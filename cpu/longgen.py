"""Long decoding of Recurloop under compact KV layouts: does the error grow with the length of the self-written history?

Serving-like protocol. The prompt (n tokens) goes through the ordinary parallel forward; only the K/V sets that the
layout keeps are stored. Positions n..L-1 are then decoded one token at a time under the layout, so their K/V are
written by the layout itself and read by every later token.

Arms (what a core block of the current token reads from the past positions):
  reference      every core iteration reads the K/V set of the same iteration (40 sets per token on Recurloop-113M)
  last           one K/V set per block, written by the last core iteration (12 sets per token, 30%)
  far:A:S:W      'last' + far-read transfer. The history of a core block is split
                 into edges (the first S positions, the last W positions counting the token itself) and a far part.
                 On the anchor iterations A (0-based, comma-separated) the far part is read in full and its result
                 (u_F, z_F) is kept; on every iteration y = u_L + sigmoid(z_F - z_L) (u_F - u_L), where (u_L, z_L)
                 come from the edges with the current query. Before the first anchor only the edges are read.
                 While the history is shorter than S + W the read is full.
  depthD         'last', decoded with D core iterations instead of 8 (a control that is known to lose quality)

Modes:
  gen TEMP   free generation: token n is sampled from the exact model, the following ones from the arm's own
             distribution, argmax(logits / TEMP + Gumbel noise); the noise is the same for all arms (same SEED)
  tf         teacher-forced decoding of the real continuation
Afterwards the exact model (parallel forward) scores the very same token sequence, position by position.

usage: longgen.py OUT_JSON ARM MODE N_PROMPT L FIRST_SEQ N_SEQ [BATCH] [SEED]
       MODE: 'tf' or 'genTEMP' (e.g. gen0.8);  env LONGGEN_KEEP=dir also saves per-position arrays there
"""
import json
import os
import sys
import time

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
from common import load, forward_parallel, slot_layout, DATA  # noqa: E402
from policy_prefill import PrefillDecoder  # noqa: E402

SEG = 256                                                       # segment length for the summaries


class LongDecoder(PrefillDecoder):
    def __init__(self, model, B, L, arm):
        self.anchors, self.S, self.W, self.decode_depth = None, 0, 0, None
        core = "last"
        if arm == "reference":
            core = "per_iter"
        elif arm.startswith("far:"):
            a, s, w = arm.split(":")[1:]
            self.anchors, self.S, self.W = {int(x) for x in a.split(",")}, int(s), int(w)
        elif arm.startswith("depth"):
            self.decode_depth = int(arm[5:])
        elif arm == "first_last":
            core = "first_last"                                 # loop 0 keeps its own slot, loops 1.. share the slot of the last loop
        elif arm != "last":
            raise ValueError(arm)
        super().__init__(model, B, L, passes=2, depth=model.config.core_iterations, core=core, cross="own")
        self.far, self.far_reads, self.full_reads = {}, 0, 0

    def core_slot(self, t):
        if self.core == "first_last":
            return (0, True) if t == 0 else (1, True)
        return super().core_slot(t)

    def attend(self, q, k, v):
        stage, t, j = self.layout[self.call]
        p = self.p
        if stage != "core" or self.anchors is None or p + 1 <= self.S + self.W:
            return super().attend(q, k, v)                      # full read of the slot the layout assigns
        self.call += 1
        N, D, S = self.K * self.B * self.H, self.D, self.S
        Kc, Vc = self.store[(stage, 0, j)]
        Q, Kn, Vn = q.reshape(N, 1, D), k.reshape(N, 1, D), v.reshape(N, 1, D)
        cut = p + 1 - self.W                                    # far part = [S, cut); edges = [0, S), [cut, p) and the token itself
        Qt = Q.transpose(1, 2)
        parts = [torch.bmm(Kc[:, cut:p], Qt).squeeze(2), (Q * Kn).sum(-1)]
        if S:
            parts.insert(0, torch.bmm(Kc[:, :S], Qt).squeeze(2))
        s_loc = torch.cat(parts, -1) * self.scale               # (N, S + W)
        z_L = torch.logsumexp(s_loc, -1, keepdim=True)
        w = torch.softmax(s_loc, -1)
        u_L = torch.bmm(w[:, None, S:-1], Vc[:, cut:p]).squeeze(1) + w[:, -1:] * Vn[:, 0]
        if S:
            u_L = u_L + torch.bmm(w[:, None, :S], Vc[:, :S]).squeeze(1)
        self.full_reads += 1
        if t in self.anchors:
            s_far = torch.bmm(Kc[:, S:cut], Qt).squeeze(2) * self.scale
            self.far[j] = (torch.bmm(torch.softmax(s_far, -1)[:, None], Vc[:, S:cut]).squeeze(1), torch.logsumexp(s_far, -1, keepdim=True))
            self.far_reads += 1
        if j in self.far:
            u_F, z_F = self.far[j]
            out = u_L + torch.sigmoid(z_F - z_L) * (u_F - u_L)
        else:
            out = u_L                                           # no far result yet for this token: edges only
        Kc[:, p], Vc[:, p] = Kn[:, 0], Vn[:, 0]
        return out.reshape(self.K * self.B, 1, self.H, D)

    @torch.inference_mode()
    def decode(self, ids, n, temperature=None, generator=None, first_logits=None):
        """Prefill [0, n) exactly, then decode n..L-1. Returns the token ids and the arm's log-probabilities for the
        predictions made at positions n..L-2 (of tokens n+1..L-1)."""
        m, K, B, L = self.m, self.K, self.B, self.L
        wte = m.get_input_embeddings()
        V = wte.weight.size(0)
        ids = ids.clone()

        def pick(logits):
            g = -torch.log(-torch.log(torch.rand(B, V, generator=generator).clamp_min(1e-20)))
            return (logits / temperature + g).argmax(-1)

        if temperature is not None:
            ids[:, n] = pick(first_logits)
        prev = self.prefill(ids[:, :n])
        if self.decode_depth is not None:
            self.T, self.layout = self.decode_depth, slot_layout(m, self.decode_depth)
        arm_lp = torch.empty(B, L - 1 - n, V)
        for p in range(n, L):
            e = wte(ids[:, p]).unsqueeze(1)
            boundary = ids[:, p - 1].eq(1).unsqueeze(1)
            rounds = [torch.stack((e, e), -2), torch.stack((e, m.inject_feedback(e, prev[0], boundary)), -2)]
            noise = torch.cat([bank[:, p:p + 1].expand(B, -1, -1) for bank in self.banks[:K]])
            self.p, self.call, self.far = p, 0, {}
            h = m.trunk(torch.cat(rounds), noise, m.base.freqs_cis[:, p:p + 1], self.T, self.attend)
            hk = h.view(K, B, 1, -1)
            prev = [hk[0]]
            if p < L - 1:
                logits = (hk[K - 1][:, 0] @ wte.weight.T).float()
                arm_lp[:, p - n] = F.log_softmax(logits, -1)
                if temperature is not None:
                    ids[:, p + 1] = pick(logits)
        return ids, arm_lp


def repeated(row, n_prompt, n=4):
    """for every generated position: 1 if the n-gram ending there has already occurred earlier in the sequence"""
    seen, out = set(), []
    for i in range(n - 1, len(row)):
        g = tuple(row[i - n + 1:i + 1])
        if i >= n_prompt:
            out.append(float(g in seen))
        seen.add(g)
    return out


if __name__ == "__main__":
    out_json, arm, mode, n, L, first, n_seq = sys.argv[1], sys.argv[2], sys.argv[3], *map(int, sys.argv[4:8])
    batch = int(sys.argv[8]) if len(sys.argv) > 8 else 8
    seed = int(sys.argv[9]) if len(sys.argv) > 9 else 20261228
    temperature = None if mode == "tf" else float(mode[3:])
    if os.path.exists(out_json):                                # explicit checks: asserts vanish under python -O
        sys.exit("refusing to overwrite " + out_json)
    if (L - n) % SEG:
        sys.exit(f"the decoded length L - N_PROMPT must be a multiple of {SEG}")
    model, tok = load()
    data = torch.load(DATA).long()[first:first + n_seq, :L]
    keep = os.environ.get("LONGGEN_KEEP")
    for folder in (keep, os.path.dirname(out_json)):        # create the output folders if they are missing
        if folder:
            os.makedirs(folder, exist_ok=True)
    rows, t0, n_reads = [], time.time(), None
    for b0 in range(0, n_seq, batch):
        ids0 = data[b0:b0 + batch]
        B = ids0.size(0)
        gen = torch.Generator().manual_seed(seed + b0)
        first_logits = forward_parallel(model, ids0[:, :n])[:, n - 1] if temperature is not None else None
        dec = LongDecoder(model, B, L, arm)
        t1 = time.time()
        ids, arm_lp = dec.decode(ids0, n, temperature, gen, first_logits)
        sec = time.time() - t1
        n_reads = dict(far=dec.far_reads, split=dec.full_reads)
        del dec
        per = {}
        for c in range(0, B, 2):                                # the exact model on the same tokens, two sequences at a time
            ref = F.log_softmax(forward_parallel(model, ids[c:c + 2]), -1)[:, n:L - 1]      # predictions of tokens n+1..L-1
            lp = arm_lp[c:c + 2]
            tgt = ids[c:c + 2, n + 1:, None]
            vals = dict(kl_ref_arm=(ref.exp() * (ref - lp)).sum(-1), kl_arm_ref=(lp.exp() * (lp - ref)).sum(-1),
                        nll_ref=-ref.gather(2, tgt).squeeze(2), nll_arm=-lp.gather(2, tgt).squeeze(2),
                        ent_ref=-(ref.exp() * ref).sum(-1), ent_arm=-(lp.exp() * lp).sum(-1),
                        top1_same=(ref.argmax(-1) == lp.argmax(-1)).float())
            for kname, x in vals.items():
                per.setdefault(kname, []).append(x)
            del ref
        per = {kname: torch.cat(x) for kname, x in per.items()}          # (B, L - 1 - n); index i is the prediction of token n + 1 + i
        if keep:
            torch.save(dict(ids=ids.int(), **per), os.path.join(keep, os.path.basename(out_json)[:-5] + f".b{b0}.pt"))
        for i in range(B):
            rep = repeated(ids[i].tolist(), n)                           # index g is the generated token n + g
            seg = {}
            for kname, x in per.items():                                 # token n itself comes from the exact model: not scored
                full = torch.cat((torch.full((1,), float("nan")), x[i]))
                seg[kname] = [full[s:s + SEG][~full[s:s + SEG].isnan()].mean().item() for s in range(0, L - n, SEG)]
            seg["rep4"] = [sum(rep[s:s + SEG]) / SEG for s in range(0, L - n, SEG)]
            rows.append(dict(seq=first + b0 + i, ids=ids[i, n:].tolist(), **seg))
        last = rows[-B:]
        mean = lambda kname, s: sum(r[kname][s] for r in last) / B
        nseg = (L - n) // SEG
        print(f"{arm} {mode} seqs {first + b0}..{first + b0 + B - 1}: {sec:.0f}s, {1000 * sec / (L - n):.0f} ms/step | KL(ref||arm) by segment "
              + " ".join(f"{mean('kl_ref_arm', s):.4f}" for s in range(nseg)) + " | rep4 " + " ".join(f"{mean('rep4', s):.3f}" for s in range(nseg))
              + " | exact NLL " + " ".join(f"{mean('nll_ref', s):.2f}" for s in range(nseg)), flush=True)
        json.dump(dict(arm=arm, mode=mode, n_prompt=n, L=L, first=first, n_seq=len(rows), seed=seed, segment=SEG, batch=batch,
                       reads=n_reads, seconds=time.time() - t0, complete=b0 + batch >= n_seq, rows=rows), open(out_json + ".partial", "w"))
    os.replace(out_json + ".partial", out_json)
