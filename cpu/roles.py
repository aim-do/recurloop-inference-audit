"""Who writes the history and who reads it: read error and write error of compact KV layouts on Recurloop.

A layout tells which stored plane of the earlier positions every loop of the core reads:
    exact       loop t reads plane t                         (the model as trained)
    last        every loop reads the plane of the last loop  (30% of the cache)
    first_last  loop 0 reads plane 0, the others the last    (40% of the cache)
Every loop always writes its own plane, so one history can be read by any layout (emulated storage).

Protocol, teacher-forced on real text. Positions [0, n0) are prefilled exactly. Positions [n0, N) are decoded one by
one under the WRITER layout: this is the history. Positions [N, L) are then decoded under the READER layout and scored
against the exact model on the same tokens. For the writer `exact` the history is simply an exact prefill up to N.
    read error   = (writer exact, reader R)        write error = (writer W, reader exact)

usage: roles.py OUT_DIR N0 N L FIRST_SEQ N_SEQ [BATCH]
writes OUT_DIR/W__R.npz (kl, nll_ref, nll_arm of shape (sequences, L - 1 - N); index i is the prediction of token N + 1 + i)
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load, forward_parallel, DATA  # noqa: E402
from policy_prefill import PrefillDecoder  # noqa: E402

RULES = ("exact", "last", "first_last")


class RoleDecoder(PrefillDecoder):
    def __init__(self, model, B, L):
        super().__init__(model, B, L, passes=2, depth=model.config.core_iterations, core="per_iter", cross="own")
        self.rule = "exact"

    def read_plane(self, t):
        if self.rule == "exact":
            return t
        if self.rule == "last":
            return self.T - 1
        if self.rule == "first_last":
            return 0 if t == 0 else self.T - 1
        raise ValueError(self.rule)

    def attend(self, q, k, v):
        stage, t, j = self.layout[self.call]
        self.call += 1
        p, D = self.p, self.D
        n = self.K * self.B * self.H
        Q, Kn, Vn = q.reshape(n, 1, D), k.reshape(n, 1, D), v.reshape(n, 1, D)
        core = stage == "core"
        Kc, Vc = self.store[(stage, self.read_plane(t) if core else 0, j)]       # the plane this loop reads
        s_self = (Q * Kn).sum(-1, keepdim=True) * self.scale
        s_past = torch.bmm(Kc[:, :p], Q.transpose(1, 2)).transpose(1, 2) * self.scale
        w = torch.softmax(torch.cat((s_past, s_self), -1), -1)
        out = torch.bmm(w[..., :p], Vc[:, :p]) + w[..., p:] * Vn
        Kw, Vw = self.store[(stage, t if core else 0, j)]                        # every loop writes its own plane
        Kw[:, p], Vw[:, p] = Kn[:, 0], Vn[:, 0]
        return out.reshape(self.K * self.B, 1, self.H, D)

    @torch.inference_mode()
    def steps(self, ids, prev, a, b, rule, want_logprobs):
        """decode positions a..b-1 teacher-forced under `rule`; -> (state for the next token, log-probs of tokens a+1..b-1 or None)"""
        m, K, B = self.m, self.K, self.B
        wte = m.get_input_embeddings()
        self.rule = rule
        lp = torch.empty(B, b - 1 - a, wte.weight.size(0)) if want_logprobs else None
        for p in range(a, b):
            e = wte(ids[:, p]).unsqueeze(1)
            boundary = ids[:, p - 1].eq(1).unsqueeze(1)
            rounds = [torch.stack((e, e), -2), torch.stack((e, m.inject_feedback(e, prev[0], boundary)), -2)]
            noise = torch.cat([bank[:, p:p + 1].expand(B, -1, -1) for bank in self.banks[:K]])
            self.p, self.call = p, 0
            h = m.trunk(torch.cat(rounds), noise, m.base.freqs_cis[:, p:p + 1], self.T, self.attend)
            hk = h.view(K, B, 1, -1)
            prev = [hk[0]]
            if want_logprobs and p < b - 1:
                lp[:, p - a] = F.log_softmax((hk[K - 1][:, 0] @ wte.weight.T).float(), -1)
        return prev, lp


if __name__ == "__main__":
    out_dir, (n0, N, L, first, n_seq) = sys.argv[1], map(int, sys.argv[2:7])
    batch = int(sys.argv[7]) if len(sys.argv) > 7 else 8
    writers = os.environ.get("ROLES_WRITERS", ",".join(RULES)).split(",")
    readers = os.environ.get("ROLES_READERS", ",".join(RULES)).split(",")
    os.makedirs(out_dir, exist_ok=True)
    model, tok = load()
    data = torch.load(DATA).long()[first:first + n_seq, :L]
    acc = {(w, r): dict(kl=[], nll_ref=[], nll_arm=[]) for w in writers for r in readers}
    t0 = time.time()
    for b0 in range(0, n_seq, batch):
        ids = data[b0:b0 + batch]
        B = ids.size(0)
        ref = torch.cat([F.log_softmax(forward_parallel(model, ids[c:c + 2]), -1)[:, N:L - 1] for c in range(0, B, 2)])   # tokens N+1..L-1
        tgt = ids[:, N + 1:, None]
        nll_ref = -ref.gather(2, tgt).squeeze(2)
        for w in writers:
            dec = RoleDecoder(model, B, L)
            t1 = time.time()
            if w == "exact":
                prev = dec.prefill(ids[:, :N])                                   # an exact history up to N
            else:
                prev = dec.prefill(ids[:, :n0])
                prev, _ = dec.steps(ids, prev, n0, N, w, False)                   # the history written under the layout w
            t_hist = time.time() - t1
            line = []
            for r in readers:
                _, lp = dec.steps(ids, [x.clone() for x in prev], N, L, r, True)   # rows >= N are rewritten by every reader
                kl = (ref.exp() * (ref - lp)).sum(-1)
                a = acc[(w, r)]
                a["kl"].append(kl), a["nll_ref"].append(nll_ref), a["nll_arm"].append(-lp.gather(2, tgt).squeeze(2))
                line.append(f"{r} {kl.mean():.5f}")
                del lp
            del dec
            print(f"seqs {first + b0}..{first + b0 + B - 1} writer {w:10s} history {t_hist:5.0f}s | mean KL by reader: " + ", ".join(line)
                  + f" | {time.time() - t0:.0f}s", flush=True)
        del ref
    for (w, r), a in acc.items():
        np.savez_compressed(os.path.join(out_dir, f"{w}__{r}.npz"), **{k: torch.cat(v).numpy().astype(np.float32) for k, v in a.items()})
    print("done", f"{time.time() - t0:.0f}s")
