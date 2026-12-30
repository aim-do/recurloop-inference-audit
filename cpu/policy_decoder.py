"""Teacher-forced token-by-token decoding of Recurloop with a configurable KV-cache layout.

Every attention call of the current token reads the *past* positions from a physical cache slot chosen by the
policy and always uses its own current key/value for the self position. Past entries are whatever the policy
left in that slot when those positions were decoded, so the cache is on-policy (as in real serving), while the
tokens themselves are teacher-forced.

Core policies (which physical slot core iteration t uses, and whether it writes):
  per_iter : slot t, always writes                      (reference: one slot per iteration)
  last     : slot 0, always writes (overwrite)          (past = last iteration)
  first    : slot 0, writes only at t == 0              (past = first iteration)
  anchorA  : slot 0, writes only at t == A              (past = iteration A)
  modM     : slot t % M, always writes (overwrite)
  half     : slot t // (T/2), always writes (overwrite) (two slots: last of early half, last of late half)
Cross-pass policies, applied to the stages listed in cross_stages:
  own   : every pass keeps its own rows
  last  : all passes read the rows written by the final pass
  first : all passes read the rows written by pass 0
Mode 'rolling' is the paper's single-pass cached decoding: one pass per token, feedback from the previous token.
"""
import math

import torch
from torch.nn import functional as F

from common import noise_banks, slot_layout


class PolicyDecoder:
    def __init__(self, model, B, L, passes=2, depth=8, core="per_iter", cross="own",
                 cross_stages=("prelude", "core", "coda"), rolling=False, shadow=False):
        cfg = model.config
        self.m, self.B, self.L, self.T = model, B, L, depth
        self.rolling = rolling
        self.shadow = shadow
        self.K = 1 if rolling else passes
        self.H, self.D = cfg.hidden_size // 128, 128
        self.scale = 1.0 / math.sqrt(self.D)
        self.layout = slot_layout(model, depth)
        self.core, self.cross, self.cross_stages = core, cross, set(cross_stages)
        self.banks = noise_banks(model, passes)
        self.store = {}
        self.reads = 0

    # ---- policy -------------------------------------------------------------------------------------------
    def core_slot(self, t):
        c = self.core
        if c == "per_iter":
            return t, True
        if c == "last":
            return 0, True
        if c == "first":
            return 0, t == 0
        if c.startswith("anchor"):
            return 0, t == int(c[6:])
        if c.startswith("mod"):
            return t % int(c[3:]), True
        if c == "half":
            return t // max(1, self.T // 2), True
        raise ValueError(c)

    def n_physical_slots(self):
        """Number of (K or V) planes kept per token, counting every pass that owns rows."""
        total = 0
        seen = set()
        for stage, t, j in self.layout:
            key = (stage, self.core_slot(t)[0] if stage == "core" else 0, j)
            if key in seen:
                continue
            seen.add(key)
            shared = self.cross != "own" and stage in self.cross_stages
            total += 1 if shared else self.K
        return total

    # ---- attention hook -----------------------------------------------------------------------------------
    def attend(self, q, k, v):
        stage, t, j = self.layout[self.call]
        self.call += 1
        K, B, H, D, p = self.K, self.B, self.H, self.D, self.p
        if stage == "core":
            slot, write = self.core_slot(t)
        else:
            slot, write = 0, True
        shared = self.cross != "own" and stage in self.cross_stages and K > 1
        shadow_copy = shared and self.shadow
        if shadow_copy:
            shared = False
        key = (stage, slot, j)
        if key not in self.store:
            rows = (B if shared else K * B) * H
            self.store[key] = (torch.empty(rows, self.L, D), torch.empty(rows, self.L, D))
        Kc, Vc = self.store[key]
        if shared:  # (K*B,1,H,D) -> (B*H, K, D): the K passes of one sequence query the same rows
            arrange = lambda x: x.view(K, B * H, D).transpose(0, 1).contiguous()
            restore = lambda x: x.transpose(0, 1).reshape(K * B, 1, H, D)
        else:
            arrange = lambda x: x.reshape(K * B * H, 1, D)
            restore = lambda x: x.reshape(K * B, 1, H, D)
        Q, Kn, Vn = arrange(q), arrange(k), arrange(v)
        s_self = (Q * Kn).sum(-1, keepdim=True) * self.scale                    # (N, Kq, 1)
        if p == 0:
            out = Vn.clone()
        else:
            s_past = torch.bmm(Kc[:, :p], Q.transpose(1, 2)).transpose(1, 2) * self.scale   # (N, Kq, p)
            w = torch.softmax(torch.cat((s_past, s_self), -1), -1)
            out = torch.bmm(w[..., :p], Vc[:, :p]) + w[..., p:] * Vn
            self.reads += 1
        if write:
            if shared:
                src = K - 1 if self.cross == "last" else 0
                Kc[:, p] = Kn[:, src]
                Vc[:, p] = Vn[:, src]
            elif shadow_copy:  # own-row layout, but every pass gets a copy of the writer pass's entry
                src = K - 1 if self.cross == "last" else 0
                Kc.view(K, B * H, self.L, D)[:, :, p] = Kn.view(K, B * H, D)[src]
                Vc.view(K, B * H, self.L, D)[:, :, p] = Vn.view(K, B * H, D)[src]
            else:
                Kc[:, p] = Kn[:, 0]
                Vc[:, p] = Vn[:, 0]
        return restore(out)

    # ---- teacher-forced run -------------------------------------------------------------------------------
    @torch.inference_mode()
    def run(self, ids, ref_logprobs=None, keep_logits=False, progress=None, n_prompt=None, temperature=1.0, generator=None):
        m, K, B, L = self.m, self.K, self.B, self.L
        assert ids.shape == (B, L)
        wte = m.get_input_embeddings()
        ce = torch.zeros(B, L - 1)
        top1 = torch.zeros(B, L - 1, dtype=torch.long)
        kl = torch.zeros(B, L - 1) if ref_logprobs is not None else None
        logits_all = torch.empty(B, L, wte.weight.size(0)) if keep_logits else None
        prev = None
        if n_prompt is not None:  # free-running: positions >= n_prompt are sampled from this decoder's own distribution
            ids = ids.clone()
            step_logprobs = torch.empty(B, L, wte.weight.size(0), dtype=torch.float16)
        for p in range(L):
            e = wte(ids[:, p]).unsqueeze(1)
            boundary = torch.ones(B, 1, dtype=torch.bool) if p == 0 else ids[:, p - 1].eq(1).unsqueeze(1)
            if self.rolling:
                second = e if prev is None else m.inject_feedback(e, prev[0], boundary)
                rounds = [torch.stack((e, second), -2)]
                noise = self.banks[-1][:, p:p + 1].expand(B, -1, -1)
            else:
                rounds = [torch.stack((e, e), -2)]
                for k in range(1, K):
                    second = e if prev is None else m.inject_feedback(e, prev[k - 1], boundary)
                    rounds.append(torch.stack((e, second), -2))
                noise = torch.cat([bank[:, p:p + 1].expand(B, -1, -1) for bank in self.banks[:K]])
            self.p, self.call = p, 0
            h = m.trunk(torch.cat(rounds), noise, m.base.freqs_cis[:, p:p + 1], self.T, self.attend)
            hk = h.view(K, B, 1, -1)
            prev = [hk[0]] if self.rolling else [hk[k] for k in range(K - 1)]
            logits = (hk[K - 1][:, 0] @ wte.weight.T).float()
            if keep_logits:
                logits_all[:, p] = logits
            if n_prompt is not None:
                step_logprobs[:, p] = F.log_softmax(logits, -1).half()
                if p + 1 >= n_prompt and p + 1 < L:
                    ids[:, p + 1] = torch.multinomial(torch.softmax(logits / temperature, -1), 1, generator=generator).squeeze(1)
            if p < L - 1:
                lp = F.log_softmax(logits, -1)
                ce[:, p] = -lp.gather(1, ids[:, p + 1:p + 2]).squeeze(1)
                top1[:, p] = logits.argmax(-1)
                if kl is not None:
                    r = ref_logprobs[:, p].float()
                    kl[:, p] = (r.exp() * (r - lp)).sum(-1)
            if progress and (p + 1) % progress == 0:
                print(f"    step {p + 1}/{L}", flush=True)
        if n_prompt is not None:
            return dict(ids=ids, step_logprobs=step_logprobs, ce=ce, top1=top1, kl=kl, logits=logits_all)
        return dict(ce=ce, top1=top1, kl=kl, logits=logits_all)
