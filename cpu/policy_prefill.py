"""Serving-like protocol: the prompt is prefilled with the ordinary parallel forward (every iteration attends to
same-iteration keys/values), only the planes the policy keeps are stored, then decoding continues token by token
under the policy. Compare with policy_decoder.PolicyDecoder.run, where the cache is built under the policy from
position 0."""
import torch
from torch.nn import functional as F

from recurloop.modeling_recurloop import attention
from policy_decoder import PolicyDecoder


class PrefillDecoder(PolicyDecoder):
    @torch.inference_mode()
    def prefill(self, ids):
        m, B, H, D = self.m, self.B, self.H, self.D
        n = ids.size(1)
        passes = len(self.banks)                       # passes run during prefill (2), even in rolling mode
        Kd = self.K                                    # passes that own rows while decoding (1 in rolling mode)
        e = m.get_input_embeddings()(ids)
        boundary = F.pad(ids[:, :-1].eq(1), (1, 0), value=True)
        freq = m.base.freqs_cis[:, :n]
        h, hs = None, []
        for k in range(passes):
            second = e if h is None else m.inject_feedback(e, F.pad(h[:, :-1], (0, 0, 1, 0)), boundary)
            init = self.banks[k][:, :n].expand(B, -1, -1)
            call = [0]

            def attend(q, kk, v, _k=k):
                stage, t, j = self.layout[call[0]]
                call[0] += 1
                slot, write = self.core_slot(t) if stage == "core" else (0, True)
                if write:
                    shared = self.cross != "own" and stage in self.cross_stages and Kd > 1
                    key = (stage, slot, j)
                    if key not in self.store:
                        rows = (B if shared else Kd * B) * H
                        self.store[key] = (torch.empty(rows, self.L, D), torch.empty(rows, self.L, D))
                    Kc, Vc = self.store[key]
                    kb = kk.permute(0, 2, 1, 3).reshape(B * H, n, D)
                    vb = v.permute(0, 2, 1, 3).reshape(B * H, n, D)
                    if self.rolling:                    # keep the final prefill pass only
                        if _k == passes - 1:
                            Kc[:, :n], Vc[:, :n] = kb, vb
                    elif shared:
                        if _k == (Kd - 1 if self.cross == "last" else 0):
                            Kc[:, :n], Vc[:, :n] = kb, vb
                    else:
                        Kc.view(Kd, B * H, self.L, D)[_k, :, :n] = kb
                        Vc.view(Kd, B * H, self.L, D)[_k, :, :n] = vb
                return attention(q, kk, v)

            h = m.trunk(torch.stack((e, second), -2), init, freq, self.T, attend)
            hs.append(h)
        if self.rolling:
            return [hs[-1][:, n - 1:n].clone()]
        return [hs[k][:, n - 1:n].clone() for k in range(Kd - 1)]

    @torch.inference_mode()
    def run_after_prefill(self, ids, n, ref_logprobs=None):
        """Prefill positions [0, n) in parallel, then decode positions n..L-1 teacher-forced under the policy."""
        m, K, B, L = self.m, self.K, self.B, self.L
        wte = m.get_input_embeddings()
        prev = self.prefill(ids[:, :n])
        ce = torch.zeros(B, L - 1 - n)
        kl = torch.zeros(B, L - 1 - n) if ref_logprobs is not None else None
        top1 = torch.zeros(B, L - 1 - n, dtype=torch.long)
        for p in range(n, L):
            e = wte(ids[:, p]).unsqueeze(1)
            boundary = ids[:, p - 1].eq(1).unsqueeze(1)
            if self.rolling:
                rounds = [torch.stack((e, m.inject_feedback(e, prev[0], boundary)), -2)]
                noise = self.banks[-1][:, p:p + 1].expand(B, -1, -1)
            else:
                rounds = [torch.stack((e, e), -2)]
                for k in range(1, K):
                    rounds.append(torch.stack((e, m.inject_feedback(e, prev[k - 1], boundary)), -2))
                noise = torch.cat([bank[:, p:p + 1].expand(B, -1, -1) for bank in self.banks[:K]])
            self.p, self.call = p, 0
            h = m.trunk(torch.cat(rounds), noise, m.base.freqs_cis[:, p:p + 1], self.T, self.attend)
            hk = h.view(K, B, 1, -1)
            prev = [hk[0]] if self.rolling else [hk[k] for k in range(K - 1)]
            if p < L - 1:
                lp = F.log_softmax((hk[K - 1][:, 0] @ wte.weight.T).float(), -1)
                ce[:, p - n] = -lp.gather(1, ids[:, p + 1:p + 2]).squeeze(1)
                top1[:, p - n] = lp.argmax(-1)
                if kl is not None:
                    r = ref_logprobs[:, p].float()
                    kl[:, p - n] = (r.exp() * (r - lp)).sum(-1)
        return dict(ce=ce, kl=kl, top1=top1)
