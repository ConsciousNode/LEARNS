# v0.0017 model, copied verbatim from the Kaggle notebook (cell 3) for equivalence tests
from torch.utils.checkpoint import checkpoint
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class LEARNSConfig:
    vocab_size: int = 4096
    dim: int = 192
    num_layers: int = 4
    inner_fp: int = 2
    helix_fixed_ret: bool = True
    helix_rmsnorm: bool = True
    ternary_qat: bool = False

def ste_ternary(w: torch.Tensor) -> torch.Tensor:
    scale = w.abs().mean() + 1e-8
    thr = 0.5 * scale
    q = torch.where(w > thr, torch.ones_like(w), torch.where(w < -thr, -torch.ones_like(w), torch.zeros_like(w)))
    return w + (q * scale - w).detach()

class TernaryLinear(nn.Linear):
    def __init__(self, in_f: int, out_f: int, ternary: bool = False):
        super().__init__(in_f, out_f, bias=False)
        self.ternary = ternary
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_ternary(self.weight) if self.ternary else self.weight
        return F.linear(x, w)

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

class LEARNSBlock(nn.Module):
    def __init__(self, cfg: LEARNSConfig):
        super().__init__()
        D, t = cfg.dim, cfg.ternary_qat
        self.W_A = TernaryLinear(2 * D, D, t)
        self.ln_fpAsym = nn.LayerNorm(D)
        self.W_B = TernaryLinear(2 * D, D, t)
        self.W_gA = TernaryLinear(D, D, t)
        self.W_gB = TernaryLinear(D, D, t)
        self.thetas = nn.Parameter(torch.randn(D // 2) * 0.01)
        self.rho = nn.Parameter(torch.full((D,), 2.2), requires_grad=not cfg.helix_fixed_ret)
        self.W_px = TernaryLinear(3 * D, D, t)
        self.W_prog = TernaryLinear(D, D, t)
        self.helix_norm = RMSNorm(D) if cfg.helix_rmsnorm else nn.Identity()
        self.inner_fp = cfg.inner_fp
        self.helix_fixed_ret = cfg.helix_fixed_ret

    def givens_rotate(self, h: torch.Tensor) -> torch.Tensor:
        c, s = torch.cos(self.thetas), torch.sin(self.thetas)
        h_e, h_o = h[..., 0::2], h[..., 1::2]
        out = torch.empty_like(h)
        out[..., 0::2] = c * h_e - s * h_o
        out[..., 1::2] = s * h_e + c * h_o
        return out

    def forward(self, h, R_comb, sfx, e):
        K = torch.zeros_like(h)
        for _ in range(self.inner_fp):
            K = self.ln_fpAsym(torch.tanh(self.W_A(torch.cat([K, sfx], dim=-1))))
        a_t = K
        b_t = torch.tanh(self.W_B(torch.cat([h, R_comb], dim=-1)))
        K_A = torch.sigmoid(self.W_gA(b_t)) * a_t
        K_B = torch.sigmoid(self.W_gB(a_t)) * b_t
        h_rot = self.givens_rotate(h)
        px = torch.tanh(self.W_px(torch.cat([h, 0.5 * (K_A + K_B), e], dim=-1)))
        P = self.W_prog(px)
        ret = (1.0 / (1.0 + math.exp(-2.2))) if self.helix_fixed_ret else torch.sigmoid(self.rho)
        h_next = self.helix_norm(ret * h_rot + P)
        return h_next, K_A, K_B

class LEARNSForCausalLM(nn.Module):
    def __init__(self, cfg: LEARNSConfig):
        super().__init__()
        self.cfg = cfg
        D, V, t = cfg.dim, cfg.vocab_size, cfg.ternary_qat
        self.W_embed = nn.Embedding(V, D)
        self.W_rel = TernaryLinear(D, D, t)
        self.layers = nn.ModuleList([LEARNSBlock(cfg) for _ in range(cfg.num_layers)])
        self.W_rec_A = TernaryLinear(D, D, t)
        self.W_rec_B = TernaryLinear(D, D, t)
        self.W_cross_A = TernaryLinear(D, D, t)
        self.W_cross_B = TernaryLinear(D, D, t)
        self.ln_recA = nn.LayerNorm(D)
        self.ln_recB = nn.LayerNorm(D)
        self.W_frontier = TernaryLinear(D, V, t)
        self.W_present = TernaryLinear(D, V, t)

    def set_ternary_qat(self, enabled: bool):
        self.cfg.ternary_qat = enabled
        for m in self.modules():
            if isinstance(m, TernaryLinear):
                m.ternary = enabled

    def forward(self, input_ids: torch.Tensor, state=None):
        B, T = input_ids.shape
        D = self.cfg.dim
        emb = self.W_embed(input_ids)
        if state is None:
            h = torch.zeros(B, D, device=input_ids.device, dtype=emb.dtype)
            R_A = torch.zeros_like(h)
            R_B = torch.zeros_like(h)
        else:
            h, R_A, R_B = state

        h_seq, r_seq = [], []
        for t_idx in range(T):
            R_comb = 0.5 * (R_A + R_B)
            e = emb[:, t_idx, :] + self.W_rel(R_comb)
            if t_idx == 0:
                sfx = torch.zeros_like(h)
            else:
                lo = max(0, t_idx - 16)
                n = t_idx - lo
                wts = torch.arange(1, n + 1, device=emb.device, dtype=emb.dtype).view(1, n, 1) / (n * n)
                sfx = (emb[:, lo:t_idx, :] * wts).sum(dim=1)
            for blk in self.layers:
                h, K_A, K_B = blk(h, R_comb, sfx, e)
            R_A = self.ln_recA(R_A + self.W_rec_A(K_A) + self.W_cross_A(R_B))
            R_B = self.ln_recB(R_B + self.W_rec_B(K_B) + self.W_cross_B(R_A))
            h_seq.append(h)
            r_seq.append(0.5 * (R_A + R_B))

        # Single batched Tensor Core matmul across all T tokens at once!
        H = torch.stack(h_seq, dim=1)
        R = torch.stack(r_seq, dim=1)
        logits = self.W_frontier(R) + self.W_present(H)
        return logits, (h, R_A, R_B)

