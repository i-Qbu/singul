"""083 Standard Non-Recursive Causal Transformer (T_std_eq) matched in BOTH total params & inference FLOPs to R8-Full.
Determined strictly BEFORE seeing any dev loss:
  - D = 144, H = 3 (HD = 48), L_LAYERS = 16, FFN = 560, V = 4096, L_MAX = 512
  - Tied input/output embedding (emb.weight), sinusoidal PE (0.02 * sin/cos), Pre-LN, bias-free Q/K/V/O/FF1/FF2, GELU
  - Total params: 4,506,912 (= 0.9989x R8-Full 4,511,688, diff -0.11%, within +-1%)
  - Inference FLOPs on dev (262,299 pos, mean_n=229.314):
      2 * (V*D + L_LAYERS * (4*D^2 + 2*D*FFN + 2*n*D))
      = 2,913,560,727,552 FLOPs (= 0.9975x B, diff -0.25%, within +-1%)
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D = 144
H = 3
HD = D // H       # 48
L_LAYERS = 16
FFN = 560
V = 4096
L_MAX = 512
INV_LN2 = 1.0 / math.log(2.0)

PARAMS_BLK = 2 * D + 4 * D * D + 2 * D + FFN * D + D * FFN  # 244,800
TOTAL_PARAMS_TSTD = V * D + L_LAYERS * PARAMS_BLK + 2 * D   # 4,506,912


def cost_tstd(lengths: np.ndarray) -> np.ndarray:
    """Exact FLOPs (= 2 * MACs) per position for T_std_eq."""
    n = np.asarray(lengths, dtype=np.float64)
    per_blk = 4.0 * D * D + 2.0 * D * FFN + 2.0 * n * D
    return 2.0 * (float(V * D) + float(L_LAYERS) * per_blk)


class BlockStd(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.q = nn.Linear(D, D, bias=False)
        self.k = nn.Linear(D, D, bias=False)
        self.v = nn.Linear(D, D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.ff = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, FFN, bias=False),
            nn.GELU(),
            nn.Linear(FFN, D, bias=False),
        )

    @staticmethod
    def split(x: torch.Tensor) -> torch.Tensor:
        return x.view(*x.shape[:2], H, HD).transpose(1, 2)

    def forward(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(HD)
        h = self.ln(z)
        q = self.split(self.q(h))
        k = self.split(self.k(h))
        v = self.split(self.v(h))
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~mask, -1e9)
        probs = F.softmax(scores, dim=-1)
        a = torch.matmul(probs, v).transpose(1, 2).reshape_as(z)
        y = z + self.o(a)
        return y + self.ff(y)


class TStdEqNet(nn.Module):
    def __init__(self, seed: int = 67):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([BlockStd() for _ in range(L_LAYERS)])
        self.out = nn.LayerNorm(D)
        u = torch.arange(L_MAX)[:, None] * torch.exp(-math.log(10000.0) * torch.arange(0, D, 2) / D)
        self.register_buffer("pe", 0.02 * torch.stack([u.sin(), u.cos()], dim=-1).flatten(1))

    def forward(self, x: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        z = self.emb(x) + self.pe[pos].to(self.emb.weight.dtype)
        mask = (seg[:, :, None] == seg[:, None, :]).tril().unsqueeze(1)
        for blk in self.blocks:
            z = blk(z, mask)
        h = self.out(z)
        return F.linear(h, self.emb.weight)

    def ordered_parameters(self):
        return list(self.parameters())

    def flatten_params(self) -> np.ndarray:
        flat = np.concatenate([p.detach().cpu().numpy().astype(np.float32).ravel() for p in self.ordered_parameters()])
        assert len(flat) == TOTAL_PARAMS_TSTD, f"Expected {TOTAL_PARAMS_TSTD}, got {len(flat)}"
        return flat

    def flatten_grads(self) -> np.ndarray:
        parts = []
        for p in self.ordered_parameters():
            if p.grad is None:
                parts.append(np.zeros(p.numel(), dtype=np.float32))
            else:
                parts.append(p.grad.detach().cpu().numpy().astype(np.float32).ravel())
        flat = np.concatenate(parts)
        assert len(flat) == TOTAL_PARAMS_TSTD
        return flat

    def load_flat_params(self, flat: np.ndarray):
        assert len(flat) == TOTAL_PARAMS_TSTD, f"Expected {TOTAL_PARAMS_TSTD}, got {len(flat)}"
        off = 0
        with torch.no_grad():
            for p in self.ordered_parameters():
                n = p.numel()
                p.copy_(torch.from_numpy(flat[off:off + n].reshape(p.shape)).to(p.dtype))
                off += n
        assert off == TOTAL_PARAMS_TSTD


def compute_tstd_loss_bits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    B, T, _ = logits.shape
    ce_nats = F.cross_entropy(logits.reshape(B * T, V), targets.reshape(B * T), reduction="mean")
    return ce_nats * INV_LN2
