"""Consultation 072: Model R3 (True self-attention recursion + ramped exit weights [0.10, 0.15, 0.25, 0.50]).
Architecture: 1 bottom layer + 2 shared recursive layers (each loop computes fresh Q, K, V from current state)
x 1..4 loops + learnable step_emb[4, 256].
Token 0 is BOS; segment IDs are masks, not embeddings.
"""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

D, V, L = 256, 4096, 512
N_BOT = 1
N_SHARED = 2
N_LOOP = 4
TOTAL_PARAMS_R3 = 3412480
EXIT_WEIGHTS = (0.10, 0.15, 0.25, 0.50)


def read(root, name):
    if "sealed_test" in str(name):
        raise RuntimeError("FORBIDDEN: sealed_test access blocked!")
    p = Path(root) / name
    x = np.fromfile(str(p) + ".u16", dtype="<u2")
    s = np.fromfile(str(p) + ".idx", dtype="<u4").astype("int64")
    if not (s[0] == 0 and s[-1] == len(x) and (np.diff(s) > 0).all() and x.min() > 0 and x.max() < V):
        raise ValueError("bad stream")
    return torch.from_numpy(x.astype("int64")), torch.from_numpy(s)


def batch(data, offset, start, b=8, l=L):
    t = torch.arange(start, start + b * l, device=data.device).view(b, l)
    seg = torch.searchsorted(offset, t, right=True) - 1
    begins = offset[seg]
    x = torch.where(t == begins, 0, data[(t - 1).clamp_min(0)])
    pos = t - torch.maximum(begins, t[:, :1])
    return x, data[t], seg, pos


def cost_r3(lengths, in_dim=0, hidden=0, needs_p1=False):
    """Exact FLOPs for R3 (N_BOT=1, N_SHARED=2 with fresh Q, K, V per loop):
    2 * (base + mlp_macs + extra_logit + k * again).
    """
    n = np.asarray(lengths, dtype=np.float64)[:, None]
    k = np.arange(1, 5, dtype=np.float64)
    base = float(N_BOT) * (12.0 * D ** 2 + 2.0 * n * D) + D * V
    again = float(N_SHARED) * (12.0 * D ** 2 + 2.0 * n * D)
    mlp_macs = float((in_dim + 4) * hidden) if hidden > 0 else 0.0
    extra_logit = (k > 1.0) * (D * V) if needs_p1 else 0.0
    return 2.0 * (base + mlp_macs + extra_logit + k * again)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(D)
        self.q, self.k, self.v, self.o = [nn.Linear(D, D, bias=False) for _ in range(4)]
        self.ff = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, 4 * D, bias=False),
            nn.GELU(),
            nn.Linear(4 * D, D, bias=False),
        )

    @staticmethod
    def split(x):
        return x.view(*x.shape[:2], 4, D // 4).transpose(1, 2)

    def memory(self, h):
        return self.split(self.k(h)), self.split(self.v(h))

    def update(self, x, h, kv, mask=None):
        a = F.scaled_dot_product_attention(self.split(self.q(h)), *kv, attn_mask=mask)
        y = x + self.o(a.transpose(1, 2).reshape_as(x))
        return y + self.ff(y)


class R3(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.bottom = nn.ModuleList(Block() for _ in range(N_BOT))
        self.shared = nn.ModuleList(Block() for _ in range(N_SHARED))
        self.step_emb = nn.Parameter(torch.empty(N_LOOP, D))
        nn.init.normal_(self.step_emb, std=0.02)
        self.out = nn.LayerNorm(D)
        u = torch.arange(L)[:, None] * torch.exp(-math.log(10000.0) * torch.arange(0, D, 2) / D)
        self.register_buffer("pe", 0.02 * torch.stack([u.sin(), u.cos()], dim=-1).flatten(1))

    def project(self, x):
        return F.linear(x, self.emb.weight)

    def forward(self, x, seg, pos, inspect=False):
        """Standard full-depth forward across all 4 loops (true self-attention recursion)."""
        mask = (seg[:, :, None] == seg[:, None, :]).tril().unsqueeze(1)
        z = self.emb(x) + self.pe[pos]
        for m in self.bottom:
            h = m.ln(z)
            kv = m.memory(h)
            z = m.update(z, h, kv, mask)
        z_bot = z
        states = []
        for k in range(N_LOOP):
            z = z + self.step_emb[k]
            for m in self.shared:
                h = m.ln(z)
                kv = m.memory(h)
                z = m.update(z, h, kv, mask)
            states.append(self.out(z))
        logits = self.project(torch.stack(states, 2))
        return (logits, states[0], self.out(z_bot)) if inspect else logits

    def forward_var_depth(self, x, seg, pos, depths):
        """True causal variable-depth forward with KV carry-over.
        depths: LongTensor (B, T) with values in {1, 2, 3, 4}.
        For tokens with depths <= k, their hidden state z and shared-layer K/V are carried over
        from their final active loop (k_t - 1) without recomputation.
        Returns final logits (B, T, V).
        """
        mask = (seg[:, :, None] == seg[:, None, :]).tril().unsqueeze(1)
        z = self.emb(x) + self.pe[pos]
        for m in self.bottom:
            h = m.ln(z)
            kv = m.memory(h)
            z = m.update(z, h, kv, mask)

        kv_carry = [None] * N_SHARED
        for k in range(N_LOOP):
            active = (depths > k)  # (B, T) bool
            active_kv = active[:, None, :, None]  # (B, 1, T, 1)
            active_z = active.unsqueeze(-1)       # (B, T, 1)
            prev_z = z
            z_cur = z + self.step_emb[k]
            for u, m in enumerate(self.shared):
                h = m.ln(z_cur)
                k_new, v_new = m.memory(h)
                if k == 0:
                    kv_carry[u] = (k_new, v_new)
                else:
                    k_old, v_old = kv_carry[u]
                    kv_carry[u] = (
                        torch.where(active_kv, k_new, k_old),
                        torch.where(active_kv, v_new, v_old),
                    )
                z_cur = m.update(z_cur, h, kv_carry[u], mask)
            z = torch.where(active_z, z_cur, prev_z)
        return self.project(self.out(z))


class StreamR3:
    """Single-document streaming reference for R3 with true causal KV carry-over."""
    def __init__(self, net: R3):
        self.m = net
        self.bot_kv = [None] * N_BOT
        self.sh_kv = [[None] * N_LOOP for _ in range(N_SHARED)]
        self.t = 0

    @staticmethod
    def _append(old, pair):
        return pair if old is None else tuple(torch.cat([a, b], dim=2) for a, b in zip(old, pair))

    def step(self, prev, choose):
        m = self.m
        if self.t == L:
            self.bot_kv = [None] * N_BOT
            self.sh_kv = [[None] * N_LOOP for _ in range(N_SHARED)]
            self.t = 0
        z = m.emb(torch.tensor([[prev]], device=m.pe.device)) + m.pe[self.t]
        self.t += 1
        for i, b in enumerate(m.bottom):
            h = b.ln(z)
            self.bot_kv[i] = self._append(self.bot_kv[i], b.memory(h))
            z = b.update(z, h, self.bot_kv[i])

        last_kv = [None] * N_SHARED
        depth = N_LOOP
        shallow = None
        for k in range(N_LOOP):
            if k < depth:
                z = z + m.step_emb[k]
                for u, b in enumerate(m.shared):
                    h = b.ln(z)
                    pair = b.memory(h)
                    last_kv[u] = pair
                    self.sh_kv[u][k] = self._append(self.sh_kv[u][k], pair)
                    z = b.update(z, h, self.sh_kv[u][k])
                if k == 0:
                    shallow = m.out(z)
                    depth = int(choose(shallow))
                    if depth not in range(1, N_LOOP + 1):
                        raise ValueError(depth)
            else:
                # Early-exited token: carry over its final active loop's KV into upper loops
                for u in range(N_SHARED):
                    self.sh_kv[u][k] = self._append(self.sh_kv[u][k], last_kv[u])
        return m.project(shallow if depth == 1 else m.out(z))[0, 0], shallow, depth


def loss(scores, target):
    """Ramped 4-exit cross-entropy loss with weights [0.10, 0.15, 0.25, 0.50]."""
    total = 0.0
    for k, w in enumerate(EXIT_WEIGHTS):
        total = total + w * F.cross_entropy(scores[:, :, k, :].reshape(-1, V), target.reshape(-1))
    return total
