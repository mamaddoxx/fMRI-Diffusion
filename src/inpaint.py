import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import os, math, json, csv, random
from dataclasses import dataclass, asdict
from typing import Optional, Tuple, Dict, Any, List
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ----------------------------
# Plotting (optional)
# ----------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except Exception:
    _HAS_PLT = False

# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    # data
    data_path: str = "subjects_timeseries.npy"   # (N,K,Tfull)
    roi_index_path: Optional[str] = None         # json/txt indices
    roi_indices: Optional[List[int]] = None      # direct list overrides roi_index_path
    train_frac: float = 0.8
    seed: int = 42

    # window/masking
    T: int = 152
    cond_frac: float = 0.8
    mask_mode: str = "center"  # "center" or "center_random" (recommended), also supports "random", "contiguous_obs"

    # model
    base_ch: int = 64
    ch_mult: Tuple[int, ...] = (1, 2, 2, 4)
    num_res_blocks: int = 2
    attn_resolutions: Tuple[int, ...] = (32,)
    dropout: float = 0.1
    groups: int = 8
    attn_heads: int = 4
    attn_head_dim: int = 32
    time_ch: int = 256

    # diffusion
    timesteps: int = 100
    beta_start: float = 1e-4
    beta_end: float = 0.02

    # training
    device: str = "cpu"
    epochs: int = 300
    batch_size: int = 4
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    num_workers: int = 0

    # losses (computed ONLY on missing region)
    lambda_x0_missing: float = 0.05     # small is safer
    lambda_fc_missing: float = 0.0      # keep 0 until inpainting works

    # robust x0
    x0_huber_beta: float = 0.5
    x0_clamp: float = 5.0

    # ema
    ema_decay: float = 0.995

    # logging/checkpoints
    out_dir: str = "outputs/inpaint"
    save_every: int = 20

    # sampling during training
    sample_every: int = 20
    num_sample_subjects: int = 4
    sample_steps: Optional[int] = None     # None => cfg.timesteps
    sample_clamp: float = 5.0

    # visualization
    plot_num_rois: int = 6
    plot_max_T: int = 512

    # deterministic validation
    val_deterministic: bool = True
    val_fixed_t: int = 100               # will be clamped to [0, timesteps-1]
    val_fixed_eps_seed: int = 1234
    val_fixed_mask_seed: int = 4321

    # early stopping
    early_stop_patience: int = 200
    early_stop_min_delta: float = 0.0
    early_stop_warmup: int = 0


# ----------------------------
# Utilities
# ----------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def save_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def load_roi_indices(cfg: Config, K: int) -> np.ndarray:
    if cfg.roi_indices is not None and len(cfg.roi_indices) > 0:
        idx = np.array(cfg.roi_indices, dtype=np.int64)
        return idx

    path = cfg.roi_index_path
    if path is None:
        return np.arange(K, dtype=np.int64)

    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        return np.array(idx, dtype=np.int64)

    with open(path, "r", encoding="utf-8") as f:
        txt = f.read().strip().replace(",", " ")
    idx = [int(x) for x in txt.split() if len(x)]
    return np.array(idx, dtype=np.int64)


def make_time_mask(T: int, cond_frac: float, mode: str = "center") -> np.ndarray:
    """
    Returns mask m: (T,) float32 with 1=observed, 0=missing.

    For "fill the middle": use mode="center" or "center_random".
    - cond_frac controls observed fraction (left+right). missing length = T - round(T*cond_frac)

    Other modes:
    - "random": observed points random
    - "contiguous_obs": observed is one contiguous block (NOT center fill)
    """
    Tc = int(round(T * cond_frac))  # number observed
    Tc = max(2, min(T - 2, Tc))
    Lmiss = T - Tc
    Lmiss = max(1, min(T - 1, Lmiss))

    if mode in ("center", "center_random"):
        m = np.ones((T,), dtype=np.float32)
        start = (T - Lmiss) // 2
        if mode == "center_random":
            jitter = max(1, int(0.1 * T))
            start = start + np.random.randint(-jitter, jitter + 1)
            start = int(np.clip(start, 0, T - Lmiss))
        m[start:start + Lmiss] = 0.0
        return m

    if mode == "random":
        m = np.zeros((T,), dtype=np.float32)
        idx = np.random.choice(T, size=Tc, replace=False)
        m[idx] = 1.0
        return m

    if mode == "contiguous_obs":
        m = np.zeros((T,), dtype=np.float32)
        start = np.random.randint(0, T - Tc + 1)
        m[start:start + Tc] = 1.0
        return m

    raise ValueError(f"Unknown mask_mode={mode}")


def compute_norm_stats(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # data: (N,K,T)
    mean = data.mean(axis=(0, 2))
    std = data.std(axis=(0, 2))
    std = np.maximum(std, 1e-2)  # avoid tiny std
    return mean.astype(np.float32), std.astype(np.float32)


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


def _seed_worker(worker_id: int, base_seed: int):
    seed = int(base_seed) + int(worker_id)
    np.random.seed(seed)
    random.seed(seed)


def _masked_mse_mean(pred: torch.Tensor, target: torch.Tensor, w: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # pred/target/w: (B,*,T). returns mean over masked elements only.
    num = ((pred - target) ** 2 * w).sum()
    den = w.sum().clamp(min=eps)
    return num / den


# ----------------------------
# Dataset
# ----------------------------
class MultiROISeriesDataset(Dataset):
    """
    Returns:
      x      (K,T) normalized
      mask   (K,T) 1 observed, 0 missing (middle is missing in center-mode)
    """
    def __init__(self, data: np.ndarray, T: int, cond_frac: float, mask_mode: str,
                 mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.data = data
        self.N, self.K, self.Tfull = data.shape
        self.T = min(T, self.Tfull)
        self.cond_frac = cond_frac
        self.mask_mode = mask_mode
        self.mean = mean
        self.std = std

    def __len__(self): return self.N

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        x = self.data[idx]  # (K,Tfull)

        if self.T < self.Tfull:
            start = np.random.randint(0, self.Tfull - self.T + 1)
            x = x[:, start:start + self.T]
        else:
            x = x[:, :self.T]

        x = (x - self.mean[:, None]) / (self.std[:, None] + 1e-8)
        x = x.astype(np.float32)

        m = make_time_mask(self.T, self.cond_frac, self.mask_mode)  # (T,)
        mK = np.repeat(m[None, :], self.K, axis=0).astype(np.float32)
        mK = (mK > 0.5).astype(np.float32)

        return {"x": torch.from_numpy(x), "mask": torch.from_numpy(mK)}


# ----------------------------
# Model blocks
# ----------------------------
class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, time_ch: int, dropout: float, groups: int):
        super().__init__()
        assert in_ch % groups == 0 and out_ch % groups == 0
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_ch, out_ch))
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None]
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)
class SelfAttention1D(nn.Module):
    def __init__(self, ch: int, heads: int, head_dim: int, groups: int):
        super().__init__()
        assert ch % groups == 0
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.norm = nn.GroupNorm(groups, ch)
        self.qkv = nn.Conv1d(ch, inner * 3, 1)
        self.proj = nn.Conv1d(inner, ch, 1)

    def forward(self, x):
        b, c, t = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        inner = self.heads * self.head_dim
        q, k, v = qkv[:, :inner], qkv[:, inner:2*inner], qkv[:, 2*inner:]
        q = q.view(b, self.heads, self.head_dim, t)
        k = k.view(b, self.heads, self.head_dim, t)
        v = v.view(b, self.heads, self.head_dim, t)
        scale = 1.0 / math.sqrt(self.head_dim)
        attn = torch.einsum("bhdt,bhds->bhts", q * scale, k).softmax(dim=-1)
        out = torch.einsum("bhts,bhds->bhdt", attn, v).reshape(b, inner, t)
        return x + self.proj(out)

class Downsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 4, stride=2, padding=1)
    def forward(self, x): return self.conv(x)

class Upsample1D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=1)
    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)

class UNet1DConditional(nn.Module):
    """
    Input channels: noisy_x (K) + x_cond (K) + mask (K) => 3K
    Output: eps_pred (K)
    """
    def __init__(self, K: int, T: int, cfg: Config):
        super().__init__()
        self.K = K
        self.T = T
        self.time_ch = cfg.time_ch
        self.attn_resolutions = set(cfg.attn_resolutions)

        in_ch = 3 * K
        base = cfg.base_ch

        self.time_in = nn.Linear(cfg.time_ch, cfg.time_ch)
        self.time_mlp = nn.Sequential(
            nn.Linear(cfg.time_ch, cfg.time_ch * 4),
            nn.SiLU(),
            nn.Linear(cfg.time_ch * 4, cfg.time_ch),
        )

        self.in_conv = nn.Conv1d(in_ch, base, 3, padding=1)

        self.downs = nn.ModuleList()
        self.down_channels = [base]
        ch = base
        cur_T = T

        for i, mult in enumerate(cfg.ch_mult):
            out_ch = base * mult
            for _ in range(cfg.num_res_blocks):
                self.downs.append(ResBlock1D(ch, out_ch, cfg.time_ch, cfg.dropout, cfg.groups))
                ch = out_ch
                if cur_T in self.attn_resolutions:
                    self.downs.append(SelfAttention1D(ch, cfg.attn_heads, cfg.attn_head_dim, cfg.groups))
                self.down_channels.append(ch)
            if i != len(cfg.ch_mult) - 1:
                self.downs.append(Downsample1D(ch))
                cur_T //= 2
                self.down_channels.append(ch)

        self.mid1 = ResBlock1D(ch, ch, cfg.time_ch, cfg.dropout, cfg.groups)
        self.mid_attn = SelfAttention1D(ch, cfg.attn_heads, cfg.attn_head_dim, cfg.groups)
        self.mid2 = ResBlock1D(ch, ch, cfg.time_ch, cfg.dropout, cfg.groups)

        self.ups = nn.ModuleList()
        cur_T = T // (2 ** (len(cfg.ch_mult) - 1))
        for i, mult in list(enumerate(cfg.ch_mult))[::-1]:
            out_ch = base * mult
            for _ in range(cfg.num_res_blocks + 1):
                skip_ch = self.down_channels.pop()
                self.ups.append(ResBlock1D(ch + skip_ch, out_ch, cfg.time_ch, cfg.dropout, cfg.groups))
                ch = out_ch
                if cur_T in self.attn_resolutions:
                    self.ups.append(SelfAttention1D(ch, cfg.attn_heads, cfg.attn_head_dim, cfg.groups))
            if i != 0:
                self.ups.append(Upsample1D(ch))
                cur_T *= 2

        self.out_norm = nn.GroupNorm(cfg.groups, ch)
        self.out_conv = nn.Conv1d(ch, K, 3, padding=1)

    def forward(self, x_t, t, x_cond, mask):
        # (B,K,T) -> concat as channels for Conv1d => (B,3K,T)
        x_in = torch.cat([x_t, x_cond, mask], dim=1)
        h = self.in_conv(x_in)

        t_emb = timestep_embedding(t, self.time_ch)
        t_emb = self.time_in(t_emb)
        t_emb = self.time_mlp(t_emb)

        hs = [h]
        for layer in self.downs:
            if isinstance(layer, ResBlock1D):
                h = layer(h, t_emb); hs.append(h)
            elif isinstance(layer, SelfAttention1D):
                h = layer(h); hs.append(h)
            else:
                h = layer(h); hs.append(h)

        h = self.mid1(h, t_emb)
        h = self.mid_attn(h)
        h = self.mid2(h, t_emb)

        for layer in self.ups:
            if isinstance(layer, ResBlock1D):
                skip = hs.pop()
                h = torch.cat([h, skip], dim=1)
                h = layer(h, t_emb)
            elif isinstance(layer, SelfAttention1D):
                h = layer(h)
            else:
                h = layer(h)

        return self.out_conv(F.silu(self.out_norm(h)))
# ----------------------------
# Diffusion
# ----------------------------
class Diffusion1D:
    def __init__(self, timesteps: int, beta_start: float, beta_end: float, device: str):
        self.timesteps = timesteps
        self.device = device
        betas = torch.linspace(beta_start, beta_end, timesteps, device=device)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alpha_bar = alpha_bar
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        a = self.sqrt_alpha_bar[t].view(-1, 1, 1)
        b = self.sqrt_one_minus_alpha_bar[t].view(-1, 1, 1)
        return a * x0 + b * noise

    @torch.no_grad()
    def p_sample(self, model: nn.Module, x_t: torch.Tensor, t_int: int, x_cond: torch.Tensor, mask: torch.Tensor):
        bsz = x_t.shape[0]
        t = torch.full((bsz,), t_int, device=x_t.device, dtype=torch.long)
        eps = model(x_t, t, x_cond, mask)

        beta_t = self.betas[t_int]
        alpha_t = self.alphas[t_int]
        alpha_bar_t = self.alpha_bar[t_int]

        # DDPM mean
        coef1 = 1.0 / torch.sqrt(alpha_t)
        coef2 = beta_t / torch.sqrt(1.0 - alpha_bar_t + 1e-8)
        mean = coef1 * (x_t - coef2 * eps)

        if t_int > 0:
            z = torch.randn_like(x_t)
            x_prev = mean + torch.sqrt(beta_t) * z
        else:
            x_prev = mean
        return x_prev

    @torch.no_grad()
    def sample_inpaint_hard_centerfill(
        self,
        model: nn.Module,
        x_clean: torch.Tensor,    # (B,K,T) clean normalized ground truth (used for conditioning on observed region)
        mask: torch.Tensor,       # (B,K,T) 1 observed, 0 missing (middle missing)
        steps: Optional[int] = None,
        clamp: Optional[float] = 5.0,
    ) -> torch.Tensor:
        """
        Hard conditioning with forward-consistent noised observations.

        Important stability detail:
        - At each timestep t, we draw ONE noise eps_t and use it to create x_obs_t = q_sample(x_clean, t, eps_t).
        - We overwrite observed region ONCE before the reverse step.
        - After reverse step, we project the observed region to the SAME x_obs_t (same eps_t).
          (Do NOT resample new noise for the same timestep; that introduces inconsistency.)
        """
        if steps is None:
            steps = self.timesteps
        if steps != self.timesteps:
            raise ValueError("This sampler currently expects steps == timesteps for consistency.")

        B, K, T = x_clean.shape
        x_t = torch.randn((B, K, T), device=x_clean.device)


        
        for t_int in reversed(range(self.timesteps)):
            eps_t = torch.randn_like(x_clean)
            t = torch.full((B,), t_int, device=x_clean.device, dtype=torch.long)
            x_obs_t = self.q_sample(x_clean, t, eps_t)
            x_t = mask * x_obs_t + (1.0 - mask) * x_t
            x_t = self.p_sample(model, x_t, t_int, x_obs_t, mask)

            # enforce again using SAME x_obs_t
            x_t = mask * x_obs_t + (1.0 - mask) * x_t

            if clamp is not None:
                x_t = x_t.clamp(-clamp, clamp)

        # final exact projection to clean observed values
        x_t = mask * x_clean + (1.0 - mask) * x_t
        return x_t

# ----------------------------
# FC (optional)
# ----------------------------
def fc_masked(x: torch.Tensor, include_t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    x: (B,K,T)
    include_t: (B,1,T) with 1 for included timesteps, 0 excluded
    returns: (B,K,K) FC-like correlation computed only over included timesteps
    """
    w = include_t
    wsum = w.sum(dim=-1, keepdim=True)  # (B,1,1)
    valid = (wsum >= 8.0).float()
    wsum_safe = wsum.clamp(min=8.0)

    mean = (x * w).sum(dim=-1, keepdim=True) / wsum_safe
    xc = (x - mean) * w
    var = (xc * xc).sum(dim=-1, keepdim=True) / (wsum_safe - 1.0)
    std = torch.sqrt(var + eps).clamp(min=1e-2)
    xz = xc / std

    denom = (wsum_safe - 1.0).view(-1, 1, 1)
    fc = (xz @ xz.transpose(1, 2)) / denom
    fc = fc * valid.view(-1, 1, 1)
    return fc.clamp(-1.0, 1.0)

# ----------------------------
# EMA
# ----------------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[n].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for n, p in model.named_parameters():
            if n in self.shadow:
                p.data.copy_(self.shadow[n])
# ----------------------------
# History + plotting
# ----------------------------
def init_history():
    keys = [
        "train_loss_total","train_loss_eps","train_loss_x0","train_loss_fc",
        "val_loss_total","val_loss_eps","val_loss_x0","val_loss_fc",
    ]
    return {k: [] for k in keys}

def append_history(h, tr, va):
    h["train_loss_total"].append(tr["loss_total"])
    h["train_loss_eps"].append(tr["loss_eps"])
    h["train_loss_x0"].append(tr["loss_x0"])
    h["train_loss_fc"].append(tr["loss_fc"])
    h["val_loss_total"].append(va["loss_total"])
    h["val_loss_eps"].append(va["loss_eps"])
    h["val_loss_x0"].append(va["loss_x0"])
    h["val_loss_fc"].append(va["loss_fc"])

def save_history_json_csv(history, out_dir):
    save_json(os.path.join(out_dir, "history.json"), history)
    keys = list(history.keys())
    n = len(history[keys[0]]) if keys else 0
    with open(os.path.join(out_dir, "history.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + keys)
        for i in range(n):
            w.writerow([i+1] + [history[k][i] for k in keys])

def plot_history(history, out_dir):
    if not _HAS_PLT:
        return
    ensure_dir(os.path.join(out_dir, "history_plots"))
    d = os.path.join(out_dir, "history_plots")
    epochs = np.arange(1, len(history["train_loss_total"]) + 1)

    def _plot(keys, title, fname):
        plt.figure(figsize=(8,5))
        for k in keys:
            plt.plot(epochs, history[k], label=k)
        plt.title(title); plt.xlabel("epoch"); plt.ylabel("loss")
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(d, fname), dpi=150)
        plt.close()

    _plot(["train_loss_total","val_loss_total"], "Total loss", "loss_total.png")
    _plot(["train_loss_eps","train_loss_x0","train_loss_fc"], "Train loss terms", "loss_terms_train.png")
    _plot(["val_loss_eps","val_loss_x0","val_loss_fc"], "Val loss terms", "loss_terms_val.png")


def save_sample_npys(sample: Dict[str, torch.Tensor], out_dir: str):
    ensure_dir(out_dir)
    for k, v in sample.items():
        np.save(os.path.join(out_dir, f"{k}.npy"), v.numpy())


def plot_sample_heatmaps(sample: Dict[str, torch.Tensor], out_dir: str, max_T: int = 512):
    if not _HAS_PLT:
        return
    ensure_dir(out_dir)
    x_true = sample["x_true"][0].numpy()
    x_cond = sample["x_cond"][0].numpy()
    x_hat  = sample["x_hat"][0].numpy()
    mask   = sample["mask"][0].numpy()

    T = min(x_true.shape[1], max_T)
    x_true, x_cond, x_hat, mask = x_true[:,:T], x_cond[:,:T], x_hat[:,:T], mask[:,:T]

    def _hm(arr, title, fname, vmin=-3, vmax=3, cmap="coolwarm"):
        plt.figure(figsize=(10,4))
        plt.imshow(arr, aspect="auto", interpolation="nearest", vmin=vmin, vmax=vmax, cmap=cmap)
        plt.colorbar(fraction=0.046, pad=0.04)
        plt.title(title); plt.xlabel("time"); plt.ylabel("ROI")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), dpi=150)
        plt.close()

    _hm(x_true, "x_true (normalized)", "heat_true.png")
    _hm(x_cond, "x_cond = x_true * mask (observed only)", "heat_cond.png")
    _hm(x_hat,  "x_hat (inpaint)", "heat_inpaint.png")
    _hm((x_hat-x_true), "error (x_hat - x_true)", "heat_error.png")
    _hm(mask, "mask (1=observed, 0=missing middle)", "heat_mask.png", vmin=0, vmax=1, cmap="gray")


def plot_sample_roi_traces(sample: Dict[str, torch.Tensor], out_dir: str, num_rois: int = 6, max_T: int = 512):
    if not _HAS_PLT:
        return
    ensure_dir(out_dir)
    x_true = sample["x_true"][0].numpy()
    x_cond = sample["x_cond"][0].numpy()
    x_hat  = sample["x_hat"][0].numpy()
    mask   = sample["mask"][0].numpy()

    K, Tfull = x_true.shape
    T = min(Tfull, max_T)
    rois = np.linspace(0, K-1, num=min(num_rois, K), dtype=int)
    t = np.arange(T)

    for r in rois:
        plt.figure(figsize=(10,3))
        plt.plot(t, x_true[r,:T], label="true", lw=1.5)
        plt.plot(t, x_hat[r,:T], label="inpaint", lw=1.2)
        obs = mask[r,:T] > 0.5
        plt.scatter(t[obs], x_cond[r,:T][obs], s=10, label="observed (cond)", alpha=0.8)
        plt.title(f"ROI {r} trace (normalized)")
        plt.xlabel("time"); plt.ylabel("value")
        plt.grid(True, alpha=0.3); plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"roi_{r:04d}.png"), dpi=150)
        plt.close()


# ----------------------------
# Eval + sampling helpers
# ----------------------------
@torch.no_grad()
def eval_one_epoch(model, ema: EMA, diffusion: Diffusion1D, loader, cfg: Config, deterministic: bool = False):
    """
    Deterministic validation:
      - fixed t (cfg.val_fixed_t)
      - fixed eps per batch (seeded)
    Losses are computed ONLY on missing region.
    """
    was_training = model.training
    model.eval()

    # swap in EMA weights
    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema.copy_to(model)

    tot = dict(loss_eps=0.0, loss_x0=0.0, loss_fc=0.0, loss_total=0.0)
    n = 0

    fixed_t = int(np.clip(cfg.val_fixed_t, 0, diffusion.timesteps - 1))

    for bi, batch in enumerate(loader):
        x = batch["x"].to(cfg.device)         # (B,K,T)
        mask = batch["mask"].to(cfg.device)   # (B,K,T)
        x_cond = x * mask
        missing = 1.0 - mask

        B = x.shape[0]
        if deterministic:
            t = torch.full((B,), fixed_t, device=cfg.device, dtype=torch.long)
            g = torch.Generator(device=cfg.device)
            g.manual_seed(int(cfg.val_fixed_eps_seed) + int(bi))
            noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=g)
        else:
            t = torch.randint(0, diffusion.timesteps, (B,), device=cfg.device)
            noise = torch.randn_like(x)

        x_t = diffusion.q_sample(x, t, noise)

        eps_pred = model(x_t, t, x_cond, mask)
        loss_eps = _masked_mse_mean(eps_pred, noise, missing)

        a = diffusion.sqrt_alpha_bar[t].view(-1,1,1)
        b = diffusion.sqrt_one_minus_alpha_bar[t].view(-1,1,1)
        x0_pred = (x_t - b * eps_pred) / (a + 1e-8)
        x0_pred = x0_pred.clamp(-cfg.x0_clamp, cfg.x0_clamp)

        loss_x0 = F.smooth_l1_loss(
            x0_pred * missing,
            x * missing,
            beta=cfg.x0_huber_beta,
            reduction="sum"
        ) / (missing.sum() + 1e-8)

        loss_fc = torch.tensor(0.0, device=cfg.device)
        if cfg.lambda_fc_missing > 0:
            include_t = missing[:, :1, :]
            FCp = fc_masked(x0_pred, include_t)
            FCt = fc_masked(x, include_t)
            loss_fc = F.smooth_l1_loss(FCp, FCt, beta=0.1)

        loss_total = loss_eps + cfg.lambda_x0_missing * loss_x0 + cfg.lambda_fc_missing * loss_fc

        for k, v in [("loss_eps",loss_eps),("loss_x0",loss_x0),("loss_fc",loss_fc),("loss_total",loss_total)]:
            tot[k] += float(v.item()) * B
        n += B

    # restore raw weights
    model.load_state_dict(raw)
    if was_training:
        model.train()

    n = max(n, 1)
    return {k: tot[k] / n for k in tot}


@torch.no_grad()
def inpaint_batch_with_ema(model, ema: EMA, diffusion: Diffusion1D, x: torch.Tensor, mask: torch.Tensor, cfg: Config):
    """
    x is clean normalized full signal. mask selects observed region (sides), missing is middle.
    """
    was_training = model.training
    model.eval()

    raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ema.copy_to(model)

    x_cond = x * mask
    x_hat = diffusion.sample_inpaint_hard_centerfill(
        model,
        x_clean=x,
        mask=mask,
        steps=cfg.sample_steps,
        clamp=cfg.sample_clamp
    )

    model.load_state_dict(raw)
    if was_training:
        model.train()

    return {
        "x_true": x.detach().cpu(),
        "x_cond": x_cond.detach().cpu(),
        "x_hat": x_hat.detach().cpu(),
        "mask": mask.detach().cpu(),
    }


# ----------------------------
# Training
# ----------------------------
def train(cfg: Config):
    set_seed(cfg.seed)
    ensure_dir(cfg.out_dir)
    ensure_dir(os.path.join(cfg.out_dir, "checkpoints"))
    ensure_dir(os.path.join(cfg.out_dir, "samples"))

    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA not available -> using CPU")
        cfg.device = "cpu"

    data_full = np.load(cfg.data_path)  # (N,K,Tfull)
    assert data_full.ndim == 3, f"Expected (N,K,T), got {data_full.shape}"
    N, Kfull, Tfull = data_full.shape

    roi_idx = load_roi_indices(cfg, Kfull)
    data = data_full[:, roi_idx, :]  # (N,Ksel,Tfull)
    N, K, Tfull = data.shape

    if cfg.T > Tfull:
        print(f"[warn] cfg.T={cfg.T} > Tfull={Tfull}. Clamping T to {Tfull}.")
        cfg.T = Tfull

    # split
    idx = np.arange(N)
    np.random.shuffle(idx)
    n_train = int(round(N * cfg.train_frac))
    n_train = max(1, min(N - 1, n_train))
    train_idx, val_idx = idx[:n_train], idx[n_train:]

    mean, std = compute_norm_stats(data[train_idx])
    save_json(os.path.join(cfg.out_dir, "config.json"), asdict(cfg))

    train_ds = MultiROISeriesDataset(data[train_idx], cfg.T, cfg.cond_frac, cfg.mask_mode, mean, std)
    val_ds   = MultiROISeriesDataset(data[val_idx],   cfg.T, cfg.cond_frac, cfg.mask_mode, mean, std)

    worker_fn = partial(_seed_worker, base_seed=cfg.seed)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, drop_last=True,
        worker_init_fn=worker_fn,
    )

    # deterministic ordering for val
    val_gen = torch.Generator()
    val_gen.manual_seed(int(cfg.val_fixed_mask_seed))

    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, drop_last=False,
        worker_init_fn=worker_fn,
        generator=val_gen,
    )

    model = UNet1DConditional(K=K, T=cfg.T, cfg=cfg).to(cfg.device)
    diffusion = Diffusion1D(cfg.timesteps, cfg.beta_start, cfg.beta_end, cfg.device)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = EMA(model, decay=cfg.ema_decay)

    history = init_history()
    best_val = float("inf")
    best_epoch = 0
    bad_epochs = 0

    fixed_val = np.random.choice(len(val_ds), size=min(cfg.num_sample_subjects, len(val_ds)), replace=False) \
        if len(val_ds) > 0 else np.array([], dtype=int)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        run = dict(loss_eps=0.0, loss_x0=0.0, loss_fc=0.0, loss_total=0.0)
        n_seen = 0

        for batch in train_loader:
            x = batch["x"].to(cfg.device)       # (B,K,T)
            mask = batch["mask"].to(cfg.device) # (B,K,T)
            # x_cond = x * mask
            missing = 1.0 - mask

            B = x.shape[0]
            t = torch.randint(0, diffusion.timesteps, (B,), device=cfg.device)
            noise = torch.randn_like(x)
            # x_t = diffusion.q_sample(x, t, noise)
            # eps_pred = model(x_t, t, x_cond, mask)
            # x_obs_clean = x * mask
            # x_obs_t = diffusion.q_sample(x_obs_clean, t, noise)
            x_obs_clean = x
            x_obs_t = diffusion.q_sample(x_obs_clean, t, noise) * mask

            x_t = diffusion.q_sample(x, t, noise)
            eps_pred = model(x_t, t, x_obs_t, mask)
            loss_eps = _masked_mse_mean(eps_pred, noise, missing)

            a = diffusion.sqrt_alpha_bar[t].view(-1,1,1)
            b = diffusion.sqrt_one_minus_alpha_bar[t].view(-1,1,1)
            x0_pred = (x_t - b * eps_pred) / (a + 1e-8)
            x0_pred = x0_pred.clamp(-cfg.x0_clamp, cfg.x0_clamp)

            loss_x0 = F.smooth_l1_loss(
                x0_pred * missing,
                x * missing,
                beta=cfg.x0_huber_beta,
                reduction="sum"
            ) / (missing.sum() + 1e-8)

            loss_fc = torch.tensor(0.0, device=cfg.device)
            if cfg.lambda_fc_missing > 0:
                include_t = missing[:, :1, :]
                FCp = fc_masked(x0_pred, include_t)
                FCt = fc_masked(x, include_t)
                loss_fc = F.smooth_l1_loss(FCp, FCt, beta=0.1)

            loss_total = loss_eps + cfg.lambda_x0_missing * loss_x0 + cfg.lambda_fc_missing * loss_fc

            optim.zero_grad(set_to_none=True)
            loss_total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()
            ema.update(model)

            for k, v in [("loss_eps",loss_eps),("loss_x0",loss_x0),("loss_fc",loss_fc),("loss_total",loss_total)]:
                run[k] += float(v.item()) * B
            n_seen += B

        n_seen = max(n_seen, 1)
        run = {k: run[k] / n_seen for k in run}

        val = eval_one_epoch(
            model, ema, diffusion, val_loader, cfg,
            deterministic=bool(cfg.val_deterministic)
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train total={run['loss_total']:.4f} eps={run['loss_eps']:.4f} x0={run['loss_x0']:.4f} fc={run['loss_fc']:.4f} | "
            f"val total={val['loss_total']:.4f} eps={val['loss_eps']:.4f} x0={val['loss_x0']:.4f} fc={val['loss_fc']:.4f}"
        )

        append_history(history, run, val)
        save_history_json_csv(history, cfg.out_dir)
        plot_history(history, cfg.out_dir)

        ckpt = {
            "model": model.state_dict(),
            "ema": ema.shadow,
            "cfg": asdict(cfg),
            "roi_indices": roi_idx.tolist(),
            "mean": mean.tolist(),
            "std": std.tolist(),
        }

        torch.save(ckpt, os.path.join(cfg.out_dir, "checkpoints", "last.pt"))
        if (epoch % cfg.save_every) == 0:
            torch.save(ckpt, os.path.join(cfg.out_dir, "checkpoints", f"epoch_{epoch:03d}.pt"))

        improved = (val["loss_total"] < (best_val - float(cfg.early_stop_min_delta)))
        if improved:
            best_val = val["loss_total"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(ckpt, os.path.join(cfg.out_dir, "checkpoints", "best.pt"))
        else:
            bad_epochs += 1

        if cfg.sample_every > 0 and (epoch % cfg.sample_every) == 0 and len(fixed_val) > 0:
            sample_dir = os.path.join(cfg.out_dir, "samples", f"epoch_{epoch:03d}")
            ensure_dir(sample_dir)

            xs, ms = [], []
            for si in fixed_val:
                item = val_ds[int(si)]
                xs.append(item["x"][None])
                ms.append(item["mask"][None])
            x_batch = torch.cat(xs, dim=0).to(cfg.device)
            m_batch = torch.cat(ms, dim=0).to(cfg.device)

            sample = inpaint_batch_with_ema(model, ema, diffusion, x_batch, m_batch, cfg)
            save_sample_npys(sample, sample_dir)
            plot_sample_heatmaps(sample, sample_dir, max_T=cfg.plot_max_T)
            plot_sample_roi_traces(sample, sample_dir, num_rois=cfg.plot_num_rois, max_T=cfg.plot_max_T)

        if epoch > int(cfg.early_stop_warmup) and int(cfg.early_stop_patience) > 0:
            if bad_epochs >= int(cfg.early_stop_patience):
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, best val {best_val:.6f}).")
                break

    return model, ema, diffusion, mean, std, roi_idx


# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":
    cfg = Config(
        data_path="data/subjects_timeseries.npy",
        out_dir="outputs/inpaint",
        T=152,

        cond_frac=0.8,          
        mask_mode="center",     # or "center_random" after it works

        # training (safer)
        epochs=1000,
        batch_size=4,
        lr=5e-4,
        weight_decay=1e-4,

        # losses (safer)
        lambda_x0_missing=1,
        lambda_fc_missing=0.0,

        device="cpu",

        sample_every=20,
        num_sample_subjects=4,

        num_res_blocks=4,
        dropout=0.1,
        val_deterministic = False,
    )

    model, ema, diffusion, mean, std, roi_idx = train(cfg)

    # final demo from best
    best_path = os.path.join(cfg.out_dir, "checkpoints", "best.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location=cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "ema" in ckpt:
            for n, p in model.named_parameters():
                if n in ckpt["ema"]:
                    p.data.copy_(ckpt["ema"][n])
        mean = np.array(ckpt["mean"], dtype=np.float32)
        std = np.array(ckpt["std"], dtype=np.float32)
        roi_idx = np.array(ckpt["roi_indices"], dtype=np.int64)
        model.eval()

    # demo sample (random subject)
    data_full = np.load(cfg.data_path)
    data = data_full[:, roi_idx, :]
    N, K, Tfull = data.shape
    subj = np.random.randint(0, N)
    x = data[subj]

    if cfg.T < Tfull:
        start = np.random.randint(0, Tfull - cfg.T + 1)
        x = x[:, start:start + cfg.T]
    else:
        x = x[:, :cfg.T]

    x = (x - mean[:, None]) / (std[:, None] + 1e-8)
    x = x.astype(np.float32)
    x_t = torch.from_numpy(x)[None].to(cfg.device)

    m = make_time_mask(cfg.T, cfg.cond_frac, cfg.mask_mode)
    mK = np.repeat(m[None, :], K, axis=0).astype(np.float32)
    mK = (mK > 0.5).astype(np.float32)
    mask = torch.from_numpy(mK)[None].to(cfg.device)

    with torch.no_grad():
        x_hat = diffusion.sample_inpaint_hard_centerfill(
            model,
            x_clean=x_t,
            mask=mask,
            steps=cfg.sample_steps,
            clamp=cfg.sample_clamp
        )

    demo_dir = os.path.join(cfg.out_dir, "samples", "final_demo")
    ensure_dir(demo_dir)

    sample = {
        "x_true": x_t.detach().cpu(),
        "x_cond": (x_t * mask).detach().cpu(),
        "x_hat": x_hat.detach().cpu(),
        "mask": mask.detach().cpu(),
    }

    save_sample_npys(sample, demo_dir)
    plot_sample_heatmaps(sample, demo_dir, max_T=cfg.plot_max_T)
    plot_sample_roi_traces(sample, demo_dir, num_rois=cfg.plot_num_rois, max_T=cfg.plot_max_T)

    max_err_obs = ((sample["x_hat"] - sample["x_true"]).abs() * sample["mask"]).max().item()
    print("Done. Outputs in:", cfg.out_dir)
    print("Max abs error on observed points (should be ~0):", max_err_obs)
