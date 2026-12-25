import os
import math
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt
from collections import defaultdict

torch.serialization.add_safe_globals([np._core.multiarray._reconstruct])

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None

# Optional DTW
try:
    from dtaidistance import dtw as dtw_lib
    HAS_DTW = True
except Exception:
    HAS_DTW = False


# ============================================================================
# CONFIG
# ============================================================================
SELECTED_ROIS = [12, 50, 16, 78, 6, 23, 41, 76, 47, 53]

CLASS_FILES = [
    ("class0", "subjects_timeseries.npy"),
]

FREQ_BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 50),
}


# ============================================================================
# BASIC UTILS
# ============================================================================
def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def moving_average_np(x, window: int = 5):
    x = np.asarray(x, dtype=float)
    if window is None or window <= 1:
        return x.copy()
    window = int(window)
    w = np.ones(window, dtype=float) / window
    ma_valid = np.convolve(x, w, mode="valid")
    out = np.full_like(x, np.nan, dtype=float)
    out[window - 1:] = ma_valid
    return out


def ensure_roi_time_format(X: np.ndarray, expected_T: int = 152) -> Tuple[np.ndarray, str]:
    if X.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {X.shape}")
    N, A, B = X.shape
    if B == expected_T:
        return X, "N,ROI,T"
    if A == expected_T:
        return np.transpose(X, (0, 2, 1)), "N,T,ROI->transposed"
    if A <= B:
        return X, "N,ROI,T (heuristic)"
    else:
        return np.transpose(X, (0, 2, 1)), "N,T,ROI->transposed (heuristic)"


def load_data_with_roi_selection(
    data_dir: Path,
    selected_rois: Optional[List[int]] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    xs, ys, class_names = [], [], []
    for class_idx, (name, filename) in enumerate(CLASS_FILES):
        filepath = data_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Missing file: {filepath}")
        arr = np.load(filepath)
        if arr.ndim == 2:
            arr = arr[None, ...]
        xs.append(arr)
        ys.append(np.full((arr.shape[0],), class_idx, dtype=np.int64))
        class_names.append(name)
        print(f"[LOAD] {filename:20s} shape={arr.shape}")

    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    X, orientation = ensure_roi_time_format(X, expected_T=152)
    print(f"[INFO] Orientation: {orientation}")
    print(f"[INFO] Shape: {X.shape}")

    if selected_rois is not None:
        X = X[:, selected_rois, :]
        print(f"[INFO] Selected ROIs: {selected_rois}, new shape: {X.shape}")

    return X.astype(np.float32), y.astype(np.int64), class_names


def normalize_data_per_split(X_train: np.ndarray, X_val: np.ndarray, clip_range: float = 5.0) -> Tuple:
    mean = X_train.mean(axis=(0, 2), keepdims=True)          # (1, ROI, 1)
    std  = X_train.std(axis=(0, 2), keepdims=True) + 1e-6    # (1, ROI, 1)
    X_train_norm = (X_train - mean) / std
    X_train_norm = np.clip(X_train_norm, -clip_range, clip_range)

    X_val_norm = (X_val - mean) / std
    X_val_norm = np.clip(X_val_norm, -clip_range, clip_range)

    return X_train_norm.astype(np.float32), X_val_norm.astype(np.float32), mean, std


# ============================================================================
# AUGMENTATION (slightly upgraded for dynamics)
# ============================================================================
def augment_fmri_temporal(
    x: torch.Tensor,
    noise_std: float = 0.08,
    time_shift_max: int = 5,
    smooth_prob: float = 0.25
) -> torch.Tensor:
    """
    x: (B, ROI, T)
    """
    B, R, T = x.shape
    x_aug = x.clone()

    # Add noise
    for b in range(B):
        signal_std = x[b].std()
        noise = torch.randn_like(x[b]) * (noise_std * signal_std)
        x_aug[b] = x_aug[b] + noise

    # Time shift
    if time_shift_max > 0:
        for b in range(B):
            shift = torch.randint(-time_shift_max, time_shift_max + 1, (1,)).item()
            x_aug[b] = torch.roll(x_aug[b], shifts=shift, dims=-1)

    # Small scaling jitter
    if torch.rand(1) < 0.35:
        scale = 1.0 + torch.randn(B, R, 1, device=x.device) * 0.04
        x_aug = x_aug * scale.clamp(0.9, 1.1)

    # Occasional mild smoothing to encourage temporal coherence
    if torch.rand(1) < smooth_prob:
        # simple 1D conv smoothing kernel
        kernel = torch.tensor([0.2, 0.6, 0.2], device=x.device, dtype=x.dtype).view(1, 1, 3)
        x_aug = F.pad(x_aug, (1, 1), mode="reflect")
        x_aug = F.conv1d(x_aug.reshape(B * R, 1, T + 2), kernel).reshape(B, R, T)

    return x_aug


class BrainDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.augment = augment

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        if self.augment:
            x = augment_fmri_temporal(x.unsqueeze(0)).squeeze(0)
        return x, self.y[idx]


# ============================================================================
# MASKING
# ============================================================================
def apply_roi_time_mask(
    x: torch.Tensor,
    time_mask_ratio: float = 0.5,
    roi_mask_ratio: float = 0.2,
    deterministic_seed: Optional[int] = None
) -> torch.Tensor:
    """
    x: (B,R,T)
    """
    B, R, T = x.shape
    x_masked = x.clone()

    if time_mask_ratio > 0:
        n_mt = int(T * time_mask_ratio)
        if n_mt > 0:
            for b in range(B):
                if deterministic_seed is not None:
                    torch.manual_seed(deterministic_seed + b)
                idx = torch.randperm(T, device=x.device)[:n_mt]
                x_masked[b, :, idx] = 0.0

    if roi_mask_ratio > 0:
        n_mr = int(R * roi_mask_ratio)
        if n_mr > 0:
            for b in range(B):
                if deterministic_seed is not None:
                    torch.manual_seed(deterministic_seed + 1000 + b)
                idx = torch.randperm(R, device=x.device)[:n_mr]
                x_masked[b, idx, :] = 0.0

    return x_masked


# ============================================================================
# FEATURES + METRICS HELPERS
# ============================================================================
def corr_fc_np(x_roi_t):
    x = x_roi_t - x_roi_t.mean(axis=-1, keepdims=True)
    x = x / (x.std(axis=-1, keepdims=True) + 1e-8)
    return (x @ x.T) / max(x.shape[1] - 1, 1)


def upper_tri_flat_np(M):
    r, c = np.triu_indices(M.shape[0], k=1)
    return M[r, c]


def flatten_np(X):
    return X.reshape(X.shape[0], -1).astype(np.float64)


def compute_psd_np(x_rt: np.ndarray, max_freq_ratio: float = 0.5, eps: float = 1e-12):
    """
    x_rt: (R,T)
    returns:
      freqs (F,), psd (R,F) in log1p(power)
    """
    x = x_rt.astype(np.float64)
    R, T = x.shape
    x = x - x.mean(axis=-1, keepdims=True)
    fft = np.fft.rfft(x, axis=-1)
    power = (fft.real**2 + fft.imag**2) / max(T, 1)
    F_all = power.shape[-1]
    F_keep = max(1, int(np.floor(F_all * max_freq_ratio)))
    power = power[..., :F_keep]
    psd = np.log1p(np.maximum(power, 0.0) + eps)
    freqs = np.fft.rfftfreq(T, d=1.0)[:F_keep]  # TR=1 assumed (normalized)
    return freqs, psd


def bandpower_from_psd(freqs, psd_log, bands=FREQ_BANDS):
    """
    psd_log: (F,)
    returns dict band->mean
    We use expm1 to revert log1p approx power scale (still relative).
    """
    p = np.expm1(psd_log)
    out = {}
    for name, (lo, hi) in bands.items():
        m = (freqs >= lo) & (freqs < hi)
        if m.sum() == 0:
            out[name] = np.nan
        else:
            out[name] = float(np.mean(p[m]))
    return out


def spectral_entropy(psd_log: np.ndarray, eps: float = 1e-12) -> float:
    p = np.expm1(psd_log)
    p = np.maximum(p, 0.0)
    s = p.sum() + eps
    p = p / s
    H = -np.sum(p * np.log(p + eps))
    return float(H)


def cosine_sim(a, b, eps=1e-12):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def lagged_corr_peak(x, y, max_lag=10):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = (x - x.mean()) / (x.std() + 1e-8)
    y = (y - y.mean()) / (y.std() + 1e-8)
    best = -1e9
    best_lag = 0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            c = np.corrcoef(x[:lag], y[-lag:])[0, 1]
        elif lag > 0:
            c = np.corrcoef(x[lag:], y[:-lag])[0, 1]
        else:
            c = np.corrcoef(x, y)[0, 1]
        if np.isfinite(c) and c > best:
            best = c
            best_lag = lag
    return float(best), int(best_lag)


# ============================================================================
# MMD/FID (kept from your original, compact)
# ============================================================================
def rbf_mmd2_np(X, Y, gamma=None, biased=True):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if gamma is None:
        Z = np.vstack([X, Y])
        m = min(300, Z.shape[0])
        idx = np.random.choice(Z.shape[0], m, replace=False)
        Zs = Z[idx]
        d2 = np.sum((Zs[:, None, :] - Zs[None, :, :]) ** 2, axis=-1)
        med = np.median(d2[d2 > 0])
        gamma = 1.0 / (2.0 * med + 1e-12)

    def K(A, B):
        d2 = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return np.exp(-gamma * d2)

    Kxx = K(X, X); Kyy = K(Y, Y); Kxy = K(X, Y)
    if biased:
        return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())
    else:
        n = X.shape[0]; m = Y.shape[0]
        return float(((Kxx.sum() - np.trace(Kxx)) / (n*(n-1)+1e-12) +
                      (Kyy.sum() - np.trace(Kyy)) / (m*(m-1)+1e-12) -
                      2.0 * Kxy.mean()))


def sqrtm_psd_np(A, eps=1e-10):
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A)
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w + eps)) @ V.T


def frechet_distance_np(mu1, Sigma1, mu2, Sigma2, eps=1e-6):
    mu1 = np.asarray(mu1, dtype=np.float64)
    mu2 = np.asarray(mu2, dtype=np.float64)
    S1 = np.asarray(Sigma1, dtype=np.float64) + np.eye(Sigma1.shape[0]) * eps
    S2 = np.asarray(Sigma2, dtype=np.float64) + np.eye(Sigma2.shape[0]) * eps
    diff = mu1 - mu2
    covmean = sqrtm_psd_np(S1 @ S2, eps=1e-12)
    return float(diff @ diff + np.trace(S1 + S2 - 2.0 * covmean))


def compute_mean_cov_np(X):
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    Sigma = (Xc.T @ Xc) / max(X.shape[0] - 1, 1)
    return mu, Sigma


def fid_from_features_np(Xr_feat, Xg_feat):
    mu_r, Sig_r = compute_mean_cov_np(Xr_feat)
    mu_g, Sig_g = compute_mean_cov_np(Xg_feat)
    return frechet_distance_np(mu_r, Sig_r, mu_g, Sig_g)


def psd_features_robust_np(X_rt, eps=1e-8, max_freq_ratio=0.5, per_roi_zscore=True):
    X = np.asarray(X_rt, dtype=np.float64)
    if X.ndim == 2:
        X2 = X[None, ...]
        squeeze = True
    else:
        X2 = X
        squeeze = False
    B, R, T = X2.shape
    if T < 4:
        F = max(1, int(np.floor((T // 2 + 1) * max_freq_ratio)))
        out = np.zeros((B, R * F), dtype=np.float64)
        return out[0] if squeeze else out
    X2 = X2 - X2.mean(axis=-1, keepdims=True)
    fft = np.fft.rfft(X2, axis=-1)
    power = (fft.real**2 + fft.imag**2) / max(T, 1)
    F_all = power.shape[-1]
    F = max(1, int(np.floor(F_all * max_freq_ratio)))
    power = power[..., :F]
    feat = np.log1p(np.maximum(power, 0.0))
    if per_roi_zscore:
        mu = feat.mean(axis=-1, keepdims=True)
        sd = feat.std(axis=-1, keepdims=True)
        feat = (feat - mu) / (sd + eps)
    feat = feat.reshape(B, R * F)
    return feat[0] if squeeze else feat


# ============================================================================
# TORCH PSD FEATURES (for loss)
# ============================================================================
def compute_psd_features_torch(
    x: torch.Tensor,
    max_freq_ratio: float = 0.5,
    per_roi_zscore: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    B, R, T = x.shape
    if T < 4:
        F = max(1, int(math.floor((T // 2 + 1) * max_freq_ratio)))
        return torch.zeros((B, R * F), device=x.device, dtype=x.dtype)
    x = x - x.mean(dim=-1, keepdim=True)
    fft = torch.fft.rfft(x, dim=-1)
    power = (fft.real ** 2 + fft.imag ** 2) / max(T, 1)
    F_all = power.shape[-1]
    F_keep = max(1, int(math.floor(F_all * max_freq_ratio)))
    power = power[..., :F_keep]
    feat = torch.log1p(torch.clamp(power, min=0.0))
    if per_roi_zscore:
        mu = feat.mean(dim=-1, keepdim=True)
        sd = feat.std(dim=-1, keepdim=True, unbiased=False)
        feat = (feat - mu) / (sd + eps)
    return feat.reshape(B, R * F_keep)


def batch_distribution_loss(pred_features: torch.Tensor, target_features: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_mean = pred_features.mean(dim=0)
    target_mean = target_features.mean(dim=0)
    loss_mean = F.mse_loss(pred_mean, target_mean)
    if pred_features.shape[0] < 2 or target_features.shape[0] < 2:
        return loss_mean
    pred_std = pred_features.std(dim=0, unbiased=False) + eps
    target_std = target_features.std(dim=0, unbiased=False) + eps
    loss_std = F.mse_loss(pred_std, target_std)
    return loss_mean + loss_std


# ============================================================================
# TEMPORAL/DYNAMICS LOSSES (new)
# ============================================================================
def temporal_diff_features(x: torch.Tensor) -> torch.Tensor:
    """
    x: (B,R,T) -> diff features (B,R,T-1)
    """
    return x[..., 1:] - x[..., :-1]


def multires_stft_mag_features(x: torch.Tensor, n_ffts=(16, 32, 64), eps: float = 1e-8) -> torch.Tensor:
    """
    Lightweight spectral-time features via STFT magnitude mean.
    x: (B,R,T)
    returns: (B, R*len(n_ffts)) feature vector (mean log-mag across time/freq per fft)
    """
    B, R, T = x.shape
    feats = []
    for n_fft in n_ffts:
        hop = max(1, n_fft // 4)
        # reshape as (B*R, T)
        xr = x.reshape(B * R, T)
        win = torch.hann_window(n_fft, device=x.device, dtype=x.dtype)
        X = torch.stft(xr, n_fft=n_fft, hop_length=hop, window=win, return_complex=True, center=True)
        mag = torch.abs(X)  # (B*R, F, frames)
        f = torch.log(mag + eps).mean(dim=(-2, -1))  # (B*R,)
        feats.append(f.reshape(B, R))
    out = torch.stack(feats, dim=-1)  # (B,R,K)
    return out.reshape(B, -1)


class UnifiedLoss:
    def __init__(
        self,
        lambda_psd: float = 0.0,
        lambda_fc: float = 0.0,
        lambda_diff: float = 0.0,
        lambda_stft: float = 0.0,
        eps: float = 1e-8
    ):
        self.lambda_psd = lambda_psd
        self.lambda_fc = lambda_fc
        self.lambda_diff = lambda_diff
        self.lambda_stft = lambda_stft
        self.eps = eps

    def __call__(self, pred: torch.Tensor, target: torch.Tensor, x_real: torch.Tensor, x_fake_x0: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_mse = F.mse_loss(pred, target)
        total = loss_mse
        d = {"mse": float(loss_mse.item()), "psd": 0.0, "fc": 0.0, "diff": 0.0, "stft": 0.0}

        if self.lambda_psd > 0:
            psd_r = compute_psd_features_torch(x_real, eps=self.eps)
            psd_f = compute_psd_features_torch(x_fake_x0, eps=self.eps)
            l = batch_distribution_loss(psd_f, psd_r, eps=self.eps)
            total = total + self.lambda_psd * l
            d["psd"] = float(l.item())

        if self.lambda_diff > 0:
            dr = temporal_diff_features(x_real)
            df = temporal_diff_features(x_fake_x0)
            l = F.l1_loss(df, dr)
            total = total + self.lambda_diff * l
            d["diff"] = float(l.item())

        if self.lambda_stft > 0:
            fr = multires_stft_mag_features(x_real, eps=self.eps)
            ff = multires_stft_mag_features(x_fake_x0, eps=self.eps)
            l = batch_distribution_loss(ff, fr, eps=self.eps)
            total = total + self.lambda_stft * l
            d["stft"] = float(l.item())

        # FC loss is batch distribution; we keep optional but skip here by default
        if self.lambda_fc > 0:
            # compute FC on x0
            fc_r = compute_fc_conditioning(x_real, eps=self.eps)
            fc_f = compute_fc_conditioning(x_fake_x0, eps=self.eps)
            l = batch_distribution_loss(fc_f, fc_r, eps=self.eps)
            total = total + self.lambda_fc * l
            d["fc"] = float(l.item())

        return total, d


def compute_fc_conditioning(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x_centered = x - x.mean(dim=-1, keepdim=True)
    x_norm = x_centered / (x_centered.std(dim=-1, keepdim=True) + eps)
    T = x.shape[-1]
    corr = torch.bmm(x_norm, x_norm.transpose(1, 2)) / (T - 1)
    n_roi = corr.shape[-1]
    triu_indices = torch.triu_indices(n_roi, n_roi, offset=1, device=x.device)
    fc_features = corr[:, triu_indices[0], triu_indices[1]]
    return fc_features


# ============================================================================
# DIFFUSION + MODEL (mostly your original)
# ============================================================================
def timestep_embedding(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half_dim = dim // 2
    exponent = -math.log(10000) * torch.arange(0, half_dim, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / max(half_dim - 1, 1)
    emb = torch.exp(exponent)
    emb = timesteps.float().unsqueeze(1) * emb.unsqueeze(0)
    emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=1)
    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
    return emb


def cosine_beta_schedule(timesteps: int, s: float = 0.008, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, device=device)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, 1e-5, 0.999)


def extract_into_tensor(array: torch.Tensor, timesteps: torch.Tensor, broadcast_shape: torch.Size) -> torch.Tensor:
    result = array.gather(0, timesteps)
    while len(result.shape) < len(broadcast_shape):
        result = result.unsqueeze(-1)
    return result


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone().detach()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data.detach(), alpha=1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name])


class SelfSupConditioningModule(nn.Module):
    def __init__(self, n_rois: int, cond_dim: int, dropout_prob: float = 0.15, base_channels: int = 32):
        super().__init__()
        self.dropout_prob = dropout_prob
        ch = max(16, base_channels)
        self.encoder = nn.Sequential(
            nn.Conv1d(n_rois, ch, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(ch, ch, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.AvgPool1d(kernel_size=2),
            nn.Conv1d(ch, 2*ch, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.AvgPool1d(kernel_size=2),
        )
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(2*ch, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.null_embedding = nn.Parameter(torch.zeros(cond_dim))

    def forward(self, x_masked: torch.Tensor, force_uncond: bool = False) -> torch.Tensor:
        B = x_masked.shape[0]
        if force_uncond:
            return self.null_embedding.unsqueeze(0).expand(B, -1)
        h = self.encoder(x_masked)
        emb = self.proj(h)
        if self.training and self.dropout_prob > 0:
            mask = (torch.rand(B, device=x_masked.device) < self.dropout_prob)
            if mask.any():
                emb = emb.clone()
                emb[mask] = self.null_embedding.unsqueeze(0).expand(mask.sum(), -1)
        return emb


class ConvBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, cond_dim: int, n_groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        g = min(n_groups, out_channels)
        while g > 1 and (out_channels % g != 0):
            g -= 1
        g = max(1, g)
        self.norm1 = nn.GroupNorm(g, out_channels)
        self.norm2 = nn.GroupNorm(g, out_channels)
        self.cond_proj = nn.Linear(cond_dim, out_channels)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.activation(h)
        cond_proj = self.cond_proj(cond)[:, :, None]
        h = h + cond_proj
        h = self.conv2(h)
        h = self.norm2(h)
        h = self.activation(h)
        return h


class UNet1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        n_rois: int,
        base_channels: int = 48,
        cond_dim: int = 64,
        cond_dropout: float = 0.2,
        cond_encoder_base: int = 32
    ):
        super().__init__()
        self.cond_dim = cond_dim
        self.time_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim)
        )
        self.ss_cond = SelfSupConditioningModule(
            n_rois=n_rois,
            cond_dim=cond_dim,
            dropout_prob=cond_dropout,
            base_channels=cond_encoder_base
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim)
        )
        self.down1 = ConvBlock1D(in_channels, base_channels, cond_dim)
        self.down2 = ConvBlock1D(base_channels, base_channels * 2, cond_dim)
        self.pool = nn.AvgPool1d(kernel_size=2)
        self.mid = ConvBlock1D(base_channels * 2, base_channels * 2, cond_dim)
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        self.up1 = ConvBlock1D(base_channels * 2 + base_channels * 2, base_channels, cond_dim)
        self.up2 = ConvBlock1D(base_channels + base_channels, base_channels, cond_dim)
        self.out_conv = nn.Conv1d(base_channels, in_channels, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        x_for_cond_masked: torch.Tensor,
        force_uncond: bool = False
    ) -> torch.Tensor:
        time_emb = timestep_embedding(timesteps, self.cond_dim)
        time_emb = self.time_mlp(time_emb)
        ss_emb = self.ss_cond(x_for_cond_masked, force_uncond=force_uncond)
        ss_emb = self.cond_mlp(ss_emb)
        cond = time_emb + ss_emb

        d1 = self.down1(x, cond)
        d2 = self.down2(self.pool(d1), cond)
        m = self.mid(self.pool(d2), cond)

        u = self.up(m)
        if u.shape[-1] != d2.shape[-1]:
            u = F.interpolate(u, size=d2.shape[-1], mode='nearest')
        u = torch.cat([u, d2], dim=1)
        u = self.up1(u, cond)

        u = self.up(u)
        if u.shape[-1] != d1.shape[-1]:
            u = F.interpolate(u, size=d1.shape[-1], mode='nearest')
        u = torch.cat([u, d1], dim=1)
        u = self.up2(u, cond)

        out = self.out_conv(u)
        return out


class DiffusionProcess:
    def __init__(self, n_timesteps: int = 200, objective: str = 'eps', device: torch.device = torch.device("cpu")):
        self.n_timesteps = n_timesteps
        self.objective = objective
        self.device = device

        self.betas = cosine_beta_schedule(n_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        self.alphas_cumprod_prev = torch.cat([torch.ones(1, device=device), self.alphas_cumprod[:-1]], dim=0)
        self.posterior_variance = self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod + 1e-12)
        self.posterior_log_variance_clipped = torch.log(torch.clamp(self.posterior_variance, min=1e-20))
        self.posterior_mean_coef1 = self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod + 1e-12)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod + 1e-12)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

    def predict_x0_from_eps(self, xt: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, xt.shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
        return (xt - sqrt_one_minus_alpha * eps) / (sqrt_alpha + 1e-12)

    @torch.no_grad()
    def p_sample_step_ddim(
        self,
        model: nn.Module,
        xt: torch.Tensor,
        t: torch.Tensor,
        x_for_cond_masked: torch.Tensor,
        guidance_scale: float = 0.0,
        eta: float = 0.0
    ) -> torch.Tensor:
        if guidance_scale > 0:
            pred_cond = model(xt, t, x_for_cond_masked, force_uncond=False)
            pred_uncond = model(xt, t, x_for_cond_masked, force_uncond=True)
            pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
        else:
            pred = model(xt, t, x_for_cond_masked, force_uncond=False)

        eps = pred if self.objective == 'eps' else pred  # keep eps objective in this script

        x0 = self.predict_x0_from_eps(xt, t, eps)

        # mild clamp for stability
        x0 = 5.0 * torch.tanh(x0 / 5.0)

        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, xt.shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
        eps = (xt - sqrt_alpha * x0) / (sqrt_one_minus_alpha + 1e-12)

        a_t = extract_into_tensor(self.alphas_cumprod, t, xt.shape)
        a_prev = extract_into_tensor(self.alphas_cumprod_prev, t, xt.shape)

        sigma = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev + 1e-12))
        noise = torch.randn_like(xt)

        dir_xt = torch.sqrt(torch.clamp(1 - a_prev - sigma**2, min=0.0)) * eps
        x_prev = torch.sqrt(a_prev) * x0 + dir_xt
        if eta > 0:
            x_prev = x_prev + sigma * noise
        return x_prev

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        x_for_cond_masked: torch.Tensor,
        guidance_scale: float = 0.0,
        show_progress: bool = True
    ) -> torch.Tensor:
        model.eval()
        x = torch.randn(shape, device=self.device)
        iterator = range(self.n_timesteps - 1, -1, -1)
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, desc="Sampling")
        for t_idx in iterator:
            t = torch.full((shape[0],), t_idx, device=self.device, dtype=torch.long)
            x = self.p_sample_step_ddim(model, x, t, x_for_cond_masked, guidance_scale=guidance_scale, eta=0.0)
        return x


# ============================================================================
# REPORTING: subject-wise evaluation + plots + PSD comparison
# ============================================================================
def compute_subject_metrics(real_rt: np.ndarray, gen_rt: np.ndarray) -> Dict[str, Any]:
    """
    real_rt, gen_rt: (R,T)
    Returns overall + ROIwise summaries.
    """
    R, T = real_rt.shape
    out = {}

    # Time-domain
    mse_roi = ((real_rt - gen_rt) ** 2).mean(axis=1)
    mae_roi = np.abs(real_rt - gen_rt).mean(axis=1)
    corr_roi = []
    lagcorr_roi = []
    lag_roi = []
    dtw_roi = []

    for r in range(R):
        a = real_rt[r]
        b = gen_rt[r]
        c = np.corrcoef(a, b)[0, 1]
        corr_roi.append(float(c) if np.isfinite(c) else np.nan)

        lc, lag = lagged_corr_peak(a, b, max_lag=min(10, T // 5))
        lagcorr_roi.append(lc)
        lag_roi.append(lag)

        if HAS_DTW:
            try:
                dtw_roi.append(float(dtw_lib.distance_fast(a.astype(np.float64), b.astype(np.float64))))
            except Exception:
                dtw_roi.append(np.nan)
        else:
            dtw_roi.append(np.nan)

    out["time_mse_mean"] = float(np.nanmean(mse_roi))
    out["time_mae_mean"] = float(np.nanmean(mae_roi))
    out["time_corr_mean"] = float(np.nanmean(corr_roi))
    out["time_lagcorr_peak_mean"] = float(np.nanmean(lagcorr_roi))
    out["time_lag_at_peak_mean"] = float(np.nanmean(lag_roi))
    out["time_dtw_mean"] = float(np.nanmean(dtw_roi))

    out["roi_time_mse"] = mse_roi.tolist()
    out["roi_time_mae"] = mae_roi.tolist()
    out["roi_time_corr"] = corr_roi
    out["roi_time_lagcorr_peak"] = lagcorr_roi
    out["roi_time_lag_at_peak"] = lag_roi
    out["roi_time_dtw"] = dtw_roi

    # FC
    fc_r = upper_tri_flat_np(corr_fc_np(real_rt))
    fc_g = upper_tri_flat_np(corr_fc_np(gen_rt))
    out["fc_corr"] = float(np.corrcoef(fc_r, fc_g)[0, 1])
    out["fc_mse"] = float(np.mean((fc_r - fc_g) ** 2))

    # PSD + bandpowers per ROI
    freqs, psd_r = compute_psd_np(real_rt, max_freq_ratio=0.5)
    _, psd_g = compute_psd_np(gen_rt, max_freq_ratio=0.5)

    psd_cos = []
    psd_mse = []
    specent_diff = []
    band_mae = []

    for r in range(R):
        pr = psd_r[r]
        pg = psd_g[r]
        psd_cos.append(cosine_sim(pr, pg))
        psd_mse.append(float(np.mean((pr - pg) ** 2)))
        specent_diff.append(abs(spectral_entropy(pr) - spectral_entropy(pg)))

        br = bandpower_from_psd(freqs, pr)
        bg = bandpower_from_psd(freqs, pg)
        # mean abs err across available bands
        diffs = []
        for k in FREQ_BANDS.keys():
            if np.isfinite(br[k]) and np.isfinite(bg[k]):
                diffs.append(abs(br[k] - bg[k]))
        band_mae.append(float(np.mean(diffs)) if diffs else np.nan)

    out["psd_cosine_mean"] = float(np.nanmean(psd_cos))
    out["psd_mse_mean"] = float(np.nanmean(psd_mse))
    out["spectral_entropy_absdiff_mean"] = float(np.nanmean(specent_diff))
    out["bandpower_mae_mean"] = float(np.nanmean(band_mae))

    out["roi_psd_cosine"] = psd_cos
    out["roi_psd_mse"] = psd_mse
    out["roi_spectral_entropy_absdiff"] = specent_diff
    out["roi_bandpower_mae"] = band_mae

    return out


def plot_subject_all_rois_timeseries(real_rt: np.ndarray, gen_rt: np.ndarray, out_png: Path, title: str):
    R, T = real_rt.shape
    fig, axes = plt.subplots(R, 1, figsize=(14, 2.0 * R), sharex=True)
    if R == 1:
        axes = [axes]
    for r in range(R):
        axes[r].plot(real_rt[r], label="Real", lw=1.8)
        axes[r].plot(gen_rt[r], label="Generated", lw=1.4, alpha=0.85)
        axes[r].set_ylabel(f"ROI {r}")
        axes[r].grid(True, alpha=0.25)
        if r == 0:
            axes[r].legend(loc="upper right")
    axes[-1].set_xlabel("Time")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def plot_subject_all_rois_psd(real_rt: np.ndarray, gen_rt: np.ndarray, out_png: Path, title: str):
    freqs, psd_r = compute_psd_np(real_rt, max_freq_ratio=0.5)
    _, psd_g = compute_psd_np(gen_rt, max_freq_ratio=0.5)
    R = real_rt.shape[0]
    fig, axes = plt.subplots(R, 1, figsize=(14, 2.0 * R), sharex=True)
    if R == 1:
        axes = [axes]
    for r in range(R):
        axes[r].plot(freqs, psd_r[r], label="Real PSD (log1p)", lw=1.8)
        axes[r].plot(freqs, psd_g[r], label="Gen PSD (log1p)", lw=1.4, alpha=0.85)
        axes[r].set_ylabel(f"ROI {r}")
        axes[r].grid(True, alpha=0.25)
        if r == 0:
            axes[r].legend(loc="upper right")
    axes[-1].set_xlabel("Freq (rfftfreq, TR=1 units)")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def _to_jsonable(x):
    import numpy as np
    import torch

    # torch tensors
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().tolist()

    # numpy scalar types
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)

    # numpy arrays
    if isinstance(x, np.ndarray):
        return x.tolist()

    # containers
    if isinstance(x, dict):
        return {str(k): _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]

    # already JSON-safe (or None)
    return x


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    obj2 = _to_jsonable(obj)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj2, f, indent=2, ensure_ascii=False)


def save_csv_report(subject_rows: List[Dict[str, Any]], path: Path):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    # flatten only top-level scalars
    keys = sorted({k for row in subject_rows for k in row.keys()})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in subject_rows:
            w.writerow(row)


# ============================================================================
# TRAINING
# ============================================================================
class EarlyStopping:
    def __init__(self, patience: int = 100, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        score = -val_loss if self.mode == 'min' else val_loss
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        else:
            self.best_score = score
            self.counter = 0
        return False


def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps: int, num_training_steps: int, num_cycles: float = 0.5):
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)


def train_and_report(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    X, y, class_names = load_data_with_roi_selection(Path(args.data_dir), selected_rois=SELECTED_ROIS)
    N, R, T = X.shape
    print(f"N={N}, R={R}, T={T}")

    indices = np.arange(N)
    np.random.shuffle(indices)
    n_val = max(2, int(args.val_split * N))
    val_idx = indices[:n_val]
    tr_idx = indices[n_val:]
    if len(tr_idx) < 2:
        raise ValueError("Not enough training samples after split.")
    print(f"Train={len(tr_idx)}, Val={len(val_idx)}")

    Xtr, Xva, data_mean, data_std = normalize_data_per_split(X[tr_idx], X[val_idx], clip_range=5.0)

    train_ds = BrainDataset(Xtr, y[tr_idx], augment=True)
    val_ds = BrainDataset(Xva, y[val_idx], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=len(tr_idx) > args.batch_size)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = UNet1D(
        in_channels=R, n_rois=R,
        base_channels=args.base_channels,
        cond_dim=args.cond_dim,
        cond_dropout=args.cond_dropout,
        cond_encoder_base=args.cond_encoder_base
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps = args.epochs * len(train_loader)
    warm = int(0.1 * steps)
    sched = get_cosine_schedule_with_warmup(optim, warm, steps)
    ema = EMA(model, decay=args.ema_decay)
    diffusion = DiffusionProcess(n_timesteps=args.n_timesteps, objective=args.objective, device=device)

    loss_fn = UnifiedLoss(
        lambda_psd=args.lambda_psd,
        lambda_fc=args.lambda_fc,
        lambda_diff=args.lambda_diff,
        lambda_stft=args.lambda_stft
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    early = EarlyStopping(patience=args.early_stop_patience, min_delta=1e-5)

    best_val = float("inf")
    mse_best = float("inf")
    history = defaultdict(list)

    def train_step(x_b):
        B = x_b.shape[0]
        x_c = apply_roi_time_mask(
            x_b, time_mask_ratio=args.cond_time_mask_ratio, roi_mask_ratio=args.cond_roi_mask_ratio,
            deterministic_seed=None
        )
        t = torch.randint(0, args.n_timesteps, (B,), device=device)
        eps = torch.randn_like(x_b)
        x_t = diffusion.q_sample(x_b, t, eps)
        pred = model(x_t, t, x_c, force_uncond=False)
        tgt = eps
        x0_hat = diffusion.predict_x0_from_eps(x_t, t, pred)
        loss, comp = loss_fn(pred, tgt, x_real=x_b, x_fake_x0=x0_hat)
        return loss, comp

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_losses = defaultdict(list)

        for x_b, _ in train_loader:
            x_b = x_b.to(device)
            optim.zero_grad(set_to_none=True)
            loss, comp = train_step(x_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            ema.update(model)

            tr_losses["total"].append(loss.item())
            for k, v in comp.items():
                tr_losses[k].append(v)

        # validate with EMA weights
        raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema.copy_to(model)
        model.eval()

        va_losses = defaultdict(list)
        with torch.no_grad():
            for x_b, _ in val_loader:
                x_b = x_b.to(device)
                B = x_b.shape[0]
                x_c = apply_roi_time_mask(
                    x_b, time_mask_ratio=args.cond_time_mask_ratio, roi_mask_ratio=args.cond_roi_mask_ratio,
                    deterministic_seed=1234 + epoch
                )
                t = torch.randint(0, args.n_timesteps, (B,), device=device)
                eps = torch.randn_like(x_b)
                x_t = diffusion.q_sample(x_b, t, eps)
                pred = model(x_t, t, x_c, force_uncond=False)
                tgt = eps
                x0_hat = diffusion.predict_x0_from_eps(x_t, t, pred)
                loss, comp = loss_fn(pred, tgt, x_real=x_b, x_fake_x0=x0_hat)
                va_losses["total"].append(loss.item())
                for k, v in comp.items():
                    va_losses[k].append(v)

        model.load_state_dict(raw_state)

        tr_avg = {k: float(np.mean(v)) for k, v in tr_losses.items()}
        va_avg = {k: float(np.mean(v)) for k, v in va_losses.items()}

        history["epoch"].append(epoch)
        history["lr"].append(sched.get_last_lr()[0])
        for k in ["total", "mse", "psd", "diff", "stft", "fc"]:
            if k in tr_avg:
                history[f"train_{k}"].append(tr_avg[k])
            if k in va_avg:
                history[f"val_{k}"].append(va_avg[k])

        if epoch % args.print_every == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | LR={sched.get_last_lr()[0]:.2e} | "
                  f"Train={tr_avg.get('total', np.nan):.6f} | Val={va_avg.get('total', np.nan):.6f} | "
                  f"psd={va_avg.get('psd', 0):.4f} diff={va_avg.get('diff', 0):.4f} stft={va_avg.get('stft', 0):.4f}")

        if va_avg["total"] < best_val:
            if va_avg["mse"]<mse_best:
                best_val = va_avg["total"]
                mse_best = va_avg["mse"]
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "ema": ema.shadow,
                    "best_loss": best_val,
                    "config": vars(args),
                    "data_stats": {"mean": data_mean, "std": data_std}
                }, out_dir / "best_model.pt")

        if early(va_avg["total"]):
            print(f"Early stopping at epoch {epoch}")
            break

        if epoch % args.save_history_every == 0:
            np.save(out_dir / "history.npy", dict(history))

    np.save(out_dir / "history.npy", dict(history))
    print(f"Training done. Best val={best_val:.6f}")

    # =========================================================================
    # SUBJECT-WISE EVALUATION / REPORT (requested)
    # =========================================================================
    ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ema.shadow = {k: v.clone() for k, v in ckpt["ema"].items()}
    ema.copy_to(model)
    model.eval()

    # Use *original* normalized full dataset for subject selection/plots
    X_all = np.concatenate([Xtr, Xva], axis=0)  # (N,R,T) normalized
    # Keep a mapping back to original subject indices is not needed; we treat 0..N-1
    N_all = X_all.shape[0]

    chosen = args.report_subjects
    if chosen is None or len(chosen) == 0:
        # deterministic choice
        chosen = list(np.linspace(0, N_all - 1, num=min(5, N_all), dtype=int))
    else:
        chosen = [int(i) for i in chosen]
    chosen = chosen[:min(5, len(chosen))]
    print("Chosen subjects for detailed report:", chosen)

    report_dir = out_dir / "subjectwise_report"
    report_dir.mkdir(parents=True, exist_ok=True)

    subject_reports = []
    subject_rows = []

    with torch.no_grad():
        for s_i, subj in enumerate(chosen):
            real = torch.from_numpy(X_all[subj:subj+1]).to(device)  # (1,R,T)

            # Condition mask built from the SAME subject (your req #1)
            x_cond = apply_roi_time_mask(
                real,
                time_mask_ratio=args.cond_time_mask_ratio,
                roi_mask_ratio=args.cond_roi_mask_ratio,
                deterministic_seed=2020 + subj
            )

            gen = diffusion.p_sample(
                model,
                shape=real.shape,
                x_for_cond_masked=x_cond,
                guidance_scale=args.guidance_scale,
                show_progress=False
            )

            real_np = real[0].cpu().numpy()
            gen_np = gen[0].cpu().numpy()

            # metrics per subject
            m = compute_subject_metrics(real_np, gen_np)

            subj_report = {
                "subject_index": int(subj),
                "metrics": m,
                "has_dtw": bool(HAS_DTW),
                "cond_time_mask_ratio": args.cond_time_mask_ratio,
                "cond_roi_mask_ratio": args.cond_roi_mask_ratio,
                "guidance_scale": args.guidance_scale,
            }
            subject_reports.append(subj_report)

            # row for CSV (top-level scalars)
            row = {
                "subject_index": int(subj),
                "time_mse_mean": m["time_mse_mean"],
                "time_mae_mean": m["time_mae_mean"],
                "time_corr_mean": m["time_corr_mean"],
                "time_lagcorr_peak_mean": m["time_lagcorr_peak_mean"],
                "time_dtw_mean": m["time_dtw_mean"],
                "fc_corr": m["fc_corr"],
                "fc_mse": m["fc_mse"],
                "psd_cosine_mean": m["psd_cosine_mean"],
                "psd_mse_mean": m["psd_mse_mean"],
                "spectral_entropy_absdiff_mean": m["spectral_entropy_absdiff_mean"],
                "bandpower_mae_mean": m["bandpower_mae_mean"],
            }
            subject_rows.append(row)

            # Plots: all ROIs time series + PSD (your req #1 and #4)
            plot_subject_all_rois_timeseries(
                real_np, gen_np,
                report_dir / f"subject_{subj:02d}_timeseries_all_rois.png",
                title=f"Subject {subj} - Real vs Generated (all ROIs)"
            )
            plot_subject_all_rois_psd(
                real_np, gen_np,
                report_dir / f"subject_{subj:02d}_psd_all_rois.png",
                title=f"Subject {subj} - PSD Real vs Generated (all ROIs)"
            )

            # Save arrays too (optional, useful for later)
            np.save(report_dir / f"subject_{subj:02d}_real.npy", real_np)
            np.save(report_dir / f"subject_{subj:02d}_gen.npy", gen_np)

    # Aggregate summary across chosen subjects
    def agg_mean(key):
        vals = [r["metrics"][key] for r in subject_reports]
        return float(np.nanmean(vals))

    summary = {
        "n_subjects_reported": len(subject_reports),
        "subjects": chosen,
        "mean_time_mse": agg_mean("time_mse_mean"),
        "mean_time_mae": agg_mean("time_mae_mean"),
        "mean_time_corr": agg_mean("time_corr_mean"),
        "mean_fc_corr": agg_mean("fc_corr"),
        "mean_psd_cosine": agg_mean("psd_cosine_mean"),
        "mean_psd_mse": agg_mean("psd_mse_mean"),
        "mean_bandpower_mae": agg_mean("bandpower_mae_mean"),
        "mean_spectral_entropy_absdiff": agg_mean("spectral_entropy_absdiff_mean"),
    }

    full_report = {
        "summary": summary,
        "subjects": subject_reports,
        "config": vars(args),
    }

    save_json(full_report, report_dir / "report_subjectwise.json")
    save_csv_report(subject_rows, report_dir / "report_subjectwise.csv")

    # Loss plots
    if len(history.get("epoch", [])) > 0:
        epochs = history["epoch"]
        plt.figure(figsize=(9, 5))
        plt.plot(epochs, history.get("train_total", []), label="train_total", alpha=0.35)
        plt.plot(epochs, history.get("val_total", []), label="val_total", alpha=0.35)
        plt.plot(epochs, moving_average_np(history.get("train_total", []), 7), label="train_total_MA", lw=2)
        plt.plot(epochs, moving_average_np(history.get("val_total", []), 7), label="val_total_MA", lw=2)
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.xlabel("epoch"); plt.ylabel("loss")
        plt.tight_layout()
        plt.savefig(out_dir / "loss_total.png", dpi=200)
        plt.close()

    # Text summary
    with open(report_dir / "summary.txt", "w") as f:
        f.write("Subject-wise Report Summary\n")
        f.write(json.dumps(_to_jsonable(summary), indent=2, ensure_ascii=False))
        f.write("\n")
        f.write(f"\nDTW installed: {HAS_DTW}\n")

    print("Saved subject-wise report to:", report_dir)


# ============================================================================
# MAIN
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Subject-wise conditional diffusion report (small fMRI)")

    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/conditional_report")

    # Model
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--cond_dim", type=int, default=64)
    parser.add_argument("--cond_dropout", type=float, default=0.25)
    parser.add_argument("--cond_encoder_base", type=int, default=32)

    # Diffusion
    parser.add_argument("--n_timesteps", type=int, default=200)
    parser.add_argument("--objective", type=str, default="eps", choices=["eps"])

    # Training
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--ema_decay", type=float, default=0.995)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--early_stop_patience", type=int, default=120)

    # Conditioning
    parser.add_argument("--cond_time_mask_ratio", type=float, default=0.3)
    parser.add_argument("--cond_roi_mask_ratio", type=float, default=0.1)

    # Loss weights
    parser.add_argument("--lambda_psd", type=float, default=0.1)
    parser.add_argument("--lambda_fc", type=float, default=0.0)
    parser.add_argument("--lambda_diff", type=float, default=0.2)   # encourages dynamics
    parser.add_argument("--lambda_stft", type=float, default=0.05)  # encourages temporal-spectral structure

    # Sampling
    parser.add_argument("--guidance_scale", type=float, default=1.0)

    # Reporting
    parser.add_argument("--report_subjects", type=int, nargs="*", default=None,
                        help="Indices of subjects to report (max 5). If omitted, auto-select 5.")
    parser.add_argument("--print_every", type=int, default=10)
    parser.add_argument("--save_history_every", type=int, default=50)

    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    train_and_report(args)


if __name__ == "__main__":
    main()
