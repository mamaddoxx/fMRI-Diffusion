import os
import math
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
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


# ============================================================================
# GLOBAL CONFIGURATION
# ============================================================================

# SELECTED_ROIS = [12, 50, 16, 78, 6, 23, 41, 76, 47, 53]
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
#==============================add PSD
def batch_distribution_loss(pred_features: torch.Tensor, target_features: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_mean = pred_features.mean(dim=0)
    target_mean = target_features.mean(dim=0)
    loss_mean = F.mse_loss(pred_mean, target_mean)

    # If batch has 1 sample, std matching is not well-defined -> skip std term
    if pred_features.shape[0] < 2 or target_features.shape[0] < 2:
        return loss_mean

    # IMPORTANT: unbiased=False prevents NaNs when batch is small
    pred_std = pred_features.std(dim=0, unbiased=False) + eps
    target_std = target_features.std(dim=0, unbiased=False) + eps
    loss_std = F.mse_loss(pred_std, target_std)

    return loss_mean + loss_std


def compute_psd_features_torch(
    x: torch.Tensor,
    max_freq_ratio: float = 0.5,
    per_roi_zscore: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    PSD-aware feature extractor (torch).
    Input:  x (B, ROI, T)
    Output: features (B, ROI * F)
    """
    B, R, T = x.shape
    if T < 4:
        F = max(1, int(math.floor((T // 2 + 1) * max_freq_ratio)))
        return torch.zeros((B, R * F), device=x.device, dtype=x.dtype)

    # Detrend (remove mean) per ROI
    x = x - x.mean(dim=-1, keepdim=True)

    # rFFT along time axis -> (B, R, F_all)
    fft = torch.fft.rfft(x, dim=-1)
    power = (fft.real ** 2 + fft.imag ** 2) / max(T, 1)

    # Keep only low-to-mid frequency bins
    F_all = power.shape[-1]
    F_keep = max(1, int(math.floor(F_all * max_freq_ratio)))
    power = power[..., :F_keep]

    # Compress dynamic range
    feat = torch.log1p(torch.clamp(power, min=0.0))

    # Optional per-ROI z-score across frequency bins
    if per_roi_zscore:
        mu = feat.mean(dim=-1, keepdim=True)
        sd = feat.std(dim=-1, keepdim=True, unbiased=False)
        feat = (feat - mu) / (sd + eps)

    # Flatten ROI × F
    return feat.reshape(B, R * F_keep)

# ============================================================================
def moving_average_np(x, window: int = 5):
    """Same-length moving average (NaN padded at start)."""
    x = np.asarray(x, dtype=float)
    if window is None or window <= 1:
        return x.copy()
    window = int(window)
    w = np.ones(window, dtype=float) / window
    ma_valid = np.convolve(x, w, mode="valid")  # len = n-window+1
    out = np.full_like(x, np.nan, dtype=float)
    out[window - 1:] = ma_valid
    return out

def augment_fmri_temporal(x: torch.Tensor, noise_std: float = 0.1, 
                         time_shift_max: int = 5) -> torch.Tensor:
    """
    Apply mild augmentations to fMRI time series.
    
    Args:
        x: (B, ROI, T)
        noise_std: Gaussian noise std relative to signal std
        time_shift_max: Maximum temporal shift in samples
    
    Returns:
        Augmented x with same shape
    """
    B, R, T = x.shape
    x_aug = x.clone()
    
    # 1. Additive Gaussian noise (per sample, scaled to signal)
    for b in range(B):
        signal_std = x[b].std()
        noise = torch.randn_like(x[b]) * (noise_std * signal_std)
        x_aug[b] = x_aug[b] + noise
    
    # 2. Temporal shift (circular shift, per sample)
    if time_shift_max > 0:
        for b in range(B):
            shift = torch.randint(-time_shift_max, time_shift_max + 1, (1,)).item()
            x_aug[b] = torch.roll(x_aug[b], shifts=shift, dims=-1)
    
    # 3. Random scaling (per ROI, per sample)
    if torch.rand(1) < 0.3:
        scale = 1.0 + torch.randn(B, R, 1, device=x.device) * 0.05
        x_aug = x_aug * scale.clamp(0.9, 1.1)
    
    return x_aug


# ============================================================================
# Validation Metrics (YOUR ORIGINAL - KEPT AS IS)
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

def robust_zscore_time_np(X_roi_t, eps=1e-8):
    X = np.asarray(X_roi_t, dtype=np.float64)
    med = np.median(X, axis=-1, keepdims=True)
    mad = np.median(np.abs(X - med), axis=-1, keepdims=True)
    return (X - med) / (1.4826 * mad + eps)

def psd_features_robust_np(X, eps=1e-8, max_freq_ratio=0.5, per_roi_zscore=True):
    """
    Robust PSD feature extractor.

    Input:
      - X: (R, T) or (B, R, T)

    Output:
      - 1D feature vector (R * F,) for (R, T)
      - 2D feature matrix (B, R * F) for (B, R, T)

    Notes:
      * Keeps ROI-specific spectra (does NOT average over ROIs).
      * Uses log1p(power) for dynamic-range compression.
      * Optionally z-scores within each ROI across frequency bins.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X2 = X[None, ...]  # (1, R, T)
        squeeze = True
    elif X.ndim == 3:
        X2 = X
        squeeze = False
    else:
        raise ValueError(f"psd_features_robust_np expects (R,T) or (B,R,T), got {X.shape}")

    B, R, T = X2.shape
    if T < 4:
        # too short; return zeros
        F = max(1, int(np.floor((T // 2 + 1) * max_freq_ratio)))
        out = np.zeros((B, R * F), dtype=np.float64)
        return out[0] if squeeze else out

    # Detrend (remove mean) per ROI
    X2 = X2 - X2.mean(axis=-1, keepdims=True)

    # rFFT along time axis -> (B, R, F_all)
    fft = np.fft.rfft(X2, axis=-1)
    power = (fft.real**2 + fft.imag**2) / max(T, 1)

    # Keep only up to max_freq_ratio of bins (drop very high freq noise)
    F_all = power.shape[-1]
    F = max(1, int(np.floor(F_all * max_freq_ratio)))
    power = power[..., :F]

    # Compress dynamic range
    feat = np.log1p(np.maximum(power, 0.0))

    if per_roi_zscore:
        mu = feat.mean(axis=-1, keepdims=True)
        sd = feat.std(axis=-1, keepdims=True)
        feat = (feat - mu) / (sd + eps)

    # Flatten ROI×F
    feat = feat.reshape(B, R * F)

    return feat[0] if squeeze else feat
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

def pca_fit_svd_np(X, n_components=128):
    X = np.asarray(X, dtype=np.float64)
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(n_components, Vt.shape[0])
    W = Vt[:k].T
    return mu, W

def pca_project_np(X, mu, W):
    X = np.asarray(X, dtype=np.float64)
    return (X - mu) @ W

def fid_pca_from_raw_np(Xr_raw, Xg_raw, n_components=128, fit_on="real"):
    Xr_raw = np.asarray(Xr_raw, dtype=np.float64)
    Xg_raw = np.asarray(Xg_raw, dtype=np.float64)
    # PCA-FID is unstable with very small sample counts; skip when too few.
    if Xr_raw.shape[0] < 3 or Xg_raw.shape[0] < 3:
        return np.nan
    n_components = int(min(n_components, Xr_raw.shape[1], max(1, Xr_raw.shape[0]-1)))
    if fit_on == "real":
        mu, W = pca_fit_svd_np(Xr_raw, n_components=n_components)
    else:
        mu, W = pca_fit_svd_np(np.vstack([Xr_raw, Xg_raw]), n_components=n_components)
    Xr_p = pca_project_np(Xr_raw, mu, W)
    Xg_p = pca_project_np(Xg_raw, mu, W)
    return fid_from_features_np(Xr_p, Xg_p)

def compute_val_metrics_real_vs_predx0(X_real, X_pred, pca_k=128, seed=0):
    rng = np.random.default_rng(seed)
    m = min(len(X_real), len(X_pred))
    if m < 2:
        return None

    if len(X_real) != len(X_pred):
        ir = rng.choice(len(X_real), m, replace=False)
        ig = rng.choice(len(X_pred), m, replace=False)
        Xr = X_real[ir]
        Xg = X_pred[ig]
    else:
        Xr = X_real[:m]
        Xg = X_pred[:m]

    fc_r = np.stack([upper_tri_flat_np(corr_fc_np(Xr[i])) for i in range(m)], axis=0)
    fc_g = np.stack([upper_tri_flat_np(corr_fc_np(Xg[i])) for i in range(m)], axis=0)
    mmd_fc = rbf_mmd2_np(fc_r, fc_g)

    psd_r = np.stack([psd_features_robust_np(Xr[i]) for i in range(m)], axis=0)
    psd_g = np.stack([psd_features_robust_np(Xg[i]) for i in range(m)], axis=0)
    mmd_psd = rbf_mmd2_np(psd_r, psd_g)

    Xr_raw = flatten_np(Xr)
    Xg_raw = flatten_np(Xg)
    mmd_raw = rbf_mmd2_np(Xr_raw, Xg_raw)

    fid_psd = fid_from_features_np(psd_r, psd_g)
    fid_pca = fid_pca_from_raw_np(Xr_raw, Xg_raw, n_components=pca_k, fit_on="real")

    return {
        "m": int(m),
        "val_mmd_fc": float(mmd_fc),
        "val_mmd_psd": float(mmd_psd),
        "val_mmd_raw": float(mmd_raw),
        "val_fid_psd": float(fid_psd),
        "val_fid_pca": float(fid_pca),
    }

def baseline_real_vs_real_np(Xc, n_gen=32, n_repeats=10, seed=0, pca_k=128):
    rng = np.random.default_rng(seed)
    Nc = Xc.shape[0]
    m = min(n_gen, Nc // 2)
    if m < 2:
        return None

    mmd_fc = []
    mmd_psd = []
    mmd_raw = []
    fid_psd = []
    fid_pca = []

    for _ in range(n_repeats):
        perm = rng.permutation(Nc)
        A = Xc[perm[:m]]
        B = Xc[perm[m:2*m]]

        A_fc  = np.stack([upper_tri_flat_np(corr_fc_np(A[i])) for i in range(m)], axis=0)
        B_fc  = np.stack([upper_tri_flat_np(corr_fc_np(B[i])) for i in range(m)], axis=0)
        A_psd = np.stack([psd_features_robust_np(A[i]) for i in range(m)], axis=0)
        B_psd = np.stack([psd_features_robust_np(B[i]) for i in range(m)], axis=0)
        A_raw = flatten_np(A)
        B_raw = flatten_np(B)

        mmd_fc.append(rbf_mmd2_np(A_fc, B_fc))
        mmd_psd.append(rbf_mmd2_np(A_psd, B_psd))
        mmd_raw.append(rbf_mmd2_np(A_raw, B_raw))
        fid_psd.append(fid_from_features_np(A_psd, B_psd))
        fid_pca.append(fid_pca_from_raw_np(A_raw, B_raw, n_components=pca_k, fit_on="real"))

    def mean_std(x):
        x = np.asarray(x, dtype=np.float64)
        return float(x.mean()), float(x.std(ddof=1))

    return {
        "m": int(m),
        "base_mmd_fc_mean_std": mean_std(mmd_fc),
        "base_mmd_psd_mean_std": mean_std(mmd_psd),
        "base_mmd_raw_mean_std": mean_std(mmd_raw),
        "base_fid_psd_mean_std": mean_std(fid_psd),
        "base_fid_pca_mean_std": mean_std(fid_pca),
    }

def safe_ratio(x, b, eps=1e-12):
    b = float(b)
    if b <= eps:
        return np.nan
    return float(x / (b + eps))


def _baseline_means_from_dict(b):
    """
    Convert baseline dict mean_std tuples into a flat dict of means.
    Example:
      b["base_fid_psd_mean_std"] = (mean, std)  -> means["fid_psd"] = mean
    """
    if b is None:
        return None
    return {
        "mmd_fc":  b["base_mmd_fc_mean_std"][0],
        "mmd_psd": b["base_mmd_psd_mean_std"][0],
        "mmd_raw": b["base_mmd_raw_mean_std"][0],
        "fid_psd": b["base_fid_psd_mean_std"][0],
        "fid_pca": b["base_fid_pca_mean_std"][0],
        "m": b.get("m", None),
    }

def add_metric_ratios(m, base_means):
    """Add ratios to a metric dict using baseline real-vs-real means.

    Ratios < 1.0 mean "better than baseline" (generated closer than typical split real-vs-real),
    ratios > 1.0 mean worse than baseline.

    Expected keys in m: val_fid_psd, val_mmd_fc, optionally val_mmd_psd, val_fid_pca
    Expected keys in base_means: fid_psd, mmd_fc, optionally mmd_psd, fid_pca
    """
    if m is None:
        return None

    def safe_ratio(x, b):
        x = float(x)
        b = float(b)
        if not np.isfinite(x) or not np.isfinite(b) or b <= 0:
            return np.nan
        return x / b

    if base_means:
        if "fid_psd" in base_means and "val_fid_psd" in m:
            m["val_fidratio"] = safe_ratio(m["val_fid_psd"], base_means["fid_psd"])
        if "mmd_fc" in base_means and "val_mmd_fc" in m:
            m["val_mmdratio"] = safe_ratio(m["val_mmd_fc"], base_means["mmd_fc"])

        # extra ratios if available
        if "mmd_psd" in base_means and "val_mmd_psd" in m:
            m["val_mmd_psd_ratio"] = safe_ratio(m["val_mmd_psd"], base_means["mmd_psd"])
        if "fid_pca" in base_means and "val_fid_pca" in m:
            m["val_fid_pca_ratio"] = safe_ratio(m["val_fid_pca"], base_means["fid_pca"])

    return m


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
        # X = X - X.mean(axis=2, keepdims=True) # test

        print(f"[INFO] Selected ROIs: {selected_rois}, new shape: {X.shape}")

    return X.astype(np.float32), y.astype(np.int64), class_names


def normalize_data_per_split(X_train: np.ndarray, X_val: np.ndarray, 
                             clip_range: float = 5.0) -> Tuple:
    """
    Compute stats on TRAIN only, apply to both train and val.
    
    Returns:
        X_train_norm, X_val_norm, mean, std
    """
    # mean = X_train.mean(axis=0, keepdims=True)
    # std = X_train.std(axis=0, keepdims=True) + 1e-6
    # per-ROI stats (stable with small N)
    mean = X_train.mean(axis=(0, 2), keepdims=True)          # (1, ROI, 1)
    std  = X_train.std(axis=(0, 2), keepdims=True) + 1e-6    # (1, ROI, 1)
    X_train_norm = (X_train - mean) / std
    X_train_norm = np.clip(X_train_norm, -clip_range, clip_range)
    
    X_val_norm = (X_val - mean) / std
    X_val_norm = np.clip(X_val_norm, -clip_range, clip_range)
    
    return X_train_norm.astype(np.float32), X_val_norm.astype(np.float32), mean, std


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
# FEATURE COMPUTATION 
# ============================================================================

def compute_fc_conditioning(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    x_centered = x - x.mean(dim=-1, keepdim=True)
    x_norm = x_centered / (x_centered.std(dim=-1, keepdim=True) + eps)
    T = x.shape[-1]
    corr = torch.bmm(x_norm, x_norm.transpose(1, 2)) / (T - 1)
    n_roi = corr.shape[-1]
    triu_indices = torch.triu_indices(n_roi, n_roi, offset=1, device=x.device)
    fc_features = corr[:, triu_indices[0], triu_indices[1]]
    return fc_features

def compute_band_power_torch(
    x: torch.Tensor,
    fs: float = 1.0,
    bands: Optional[Dict[str, Tuple[float, float]]] = None,
    eps: float = 1e-8
) -> torch.Tensor:
    if bands is None:
        bands = FREQ_BANDS
    fft = torch.fft.rfft(x, dim=-1)
    power = torch.abs(fft) ** 2
    T = x.shape[-1]
    freqs = torch.fft.rfftfreq(T, d=1.0/fs).to(x.device)
    band_powers = []
    for _, (low, high) in bands.items():
        mask = (freqs >= low) & (freqs < high)
        if mask.sum() > 0:
            band_power = power[..., mask].mean(dim=-1).mean(dim=-1)
            band_powers.append(torch.log(band_power + eps))
    if len(band_powers) == 0:
        return torch.zeros(x.shape[0], 1, device=x.device)
    return torch.stack(band_powers, dim=-1)


# ============================================================================
# LOSS FUNCTIONS 
# ============================================================================

def batch_distribution_loss(pred_features: torch.Tensor, target_features: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred_mean = pred_features.mean(dim=0)
    target_mean = target_features.mean(dim=0)
    loss_mean = F.mse_loss(pred_mean, target_mean)

    # If batch has 1 sample, std matching is not well-defined -> skip std term
    if pred_features.shape[0] < 2 or target_features.shape[0] < 2:
        return loss_mean

    # IMPORTANT: unbiased=False prevents NaNs when batch is small
    pred_std = pred_features.std(dim=0, unbiased=False) + eps
    target_std = target_features.std(dim=0, unbiased=False) + eps
    loss_std = F.mse_loss(pred_std, target_std)

    return loss_mean + loss_std


class UnifiedLoss:
    def __init__(self, lambda_bp: float = 0.1, lambda_fc: float = 0.1, fs: float = 1.0, eps: float = 1e-8):
        self.lambda_bp = lambda_bp
        self.lambda_fc = lambda_fc
        self.fs = fs
        self.eps = eps

    def __call__(self, pred: torch.Tensor, target: torch.Tensor, x_real: torch.Tensor, x_fake: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_mse = F.mse_loss(pred, target)
        total_loss = loss_mse
        loss_dict = {'mse': loss_mse.item(), 'bp': 0.0, 'fc': 0.0}

        # --- PSD-aware replacement for BP loss (ONLY THIS PART CHANGED) ---
        if self.lambda_bp > 0:
            psd_real = compute_psd_features_torch(x_real, eps=self.eps)
            psd_fake = compute_psd_features_torch(x_fake, eps=self.eps)
            loss_bp = batch_distribution_loss(psd_fake, psd_real, eps=self.eps)
            total_loss = total_loss + self.lambda_bp * loss_bp
            loss_dict['bp'] = loss_bp.item()
        # ---------------------------------------------------------------

        if self.lambda_fc > 0:
            fc_real = compute_fc_conditioning(x_real, eps=self.eps)
            fc_fake = compute_fc_conditioning(x_fake, eps=self.eps)
            loss_fc = batch_distribution_loss(fc_fake, fc_real, eps=self.eps)
            total_loss = total_loss + self.lambda_fc * loss_fc
            loss_dict['fc'] = loss_fc.item()

        return total_loss, loss_dict

# ============================================================================
# DIFFUSION UTILITIES 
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


# ============================================================================
# SELF-SUPERVISED MASKING
# ============================================================================

def apply_roi_time_mask(
    x: torch.Tensor,
    time_mask_ratio: float = 0.5,
    roi_mask_ratio: float = 0.2,
    deterministic_seed: Optional[int] = None
) -> torch.Tensor:
    """
    FIX: Added deterministic_seed for reproducible validation masking.
    
    If deterministic_seed is provided, masking is reproducible.
    Otherwise, fully random (for training augmentation).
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
# MODEL ARCHITECTURE 
# ============================================================================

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
        base_channels: int = 128,
        cond_dim: int = 128,
        cond_dropout: float = 0.15,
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


# ============================================================================
# DIFFUSION PROCESS
# ============================================================================
class DiffusionProcess:
    def __init__(self, n_timesteps: int = 1000, objective: str = 'v', device: torch.device = torch.device("cpu")):
        self.n_timesteps = n_timesteps
        self.objective = objective
        self.device = device

        # Forward process
        self.betas = cosine_beta_schedule(n_timesteps, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # Common cached terms
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # ---- FIX: correct posterior coefficients/variance for reverse sampling ----
        # Using beta_t directly as variance is a common source of unstable sampling (esp. cosine schedule).
        self.alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=device), self.alphas_cumprod[:-1]], dim=0
        )

        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod + 1e-12)
        )
        self.posterior_log_variance_clipped = torch.log(torch.clamp(self.posterior_variance, min=1e-20))

        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod + 1e-12)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod + 1e-12)
        )

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

    def get_v_from_eps(self, x0: torch.Tensor, t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, x0.shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x0.shape)
        return sqrt_alpha * eps - sqrt_one_minus_alpha * x0



    def get_eps_from_v(self, xt: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, xt.shape)
        sqrt_one_minus = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
        return sqrt_alpha * v + sqrt_one_minus * xt
    
    
    # def get_eps_from_v(self, xt: torch.Tensor, t: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    #     sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, xt.shape)
    #     sqrt_one_minus = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
    #     return sqrt_alpha * xt + sqrt_one_minus * v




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
        # CFG
        if guidance_scale > 0:
            pred_cond = model(xt, t, x_for_cond_masked, force_uncond=False)
            pred_uncond = model(xt, t, x_for_cond_masked, force_uncond=True)
            pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
        else:
            pred = model(xt, t, x_for_cond_masked, force_uncond=False)

        # pred -> eps
        if self.objective == 'v':
            eps = self.get_eps_from_v(xt, t, pred)
        else:
            eps = pred

        # x0
        x0 = self.predict_x0_from_eps(xt, t, eps)
        x0 = 5.0 * torch.tanh(x0 / 5.0)  # Clamp 
        # x0 = 6.0 * torch.tanh(x0 / 6.0)  # Clamp 
        # s = torch.quantile(x0.abs().reshape(x0.shape[0], -1), 0.995, dim=1)  # (B,)
        # s = torch.clamp(s, min=1.0)
        # # s = s.view(-1, 1, 1)
        # x0 = torch.clamp(x0, -s, s) 
        # x0 = x0 * 3.0
        #======================================== Recompute Again
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, xt.shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
        eps = (xt - sqrt_alpha * x0) / (sqrt_one_minus_alpha + 1e-12)
        #========================================
        # alphas
        a_t = extract_into_tensor(self.alphas_cumprod, t, xt.shape)
        a_prev = extract_into_tensor(self.alphas_cumprod_prev, t, xt.shape)

        # DDIM sigma (eta=0 => deterministic)
        sigma = eta * torch.sqrt((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev + 1e-12))
        noise = torch.randn_like(xt)

        # direction
        dir_xt = torch.sqrt(torch.clamp(1 - a_prev - sigma**2, min=0.0)) * eps
        x_prev = torch.sqrt(a_prev) * x0 + dir_xt

        if eta > 0:
            x_prev = x_prev + sigma * noise

        return x_prev

    @torch.no_grad()
    def p_sample_step(
        self,
        model: nn.Module,
        xt: torch.Tensor,
        t: torch.Tensor,
        x_for_cond_masked: torch.Tensor,
        guidance_scale: float = 0.0
    ) -> torch.Tensor:
        """
        Single reverse step x_t -> x_{t-1}.

        FIX: use correct posterior mean/variance (not beta_t) for stable sampling.
        Also applies a mild 'dynamic threshold' on x0 prediction to avoid exploding trajectories
        when data is clipped to [-5,5].
        """
        # Classifier-free guidance (CFG)
        if guidance_scale > 0:
            pred_cond = model(xt, t, x_for_cond_masked, force_uncond=False)
            pred_uncond = model(xt, t, x_for_cond_masked, force_uncond=True)
            pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
        else:
            pred = model(xt, t, x_for_cond_masked, force_uncond=False)

        # Convert model output -> eps
        if self.objective == 'v':
            eps = self.get_eps_from_v(xt, t, pred)
        else:
            eps = pred

        # Predict x0 from eps
        x0_pred = self.predict_x0_from_eps(xt, t, eps)

        # ---- Stability: dynamic thresholding in normalized space ----
        # (keeps behavior similar to your later clamp, but prevents early-step blow-ups)
        # Reference: Imagen/DDPM dynamic threshold idea.
        s = torch.quantile(x0_pred.abs().reshape(x0_pred.shape[0], -1), 0.995, dim=1)
        # For z-scored (unbounded) signals, DO NOT rescale to [-1, 1] (that causes amplitude collapse).
        # We only clamp extreme outliers per-sample to stabilize early reverse steps.
        s = torch.clamp(s, min=3.0).view(-1, *([1] * (x0_pred.ndim - 1)))
        x0_pred = torch.clamp(x0_pred, -s, s)

        # Recompute eps if x0 was clipped (important for correct posterior mean)
        sqrt_alpha = extract_into_tensor(self.sqrt_alphas_cumprod, t, xt.shape)
        sqrt_one_minus_alpha = extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, xt.shape)
        eps = (xt - sqrt_alpha * x0_pred) / (sqrt_one_minus_alpha + 1e-12)

        # Posterior mean (q(x_{t-1} | x_t, x0))
        coef1 = extract_into_tensor(self.posterior_mean_coef1, t, xt.shape)
        coef2 = extract_into_tensor(self.posterior_mean_coef2, t, xt.shape)
        mean = coef1 * x0_pred + coef2 * xt

        # Posterior variance
        log_var = extract_into_tensor(self.posterior_log_variance_clipped, t, xt.shape)
        noise = torch.randn_like(xt)

        # No noise when t == 0
        mask = (t != 0).float()
        while len(mask.shape) < len(xt.shape):
            mask = mask.unsqueeze(-1)

        return mean + mask * torch.exp(0.5 * log_var) * noise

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
        # x = torch.randn(shape, device=self.device) *0.5 

        iterator = range(self.n_timesteps - 1, -1, -1)
        if show_progress and tqdm is not None:
            iterator = tqdm(iterator, desc="Sampling")
        for t_idx in iterator:
            t = torch.full((shape[0],), t_idx, device=self.device, dtype=torch.long)
            # x = self.p_sample_step(model, x, t, x_for_cond_masked, guidance_scale)
            
            x = self.p_sample_step_ddim(
                    model, x, t, x_for_cond_masked,
                    guidance_scale=guidance_scale,
                    eta=0.0
                            )
            # if t_idx in [self.n_timesteps-1, self.n_timesteps // 2, 1]:
            #     a_t = extract_into_tensor(self.alphas_cumprod, t, x.shape)
            #     a_prev = extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
            #     print("t", t_idx, "a_t[min,max]", a_t.min().item(), a_t.max().item(),
            #         "a_prev[min,max]", a_prev.min().item(), a_prev.max().item())

        return x

# ============================================================================
# PLOTTING HELPERS
# ============================================================================
def plot_losses(train_hist: List[float], val_hist: List[float], out_path: Path, title: str, ma_window: int = 5):
    plt.figure(figsize=(8, 4))

    # raw (kamarang)
    plt.plot(train_hist, label="train (raw)", linewidth=1.2, alpha=0.18)
    plt.plot(val_hist,   label="val (raw)",   linewidth=1.2, alpha=0.18)

    # moving average (por-rang)
    tr_ma = moving_average_np(train_hist, window=ma_window)
    va_ma = moving_average_np(val_hist,   window=ma_window)
    plt.plot(tr_ma, label=f"train (MA w={ma_window})", linewidth=2.0, alpha=0.95)
    plt.plot(va_ma, label=f"val (MA w={ma_window})",   linewidth=2.0, alpha=0.95)

    plt.legend()
    plt.title(title)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def save_plot_total_loss(history: dict, output_dir: Path, ma_window: int = 5):
    epochs = history.get("epoch", [])
    if len(epochs) == 0:
        return
    train_total = history.get("train_total", [])
    val_total = history.get("val_total", [])
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_total, label="Train_raw", marker='o', markersize=3,linewidth=1.2, alpha=0.3)
    plt.plot(epochs, val_total, label="Val_raw", marker='s', markersize=3,linewidth=1.2, alpha=0.3)
    tr_ma = moving_average_np(train_total, window=ma_window)
    va_ma = moving_average_np(val_total,   window=ma_window)
    plt.plot(epochs, tr_ma, label=f"Train MA w={ma_window}", linewidth=2.0, alpha=0.9)
    plt.plot(epochs, va_ma, label=f"Val MA w={ma_window}", linewidth=2.0, alpha=0.9)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_total_train_vs_val.png", dpi=200)
    plt.close()

def save_plot_loss_terms(history: dict, output_dir: Path):
    epochs = history.get("epoch", [])
    if len(epochs) == 0:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, history.get("train_mse", []), label="Train MSE", marker='o', markersize=2)
    ax.plot(epochs, history.get("val_mse", []), label="Val MSE", marker='s', markersize=2)
    if max(history.get("train_bp", [0])) > 1e-6:
        ax.plot(epochs, history.get("train_bp", []), label="Train BP", alpha=0.7)
        ax.plot(epochs, history.get("val_bp", []), label="Val BP", alpha=0.7)
    if max(history.get("train_fc", [0])) > 1e-6:
        ax.plot(epochs, history.get("train_fc", []), label="Train FC", alpha=0.7)
        ax.plot(epochs, history.get("val_fc", []), label="Val FC", alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_terms_train_vs_val.png", dpi=200)
    plt.close()

def save_metrics_plot(metrics_list: List[Dict], output_dir: Path, name: str = "metrics"):
    if not metrics_list:
        return
    epochs = list(range(len(metrics_list)))
    keys = ["val_mmd_fc", "val_mmd_psd", "val_fid_psd", "val_fid_pca"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    for idx, key in enumerate(keys):
        values = [m.get(key, np.nan) for m in metrics_list if m is not None]
        if len(values) > 0:
            axes[idx].plot(range(len(values)), values, marker='o')
            axes[idx].set_title(key)
            axes[idx].set_xlabel("Eval #")
            axes[idx].set_ylabel("Value")
            axes[idx].grid(True, alpha=0.3)
    plt.suptitle(f"Metrics: {name}")
    plt.tight_layout()
    plt.savefig(output_dir / f"metrics_{name}.png", dpi=200)
    plt.close()


# ============================================================================
#  Save metrics to JSON for recovery
# ============================================================================

def save_metrics_json(metrics_list: List[Dict], output_dir: Path, name: str):
    """Save metrics list to JSON file."""
    filepath = output_dir / f"{name}_metrics.json"
    with open(filepath, 'w') as f:
        json.dump(metrics_list, f, indent=2)
    print(f"[SAVE] Metrics saved to {filepath}")


# ============================================================================
# DEMO GENERATION (YOUR ORIGINAL - KEPT)
# ============================================================================

@torch.no_grad()
def generate_and_plot_3_samples(
    model: nn.Module,
    diffusion: DiffusionProcess,
    X_real_norm: np.ndarray,
    output_dir: Path,
    device: torch.device,
    time_mask_ratio: float,
    roi_mask_ratio: float,
    guidance_scale: float = 0.0,
    seed: int = 123,
    data_mean: np.ndarray = None,
    data_std: np.ndarray = None,
    plot_denorm: bool = True
):
    rng = np.random.default_rng(seed)
    N = X_real_norm.shape[0]
    if N < 3:
        print("[DEMO] Not enough subjects.")
        return

    idxs = rng.choice(N, size=min(3, N), replace=False)
    roi_choices = [0, min(3, X_real_norm.shape[1]-1), min(7, X_real_norm.shape[1]-1)]

    if plot_denorm and data_mean is not None and data_std is not None:
        mu = np.asarray(data_mean).squeeze()
        sd = np.asarray(data_std).squeeze()
    else:
        plot_denorm = False

    print("[DEMO] Teacher-forced sampling...")
    for i, idx in enumerate(idxs):
        x_real = torch.from_numpy(X_real_norm[idx:idx+1]).to(device)
        x_cond = apply_roi_time_mask(x_real, time_mask_ratio=time_mask_ratio, 
                                     roi_mask_ratio=roi_mask_ratio, deterministic_seed=seed+i)
        
        t = torch.tensor([diffusion.n_timesteps // 2], device=device)
        noise = torch.randn_like(x_real)
        x_t = diffusion.q_sample(x_real, t, noise)
        pred = model(x_t, t, x_cond, force_uncond=False)
        
        if diffusion.objective == 'v':
            eps_p = diffusion.get_eps_from_v(x_t, t, pred)
        else:
            eps_p = pred
        
        x0_hat = diffusion.predict_x0_from_eps(x_t, t, eps_p)
        # pass  # removed hard clamp (use dynamic thresholding only)
        gen = x0_hat[0].cpu().numpy()
        real = x_real[0].cpu().numpy()
        print(f"[DEBUG][TF][NORM] i={i} real mean/std:", real.mean(), real.std(),
                "| gen mean/std:", gen.mean(), gen.std())

        if plot_denorm:
            mu = np.asarray(data_mean).squeeze()
            sd = np.asarray(data_std).squeeze()

            if mu.ndim == 1: mu = mu[:, None]
            if sd.ndim == 1: sd = sd[:, None]

            gen = gen * sd + mu
            real = real * sd + mu

        print(f"[DEBUG][TF][DEN ] i={i} real mean/std:", real.mean(), real.std(),
          "| gen mean/std:", gen.mean(), gen.std())

        r = roi_choices[i]
        plt.figure(figsize=(10, 4))
        plt.plot(real[r], label="Real", lw=2)
        plt.plot(gen[r], label="Teacher-Forced", lw=2, alpha=0.8)
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.title(f"Teacher-Forced {i+1}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / f"demo_teacher_forced_{i+1}.png", dpi=200)
        plt.close()

    print("[DEMO] Full sampling...")
    for i, idx in enumerate(idxs):
        x_real = torch.from_numpy(X_real_norm[idx:idx+1]).to(device)
        x_cond = apply_roi_time_mask(x_real, time_mask_ratio=time_mask_ratio, 
                                     roi_mask_ratio=roi_mask_ratio, deterministic_seed=seed+i)
        
        sample = diffusion.p_sample(model, x_real.shape, x_cond, 
                                   guidance_scale=guidance_scale, show_progress=False)
        # sample = torch.clamp(sample, -10.0, 10.0)  # removed hard clamp

        gen = sample[0].cpu().numpy()
        real = x_real[0].cpu().numpy()
        print(f"[DEBUG][FS][NORM] i={i} real mean/std:", real.mean(), real.std(),
      "| gen mean/std:", gen.mean(), gen.std())

        if plot_denorm:
            gen = gen * sd + mu
            real = real * sd + mu
            print(f"[DEBUG][FS][DEN ] i={i} real mean/std:", real.mean(), real.std(),
      "| gen mean/std:", gen.mean(), gen.std())

        r = roi_choices[i]
        plt.figure(figsize=(10, 4))
        plt.plot(real[r], label="Real", lw=2)
        plt.plot(gen[r], label="Full-Sampled", lw=2, alpha=0.8)
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.title(f"Full-Sampling {i+1}")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / f"demo_full_sampling_{i+1}.png", dpi=200)
        plt.close()

    print("[DEMO] Done.")


# ============================================================================
# EARLY STOPPING + LR SCHEDULER
# ============================================================================

class EarlyStopping:
    """Early stopping to halt training if validation loss doesn't improve."""
    
    def __init__(self, patience: int = 50, min_delta: float = 0.0, mode: str = 'min'):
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


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5
):
    """Cosine learning rate schedule with warmup."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))
    
    from torch.optim.lr_scheduler import LambdaLR
    return LambdaLR(optimizer, lr_lambda)


# ============================================================================
# TRAINING - CORRECTED VERSION
# ============================================================================

def train_model(args):

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*80}\nTRAINING CORRECTED FOR limited data\n{'='*80}\n")
    print(f"Device: {device}\n")

    # Load data
    X, y, class_names = load_data_with_roi_selection(Path(args.data_dir), selected_rois=SELECTED_ROIS)
    N, n_rois, T = X.shape
    print(f"\nN={N}, ROI={n_rois}, T={T}\n")
    # X=X[:,1:,:]
    # Split indices
    indices = np.arange(N)
    np.random.shuffle(indices)
    n_val = max(2, int(args.val_split * N))  # Ensure at least 2 val samples
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]

    if len(train_indices) < 2:
        raise ValueError(f"Not enough training samples: {len(train_indices)}")

    print(f"Train: {len(train_indices)}, Val: {len(val_indices)}\n")

    X_train_norm, X_val_norm, data_mean, data_std = normalize_data_per_split(
        X[train_indices], X[val_indices], clip_range=5.0
    )
    print("norm train min/max:", X_train_norm.min(), X_train_norm.max())
    print("std min/max:", data_std.min(), data_std.max())

    # --- Baseline (Real-vs-Real) computed ONCE per split ---
    X_pool_norm = np.concatenate([X_train_norm, X_val_norm], axis=0)
    base_dict = baseline_real_vs_real_np(
        X_pool_norm, n_gen=args.val_metrics_n_gen, n_repeats=args.val_metrics_base_repeats,
        seed=42, pca_k=args.val_metrics_pca_k
    )
    base_means = _baseline_means_from_dict(base_dict)

    if base_dict is None:
        print(" Baseline real-vs-real could not be computed (val too small). Ratios will be NaN.")
    else:
        print(
            "Baseline (Real-vs-Real) means: "
            f"FID_PSD={base_means['fid_psd']:.4f} | MMD_FC={base_means['mmd_fc']:.4f} "
            f"(m={base_means['m']})"
        )

    # Datasets with augmentation
    train_dataset = BrainDataset(X_train_norm, y[train_indices], augment=True)
    val_dataset = BrainDataset(X_val_norm, y[val_indices], augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                             drop_last=len(train_indices) > args.batch_size)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    # Model - REDUCED SIZE for limited data
    model = UNet1D(
        in_channels=n_rois,
        n_rois=n_rois,
        base_channels=args.base_channels,  
        cond_dim=args.cond_dim,           
        cond_dropout=args.cond_dropout,
        cond_encoder_base=args.cond_encoder_base
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}\n")
    
    if n_params > 500000:
        print(f"  WARNING: {n_params:,} parameters may overfit N={N} samples!")
        print(f"  Consider: --base_channels 32 --cond_dim 32\n")

    # Optimizer + Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, 
                                 weight_decay=args.weight_decay)
    
    num_training_steps = args.epochs * len(train_loader)
    num_warmup_steps = int(0.1 * num_training_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    
    ema = EMA(model, decay=args.ema_decay)
    diffusion = DiffusionProcess(n_timesteps=args.n_timesteps, objective=args.objective, device=device)
    loss_fn = UnifiedLoss(lambda_bp=args.lambda_bp, lambda_fc=args.lambda_fc)

    early_stopping = EarlyStopping(patience=args.early_stop_patience, min_delta=1e-5)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float('inf')
    history = defaultdict(list)
    
    metrics_tf = []
    metrics_fs = []

    print("Starting training...\n")

    def train_step(x_batch):
        B = x_batch.shape[0]
        
        x_c = apply_roi_time_mask(
            x_batch, 
            time_mask_ratio=args.cond_time_mask_ratio, 
            roi_mask_ratio=args.cond_roi_mask_ratio,
            deterministic_seed=None  
        )
        
        t = torch.randint(0, args.n_timesteps, (B,), device=device)
        eps = torch.randn_like(x_batch)
        x_t = diffusion.q_sample(x_batch, t, eps)
        pred = model(x_t, t, x_c, force_uncond=False)

        if args.objective == 'v':
            tgt = diffusion.get_v_from_eps(x_batch, t, eps)
            eps_p = diffusion.get_eps_from_v(x_t, t, pred)
        else:
            tgt = eps
            eps_p = pred

        x0_p = diffusion.predict_x0_from_eps(x_t, t, eps_p)
        loss, loss_dict = loss_fn(pred, tgt, x_real=x_batch, x_fake=x0_p)
        return loss, loss_dict

    for epoch in range(1, args.epochs + 1):
        # TRAIN
        model.train()
        train_losses = defaultdict(list)

        for x_b, _ in train_loader:
            x_b = x_b.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, comp = train_step(x_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            train_losses['total'].append(loss.item())
            train_losses['mse'].append(comp['mse'])
            train_losses['bp'].append(comp['bp'])
            train_losses['fc'].append(comp['fc'])

        raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema.copy_to(model)
        model.eval()

        val_losses = defaultdict(list)
        val_real_list = []
        val_pred_tf_list = []
        val_pred_fs_list = []

        with torch.no_grad():
            for batch_idx, (x_b, _) in enumerate(val_loader):
                x_b = x_b.to(device)
                B = x_b.shape[0]
                
                x_c = apply_roi_time_mask(
                    x_b, 
                    time_mask_ratio=args.cond_time_mask_ratio, 
                    roi_mask_ratio=args.cond_roi_mask_ratio,
                    deterministic_seed=42 + epoch 
                )

                t = torch.randint(0, args.n_timesteps, (B,), device=device)
                eps = torch.randn_like(x_b)
                x_t = diffusion.q_sample(x_b, t, eps)
                pred = model(x_t, t, x_c, force_uncond=False)

                if args.objective == 'v':
                    tgt = diffusion.get_v_from_eps(x_b, t, eps)
                    eps_p = diffusion.get_eps_from_v(x_t, t, pred)
                else:
                    tgt = eps
                    eps_p = pred

                x0_tf = diffusion.predict_x0_from_eps(x_t, t, eps_p)
                # x0_tf = torch.clamp(x0_tf, -10.0, 10.0)  

                loss, comp = loss_fn(pred, tgt, x_real=x_b, x_fake=x0_tf)
                val_losses['total'].append(loss.item())
                val_losses['mse'].append(comp['mse'])
                val_losses['bp'].append(comp['bp'])
                val_losses['fc'].append(comp['fc'])

                val_real_list.append(x_b.cpu().numpy())
                val_pred_tf_list.append(x0_tf.cpu().numpy())

                if epoch % args.val_metrics_every == 0:
                    x0_fs = diffusion.p_sample(model, x_b.shape, x_c, 
                                              guidance_scale=0.0, show_progress=False)
                    # x0_fs = torch.clamp(x0_fs, -10.0, 10.0)  
                    val_pred_fs_list.append(x0_fs.cpu().numpy())

        # Restore training weights
        model.load_state_dict(raw_state)

        train_avg = {k: float(np.mean(v)) for k, v in train_losses.items()}
        val_avg = {k: float(np.mean(v)) for k, v in val_losses.items()}

        # Update history
        history['epoch'].append(epoch)
        history['lr'].append(scheduler.get_last_lr()[0])
        for key in ['total', 'mse', 'bp', 'fc']:
            history[f'train_{key}'].append(train_avg[key])
            history[f'val_{key}'].append(val_avg[key])

        # Print
        if epoch % args.print_every == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | LR={scheduler.get_last_lr()[0]:.2e} | "
                  f"Train={train_avg['total']:.6f} | Val={val_avg['total']:.6f} | "
                  f"ES={early_stopping.counter}/{early_stopping.patience} | "
                  f"TR_FC loss = {train_avg['fc']:.6f}| Val_FC = {val_avg['fc']:.6f} |"
                  f"TR_PSD Loss = {train_avg['bp']:.6f} | Val_PSD = {val_avg['bp']:.6f} |")

        
        if epoch % args.val_metrics_every == 0 and len(val_real_list) > 0:
            Xr = np.concatenate(val_real_list, axis=0)
            Xtf = np.concatenate(val_pred_tf_list, axis=0)

            m_tf = compute_val_metrics_real_vs_predx0(
                Xr, Xtf, pca_k=args.val_metrics_pca_k, seed=42
            )
            m_tf = add_metric_ratios(m_tf, base_means)

            if m_tf is not None:
                metrics_tf.append(m_tf)
                print(
                    f"  [TF] FID_PSD={m_tf['val_fid_psd']:.4f} | MMD_FC={m_tf['val_mmd_fc']:.4f} | "
                    f"FIDratio={m_tf.get('val_fidratio', np.nan):.3f} | "
                    f"MMDratio={m_tf.get('val_mmdratio', np.nan):.3f}"
                )

            if len(val_pred_fs_list) > 0:
                Xfs = np.concatenate(val_pred_fs_list, axis=0)
                m_fs = compute_val_metrics_real_vs_predx0(
                    Xr, Xfs, pca_k=args.val_metrics_pca_k, seed=42
                )
                m_fs = add_metric_ratios(m_fs, base_means)

                if m_fs is not None:
                    metrics_fs.append(m_fs)
                    print(
                        f"  [FS] FID_PSD={m_fs['val_fid_psd']:.4f} | MMD_FC={m_fs['val_mmd_fc']:.4f} | "
                        f"FIDratio={m_fs.get('val_fidratio', np.nan):.3f} | "
                        f"MMDratio={m_fs.get('val_mmdratio', np.nan):.3f}"
                    )
        # Save best model
        if val_avg['total'] < best_val_loss:
            best_val_loss = val_avg['total']
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'ema': ema.shadow,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_loss': best_val_loss,
                'config': vars(args),
                'data_stats': {'mean': data_mean, 'std': data_std}
            }, output_dir / 'best_model.pt')
            print(f" Saved best model (val_loss={best_val_loss:.6f})")

        # Save metrics periodically
        if epoch % args.save_history_every == 0:
            np.save(output_dir / 'history.npy', dict(history))
            save_metrics_json(metrics_tf, output_dir, "teacher_forced")
            save_metrics_json(metrics_fs, output_dir, "full_sampling")

        # Early stopping check
        if early_stopping(val_avg['total']):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break

    # Final saves
    np.save(output_dir / 'history.npy', dict(history))
    save_plot_total_loss(dict(history), output_dir)
    save_plot_loss_terms(dict(history), output_dir)
    save_metrics_plot(metrics_tf, output_dir, "teacher_forced")
    save_metrics_plot(metrics_fs, output_dir, "full_sampling")
    save_metrics_json(metrics_tf, output_dir, "teacher_forced")
    save_metrics_json(metrics_fs, output_dir, "full_sampling")

    # Demo generation
    ckpt = torch.load(output_dir / 'best_model.pt', map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    ema.shadow = {k: v.clone() for k, v in ckpt['ema'].items()}
    ema.copy_to(model)
    model.eval()

    # Use ALL normalized data for demo
    X_all_norm = np.vstack([X_train_norm, X_val_norm])
    
    generate_and_plot_3_samples(
        model, diffusion, X_all_norm, output_dir, device,
        args.cond_time_mask_ratio, args.cond_roi_mask_ratio, 
        args.guidance_scale, seed=123,
        data_mean=data_mean, data_std=data_std, plot_denorm=True
    )

    print(f"\n{'='*80}\nDone! Best={best_val_loss:.6f}\n{'='*80}\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    
    parser = argparse.ArgumentParser(description="Corrected Diffusion for limited data")
    
    # Data
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='outputs/conditional_ddpm')
    
    # Model 
    parser.add_argument('--base_channels', type=int, default=48)  
    parser.add_argument('--cond_dim', type=int, default=64)       
    parser.add_argument('--cond_dropout', type=float, default=0.3)
    parser.add_argument('--cond_encoder_base', type=int, default=32)  
    
    # Diffusion 
    parser.add_argument('--n_timesteps', type=int, default=200) 
    parser.add_argument('--objective', type=str, default='eps', choices=['eps', 'v'])
    
    # Training
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)  
    parser.add_argument('--ema_decay', type=float, default=0.995)    
    parser.add_argument('--epochs', type=int, default=1000)         
    parser.add_argument('--val_split', type=float, default=0.2)     
    parser.add_argument('--early_stop_patience', type=int, default=100)
    
    # Conditioning
    parser.add_argument('--cond_time_mask_ratio', type=float, default=0.3)
    parser.add_argument('--cond_roi_mask_ratio', type=float, default=0.1)
    
    # Loss
    parser.add_argument('--lambda_bp', type=float, default=0.0)
    parser.add_argument('--lambda_fc', type=float, default=0.0)
    
    # Validation
    parser.add_argument('--val_metrics_max', type=int, default=100)  
    parser.add_argument('--val_metrics_pca_k', type=int, default=4)  
    parser.add_argument('--val_base_repeats', type=int, default=10)
    parser.add_argument('--val_metrics_every', type=int, default=25)
    
    # Logging
    parser.add_argument('--save_history_every', type=int, default=50)
    parser.add_argument('--print_every', type=int, default=10)
    
    # Sampling
    parser.add_argument('--guidance_scale', type=float, default=1)
    
    # METRICS validation vals:
    parser.add_argument('--val_metrics_n_gen', type=int, default=8)  
    parser.add_argument('--val_metrics_base_repeats',type=int, default=10)
    args = parser.parse_args()

    # Seed
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    train_model(args)


if __name__ == '__main__':
    main()
