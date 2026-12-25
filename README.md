# Data-Efficient Diffusion Models for Functional MRI Signal Generation

Research code by Mohammad Esfandiarpour exploring diffusion-based generation of multivariate fMRI region-of-interest time series when training data are limited. The experiments investigate self-supervised conditioning, temporal and spectral objectives, latent diffusion, patch-based latent diffusion, and exploratory inpainting.

## Repository layout

- `src/conditional_ddpm_1d.py`: conditional diffusion training and evaluation.
- `src/conditional_ddpm_report.py`: extended temporal, spectral and connectivity evaluation.
- `src/inpaint.py`: conditional inpainting experiment.
- `notebooks/latent_conditional_1d.ipynb`: autoencoder and latent diffusion experiments, including a FiLM variant.
- `notebooks/patch_latent_diffusion.ipynb`: patch-based latent diffusion and evaluation.

## Local setup

Use a separate Python environment and install the inferred dependencies:

```bash
python -m pip install -r requirements.txt
```

Supply your own authorized, local NumPy array at `data/subjects_timeseries.npy` (subjects × ROIs × time). Review ROI indices, time dimension, split and hyperparameters before running. No dataset or model weights are provided.

Example entry points, from the repository root:

```bash
python src/conditional_ddpm_1d.py --data_dir data --output_dir outputs/conditional_ddpm
python src/conditional_ddpm_report.py --data_dir data --output_dir outputs/conditional_report
python src/inpaint.py
```

For latent experiments, open the notebooks with their working directory set to `notebooks/`. Train the autoencoder locally before running patch-based experiments. The notebooks contain research configurations and alternative experiments; review cells selectively rather than assuming a reproducible Run All workflow. The original autoencoder default uses an overfit diagnostic split, not independent validation.

## Research status and privacy

This is a sanitized research-code snapshot, not a validated release. Dependency versions and end-to-end execution have not yet been verified. No performance claims are made. Training and evaluation may write real-signal arrays, plots, subject-level metrics, and checkpoints locally. Keep all inputs, outputs and checkpoints private; never force-add ignored files. Only load checkpoints you created or trust.
