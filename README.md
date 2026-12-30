# Pet autoencoders

A controlled comparison of four autoencoders (CAE, DAE, VAE and β-VAE) on the Oxford-IIIT Pet dataset (64×64): reconstruction quality, usefulness of the codes as features, and latent-space structure. All four share the same network and training recipe; the code is an 8×8 grid (final models: 16 channels = 1,024 numbers, 12× fewer than the 64×64×3 = 12,288 pixel values). `report_figures.py` creates all figures of the report in `report/figures/`.

## Contents

| Path | What it is |
|---|---|
| `prepare_data.py` | Builds the image cache: centre square of every image, resized to 72×72, plus duplicate-photo detection |
| `data.py` | Dataset, 90/5/5 split (stratified by breed, seed 42; duplicates of training images removed from validation/test), augmentation, input corruptions |
| `model.py` | Network (grid or flat-vector code), loss and metrics |
| `train.py` | Trains one model |
| `evaluate.py` | Test metrics, train–test gap, linear probe and figures |
| `extra_experiments.py` | Flat vs position-pooled linear probe; VAE with β = 2 |
| `report_figures.py` | All figures of the report (PDF, in `report/figures/`) and the noise-robustness test |
| `runs/64px_grid/` | Final models: `<model>_d1024` (16 channels), `<model>_d512` (8 channels), `beta2_vae_d1024`, each with `model.pt`, `history.csv` and `curves.png` |
| `runs/64px_vector/` | Flat-vector comparison models (code sizes 32, 128, 512) |
| `results/64px_grid/` | Metrics (`metrics.csv`) and figures for the grid models (`d1024/`, `d512/`) |
| `results/64px_vector/` | The same for the flat-vector models, on the same test images |
| `results/extra/` | Pooled-probe and β-comparison results |

Model weights (`*.pt`) are stored with Git LFS.

## Setup

```bash
uv sync
```

Download the [Oxford-IIIT Pet dataset](https://www.kaggle.com/datasets/julinmaloof/the-oxfordiiit-pet-dataset) so that the images are in `data/oxford/oxford-iiit-pet/images/` and the labels in `data/oxford/oxford-iiit-pet/annotations/list.txt`, then build the cache:

```bash
uv run prepare_data.py
```

## Usage

```bash
uv run train.py cae|dae|vae|beta_vae [latent_dim] [epochs] [--vector]   # default: 512, 150, grid code
uv run evaluate.py [latent_dim] [--runs DIR] [--figures-only]          # default: 512, runs/64px_grid
uv run extra_experiments.py probe
uv run extra_experiments.py beta2 [--eval-only]
```

`latent_dim` is the total number of code values; for the grid code it must be a multiple of 64 (8×8 positions), e.g. 512 = 8 channels and 1024 = 16 channels. Training saves the weights of the epoch with the lowest validation loss.

## Reproducing the results

```bash
for m in cae dae vae beta_vae; do
  uv run train.py $m 1024; uv run train.py $m 512
  for d in 32 128 512; do uv run train.py $m $d --vector; done
done
uv run evaluate.py 1024
uv run evaluate.py 512
uv run evaluate.py 512 --runs runs/64px_vector
uv run extra_experiments.py probe
uv run extra_experiments.py beta2
uv run report_figures.py
```

All models use the same recipe (150 epochs, same split and test images). Each training run takes about 40 minutes on one GPU.
