"""Evaluate trained models:  python evaluate.py [latent_dim] [--runs DIR] [--figures-only]

latent_dim defaults to 512; --runs defaults to runs/64px_grid (use --runs runs/64px_vector for the flat-vector
comparison models). Results go to results/<name of the runs folder>/.
- Metrics for every run found (all latent sizes), on the test images: MSE / PSNR / SSIM on clean, noisy and masked
  input; the same on an equal number of training images (train-test gap); a linear probe on the codes.
  Printed and saved to metrics.csv; compression plot in compression.png. Skipped with --figures-only.
- Figures for the four models at the chosen latent size (subfolder d<latent_dim>/): reconstructions of test images
  (clean, noisy, masked) and of training images, interpolation, random samples (VAEs), latent traversal and
  PCA / t-SNE of the codes.
"""

import csv
import glob
import os
import sys
import warnings

import matplotlib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import Pets, corrupt, loader
from model import load, metrics

NAMES = ["cae", "dae", "vae", "beta_vae"]
PIXELS = 3 * 64 * 64
argv = sys.argv[1:]
RUNS = argv[argv.index("--runs") + 1].rstrip("/") if "--runs" in argv else "runs/64px_grid"
FIGURES_ONLY = "--figures-only" in argv
ARGS = [a for i, a in enumerate(argv) if not a.startswith("--") and (i == 0 or argv[i - 1] != "--runs")]
MAIN_DIM = int(ARGS[0]) if ARGS else 512
OUT = f"results/{os.path.basename(RUNS)}"
FIG = f"{OUT}/d{MAIN_DIM}"
os.makedirs(FIG, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# every run trained by train.py (<runs>/<name>_d<dim>/model.pt)
runs = {}
for path in sorted(glob.glob(f"{RUNS}/*_d*/model.pt")):
    name, dim = os.path.basename(os.path.dirname(path)).rsplit("_d", 1)
    if name in NAMES:
        runs[(name, int(dim))] = load(path, dev)
dims = sorted({d for _, d in runs})
print(f"{RUNS}: found {len(runs)} runs, latent sizes {dims}")

# the evaluation images: all test images, and the same number of random training images (centre crops, no augmentation)
test_set, train_set = Pets("test"), Pets("train")
TEST = torch.stack([test_set[i][0] for i in range(len(test_set))])
train_pick = np.random.default_rng(0).choice(len(train_set), len(test_set), replace=False)
TRAIN = torch.stack([train_set[int(i)][0] for i in train_pick])


@torch.no_grad()
def reconstruct(model, kind, images=TEST):
    g = torch.Generator().manual_seed(0)  # same corruption for every model
    return torch.cat([model(corrupt(x.to(dev), kind, generator=g))[0].cpu() for x in images.split(64)])


@torch.no_grad()
def codes(model, split):
    return torch.cat([model.encode(x.to(dev))[0].flatten(1).cpu() for x, *_ in loader(split, 64)]).numpy()


labels = {s: Pets(s).labels() for s in ["train", "val", "test"]}


def probe(model):
    """Logistic regression on frozen codes: fit on train, pick C on val, score on test (balanced accuracy)."""
    X = {s: codes(model, s) for s in labels}
    scaler = StandardScaler().fit(X["train"])
    X = {s: scaler.transform(v) for s, v in X.items()}
    out = {}
    for k, task in enumerate(["species", "breed"]):
        best = max(
            (LogisticRegression(C=c, max_iter=500).fit(X["train"], labels["train"][k]) for c in [0.01, 0.1, 1]),
            key=lambda clf: balanced_accuracy_score(labels["val"][k], clf.predict(X["val"])),
        )
        out[task] = balanced_accuracy_score(labels["test"][k], best.predict(X["test"]))
    return out


def grid_figure(rows, path, ncols=8):
    fig, ax = plt.subplots(len(rows), ncols, figsize=(1.5 * ncols, 1.6 * len(rows)), squeeze=False)
    for r, (name, imgs) in enumerate(rows.items()):
        for c in range(ncols):
            ax[r, c].imshow(imgs[c].permute(1, 2, 0).clamp(0, 1)), ax[r, c].axis("off")
        ax[r, 0].set_title(name, fontsize=8, loc="left")
    plt.tight_layout(), plt.savefig(path, dpi=110), plt.close()


if not FIGURES_ONLY:
    print(f"--- {len(TEST)} test images (and {len(TRAIN)} training images for the train-test gap) ---")
    rows = []
    for (name, dim), model in sorted(runs.items(), key=lambda kv: (kv[0][1], NAMES.index(kv[0][0]))):
        row = dict(model=name, latent_dim=dim, code=model.shape, compression=round(PIXELS / dim, 1))
        for kind in ["clean", "gaussian", "mask"]:
            m = metrics(reconstruct(model, kind), TEST)
            for k in ["mse", "psnr", "ssim"]:
                row[f"{kind}_{k}"] = m[k].mean().item()
        m = metrics(reconstruct(model, "clean", TRAIN), TRAIN)
        row.update(train_psnr=m["psnr"].mean().item(), train_ssim=m["ssim"].mean().item())
        row["gap_psnr"] = row["train_psnr"] - row["clean_psnr"]
        row.update({f"probe_{k}": v for k, v in probe(model).items()})
        rows.append(row)
        print(
            f"{name:9s} d={dim:<5d} ({row['compression']:>5.1f}x)  test MSE {row['clean_mse']:.5f} PSNR {row['clean_psnr']:.2f} "
            f"SSIM {row['clean_ssim']:.3f} | train PSNR {row['train_psnr']:.2f} (gap {row['gap_psnr']:+.2f}) | "
            f"noisy PSNR {row['gaussian_psnr']:.2f} | masked PSNR {row['mask_psnr']:.2f} | "
            f"species {row['probe_species']:.3f} breed {row['probe_breed']:.3f}",
            flush=True,
        )
    for kind in ["gaussian", "mask"]:
        m = metrics(corrupt(TEST, kind, generator=torch.Generator().manual_seed(0)), TEST)
        print(
            f"(corrupted input itself) {kind:8s} MSE {m['mse'].mean():.5f} PSNR {m['psnr'].mean():.2f} SSIM {m['ssim'].mean():.3f}"
        )
    with open(f"{OUT}/metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)

    # compression plot: quality and probe accuracy vs compression ratio
    if len(dims) > 1:
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
        for name in NAMES:
            r = sorted((x for x in rows if x["model"] == name), key=lambda x: x["compression"])
            if r:
                for a, key in zip(ax, ["clean_psnr", "clean_ssim", "probe_breed"]):
                    a.plot([x["compression"] for x in r], [x[key] for x in r], "o-", label=name)
        for a, title in zip(ax, ["test PSNR (dB)", "test SSIM", "breed probe (balanced acc.)"]):
            a.set_xscale("log"), a.set_xlabel("compression ratio (pixel values / code size)"), a.set_title(title)
        ax[0].legend()
        plt.tight_layout(), plt.savefig(f"{OUT}/compression.png", dpi=110), plt.close()


models = {n: runs[(n, MAIN_DIM)] for n in NAMES if (n, MAIN_DIM) in runs}
print(f"--- figures for latent_dim={MAIN_DIM}: {list(models)} ---")

# reconstructions: test images (clean, noisy, masked) and training images
for kind in ["clean", "gaussian", "mask"]:
    rows = {"original (test)": TEST[:8]}
    if kind != "clean":
        rows[kind + " input"] = corrupt(TEST[:8], kind, generator=torch.Generator().manual_seed(0))
    rows.update({n: reconstruct(m, kind, TEST[:8]) for n, m in models.items()})
    grid_figure(rows, f"{FIG}/reconstruction_{kind}.png")
grid_figure(
    {"original (training)": TRAIN[:8], **{n: reconstruct(m, "clean", TRAIN[:8]) for n, m in models.items()}},
    f"{FIG}/reconstruction_train.png",
)

# interpolation between a cat and a dog (test images)
cat = next(i for i in range(len(test_set)) if test_set[i][1] == 0)
dog = next(i for i in range(len(test_set)) if test_set[i][1] == 1)
pair = TEST[[cat, dog]].to(dev)
ts = torch.linspace(0, 1, 9)
fig, ax = plt.subplots(len(models), 9, figsize=(13, 1.6 * len(models)), squeeze=False)
with torch.no_grad():
    for r, (n, model) in enumerate(models.items()):
        z = model.encode(pair)[0]
        for c, t in enumerate(ts):
            img = model.decode(((1 - t) * z[0] + t * z[1])[None])[0].cpu()
            ax[r, c].imshow(img.permute(1, 2, 0).clamp(0, 1)), ax[r, c].axis("off")
        ax[r, 0].set_title(n, fontsize=8, loc="left")
plt.tight_layout(), plt.savefig(f"{FIG}/interpolation.png", dpi=110), plt.close()

# random samples from the prior N(0, I) (only meaningful for the VAEs)
for n in ["vae", "beta_vae"]:
    if n not in models:
        continue
    with torch.no_grad():
        z = torch.randn(16, *models[n].code_shape, generator=torch.Generator().manual_seed(0)).to(dev)
        imgs = models[n].decode(z).cpu()
    fig, ax = plt.subplots(2, 8, figsize=(12, 3.2))
    for a, img in zip(ax.flat, imgs):
        a.imshow(img.permute(1, 2, 0).clamp(0, 1)), a.axis("off")
    plt.suptitle(f"{n}: random samples from N(0, I)"), plt.savefig(f"{FIG}/samples_{n}.png", dpi=110), plt.close()

# latent traversal (coordinate manipulation) on one test image, by -3σ ... +3σ (σ = spread over the validation codes).
# Vector code: the 8 coordinates with the largest spread. Grid code: each channel (up to 8), shifted at all 8x8
# positions at once, so a row shows what that channel encodes across the image.
steps = torch.linspace(-3, 3, 7)
x0 = TEST[:1].to(dev)
with torch.no_grad():
    for n, model in models.items():
        z0 = model.encode(x0)[0]
        cv = torch.from_numpy(codes(model, "val")).to(dev).view(-1, *model.code_shape)
        if model.shape == "grid":
            std = cv.transpose(0, 1).flatten(1).std(1)  # one spread per channel
            items = [(f"ch {c}", c, std[c]) for c in std.argsort(descending=True)[:8].tolist()]
        else:
            std = cv.std(0)
            items = [(f"z[{i}]", i, std[i]) for i in std.argsort(descending=True)[:8].tolist()]
        fig, ax = plt.subplots(len(items), len(steps), figsize=(1.6 * len(steps), 1.7 * len(items)), squeeze=False)
        for r, (label, i, s) in enumerate(items):
            for c, v in enumerate(steps):
                z = z0.clone()
                z[0, i] += v * s
                ax[r, c].imshow(model.decode(z)[0].cpu().permute(1, 2, 0).clamp(0, 1)), ax[r, c].axis("off")
                if r == 0:
                    ax[r, c].set_title(f"{v:+.0f}σ", fontsize=8)
            ax[r, 0].text(-0.1, 0.5, label, fontsize=8, ha="right", va="center", transform=ax[r, 0].transAxes)
        plt.suptitle(f"{n}: latent traversal ({model.shape} code)")
        plt.tight_layout(), plt.savefig(f"{FIG}/traversal_{n}.png", dpi=110), plt.close()

# latent-space visualisation: PCA and t-SNE of the codes of 2,000 training images, coloured by species
species = labels["train"][0]
pick = np.random.default_rng(0).choice(len(species), min(2000, len(species)), replace=False)
fig, ax = plt.subplots(2, len(models), figsize=(4 * len(models), 8), squeeze=False)
for col, (n, model) in enumerate(models.items()):
    X = StandardScaler().fit_transform(codes(model, "train")[pick])
    X50 = PCA(min(50, X.shape[1]), random_state=0).fit_transform(X)
    proj = {"PCA": X50[:, :2], "t-SNE": TSNE(2, init="pca", perplexity=30, random_state=0).fit_transform(X50)}
    for r, (method, P) in enumerate(proj.items()):
        for s, (label, colour) in enumerate([("cat", "tab:orange"), ("dog", "tab:blue")]):
            m = species[pick] == s
            ax[r, col].scatter(P[m, 0], P[m, 1], s=4, alpha=0.5, c=colour, label=label)
        ax[r, col].set_title(f"{n} – {method}", fontsize=10), ax[r, col].set_xticks([]), ax[r, col].set_yticks([])
ax[0, 0].legend(markerscale=3)
plt.tight_layout(), plt.savefig(f"{FIG}/latent_space.png", dpi=110), plt.close()
