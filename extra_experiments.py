"""Two additional experiments, kept apart from the main pipeline (train.py / evaluate.py are not changed).

  python extra_experiments.py probe        pooled linear probe for the four main grid models (minutes)
  python extra_experiments.py beta2        train a VAE with beta = 2 (16 channels, 150 epochs) and compare it with
                                           the VAE (beta = 1) and the beta-VAE (beta = 4)
  python extra_experiments.py beta2 --eval-only    the comparison only (the beta = 2 model must already be trained)

1. Pooled probe. The usual probe sees every grid cell, so the same breed in another pose gives a different code.
   Here each channel is summarised over the 8x8 positions (its mean and standard deviation), which removes *where*
   and keeps *what*. Both probes are reported with 95% bootstrap intervals over the test images, so differences can
   be judged against the noise of a 364-image test set.
2. beta = 2. With beta = 4 only 3-4 of 16 channels were used. beta = 2 is the middle point between the VAE and the
   beta-VAE; the comparison reports PSNR / SSIM, the KL, the number of active channels, both probes and figures.

Results go to results/extra/ (and the beta = 2 model to runs/64px_grid/beta2_vae_d1024/, which evaluate.py
ignores).
"""

import csv
import os
import sys
import warnings

import matplotlib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import train
from data import Pets, loader
from model import kl, load, metrics

RUNS, OUT = "runs/64px_grid", "results/extra"
NAMES = ["cae", "dae", "vae", "beta_vae"]
dev = "cuda" if torch.cuda.is_available() else "cpu"
labels = {s: Pets(s).labels() for s in ["train", "val", "test"]}


@torch.no_grad()
def codes(model, split, pooled=False):
    """Codes (the mean for VAEs) of every image of a split: flattened, or per-channel mean and std over positions."""
    out = []
    for x, *_ in loader(split, 64):
        z = model.encode(x.to(dev))[0].float()
        out.append(torch.cat([z.mean((2, 3)), z.std((2, 3))], 1) if pooled else z.flatten(1))
    return torch.cat(out).cpu().numpy()


def probe(model, pooled=False, n_boot=1000):
    """Logistic regression on frozen codes (fit on train, C chosen on val), balanced accuracy on test with a
    95% bootstrap interval (half-width) over the test images."""
    X = {s: codes(model, s, pooled) for s in labels}
    scaler = StandardScaler().fit(X["train"])
    X = {s: scaler.transform(v) for s, v in X.items()}
    rng = np.random.default_rng(0)
    out = {}
    for k, task in enumerate(["species", "breed"]):
        best = max(
            (LogisticRegression(C=c, max_iter=1000).fit(X["train"], labels["train"][k]) for c in [0.01, 0.1, 1]),
            key=lambda clf: balanced_accuracy_score(labels["val"][k], clf.predict(X["val"])),
        )
        y, p = labels["test"][k], best.predict(X["test"])
        boot = [balanced_accuracy_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
        out[task], out[task + "_ci"] = balanced_accuracy_score(y, p), (np.percentile(boot, 97.5) - np.percentile(boot, 2.5)) / 2
    return out


def fmt(r, prefix):
    return f"species {r[prefix + 'species']:.3f} ± {r[prefix + 'species_ci']:.3f}  breed {r[prefix + 'breed']:.3f} ± {r[prefix + 'breed_ci']:.3f}"


def run_probe():
    """Flat vs pooled probe for the four main models at both grid sizes."""
    rows = []
    print("linear probe, balanced accuracy on the test images (± = 95% interval); chance: species 0.5, breed 0.027")
    for dim in [512, 1024]:
        for name in NAMES:
            path = f"{RUNS}/{name}_d{dim}/model.pt"
            if not os.path.exists(path):
                continue
            model = load(path, dev)
            row = dict(
                model=name,
                latent_dim=dim,
                **{f"flat_{k}": v for k, v in probe(model).items()},
                **{f"pooled_{k}": v for k, v in probe(model, pooled=True).items()},
            )
            rows.append(row)
            print(f"{name:9s} d={dim:<5d} flat: {fmt(row, 'flat_')}  |  pooled: {fmt(row, 'pooled_')}", flush=True)
    with open(f"{OUT}/probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)

    # bar chart: species and breed accuracy, flat vs pooled
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    labels_ = [f"{r['model']}\n{r['latent_dim']}" for r in rows]
    x = np.arange(len(rows))
    for a, task, chance in zip(ax, ["species", "breed"], [0.5, 1 / 37]):
        for off, kind in [(-0.2, "flat"), (0.2, "pooled")]:
            a.bar(
                x + off,
                [r[f"{kind}_{task}"] for r in rows],
                0.4,
                yerr=[r[f"{kind}_{task}_ci"] for r in rows],
                label=kind,
                capsize=2,
            )
        a.axhline(chance, color="grey", ls=":", lw=1)
        a.set_xticks(x, labels_, fontsize=7), a.set_title(f"{task} (balanced accuracy; dotted = chance)")
    ax[0].legend()
    plt.tight_layout(), plt.savefig(f"{OUT}/probe.png", dpi=110), plt.close()


@torch.no_grad()
def compare_betas():
    """VAE (beta 1), beta 2 and beta-VAE (beta 4) at 16 channels: quality, KL, active channels, probes, figures."""
    models = {f"beta = {b}": load(f"{RUNS}/{n}_d1024/model.pt", dev) for b, n in [(1, "vae"), (2, "beta2_vae"), (4, "beta_vae")]}
    test = Pets("test")
    TEST = torch.stack([test[i][0] for i in range(len(test))])
    rows = []
    print(f"--- VAEs with 16 channels, {len(TEST)} test images ---")
    for name, model in models.items():
        recon, mus, kls = [], [], []
        for x in TEST.split(64):
            r, mu, logvar = model(x.to(dev))
            recon.append(r.cpu()), mus.append(mu.cpu()), kls.append(kl(mu, logvar).cpu())
        m = metrics(torch.cat(recon), TEST)
        mu = torch.cat(mus)  # N x 16 x 8 x 8
        activity = mu.var(0).mean((1, 2))
        row = dict(
            model=name,
            psnr=m["psnr"].mean().item(),
            ssim=m["ssim"].mean().item(),
            kl=torch.cat(kls).mean().item(),
            active_channels=int((activity > 0.01).sum()),
            **{f"flat_{k}": v for k, v in probe(model).items()},
            **{f"pooled_{k}": v for k, v in probe(model, pooled=True).items()},
        )
        rows.append(row)
        print(
            f"{name}: PSNR {row['psnr']:.2f}  SSIM {row['ssim']:.3f}  KL {row['kl']:.0f} nats  "
            f"active channels {row['active_channels']}/16 | flat: {fmt(row, 'flat_')} | pooled: {fmt(row, 'pooled_')}",
            flush=True,
        )
    with open(f"{OUT}/beta_comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(), w.writerows(rows)

    # reconstructions
    imgs = {"original (test)": TEST[:8], **{n: m(TEST[:8].to(dev))[0].cpu() for n, m in models.items()}}
    fig, ax = plt.subplots(len(imgs), 8, figsize=(12, 1.6 * len(imgs)))
    for r, (n, ims) in enumerate(imgs.items()):
        for c in range(8):
            ax[r, c].imshow(ims[c].permute(1, 2, 0).clamp(0, 1)), ax[r, c].axis("off")
        ax[r, 0].set_title(n, fontsize=8, loc="left")
    plt.tight_layout(), plt.savefig(f"{OUT}/beta_reconstruction.png", dpi=110), plt.close()

    # random samples, one row per beta
    fig, ax = plt.subplots(3, 8, figsize=(12, 4.8))
    z = torch.randn(8, 16, 8, 8, generator=torch.Generator().manual_seed(0)).to(dev)
    for r, (n, model) in enumerate(models.items()):
        for c, img in enumerate(model.decode(z).cpu()):
            ax[r, c].imshow(img.permute(1, 2, 0).clamp(0, 1)), ax[r, c].axis("off")
        ax[r, 0].set_title(n, fontsize=8, loc="left")
    plt.suptitle("random samples from N(0, I) (same noise for every row)")
    plt.tight_layout(), plt.savefig(f"{OUT}/beta_samples.png", dpi=110), plt.close()

    model, steps = models["beta = 2"], torch.linspace(-3, 3, 7)
    cv = torch.cat([model.encode(x.to(dev))[0] for x, *_ in loader("val", 64)])
    std = cv.transpose(0, 1).flatten(1).std(1)
    z0 = model.encode(TEST[:1].to(dev))[0]
    top = std.argsort(descending=True)[:8].tolist()
    fig, ax = plt.subplots(len(top), len(steps), figsize=(1.6 * len(steps), 1.7 * len(top)))
    for r, ch in enumerate(top):
        for c, v in enumerate(steps):
            z = z0.clone()
            z[0, ch] += v * std[ch]
            ax[r, c].imshow(model.decode(z)[0].cpu().permute(1, 2, 0).clamp(0, 1)), ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(f"{v:+.0f}σ", fontsize=8)
        ax[r, 0].text(-0.1, 0.5, f"ch {ch}", fontsize=8, ha="right", va="center", transform=ax[r, 0].transAxes)
    plt.suptitle("beta = 2: latent traversal (grid code)")
    plt.tight_layout(), plt.savefig(f"{OUT}/beta2_traversal.png", dpi=110), plt.close()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    task = sys.argv[1] if len(sys.argv) > 1 else ""
    if task == "probe":
        run_probe()
    elif task == "beta2":
        if "--eval-only" not in sys.argv:
            train.MODELS["beta2_vae"] = dict(beta=2, noise=0)
            train.main("beta2_vae", 1024)
        compare_betas()
    else:
        print(__doc__)
