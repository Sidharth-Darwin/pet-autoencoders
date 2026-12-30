"""Figures for the final report:  python report_figures.py

Builds every figure of the report with matplotlib from the trained models and the saved results, sized for an IEEE
two-column page (vector PDFs in report/figures/, PNG previews in report/figures/png/). It also runs one small
evaluation-only experiment, noise robustness (PSNR of every model at several noise levels, including levels the DAE
never saw); its numbers are printed and saved to results/extra/noise_robustness.csv.

Needs: runs/64px_grid (d512, d1024, beta2_vae_d1024), runs/64px_vector, results/64px_grid/metrics.csv,
results/64px_vector/metrics.csv, results/extra/probe.csv, results/extra/beta_comparison.csv and the data cache.
"""

import csv
import json
import os
import warnings

import matplotlib
import numpy as np
import torch

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import CACHE, Pets, corrupt, loader
from model import load, metrics

OUT = "report/figures"
NAMES = ["cae", "dae", "vae", "beta_vae"]
LABEL = {"cae": "CAE", "dae": "DAE", "vae": "VAE", "beta_vae": r"$\beta$-VAE"}
COLOR = {"cae": "#1f77b4", "dae": "#ff7f0e", "vae": "#2ca02c", "beta_vae": "#d62728"}
COL, PAGE = 3.5, 7.16  # IEEE column / page width in inches
dev = "cuda" if torch.cuda.is_available() else "cpu"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1.2,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "axes.formatter.useoffset": False,
    }
)


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/png/{name}.png", dpi=200)
    plt.close(fig)
    print("saved", name)


def number(v):
    try:
        return float(v)
    except ValueError:
        return v


def read_csv(path):
    with open(path) as f:
        return [{k: number(v) for k, v in r.items()} for r in csv.DictReader(f)]


def model(name, dim, runs="runs/64px_grid"):
    return load(f"{runs}/{name}_d{dim}/model.pt", dev)


def exists(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("skipped (missing):", ", ".join(missing))
    return not missing


def image_rows(rows, name, width=COL, label_size=7):
    """rows: {label: tensor N x 3 x H x W}; one row per entry, label on the left."""
    n = len(next(iter(rows.values())))
    fig, ax = plt.subplots(len(rows), n, figsize=(width, width / n * len(rows) * 1.02), squeeze=False)
    for r, (label, imgs) in enumerate(rows.items()):
        for c in range(n):
            ax[r, c].imshow(imgs[c].permute(1, 2, 0).clamp(0, 1).numpy())
            ax[r, c].set_xticks([]), ax[r, c].set_yticks([])
            for s in ax[r, c].spines.values():
                s.set_visible(False)
        ax[r, 0].set_ylabel(label, fontsize=label_size, rotation=0, ha="right", va="center", labelpad=4)
    plt.subplots_adjust(wspace=0.03, hspace=0.03)
    save(fig, name)


@torch.no_grad()
def run(m, x):
    return torch.cat([m(b.to(dev))[0].cpu() for b in x.split(64)])


def main():
    os.makedirs(f"{OUT}/png", exist_ok=True)
    test = Pets("test")
    TEST = torch.stack([test[i][0] for i in range(len(test))])
    show = TEST[:6]
    grid = f"runs/64px_grid/%s_d%d/model.pt"

    manifest = json.load(open(f"{CACHE}/manifest.json"))
    train = Pets("train")
    rng = np.random.default_rng(1)
    picks, seen = [], set()
    for i in rng.permutation(len(train)):
        r = train.records[train.idx[i]]
        n_cat = sum(train.records[train.idx[j]]["species"] == 0 for j in picks)
        if r["breed"] in seen or (r["species"] == 0 and n_cat >= 6) or (r["species"] == 1 and len(picks) - n_cat >= 6):
            continue
        picks.append(int(i)), seen.add(r["breed"])
        if len(picks) == 12:
            break
    picks.sort(key=lambda i: train.records[train.idx[i]]["species"])
    fig, ax = plt.subplots(2, 6, figsize=(COL, COL / 6 * 2 * 1.25))
    for a in ax.flat:
        a.axis("off")
    for a, i in zip(ax.flat, picks):
        r = train.records[train.idx[i]]
        a.imshow(train[i][0].permute(1, 2, 0).numpy())
        name = manifest["breeds"][r["breed"]].replace("_", " ").title()
        a.set_title(name.replace(" ", "\n", 1) if len(name) > 11 else name, fontsize=5, pad=1.5)
    plt.subplots_adjust(wspace=0.05, hspace=0.45)
    save(fig, "fig_dataset")

    if exists("results/64px_grid/metrics.csv", "results/64px_vector/metrics.csv"):
        g, v = read_csv("results/64px_grid/metrics.csv"), read_csv("results/64px_vector/metrics.csv")
        fig, ax = plt.subplots(figsize=(COL, 2.1))
        for n in NAMES:
            for rows, ls, mk in [(v, "--", "o"), (g, "-", "s")]:
                r = sorted((x for x in rows if x["model"] == n), key=lambda x: x["latent_dim"])
                ax.plot([x["latent_dim"] for x in r], [x["clean_psnr"] for x in r], ls, marker=mk, ms=3.5, color=COLOR[n])
        (
            ax.set_xscale("log", base=2),
            ax.set_xticks([32, 128, 512, 1024], ["32\n(384×)", "128\n(96×)", "512\n(24×)", "1024\n(12×)"]),
        )
        ax.set_xlabel("code size (compression ratio)"), ax.set_ylabel("test PSNR (dB)"), ax.grid(alpha=0.3)
        handles = [plt.Line2D([], [], color=COLOR[n], label=LABEL[n]) for n in NAMES]
        handles += [
            plt.Line2D([], [], color="k", ls="--", marker="o", ms=3.5, label="flat vector"),
            plt.Line2D([], [], color="k", ls="-", marker="s", ms=3.5, label="8×8 grid"),
        ]
        ax.legend(handles=handles, ncol=2, loc="upper left", frameon=False)
        save(fig, "fig_code_shape")

    if exists("runs/64px_vector/cae_d512/model.pt", grid % ("cae", 512)):
        image_rows(
            {
                "original": show,
                "vector\n(512)": run(model("cae", 512, "runs/64px_vector"), show),
                "grid\n(8×8×8)": run(model("cae", 512), show),
            },
            "fig_shape_recon",
        )

    if exists(*(grid % (n, 1024) for n in NAMES)):
        models = {n: model(n, 1024) for n in NAMES}
        image_rows({"original": show, **{LABEL[n]: run(m, show) for n, m in models.items()}}, "fig_recon")

        noisy = corrupt(show, "gaussian", 0.1, generator=torch.Generator().manual_seed(0))
        image_rows(
            {"original": show, "noisy\ninput": noisy, "CAE": run(models["cae"], noisy), "DAE": run(models["dae"], noisy)},
            "fig_denoise",
        )

        sigmas = [0, 0.05, 0.1, 0.15, 0.2, 0.3]
        curve = {n: [] for n in ["input"] + NAMES}
        for s in sigmas:
            x = corrupt(TEST, "gaussian", s, generator=torch.Generator().manual_seed(0)) if s else TEST
            curve["input"].append(metrics(x, TEST)["psnr"].mean().item() if s else float("nan"))
            for n, m in models.items():
                curve[n].append(metrics(run(m, x), TEST)["psnr"].mean().item())
        with open("results/extra/noise_robustness.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sigma"] + list(curve))
            w.writerows([[s] + [curve[n][i] for n in curve] for i, s in enumerate(sigmas)])
        print("noise robustness, test PSNR (dB):")
        print("  sigma  " + "  ".join(f"{n:>8s}" for n in curve))
        for i, s in enumerate(sigmas):
            print(f"  {s:5.2f}  " + "  ".join(f"{curve[n][i]:8.2f}" for n in curve))
        fig, ax = plt.subplots(figsize=(COL, 2.0))
        for n in NAMES:
            ax.plot(sigmas, curve[n], marker="o", ms=3, color=COLOR[n], label=LABEL[n])
        ax.plot(sigmas, curve["input"], "k:", marker="x", ms=3, label="noisy input")
        ax.axvline(0.1, color="grey", lw=0.8, ls="--")
        ax.text(0.103, ax.get_ylim()[1], "DAE training\nnoise", fontsize=6, va="top", color="grey")
        ax.set_xlabel(r"noise level $\sigma$"), ax.set_ylabel("test PSNR (dB)"), ax.grid(alpha=0.3)
        ax.legend(frameon=False, ncol=2)
        save(fig, "fig_noise")

        cat = next(i for i in range(len(test)) if test[i][1] == 0)
        dog = next(i for i in range(len(test)) if test[i][1] == 1)
        ts = torch.linspace(0, 1, 7)
        rows = {}
        with torch.no_grad():
            for n, m in models.items():
                z = m.encode(TEST[[cat, dog]].to(dev))[0]
                rows[LABEL[n]] = torch.cat([m.decode(((1 - t) * z[0] + t * z[1])[None]).cpu() for t in ts])
        image_rows(rows, "fig_interp")

        steps = torch.linspace(-3, 3, 5)
        fig, ax = plt.subplots(
            4, 11, figsize=(PAGE, PAGE / 11 * 4 * 1.08), gridspec_kw=dict(width_ratios=[1] * 5 + [0.45] + [1] * 5)
        )
        with torch.no_grad():
            for block, n in enumerate(["cae", "beta_vae"]):
                m = models[n]
                cv = torch.cat([m.encode(x.to(dev))[0] for x, *_ in loader("val", 64)])
                std = cv.transpose(0, 1).flatten(1).std(1)
                z0 = m.encode(TEST[:1].to(dev))[0]
                for r, ch in enumerate(std.argsort(descending=True)[:4].tolist()):
                    for c, v in enumerate(steps):
                        z = z0.clone()
                        z[0, ch] += v * std[ch]
                        a = ax[r, block * 6 + c]
                        a.imshow(m.decode(z)[0].cpu().permute(1, 2, 0).clamp(0, 1).numpy()), a.axis("off")
                        if r == 0:
                            a.set_title(f"{v:+.1f}σ", fontsize=6, pad=2)
                    ax[r, block * 6].text(
                        -0.08, 0.5, f"ch {ch}", fontsize=6, ha="right", va="center", transform=ax[r, block * 6].transAxes
                    )
                ax[0, block * 6 + 2].set_title(f"{LABEL[n]}\n{steps[2]:+.1f}σ", fontsize=7, pad=2)
        for r in range(4):
            ax[r, 5].axis("off")
        plt.subplots_adjust(wspace=0.03, hspace=0.05)
        save(fig, "fig_traversal")

        with torch.no_grad():
            z = torch.randn(6, 16, 8, 8, generator=torch.Generator().manual_seed(0)).to(dev)
            image_rows({LABEL[n]: models[n].decode(z).cpu() for n in ["vae", "beta_vae"]}, "fig_samples")

    hist = {n: f"runs/64px_grid/{n}_d1024/history.csv" for n in NAMES}
    if exists(*hist.values()):
        fig, ax = plt.subplots(1, 2, figsize=(COL, 1.7))
        for n, p in hist.items():
            h = read_csv(p)
            ax[0].plot([r["epoch"] for r in h], [r["val_psnr"] for r in h], color=COLOR[n], label=LABEL[n], lw=0.9)
            if n in ("vae", "beta_vae"):
                ax[1].plot([r["epoch"] for r in h], [r["train_kl"] for r in h], color=COLOR[n], label=LABEL[n], lw=0.9)
        ax[0].set_ylabel("val PSNR (dB)"), ax[1].set_ylabel("KL (nats / image)")
        for a in ax:
            a.set_xlabel("epoch"), a.grid(alpha=0.3)
        ax[0].legend(frameon=False, fontsize=6), ax[1].legend(frameon=False, fontsize=6)
        plt.tight_layout(w_pad=0.8)
        save(fig, "fig_curves")

    if exists("results/extra/beta_comparison.csv"):
        b = read_csv("results/extra/beta_comparison.csv")
        betas = [1, 2, 4]
        fig, ax = plt.subplots(1, 4, figsize=(PAGE, 1.6))
        panels = [("psnr", "test PSNR (dB)"), ("kl", "KL (nats / image)"), ("active_channels", "active channels (of 16)")]
        for a, (k, t) in zip(ax, panels):
            a.plot(betas, [r[k] for r in b], "o-", color="k", ms=4)
            a.set_title(t)
        for kind, mk in [("flat", "o"), ("pooled", "s")]:
            ax[3].errorbar(
                betas,
                [r[f"{kind}_species"] for r in b],
                yerr=[r[f"{kind}_species_ci"] for r in b],
                marker=mk,
                ms=4,
                capsize=2,
                label=kind,
            )
        (
            ax[3].axhline(0.5, color="grey", ls=":", lw=0.8),
            ax[3].set_title("species probe (bal. acc.)"),
            ax[3].legend(frameon=False),
        )
        for a in ax:
            a.set_xscale("log", base=2), a.set_xticks(betas, ["1", "2", "4"]), a.set_xlabel(r"$\beta$"), a.grid(alpha=0.3)
        plt.tight_layout(w_pad=1.0)
        save(fig, "fig_beta")

    if exists("results/extra/probe.csv"):
        p = [r for r in read_csv("results/extra/probe.csv") if r["latent_dim"] == 1024]
        fig, ax = plt.subplots(1, 2, figsize=(COL, 1.8))
        x = np.arange(len(p))
        for a, task, chance in zip(ax, ["species", "breed"], [0.5, 1 / 37]):
            for off, kind, col in [(-0.2, "flat", "#4c72b0"), (0.2, "pooled", "#dd8452")]:
                a.bar(
                    x + off,
                    [r[f"{kind}_{task}"] for r in p],
                    0.4,
                    yerr=[r[f"{kind}_{task}_ci"] for r in p],
                    capsize=1.5,
                    color=col,
                    label=kind,
                    error_kw=dict(lw=0.7),
                )
            a.axhline(chance, color="k", ls=":", lw=0.8)
            a.set_xticks(x, [LABEL[r["model"]] for r in p], fontsize=6), a.set_title(task)
        ax[0].set_ylim(0.4, 0.75), ax[1].set_ylim(0, 0.2), ax[0].set_ylabel("balanced accuracy")
        ax[0].legend(frameon=False, fontsize=6, loc="upper left")
        plt.tight_layout(w_pad=0.8)
        save(fig, "fig_probe")


if __name__ == "__main__":
    main()
