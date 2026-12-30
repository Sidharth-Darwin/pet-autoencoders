"""Train one model:  python train.py cae|dae|vae|beta_vae [latent_dim] [epochs] [--vector]

The code is an 8x8 grid with latent_dim // 64 channels (default 512 = 8 channels), or a flat vector with --vector.
Saves runs/64px_grid/<name>_d<latent_dim>/ (runs/64px_vector/... with --vector): model.pt (weights from the epoch
with the lowest validation reconstruction loss), history.csv (one row per epoch) and curves.png.
"""

import csv
import math
import os
import sys
import time

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import corrupt, loader
from model import Autoencoder, kl, metrics

MODELS = {
    "cae": dict(beta=0, noise=0),
    "dae": dict(beta=0, noise=0.1),
    "vae": dict(beta=1, noise=0),
    "beta_vae": dict(beta=4, noise=0),
}
EPOCHS, LR, MIN_LR, BATCH, KL_WARMUP, LATENT_DIM, WEIGHT_DECAY = 150, 1e-3, 1e-5, 32, 8, 512, 0.01
PIXELS = 3 * 64 * 64  # the reconstruction loss is a per-pixel mean, so the per-image KL is divided by this
# => loss = (summed reconstruction error + beta * KL) / PIXELS, i.e. the beta-VAE objective


def main(name, latent_dim=LATENT_DIM, epochs=EPOCHS, shape="grid"):
    treat = MODELS[name]
    variational = treat["beta"] > 0
    run = f"runs/64px_{shape}/{name}_d{latent_dim}"
    os.makedirs(run, exist_ok=True)
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Autoencoder(latent_dim, 64, variational, shape).to(dev)
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    train, val = loader("train", BATCH, True), loader("val", 64)
    steps = epochs * len(train)
    history, best = [], float("inf")
    cfg = dict(model=dict(latent_dim=latent_dim, base_channels=64, shape=shape), treatment=dict(variant=name, **treat))
    print(
        f"{name}: {shape} code {model.code_shape}, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, "
        f"{len(train.dataset)} training images",
        flush=True,
    )
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        sums = dict(recon=0.0, kl=0.0, n=0)
        for step, (x, *_) in enumerate(train):
            t = epoch * len(train) + step
            lr = LR * (t + 1) / len(train) if epoch < 1 else MIN_LR + (LR - MIN_LR) * 0.5 * (1 + math.cos(math.pi * t / steps))
            for g in opt.param_groups:
                g["lr"] = lr
            x = x.to(dev)
            x_in = corrupt(x, "gaussian", treat["noise"]) if treat["noise"] else x  # DAE: noisy input, clean target
            with torch.autocast(dev, enabled=dev == "cuda"):
                recon, mu, logvar = model(x_in)
            recon_loss = metrics(recon, x)["loss"].mean()
            loss = recon_loss
            if variational:
                kl_img = kl(mu, logvar).mean()  # nats per image
                beta = treat["beta"] * min(1, (epoch + step / len(train)) / KL_WARMUP)
                loss = loss + beta * kl_img / PIXELS
                sums["kl"] += kl_img.item() * len(x)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sums["recon"] += recon_loss.item() * len(x)
            sums["n"] += len(x)
        model.eval()
        with torch.no_grad():
            m = [metrics(model(x.to(dev))[0], x.to(dev)) for x, *_ in val]
        row = dict(
            epoch=epoch + 1,
            train_recon_loss=sums["recon"] / sums["n"],
            train_kl=sums["kl"] / sums["n"],
            val_loss=torch.cat([a["loss"] for a in m]).mean().item(),
            val_psnr=torch.cat([a["psnr"] for a in m]).mean().item(),
            val_ssim=torch.cat([a["ssim"] for a in m]).mean().item(),
        )
        row["best"] = row["val_loss"] < best
        if row["best"]:  # keep the weights of the best validation epoch
            best = row["val_loss"]
            torch.save(dict(model=model.state_dict(), config=dict(cfg, best_epoch=epoch + 1)), f"{run}/model.pt")
        history.append(row)
        print(
            f"{name} d={latent_dim} epoch {epoch + 1}/{epochs}  train loss {row['train_recon_loss']:.4f}  "
            + (f"KL {row['train_kl']:.1f} nats  " if variational else "")
            + f"val PSNR {row['val_psnr']:.2f} dB"
            + ("  *best" if row["best"] else "")
            + f"  ({time.time() - t0:.0f}s)",
            flush=True,
        )
        with open(f"{run}/history.csv", "w", newline="") as f:  # rewritten every epoch, so a crash keeps the curves
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader(), w.writerows(history)

    # training curves
    ep = [r["epoch"] for r in history]
    panels = [
        ("reconstruction loss", [("train", "train_recon_loss"), ("val", "val_loss")]),
        ("val PSNR (dB)", [("val", "val_psnr")]),
    ]
    if variational:
        panels.append(("KL (nats / image)", [("train", "train_kl")]))
    fig, ax = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 3.5))
    for a, (title, series) in zip(ax, panels):
        for label, key in series:
            a.plot(ep, [r[key] for r in history], label=label)
        a.set_title(title), a.set_xlabel("epoch")
        if len(series) > 1:
            a.legend()
    best_epoch = min(history, key=lambda r: r["val_loss"])["epoch"]
    for a in ax:
        a.axvline(best_epoch, color="grey", ls=":", lw=1)
    plt.suptitle(f"{name}, {shape} code, latent_dim={latent_dim} (dotted line: saved epoch {best_epoch})")
    plt.tight_layout(), plt.savefig(f"{run}/curves.png", dpi=110), plt.close()


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--vector"]
    main(
        args[0],
        int(args[1]) if len(args) > 1 else LATENT_DIM,
        int(args[2]) if len(args) > 2 else EPOCHS,
        "vector" if "--vector" in sys.argv else "grid",
    )
