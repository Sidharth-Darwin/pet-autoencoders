import torch
from torch import nn
from torch.nn import functional as F

LEAK = 0.1


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.LeakyReLU(LEAK), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + 0.1 * self.net(x)


def down(cin, cout):
    return nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(4 * cin, cout, 1), nn.LeakyReLU(LEAK), Res(cout))


def up(cin, cout):
    conv = nn.Conv2d(cin, 4 * cout, 1)
    with torch.no_grad():
        w = torch.empty(cout, cin, 1, 1)
        nn.init.kaiming_normal_(w, a=LEAK, nonlinearity="leaky_relu")
        conv.weight.copy_(w.repeat_interleave(4, 0))
        conv.bias.zero_()
    return nn.Sequential(conv, nn.PixelShuffle(2), nn.LeakyReLU(LEAK), Res(cout))


BRIDGE = 64  # vector code: channels of the 4x4 map flattened into / unflattened from the code (64 x 4 x 4 = 1,024)
GRID = 8  # grid code: an 8x8 grid of positions, latent_dim // 64 channels each


class Encoder(nn.Module):
    def __init__(self, b, latent_dim, variational, shape):
        super().__init__()
        out = latent_dim * (2 if variational else 1)
        stem = [
            nn.Conv2d(3, b, 3, padding=1),
            nn.LeakyReLU(LEAK),
            Res(b),
            down(b, 2 * b),
            down(2 * b, 3 * b),
            down(3 * b, 4 * b),
        ]  # 64 -> 8
        if shape == "grid":
            self.features = nn.Sequential(*stem, Res(4 * b))
            self.head = nn.Conv2d(4 * b, out // (GRID * GRID), 1)  # 8x8 x channels
        else:
            self.features = nn.Sequential(
                *stem,
                down(4 * b, 4 * b),  # 8 -> 4
                nn.Conv2d(4 * b, BRIDGE, 1),
                nn.LeakyReLU(LEAK),
                nn.Flatten(),
            )
            self.head = nn.Linear(BRIDGE * 4 * 4, out)


class Decoder(nn.Module):
    def __init__(self, b, latent_dim, shape):
        super().__init__()
        if shape == "grid":
            self.head = nn.Sequential(nn.Conv2d(latent_dim // (GRID * GRID), 4 * b, 1), nn.LeakyReLU(LEAK), Res(4 * b))
            self.body = nn.Sequential(
                up(4 * b, 3 * b),
                up(3 * b, 2 * b),
                up(2 * b, b),  # 8 -> 64
                nn.Conv2d(b, 3, 3, padding=1),
                nn.Sigmoid(),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(latent_dim, BRIDGE * 4 * 4),
                nn.Unflatten(1, (BRIDGE, 4, 4)),
                nn.LeakyReLU(LEAK),
                nn.Conv2d(BRIDGE, 4 * b, 1),
                nn.LeakyReLU(LEAK),
                Res(4 * b),
            )
            self.body = nn.Sequential(
                up(4 * b, 4 * b),
                up(4 * b, 3 * b),
                up(3 * b, 2 * b),
                up(2 * b, b),  # 4 -> 64
                nn.Conv2d(b, 3, 3, padding=1),
                nn.Sigmoid(),
            )


class Autoencoder(nn.Module):
    """One network for all four models (64x64x3 image in). The code has latent_dim numbers, either as a single
    vector (shape='vector') or as an 8x8 grid with latent_dim // 64 channels (shape='grid')."""

    def __init__(self, latent_dim=512, base_channels=64, variational=False, shape="grid"):
        super().__init__()
        assert shape == "vector" or latent_dim % (GRID * GRID) == 0, "grid code: latent_dim must be a multiple of 64"
        self.variational, self.latent_dim, self.shape = variational, latent_dim, shape
        self.code_shape = (latent_dim // (GRID * GRID), GRID, GRID) if shape == "grid" else (latent_dim,)
        self.encoder = Encoder(base_channels, latent_dim, variational, shape)
        self.decoder = Decoder(base_channels, latent_dim, shape)

    def encode(self, x):
        """Returns (mu, logvar), each of shape (batch, *code_shape); logvar is None for CAE/DAE."""
        h = self.encoder.head(self.encoder.features(x))
        if not self.variational:
            return h, None
        mu, logvar = h.float().chunk(2, dim=1)
        return mu, logvar.clamp(-30, 20)

    def decode(self, z):
        return self.decoder.body(self.decoder.head(z))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu
        if self.variational and self.training:
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)  # pyrefly: ignore
        return self.decode(z), mu, logvar


def load(path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=False)
    cfg = saved["config"]
    model = Autoencoder(
        cfg["model"]["latent_dim"],
        cfg["model"]["base_channels"],
        cfg["treatment"]["beta"] > 0,
        cfg["model"].get("shape", "vector"),
    )
    model.load_state_dict(saved["model"])
    return model.to(device).eval()


def ssim(x, y):
    """Per-image SSIM (11x11 Gaussian window)."""
    g = torch.exp(-((torch.arange(11, device=x.device, dtype=x.dtype) - 5) ** 2) / (2 * 1.5**2))
    g = g / g.sum()
    k = (g[:, None] * g[None, :])[None, None].expand(3, 1, 11, 11).contiguous()
    blur = lambda t: F.conv2d(t, k, groups=3)
    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    s = (2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return s.flatten(1).mean(1)


def metrics(recon, target):
    """Per-image mse, psnr, ssim and the training loss (L1 + 0.2 (1-SSIM) + 0.1 edge error)."""
    recon, target = recon.float(), target.float()
    mse = ((recon - target) ** 2).flatten(1).mean(1)
    s = ssim(recon, target)
    dx = (recon[..., 1:] - recon[..., :-1]) - (target[..., 1:] - target[..., :-1])
    dy = (recon[..., 1:, :] - recon[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])
    edge = 0.5 * (dx.abs().flatten(1).mean(1) + dy.abs().flatten(1).mean(1))
    loss = (recon - target).abs().flatten(1).mean(1) + 0.2 * (1 - s) + 0.1 * edge
    return dict(loss=loss, mse=mse, psnr=-10 * torch.log10(mse.clamp_min(1e-12)), ssim=s)


def kl(mu, logvar):
    """KL to N(0,1), summed over the code, per image (nats)."""
    return 0.5 * (mu**2 + logvar.exp() - 1 - logvar).flatten(1).sum(1)
