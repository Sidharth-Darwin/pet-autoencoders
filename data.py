import json

import numpy as np
import torch

CACHE = 'data/oxford/cache_72_center'   # made by prepare_data.py (centre square, 72x72)
SIZE = 64                               # images fed to the models


def make_splits(records, seed=42, fractions=(0.9, 0.05, 0.05)):
    """90/5/5 train/val/test split, stratified by breed so every breed appears in every split in the same ratio."""
    rng = np.random.default_rng(seed)
    breeds = np.array([r['breed'] for r in records])
    splits = {'train': [], 'val': [], 'test': []}
    for b in np.unique(breeds):
        idx = rng.permutation(np.flatnonzero(breeds == b))
        n_train, n_val = round(fractions[0] * len(idx)), round(fractions[1] * len(idx))
        splits['train'] += idx[:n_train].tolist()
        splits['val'] += idx[n_train:n_train + n_val].tolist()
        splits['test'] += idx[n_train + n_val:].tolist()
    # duplicates (found by prepare_data.py): drop from val/test every image that has a copy in the training set
    if all('group' in r for r in records):
        seen = {records[i]['group'] for i in splits['train']}
        for k in ['val', 'test']:
            splits[k] = [i for i in splits[k] if records[i]['group'] not in seen]
    return {k: sorted(v) for k, v in splits.items()}


def augment(x):
    """Training augmentation on a 3x72x72 image: random 64x64 crop (shift, no resizing), mirror, mild colour jitter."""
    margin = x.shape[-1] - SIZE
    i, j = torch.randint(0, margin + 1, (2,)).tolist()
    x = x[:, i:i + SIZE, j:j + SIZE]
    if torch.rand(()) < 0.5:
        x = x.flip(2)
    b, c, s = (1 + 0.2 * (torch.rand(3) - 0.5)).tolist()          # brightness, contrast, saturation in [0.9, 1.1]
    x = x * b
    x = (x - x.mean()) * c + x.mean()
    grey = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2])[None]
    x = grey + (x - grey) * s
    return x.clamp(0, 1)


def centre(x):
    m = (x.shape[-1] - SIZE) // 2
    return x[:, m:m + SIZE, m:m + SIZE]


class Pets(torch.utils.data.Dataset):
    """64x64 images in [0,1] of one split: random crops + jitter if train_aug, otherwise the centre crop."""

    def __init__(self, split, train_aug=False, cache=CACHE):
        manifest = json.load(open(f'{cache}/manifest.json'))
        self.records = manifest['records']
        self.idx = make_splits(self.records)[split]
        self.images = np.load(f'{cache}/images.npy', mmap_mode='r')
        self.train_aug = train_aug

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, index):
        j = self.idx[index]
        x = torch.from_numpy(np.array(self.images[j])).permute(2, 0, 1).float() / 255
        x = augment(x) if self.train_aug else centre(x)
        return x, self.records[j]['species'], self.records[j]['breed'], j

    def labels(self):
        return (np.array([self.records[j]['species'] for j in self.idx]),
                np.array([self.records[j]['breed'] for j in self.idx]))


def loader(split, batch_size=32, shuffle=False):
    """shuffle=True is the training loader: shuffled, augmented, last partial batch dropped."""
    return torch.utils.data.DataLoader(Pets(split, train_aug=shuffle), batch_size, shuffle=shuffle,
                                       num_workers=4, drop_last=shuffle, persistent_workers=shuffle)


def corrupt(x, kind, std=0.1, generator=None):
    """Gaussian noise or 8x8 grey patches (40% hidden)."""
    if kind == 'gaussian':
        return (x + std * torch.randn(x.shape, generator=generator).to(x.device)).clamp(0, 1)
    if kind == 'mask':
        g = x.shape[-1] // 8
        keep = torch.rand(len(x), 1, g, g, generator=generator).to(x.device) >= 0.4
        keep = keep.repeat_interleave(8, 2).repeat_interleave(8, 3)
        return torch.where(keep, x, torch.full_like(x, 0.5))
    return x
