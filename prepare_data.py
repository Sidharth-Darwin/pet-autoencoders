"""Build the image cache:  python prepare_data.py

Reads data/oxford/oxford-iiit-pet/{images,annotations/list.txt}, takes the centre square of every image (no
squashing), resizes it to 72x72 and saves data/oxford/cache_72_center/{images.npy, manifest.json}.
Training uses random 64x64 crops of these; validation/test use the centre 64x64 crop (see data.py).

It also finds duplicate photos (exact copies, re-saved / resized / recompressed copies, and mirrored copies) and
gives every image a duplicate-group id ('group' in the manifest). data.py removes from validation and test every
image whose group also has an image in the training set, so the test images are never seen in training.
The cache itself keeps every image in the same order, so the split of the other images does not change.
"""

import json
import os

import numpy as np
from PIL import Image

ROOT = "data/oxford/oxford-iiit-pet"
OUT = "data/oxford/cache_72_center"
SIZE = 72
HASH_BITS_MAX = 6  # candidate duplicates: difference hashes differ in at most this many of 64 bits
MIN_CORRELATION = 0.9  # ...and their 32x32 grey thumbnails are at least this correlated (rules out lookalikes)


def centre_square(img):
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def fingerprints(img):
    """64-bit difference hash (of the image and of its mirror image) and a normalised 32x32 grey thumbnail."""
    grey = img.convert("L")
    d = np.asarray(grey.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.float32)
    h = (d[:, 1:] > d[:, :-1]).flatten()
    h_mirror = (d[:, ::-1][:, 1:] > d[:, ::-1][:, :-1]).flatten()
    t = np.asarray(grey.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32).flatten()
    t = (t - t.mean()) / (t.std() + 1e-6)
    t_mirror = np.asarray(
        grey.transpose(Image.Transpose.FLIP_LEFT_RIGHT).resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32
    ).flatten()
    t_mirror = (t_mirror - t_mirror.mean()) / (t_mirror.std() + 1e-6)
    return h, h_mirror, t, t_mirror


def duplicate_groups(hashes, hashes_mirror, thumbs, thumbs_mirror, files):
    """Union-find over all pairs that look like the same photo. Returns one group id per image and the pairs."""
    n = len(hashes)
    A, M = hashes.astype(np.float32), hashes_mirror.astype(np.float32)

    def hamming(X, Y):  # bits that differ, for all pairs
        return X @ (1 - Y).T + (1 - X) @ Y.T

    candidates = []
    for start in range(0, n, 1000):  # 1,000 rows at a time to keep memory small
        d = np.minimum(hamming(A[start : start + 1000], A), hamming(A[start : start + 1000], M))
        for i, j in zip(*np.nonzero(d <= HASH_BITS_MAX)):
            if start + i < j:
                candidates.append((int(start + i), int(j), int(d[i, j])))
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    dist = {(i, j): dd for i, j, dd in candidates}
    for i, j, _ in candidates:
        corr = max(thumbs[i] @ thumbs[j], thumbs[i] @ thumbs_mirror[j]) / thumbs.shape[1]
        if corr >= MIN_CORRELATION:
            pairs.append((files[i], files[j], int(dist[i, j]), round(float(corr), 3)))
            parent[find(i)] = find(j)
    return [int(find(i)) for i in range(n)], pairs


def main():
    # list.txt lines: "<image name> <class id 1-37> <species 1=cat 2=dog> <breed id>"; lines starting with # are comments
    entries = [line.split() for line in open(f"{ROOT}/annotations/list.txt") if line.strip() and not line.startswith("#")]
    breed_names = {}
    images, records, skipped, prints = [], [], [], []
    for name, class_id, species, _ in entries:
        try:
            img = Image.open(f"{ROOT}/images/{name}.jpg").convert("RGB")  # a few files are greyscale / CMYK / RGBA
            prints.append(fingerprints(img))
            img = centre_square(img).resize((SIZE, SIZE), Image.Resampling.LANCZOS)
        except Exception as e:  # unreadable file: skip it, report at the end
            skipped.append(f"{name}: {e}")
            continue
        breed = int(class_id) - 1
        breed_names[breed] = name.rsplit("_", 1)[0]
        images.append(np.asarray(img, dtype=np.uint8))
        records.append(dict(file=name, breed=breed, species=int(species) - 1))  # species: 0 = cat, 1 = dog

    groups, pairs = duplicate_groups(*(np.stack(p) for p in zip(*prints)), [r["file"] for r in records])
    for r, g in zip(records, groups):
        r["group"] = g

    os.makedirs(OUT, exist_ok=True)
    np.save(f"{OUT}/images.npy", np.stack(images))
    json.dump(
        dict(size=SIZE, records=records, breeds=[breed_names[b] for b in sorted(breed_names)], duplicates=pairs),
        open(f"{OUT}/manifest.json", "w"),
    )
    print(f"cached {len(records)} images ({SIZE}x{SIZE}) to {OUT}; skipped {len(skipped)}")
    for s in skipped:
        print("  skipped", s)
    n_dup = len(groups) - len(set(groups))
    print(f"found {len(pairs)} duplicate pairs ({n_dup} images are a copy of another one); all listed in manifest.json:")
    for a, b, bits, corr in pairs:
        print(f"  {a:32s} {b:32s} hash bits differing {bits}, thumbnail correlation {corr}")


if __name__ == "__main__":
    main()
