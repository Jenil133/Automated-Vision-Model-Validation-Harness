from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("red", "green", "blue")


def generate_dataset(out_dir: Path, *, n: int = 60, mislabel_rate: float = 0.05,
                     brightness: float = 1.0, seed: int = 42) -> tuple[int, int]:
    """Create n 128x128 PNGs (round-robin classes) + labels.csv. Deterministic per seed.
    - Dominant channel ~U(155,255)*brightness, other channels ~U(0,100)*brightness,
      plus N(0,8) pixel noise, clipped to [0,255].  (brightness exists so Phase 2 can
      manufacture score drift deterministically.)
    - mislabel_rate flips the *label in the CSV* to a wrong class. WHY: gives accuracy < 1.0
      so metrics and (Phase 3) gate statistics have signal.
    Returns (n_images, n_mislabeled). Overwrites silently: an idempotent, seeded generator."""
    rng = np.random.default_rng(seed)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    rows, n_mis = [], 0
    for i in range(n):
        cls_idx = i % 3
        base = np.zeros((128, 128, 3), dtype=np.float64)
        for ch in range(3):
            lo, hi = ((155, 255) if ch == cls_idx else (0, 100))
            base[:, :, ch] = rng.uniform(lo, hi)
        arr = np.clip(base * brightness + rng.normal(0, 8, base.shape), 0, 255)
        fname = f"s{i:04d}.png"
        Image.fromarray(arr.astype(np.uint8), mode="RGB").save(images_dir / fname)
        label = CLASSES[cls_idx]
        if rng.random() < mislabel_rate:
            label = CLASSES[(cls_idx + 1) % 3]
            n_mis += 1
        rows.append((f"s{i:04d}", fname, label))
    with (out_dir / "labels.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_id", "filename", "label"])
        w.writerows(rows)
    return n, n_mis
