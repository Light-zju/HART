"""Local split loader for calibration, fine-tuning and retrospective evaluation."""
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from .data import calibration, functions, read_csv, thermal


def records(folder):
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise ValueError(f"Missing records in {folder}")
    t, y = map(np.stack, zip(*(read_csv(f) for f in paths)))
    if t.shape[1] != 720:
        raise ValueError("Each historical or scoring record must contain 720 rows")
    return t, y


class Dataset:
    def __init__(self, root, device="cpu"):
        self.device = device
        root = Path(root)
        self.names = sorted(d.name for d in (root / "train").iterdir() if d.is_dir())
        if not self.names:
            raise ValueError("No train/<device> folders found")
        self.groups, self.scales, self.noise = [], [], []
        ts, ys, rs, hs, ids = [], [], [], [], []
        offset = 0
        for j, name in enumerate(self.names):
            t, y = records(root / "train" / name)
            scale, raw, smoothed = calibration(t, y)
            self.scales.append(scale)
            self.groups.append(np.arange(offset, offset + len(t)))
            offset += len(t)
            ts.append(t)
            ys.append(y / scale)
            rs.append(raw)
            hs.append(smoothed)
            ids.extend([j] * len(t))
            path = root / "noise" / (name + ".npy")
            noise = None
            if path.exists():
                noise = np.load(path, allow_pickle=False)
                if noise.ndim != 2 or not noise.size or noise.shape[1] < 540 or not np.isfinite(noise).all():
                    raise ValueError("Expected finite noise array of shape [records, >=540]")
                noise = noise / scale
            self.noise.append(noise)
        self.t = np.concatenate(ts)
        self.ids = np.asarray(ids)
        self.raw = np.concatenate(rs)
        self.y = self.tensor(np.concatenate(ys))
        self.x = self.tensor(thermal(self.t))
        self.h = self.tensor(np.concatenate(hs))
        self.ff = self.tensor(functions(thermal(self.t), self.h.cpu().numpy()))
        self.valid = {}
        for j, name in enumerate(self.names):
            path = root / "val" / name
            if path.is_dir():
                self.valid[j] = records(path)
        if not self.valid:
            raise ValueError("Provide at least one validation device under val/")

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def anchor(self, sigma):
        return self.tensor(gaussian_filter1d(self.raw, sigma, axis=1))

    def perturb(self, indices, values, rng, pretrain=False):
        result = values.clone()
        for j, i in enumerate(indices):
            traces = self.noise[self.ids[i]]
            if traces is not None and (pretrain or rng.random() < .5):
                eta = self.tensor(traces[rng.integers(len(traces)), :values.size(1)])
                result[j] += (1 if pretrain else rng.random()) * (eta - eta.mean())
        return result

    def sample(self, size, rng, balanced=False, extremes=False):
        if balanced:
            queries = np.array([rng.choice(self.groups[j])
                                for j in rng.integers(len(self.groups), size=size)])
        else:
            queries = rng.integers(len(self.ids), size=size)
        contexts = []
        for q in queries:
            pool = self.groups[self.ids[q]]
            pool = pool[pool != q]
            if extremes and len(pool) > 2:
                subset = rng.choice(pool, min(12, len(pool)), replace=False)
                pair = subset[np.argsort(self.t[subset, 0])[[0, -1]]]
            elif extremes:
                pair = pool
            else:
                pair = rng.choice(pool, 2, replace=False)
            contexts.append(pair)
        return queries, np.asarray(contexts)
