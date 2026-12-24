"""Ten-second means in degrees Celsius and degrees per hour."""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d


def array(values, name):
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError(f"{name} must contain finite values")
    return x


def thermal(t):
    t = array(t, "temperature")
    t0 = t[:, :1]
    n = np.arange(1, t.shape[1] + 1)
    features = [(t - 25) / 10, np.broadcast_to((t0 - 25) / 10, t.shape),
                (t - t0) / 10, np.diff(t, axis=1, prepend=t0) * 10,
                np.broadcast_to(np.log1p(n) / math.log(541), t.shape)]
    total = np.pad(t.cumsum(1), ((0, 0), (1, 0)))
    for width in (3, 6, 30):
        start = np.maximum(0, n - width)
        features.append(((total[:, n] - total[:, start]) / (n - start) - t0) / 10)
    return np.stack(features, -1).astype(np.float32)


def functions(x, smooth):
    """Resample complete historical functions to the 180 encoder positions."""
    n = x.shape[1]
    grid = np.linspace(0, n - 1, 180)
    dx = np.diff(smooth, axis=1, prepend=smooth[:, :1])
    length = np.full_like(smooth, math.log1p(n) / math.log(721))
    f = np.concatenate([x, smooth[..., None], dx[..., None], length[..., None]], -1)
    return np.asarray([[np.interp(grid, np.arange(n), s) for s in row.T]
                       for row in f], dtype=np.float32).transpose(0, 2, 1)


def calibration(temperature, rate, scale_indices=None):
    t, y = array(temperature, "temperature"), array(rate, "rate")
    if t.shape != y.shape or t.ndim != 2 or t.shape[1] != 720 or len(t) < 3:
        raise ValueError("Expected two [K, 720] calibration arrays with K >= 3")
    if scale_indices is None:
        initial = t[:, 0]
        chosen = []
        for point in (initial.min(), np.median(initial), initial.max()):
            chosen.append(next(i for i in np.argsort(abs(initial - point)) if i not in chosen))
        scale_indices = chosen
    indices = np.asarray(scale_indices)
    if (indices.shape != (3,) or indices.dtype.kind not in 'iu' or len(set(indices)) != 3
            or np.any(indices < 0) or np.any(indices >= len(t))):
        raise ValueError("Pass three distinct in-range calibration indices")
    response = y - y[:, 540:720].mean(1, keepdims=True)
    smooth = gaussian_filter1d(response, 3, axis=1)
    scale = max(0.002, float(np.sqrt(np.mean(smooth[indices, :540] ** 2))))
    return scale, response / scale, smooth / scale


def read_csv(path):
    values = np.genfromtxt(path, names=True, delimiter=",", dtype=float, encoding="utf-8-sig")
    if values.dtype.names != ("temperature_C", "rate_dph"):
        raise ValueError(f"{path} requires the header temperature_C,rate_dph")
    return array(np.atleast_1d(values["temperature_C"]), "temperature"), array(
        np.atleast_1d(values["rate_dph"]), "rate")
