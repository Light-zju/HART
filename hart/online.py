"""Build a local calibration bank once, then create one session per startup."""
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from scipy.ndimage import gaussian_filter1d

from .model import HART
from .data import array, calibration, functions, thermal

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "weights" / "hart.safetensors"


def load_model(path=DEFAULT_WEIGHTS, device="cpu"):
    model = HART()
    model.load_state_dict(load_file(str(path)), strict=True)
    return model.to(device).eval()


class Bank:
    """In-memory state for one instrument. Never serialize or publish its contents."""
    @torch.no_grad()
    def __init__(self, model, temperature, rate, scale_indices=None, *,
                 smoothing=30, prior=24):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        t, y = np.asarray(temperature), np.asarray(rate)
        self.scale, raw, smooth = calibration(t, y, scale_indices)
        self.k = len(t)
        x = thermal(t)
        states = model.function(self.tensor(functions(x, smooth.astype(np.float32))))
        self.code = states[:, :16].tanh().mean(0, keepdim=True)
        self.z = states[:, 16:]
        self.codes = self.code.expand(self.k, -1)
        x = self.tensor(x)
        self.x0 = x[:, :60].clone()
        self.keys = model.encode(self.x0, self.tensor(y[:, :60] / self.scale), self.codes)
        h = self.tensor(gaussian_filter1d(raw, smoothing, axis=1))
        reconstruction = model.operator(x, self.codes, self.z)
        self.residual = (self.k / (self.k + prior)) * (h - reconstruction)
        self.kernel = model.operator.kernels(self.code, 720)
        self.spectrum = torch.fft.rfft(self.kernel, n=2048)

    def tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def start(self, temperature, rate):
        return Session(self, temperature, rate)


class Session:
    @torch.no_grad()
    def __init__(self, bank, temperature, rate):
        t, y = array(temperature, "temperature"), array(rate, "rate")
        if t.shape != (60,) or y.shape != (60,):
            raise ValueError("Initialization needs exactly 60 static samples per channel")
        self.bank = bank
        self.t = t.tolist()
        x = bank.tensor(thermal(t[None]))
        w, delta = bank.model.retrieve(bank.code, bank.keys[None], bank.x0[None],
                                       x, bank.tensor(y[None] / bank.scale))
        self.weights = w[0]
        self.initial = bank.z + delta[0]
        self.forcing = bank.code.new_zeros(1, 16, 720)
        self.forcing[:, :, :60] = bank.model.operator.forcing(x, bank.code)

    @torch.no_grad()
    def update(self, temperature_C):
        """Consume the next 10 s temperature mean and return drift in degrees/hour."""
        n = len(self.t)
        if n >= 720:
            raise ValueError("A session ends at 720 samples. Start a new session.")
        temp = float(temperature_C)
        if not np.isfinite(temp):
            raise ValueError("Temperature must be finite")
        bank = self.bank
        op = bank.model.operator
        self.t.append(temp)
        x = bank.tensor(thermal(np.asarray(self.t)[None]))
        self.forcing[:, :, n] = op.forcing(x[:, -2:], bank.code)[:, :, -1]
        shared = torch.fft.irfft(torch.fft.rfft(self.forcing, n=2048) * bank.spectrum, n=2048)
        last = slice(n - 7, n + 1)
        states = shared[:, :, last] + self.initial[:, :, None] * bank.kernel[:, :, last]
        response = op.decode(x[:, -8:].expand(bank.k, -1, -1), states, bank.codes)[:, -1]
        return float((self.weights * (response + bank.residual[:, n])).sum() * bank.scale)

    @torch.no_grad()
    def forecast(self, temperatures):
        """Vectorized replay from the end of initialization. Leaves the session unchanged."""
        more = array(temperatures, "temperatures")
        if len(self.t) != 60 or more.ndim != 1 or not 1 <= len(more) <= 660:
            raise ValueError("Use a fresh session and 1 to 660 subsequent temperatures")
        b = self.bank
        x = b.tensor(thermal(np.r_[self.t, more][None])).expand(b.k, -1, -1)
        n = x.size(1)
        ends = torch.arange(60, n, device=b.device).expand(b.k, -1)
        y = b.model.operator(x, b.codes, self.initial, ends)
        return ((self.weights[:, None] * (y + b.residual[:, 60:n])).sum(0) * b.scale).cpu().numpy()
