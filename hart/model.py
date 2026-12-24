"""History-assisted response transport. All network inputs use normalized units."""
import math

import torch
from torch import nn
import torch.nn.functional as F


def mlp(width, hidden, output, dropout=None):
    layers = [nn.Linear(width, hidden), nn.GELU()]
    if dropout is not None:
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers, nn.Linear(hidden, output))


class PatchBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(27)
        self.norm2 = nn.BatchNorm2d(27)
        self.tokens = mlp(10, 20, 10, 0.1)
        self.features = mlp(32, 64, 32, 0.1)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        tokens = self.norm1(x).permute(0, 3, 1, 2)
        # Input layout is batch, channel, patch, coordinate.
        y = self.drop(self.tokens(tokens)).permute(0, 2, 3, 1)
        y = self.norm2(y)
        return y + self.drop(self.features(y))


class Band(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_norm = nn.BatchNorm2d(27)
        self.embed = nn.Linear(6, 32)
        self.drop = nn.Dropout(0.1)
        self.blocks = nn.ModuleList([PatchBlock(), PatchBlock()])
        self.norm = nn.BatchNorm2d(27)
        self.head = nn.Sequential(nn.Flatten(2), nn.Linear(320, 4))

    def forward(self, series):
        patches = F.pad(series, (0, 3), mode="replicate").unfold(-1, 6, 3)
        x = self.drop(self.embed(self.patch_norm(patches)))
        x = self.blocks[0](x)
        return self.head(self.norm(x + self.blocks[1](x)))


class Prefix(nn.Module):
    """Fixed-size WPMixer-style encoder with a one-level db2 filter bank."""
    def __init__(self):
        super().__init__()
        r = math.sqrt(3)
        taps = torch.tensor([1+r, 3+r, 3-r, 1-r], dtype=torch.float64) / math.sqrt(32)
        mirror = taps.flip(0) * torch.tensor([1, -1, 1, -1])
        filters = torch.stack((taps, mirror)).float().unsqueeze(1)
        self.register_buffer("filters", filters, persistent=False)
        self.branches = nn.ModuleList([Band(), Band()])
        self.readout = mlp(162, 96, 64)

    def forward(self, x):
        batch = x.shape[0]
        signal = F.adaptive_avg_pool1d(x.transpose(1, 2), 60)
        mu = signal.mean(-1, keepdim=True)
        centered = signal - mu
        scale = (centered.var(-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
        pairs = F.conv1d((centered / scale).reshape(-1, 1, 60),
                         self.filters, stride=2, padding=2)
        bands = pairs.reshape(batch, 27, 2, 31)
        coded = torch.stack([branch(bands[:, :, i]) for i, branch in enumerate(self.branches)], 2)
        restored = F.conv_transpose1d(coded.reshape(-1, 2, 4), self.filters,
                                      stride=2, padding=2).reshape(batch, 27, 6)
        return self.readout((restored * scale + mu).transpose(1, 2).flatten(1))


class History(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(11, 32, 7, 2, 3), nn.GELU(), nn.Conv1d(32, 48, 7, 2, 3),
            nn.GELU(), nn.Conv1d(48, 48, 5, 2, 2), nn.GELU(), nn.AdaptiveAvgPool1d(6),
            nn.Flatten(), nn.Linear(288, 96), nn.GELU(), nn.Linear(96, 32))

    def forward(self, history):
        return self.net(history.transpose(1, 2))


def band_transform():
    return nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 48))


class Response(nn.Module):
    def __init__(self):
        super().__init__()
        # Retain the original checkpoint layout. HART supplies code and state externally.
        self.codes = nn.Embedding(1, 16)
        self.initial = mlp(30, 64, 16)
        self.register_buffer("log_tau", torch.linspace(math.log(20), math.log(10000), 16))
        self.tau_shift = nn.Linear(16, 16)
        self.drive = nn.Sequential(nn.Linear(24, 64), nn.GELU(), nn.Linear(64, 16), nn.Sigmoid())
        self.project = mlp(40, 48, 48)
        self.low = band_transform()
        self.coupling = nn.ModuleList(nn.Linear(16, 96) for _ in range(4))
        self.observation = nn.ModuleList(band_transform() for _ in range(3))
        self.readout = mlp(48, 48, 1)

    def kernels(self, code, length):
        shift = self.tau_shift(code).tanh()
        first = self.log_tau[0] + 2 * shift[:, :1]
        steps = self.log_tau.diff() * (1 + 0.5 * shift[:, 1:])
        tau = torch.cat((first, first + steps.cumsum(1)), 1).exp()
        time = torch.arange(length, device=code.device, dtype=code.dtype) * 10 + 5
        k = torch.erf(torch.sqrt(tau.unsqueeze(-1) / (4 * time)))
        return k / k[..., :1].clamp_min(1e-6)

    def forcing(self, x, code):
        joined = torch.cat((x, code[:, None].expand(-1, x.size(1), -1)), -1)
        return self.drive(joined).transpose(1, 2) * (F.pad(x[..., 0].diff(), (1, 0))[:, None] * 10)

    def decode(self, x, state, code):
        # Non-overlapping Haar blocks for pretraining, trailing windows for online use.
        length = x.size(1)
        h = self.project(torch.cat((x, state.transpose(1, 2),
                                    code[:, None].expand(-1, length, -1)), -1))
        if length % 8:
            h = F.pad(h.transpose(1, 2), (0, -length % 8), mode="replicate").transpose(1, 2)
        details = []
        for _ in range(3):
            even, odd = h[:, ::2], h[:, 1::2]
            details.append((even - odd) / math.sqrt(2))
            h = (even + odd) / math.sqrt(2)
        gain, shift = self.coupling[3](code[:, None]).chunk(2, -1)
        h = h + self.low(h * (1 + gain.tanh()) + shift)
        for level in (2, 1, 0):
            gain, shift = self.coupling[level](code[:, None]).chunk(2, -1)
            d = details[level]
            transform = self.observation[level]
            d = d + transform(d * (1 + gain.tanh()) + shift) - transform(shift)
            h = torch.stack((h + d, h - d), 2).flatten(1, 2) / math.sqrt(2)
        return self.readout(h[:, :length]).squeeze(-1)

    def forward(self, x, code, initial, ends=None, *, pretrain=False):
        batch, length, _ = x.shape
        kernel = self.kernels(code, length)
        nfft = 1 << (2 * length - 1).bit_length()
        spectrum = torch.fft.rfft(self.forcing(x, code), nfft) * torch.fft.rfft(kernel, nfft)
        state = torch.fft.irfft(spectrum, nfft)[..., :length] + initial[..., None] * kernel
        if pretrain:
            return self.decode(x, state, code)
        if ends is None:
            ends = torch.arange(length, device=x.device).expand(batch, -1)
        b = torch.arange(batch, device=x.device).repeat_interleave(ends.size(1))
        positions = (ends.reshape(-1, 1) + torch.arange(-7, 1, device=x.device)).clamp_min(0)
        outputs = []
        for ib, pos in zip(b.split(1024), positions.split(1024)):
            windows = state.transpose(1, 2)[ib[:, None], pos].transpose(1, 2)
            outputs.append(self.decode(x[ib[:, None], pos], windows, code[ib])[:, -1])
        return torch.cat(outputs).reshape(batch, -1)


class HART(nn.Module):
    def __init__(self):
        super().__init__()
        self.function = History()
        self.prefix = Prefix()
        self.key = nn.Linear(64, 64)
        self.value = nn.Sequential(nn.Linear(80, 96), nn.GELU(), nn.Linear(96, 64),
                                   nn.GELU(), nn.Linear(64, 16))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)
        self.log_T_precision = nn.Parameter(torch.tensor(math.log(10.)))
        self.log_rise_precision = nn.Parameter(torch.tensor(math.log(10.)))
        self.log_key_scale = nn.Parameter(torch.zeros(()))
        self.operator = Response()

    def encode(self, x, gyro, code):
        sigma = (gyro.diff().std(-1, unbiased=False) / math.sqrt(2)).clamp_min(0.001)
        y = F.avg_pool1d(F.pad(gyro[:, None], (2, 2), mode="replicate"), 5, 1).squeeze(1)
        y = (y - y.mean(1, keepdim=True)) / sigma[:, None]
        features = torch.cat((x, code[:, None].expand(-1, x.size(1), -1),
                              sigma.log()[:, None, None].expand(-1, x.size(1), 1),
                              F.pad(y.diff(), (1, 0))[..., None], y[..., None]), -1)
        return self.key(self.prefix(features))

    def retrieve(self, code, keys, memory_x, query_x, query_y):
        delta = self.encode(query_x, query_y, code)[:, None] - keys
        dist = delta.square().mean(-1) / self.log_key_scale.exp().clamp(0.01, 100)
        for t, j, precision in [(0, 1, self.log_T_precision), (-1, 2, self.log_rise_precision)]:
            gap = query_x[:, None, t, j] - memory_x[:, :, t, j]
            dist = dist + precision.exp().clamp_max(300) * gap.square()
        c = code[:, None].expand(-1, keys.size(1), -1)
        shift = self.value(torch.cat((delta, c), -1)) - self.value(torch.cat((delta * 0, c), -1))
        return (-dist).softmax(1), shift
