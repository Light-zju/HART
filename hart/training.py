"""Episodic learning on historical records. Indices address the training split only."""
import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import functions, thermal

ORIGINS = np.array([0, 6, 12, 18, 30, 60, 120, 180, 300, 420, 540, 600, 660])
STAGES = [(3, 0), (90, 0), (30, 8), (30, 24)]  # anchor sigma in samples, prior


def repeat(x, count):
    return x.repeat_interleave(count, dim=0)


def retrieve(model, code, mx, my, x, y):
    batch, count, length = mx.shape[:3]
    keys = model.encode(mx.flatten(0, 1), my.flatten(0, 1), repeat(code, count))
    weights, shifts = model.retrieve(code, keys.view(batch, count, -1), mx, x, y)
    w = weights.unsqueeze(-1)
    return w, shifts, (w * shifts).sum(1)


def contrastive(codes, labels):
    v = F.normalize(codes.flatten(0, 1), dim=-1)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(v), dtype=torch.bool, device=v.device)
    log_prob = ((v @ v.T / .2).masked_fill(eye, -1e4)).log_softmax(1)
    pos = same & ~eye
    return -((log_prob * pos).sum(1) / pos.sum(1).clamp_min(1)).mean()


def noise_scale(gyro):
    return (gyro.diff().std(-1, unbiased=False) / math.sqrt(2)).clamp_min(.1)


def shifted_functions(data):
    h = data.h.cpu().numpy()
    return torch.stack([data.tensor(functions(thermal(data.t[:, o:]), h[:, o:]))
                        for o in ORIGINS], 1)


def shifted_memory(model, data, ff, ctx, length):
    batch, k = ctx.shape
    origins = ORIGINS[ORIGINS <= 720 - length]
    ids = np.repeat(ctx, len(origins), axis=1)
    offset = np.tile(origins, k)
    pos = offset[:, None] + np.arange(length)
    t = data.t[ids[..., None], pos]
    mx = data.tensor(thermal(t.reshape(-1, length))).reshape(batch, -1, length, 8)
    my, mh = data.y[ids[..., None], pos], data.h[ids[..., None], pos]
    features = ff[ctx, :len(origins)].reshape(-1, 180, 11)
    z = model.function(features)[:, 16:]
    return mx, my, mh, z


def transport(model, code, memory, x, y):
    mx, my, mh, z = memory
    k = mx.size(1)
    w, shift, delta = retrieve(model, code, mx, my, x, y)
    codes = repeat(code, k)
    historical = model.operator(mx.flatten(0, 1), codes, z, pretrain=True).reshape_as(mh)
    current = model.operator(repeat(x, k), codes, z + shift.flatten(0, 1), pretrain=True)
    return (w * (mh + current.reshape_as(mh) - historical)).sum(1), historical, delta


def pretrain_loss(model, data, ff, rng, batch):
    q, ctx = data.sample(batch, rng, extremes=True)
    n = int(rng.choice([60, 120, 180, 360, 540], p=[.5, .2, .15, .1, .05]))
    start = rng.choice(ORIGINS[ORIGINS <= 720 - n], batch)
    start[rng.random(batch) < .7] = 0
    pos = start[:, None] + np.arange(n)
    rows = q[:, None]
    x = data.tensor(thermal(data.t[rows, pos]))
    clean = data.y[rows, pos]
    y = data.perturb(q, clean, rng, pretrain=True)
    target = data.tensor(data.raw[rows, pos]) + (y - clean)
    states = model.function(data.ff[ctx.flatten()]).reshape(batch, 2, 32)
    codes = states[:, :, :16].tanh()
    code = codes.mean(1)
    memory = shifted_memory(model, data, ff, ctx, n)
    pred, recon, delta = transport(model, code, memory, x, y)
    cal = model.operator(data.x[ctx.flatten()], repeat(code, 2),
                         states[:, :, 16:].reshape(-1, 16), pretrain=True).reshape(batch, 2, -1)
    sigma = noise_scale(clean)[:, None] * .315
    sigma_c = noise_scale(data.y[ctx])
    loss = F.smooth_l1_loss(pred / sigma, data.h[rows, pos] / sigma, beta=.15)
    half = (pred - target)[:, n // 2:].mean(1) / noise_scale(y)
    loss += 3 * F.smooth_l1_loss(half, torch.zeros_like(half), beta=.15)
    s = sigma_c[..., None] * .315
    loss += .3 * F.smooth_l1_loss(cal / s, data.h[ctx] / s, beta=.15)
    loss += .1 * (cal[:, :, 540:].mean(-1) * math.sqrt(180) / sigma_c).square().mean()
    loss += .3 * F.smooth_l1_loss(recon, memory[2], beta=.15)
    loss += (codes - code[:, None]).square().mean() + .001 * delta.square().mean()
    labels = torch.as_tensor(data.ids[ctx].ravel(), device=data.device)
    return loss + .05 * contrastive(codes, labels)


@torch.no_grad()
def pretrain_score(model, data, ff):
    model.eval()
    scores, fallback = [], []
    for j, (t, y) in data.valid.items():
        group = data.groups[j]
        code = model.function(data.ff[group])[:, :16].tanh().mean(0, keepdim=True)
        errors = []
        for n in (60, 120, 180):
            memory = shifted_memory(model, data, ff, group[None], n)
            values = []
            for temp, rate in zip(t, y):
                x = data.tensor(thermal(temp[None, :n]))
                g = data.tensor(rate[None, :n] / data.scales[j])
                pred = transport(model, code, memory, x, g)[0][0].cpu().numpy()
                corrected = rate[:n] - pred * data.scales[j]
                values.append(abs(corrected[n // 2:].mean() - rate[540:].mean()))
            errors.append(values)
        lo, hi = np.min(data.t[group, 0]), np.max(data.t[group, 0])
        fallback.append(np.mean(errors))
        for a, b in ((lo, 18), (18, 24), (24, hi + 1e-6)):
            mask = (t[:, 0] >= a) & (t[:, 0] < b)
            if mask.any():
                scores.append(np.mean(np.asarray(errors)[:, mask]))
    # Small external datasets may have no observations in the selection bins.
    return float(np.mean(scores or fallback))


def online_loss(model, data, rng, batch, stage, anchor, teacher):
    q, ctx = data.sample(batch, rng, balanced=stage < 2)
    gyro = data.perturb(q, data.y[q, :60], rng)
    if stage == 0:
        blocks = rng.integers(10, 120, (batch, 4))
    else:
        blocks = np.column_stack([rng.integers(a, b, (batch, count))
                                  for a, b, count in [(0, 10, 2), (10, 90, 4), (90, 120, 1)]])
    ends = torch.as_tensor((blocks[..., None] * 6 + np.arange(6)).reshape(batch, -1),
                           device=data.device)
    k = ctx.shape[1]
    encoded = model.function(data.ff[ctx.flatten()]).view(batch, k, 32)
    code, z = encoded[:, :, :16].tanh().mean(1), encoded[:, :, 16:]
    w, shift, delta = retrieve(model, code, data.x[ctx, :60], data.y[ctx, :60],
                               data.x[q, :60], gyro)
    codes, grid = repeat(code, k), repeat(ends, k)
    current = model.operator(repeat(data.x[q], k), codes, (z + shift).flatten(0, 1), grid)
    hist = model.operator(data.x[ctx.flatten()], codes, z.flatten(0, 1), grid)
    h = anchor[ctx.flatten()[:, None], grid]
    adjusted = current + (h - hist) * (k / (k + STAGES[stage][1]))
    pred = (w * adjusted.reshape(batch, k, -1)).sum(1)
    target = data.h[q[:, None], ends]
    loss = F.smooth_l1_loss(pred, target, beta=.2)
    loss += F.smooth_l1_loss(pred.view(-1, 6).mean(1), target.reshape(-1, 6).mean(1), beta=.1)
    loss += (.2 if stage < 2 else 1.) * F.smooth_l1_loss(hist, h, beta=.2)
    loss += .001 * delta.square().mean()
    if teacher is not None:
        scale = teacher.std(0, unbiased=False).clamp_min(.1)
        state = (w * (z + shift)).sum(1)
        loss += .2 * F.smooth_l1_loss(state / scale, teacher[q] / scale, beta=.5)
    return loss
