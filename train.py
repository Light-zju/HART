"""Pretrain the response model and fit its four causal continuation stages."""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from evaluate import residuals
from hart import HART, Bank, load_model
from hart.records import Dataset
from hart.training import STAGES, online_loss, pretrain_loss, pretrain_score, shifted_functions


@torch.no_grad()
def validation(model, data, stage):
    sigma, prior = STAGES[stage]
    scores = []
    for j, (t, y) in data.valid.items():
        ids = data.groups[j]
        bank = Bank(model, data.t[ids], data.y[ids].cpu().numpy() * data.scales[j],
                    smoothing=sigma, prior=prior)
        err = residuals(bank, t, y, minutes=stage > 0)
        scores.append(np.abs(err if stage else err[:, 2::6]).mean())
    return float(np.mean(scores))


def fit(model, data, args, stage):
    pre = stage < 0
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    steps = args.pretrain_steps if pre else args.steps
    lr, floor, interval = (.0005, .1, 500) if pre else (.0002, .2, 300)
    model.function.requires_grad_(stage < 2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.001)
    if pre:
        ema = copy.deepcopy(model).requires_grad_(False)
        ff = shifted_functions(data)
    else:
        anchor = data.anchor(STAGES[stage][0])
        with torch.no_grad():
            teacher = model.function(data.ff)[:, 16:] if stage >= 2 else None
    best, state = math.inf, None
    for step in range(steps):
        model.train()
        opt.zero_grad(set_to_none=True)
        if pre:
            loss = pretrain_loss(model, data, ff, rng, 2 * args.batch_size)
        else:
            loss = online_loss(model, data, rng, args.batch_size, stage, anchor, teacher)
        loss.backward()
        if not pre and step < min(300, steps // 4):
            for name, p in model.named_parameters():
                if not name.startswith("operator."):
                    p.grad = None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        for group in opt.param_groups:
            group["lr"] = lr * (floor + (1 - floor) * .5 * (1 + math.cos(math.pi * step / steps)))
        if pre:
            with torch.no_grad():
                for p, v in zip(ema.parameters(), model.parameters()):
                    p.lerp_(v, .01)
                for buf, value in zip(ema.buffers(), model.buffers()):
                    buf.copy_(value)
        if (step + 1) % interval == 0 or step + 1 == steps:
            candidate = ema if pre else model
            score = pretrain_score(candidate, data, ff) if pre else validation(model, data, stage)
            print(f"stage={stage+1} step={step+1} validation={score:.7g} deg/h", flush=True)
            if score < best:
                best = score
                state = {k: v.detach().cpu().clone().contiguous()
                         for k, v in candidate.state_dict().items()}
    if state is None:
        raise RuntimeError("No finite validation score")
    model.load_state_dict(state)
    name = "hart" if stage == 3 else f"stage{stage+1}"
    save_file(state, str(args.out / f"{name}.safetensors"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="New directory")
    p.add_argument("--init", type=Path, help="Optional initial safetensors file")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--pretrain-steps", type=int, default=4000)
    p.add_argument("--steps", type=int, default=1800, help="Updates per online stage")
    args = p.parse_args()
    if args.steps < 1 or args.pretrain_steps < 0 or args.batch_size < 2:
        p.error("Use positive steps, nonnegative pretraining steps and batch size >= 2")
    if not args.pretrain_steps and not args.init:
        p.error("Pass --init when skipping pretraining")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(args.init, args.device) if args.init else HART().to(args.device)
    data = Dataset(args.data, args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    for stage in range(-1 if args.pretrain_steps else 0, 4):
        fit(model, data, args, stage)


if __name__ == "__main__":
    main()
