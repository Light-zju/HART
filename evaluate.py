"""Score held-out static runs, with a separate calibration bank per device."""
import argparse
from pathlib import Path

import numpy as np
import torch

from hart import Bank, load_model
from hart.records import records
from hart.online import DEFAULT_WEIGHTS


def residuals(bank, t, y, minutes=True):
    errors = []
    for temp, rate in zip(t, y):
        run = bank.start(temp[:60], rate[:60])
        drift = run.forecast(temp[60:540])
        errors.append(rate[60:540] - drift - rate[540:720].mean())
    e = np.stack(errors)
    return e.reshape(len(e), 80, 6).mean(-1) if minutes else e


def evaluate(model, root, minutes=True):
    devices = sorted(d for d in (root / "test").iterdir() if d.is_dir())
    if not devices:
        raise ValueError("Expected test/<device> folders")
    scores = {}
    for folder in devices:
        t, y = records(root / "train" / folder.name)
        qt, qy = records(folder)
        for temp, rate in zip(qt, qy):
            if ((t == temp).all(1) & (y == rate).all(1)).any():
                raise ValueError("A test record is also present in the calibration bank")
        e = residuals(Bank(model, t, y), qt, qy, minutes)
        scores[folder.name] = (np.abs(e).mean(), np.sqrt(np.mean(e ** 2)))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--native", action="store_true", help="Score 10 s residuals")
    args = parser.parse_args()
    torch.set_num_threads(2)
    scores = evaluate(load_model(args.weights, args.device), args.data, not args.native)
    print("10 s" if args.native else "1 min", "residuals, 10^-3 deg/h")
    print("device           MAE      RMSE")
    for name, (mae, rmse) in scores.items():
        print(f"{name:<12} {1000 * mae:8.3f} {1000 * rmse:8.3f}")
    macro = np.mean(list(scores.values()), axis=0) * 1000
    print(f"macro        {macro[0]:8.3f} {macro[1]:8.3f}")


if __name__ == "__main__":
    main()
