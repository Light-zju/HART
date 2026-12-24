"""Run a synthetic example or replay local CSV records."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from hart import Bank, load_model
from hart.data import read_csv
from hart.online import DEFAULT_WEIGHTS


def synthetic(seed=17, count=5):
    """Deterministic artificial signals for an API check. No files required."""
    rng = np.random.default_rng(seed)
    time = np.arange(720)[None, :] / 6
    start = np.linspace(15, 29, count)[:, None]
    tau = rng.uniform(14, 22, (count, 1))
    t = start + 7 * (1 - np.exp(-time / tau))
    y = 0.3 + 0.013 * np.exp(-time / (tau * 1.7)) + rng.normal(0, .004, t.shape)
    return t, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, help="Directory of 120-minute calibration CSVs")
    parser.add_argument("--query", type=Path, help="New startup CSV (61 to 720 rows)")
    parser.add_argument("--output", type=Path, help="New file for corrections")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.bank is None and args.query is None:
        t, y = synthetic(count=4)
        bt, by, qt, qy = t[:3], y[:3], t[3], y[3]
        print("Synthetic input for an API demonstration")
    elif args.bank and args.query:
        files = sorted(args.bank.glob("*.csv"))
        if len(files) < 3 or args.query.resolve() in [f.resolve() for f in files]:
            parser.error("Use at least three calibration CSVs and a separate query")
        bt, by = map(np.stack, zip(*(read_csv(f) for f in files)))
        qt, qy = read_csv(args.query)
    else:
        parser.error("Provide both --bank and --query, or neither")
    if not 61 <= len(qt) <= 720:
        parser.error("Expected 61 to 720 samples per query")
    model = load_model(args.weights, args.device)
    run = Bank(model, bt, by).start(qt[:60], qy[:60])
    rows = []
    for i in range(60, len(qt)):
        drift = run.update(qt[i])
        rows.append(((i + 1) * 10, drift, qy[i] - drift))
    print("end_s   drift_dph   corrected_dph")
    for end, drift, corrected in rows[:5]:
        print(f"{end:5}   {drift: .7f}   {corrected: .7f}")
    print(f"{len(rows)} updates through {rows[-1][0]} s")
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["end_s", "drift_dph", "corrected_dph"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
