import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from demo import synthetic
from evaluate import evaluate
from hart import Bank, load_model


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        t, y = synthetic(count=4)
        cls.bank = Bank(load_model(), t[:3], y[:3])
        cls.t, cls.y = t[3], y[3]

    def test_streaming(self):
        run = self.bank.start(self.t[:60], self.y[:60])
        predicted = run.forecast(self.t[60:540])
        changed = self.t[60:540].copy()
        changed[40:] += 2
        np.testing.assert_allclose(run.forecast(changed)[:40], predicted[:40], atol=2e-6)
        stream = [run.update(t) for t in self.t[60:540]]
        np.testing.assert_allclose(stream, predicted, atol=2e-6)
        self.assertGreater(np.ptp(stream), 1e-6)
        self.assertAlmostEqual(float(run.weights.sum()), 1, places=5)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            self.bank.start(self.t[:59], self.y[:59])
        run = self.bank.start(self.t[:60], self.y[:60])
        with self.assertRaises(ValueError):
            run.update(float("nan"))
        self.assertEqual(len(run.t), 60)


class Pipeline(unittest.TestCase):
    def test_one_update_per_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t, y = synthetic(count=6)
            for i, split in enumerate(["train", "train", "train", "train", "val", "test"]):
                folder = root / split / "unit"
                folder.mkdir(parents=True, exist_ok=True)
                np.savetxt(folder / f"{i}.csv", np.column_stack((t[i], y[i])),
                           delimiter=",", header="temperature_C,rate_dph", comments="")
            output = root / "run"
            subprocess.run([sys.executable, "train.py", "--data", str(root), "--out", str(output),
                            "--batch-size", "2", "--steps", "1", "--pretrain-steps", "1"],
                           check=True, cwd=Path(__file__).resolve().parents[1])
            model = load_model(output / "hart.safetensors")
            result = evaluate(model, root)
            self.assertTrue(np.isfinite(result["unit"]).all())


if __name__ == "__main__":
    unittest.main()
