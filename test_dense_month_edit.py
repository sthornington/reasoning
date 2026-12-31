"""The compact replay must use identical edited output factors."""

import unittest
from importlib.util import find_spec

import dense_month_trial as trial
from test_dense_month_map import dataset

e = trial.edit


class Replay(unittest.TestCase):
    def test_physical_scoring(self):
        qs = dataset()[-384:]
        rows = [[f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 6, True] for q in qs]
        self.assertEqual(list(map(len, trial.summarize(qs, rows))), [384, 384, 192, 48])
        rows[0][0] = ""
        self.assertEqual(list(map(len, trial.summarize(qs, rows))), [383, 383, 191, 47])
        data = {
            "buffers": dict.fromkeys(("model", "adapter", "KV", "compute"), 2.0),
            "runs": {
                k: {"seconds": 2, "tokens": 6 * 384, "rows": rows}
                for k in trial.e.ORDERS
            },
        }
        with self.assertRaises(ValueError):
            trial.validate(qs, data, rows[:-1])
        trial.validate(qs, data, rows)

    def test_weights(self):
        raw = bytes(e.BYTES + 4)
        changed = raw[:4] + b"\x00\x3c" + raw[6:]
        self.assertEqual(e.effect(raw, changed, [4]), [1, 1])
        with self.assertRaises(ValueError):
            e.effect(raw, b"x" + changed[1:], [4])
        jobs = list(trial.jobs())
        self.assertEqual(len(jobs), 11)
        self.assertEqual([len(work.requires) for work in jobs[-2:]], [6, 7])

    @unittest.skipUnless(find_spec("numpy"), "CPU study image supplies NumPy")
    def test_fit(self):
        import numpy as np

        rng = np.random.default_rng(221)
        choices = {"month": 2, "order": 2}
        cases = dataset()
        groups = [(cases[j : j + 48], None) for j in range(0, 384, 48)]
        raw = [{"coordinates": rng.normal(size=(48, 16, 4))} for _ in groups]
        updates = e.learn(groups, raw, choices)
        self.assertEqual(set(updates), {2})
        x = rng.normal(size=(384, 4))
        b = rng.normal(size=(3072, 4)).astype("<f2")
        theta = rng.normal(size=(4, 4))
        fit = e.ridge(x, x @ theta)
        self.assertLess(np.linalg.norm(fit - theta), 0.02 * np.linalg.norm(theta))
        data = e.patch(b.tobytes(), updates[2])
        delta = {
            k: np.frombuffer(v, dtype="<f2").astype(float).reshape(-1, 4) - b
            for k, v in data.items()
        }
        self.assertLess(np.linalg.norm(delta[e.DIRECT] + delta[e.REVERSE]), 0.05)
        self.assertAlmostEqual(
            np.linalg.norm(delta[e.DIRECT]),
            np.linalg.norm(delta[e.SHUFFLED]),
            delta=0.05,
        )
        self.assertTrue(
            np.allclose(
                (b + delta[e.DIRECT]) @ x.T, b @ (x + x @ updates[2][0]).T, atol=0.018
            )
        )
        with self.assertRaises(ValueError):
            e.ridge(np.zeros_like(x), x)
