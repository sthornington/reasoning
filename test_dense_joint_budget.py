import unittest

import dense_joint_budget_trial as study

b = study.b


class Budget(unittest.TestCase):
    def test_rank_and_cost(self):
        guided, reverse, even = [
            b.counts(k, range(26)) for k in (b.GUIDED, b.REVERSE, b.EVEN)
        ]
        for n in (guided, reverse, even):
            self.assertEqual(n[25], 33)
            self.assertEqual(sum(n), 28 * 25 + 33)
            self.assertEqual(sum(n[i] for i in b.a.ADAPTED), 15 * 28 + 33)
        self.assertEqual(guided[:2], [25, 25])
        self.assertEqual(guided[23:25], [31, 31])
        self.assertEqual(guided.count(28), 1)
        self.assertTrue(
            all(x + y == 2 * z for x, y, z in zip(guided, reverse, even, strict=True))
        )
        with self.assertRaises(ValueError):
            b.counts(b.GUIDED, [0] * 25 + [float("nan")])

    def test_last_layer(self):
        import numpy as np

        keep = [list(range(2, 30)) for i in range(25)] + [list(range(33))]
        data = {}
        for i in b.a.ADAPTED:
            rank = 32 if i == 25 else 4
            for name, value in [
                ("a", np.arange(rank * 8448).reshape(rank, 8448)),
                ("b", np.zeros((3072, rank))),
            ]:
                data[f"blk.{i}.ffn_down.weight.lora_{name}"] = value
        out = b.restrict(data, keep)
        for name, x in data.items():
            sliced = name.endswith("lora_a") and not name.startswith("blk.25.")
            self.assertTrue(np.array_equal(out[name], x[:, 512:7680] if sliced else x))
        keep[25].pop()
        with self.assertRaises(ValueError):
            b.restrict(data, keep)

    def test_reload_uses_the_same_artifact(self):
        from unittest.mock import patch

        t = study.stage()
        fake = {"files": {b.EVEN: {"adapter": "dummy"}}}
        with (
            patch.object(b.c, "load", return_value=fake),
            patch.object(b, "config", return_value={}),
            patch.object(study, "read", return_value={"digest": "old"}),
        ):
            self.assertEqual(
                t.identities(b.EVEN, study.RELOAD), t.identities(b.EVEN, b.BASE)
            )
            with self.assertRaises(ValueError):
                t.identities(b.EVEN, "bad")

    def test_isolation(self):
        t = study.stage()
        self.assertIsNot(t, study.previous)
        self.assertIs(t.a, b)
        self.assertIsNot(study.previous.a, b)
        jobs = list(study.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 10)
        for j in jobs[-3:]:
            self.assertIn(t.tool_marker(j.command[-2], study.RELOAD), j.requires)
        for j in jobs[4:7]:
            self.assertTrue(all(k.marker in j.requires for k in jobs[1:4]))
