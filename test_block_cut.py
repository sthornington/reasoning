import unittest

import numpy as np

import block_cut as b


class BlockRemoval(unittest.TestCase):
    def test_joint_moment(self):
        rng = np.random.default_rng(751)
        x = rng.normal(size=(103, 21)).astype("f4")
        w = rng.normal(size=(10, 21)).astype("f4")
        q = b.matrix(w, x.T @ x / len(x), 3)
        for plan in ([1], [0, 3], [3, 6, 4], [0, 1, 2, 3, 4, 5, 6]):
            remove = [j for i in plan for j in range(3 * i, 3 * i + 3)]
            error = np.square(x[:, remove] @ w[:, remove].T).mean()
            np.testing.assert_allclose(b.cost(q, plan), error, rtol=1e-5)
        self.assertRaises(ValueError, b.matrix, w, x.T @ x, 5)

    def test_cancellation(self):
        x = np.array([[1.0, 0.0], [0.0, 0.5], [0.0, -0.05], [-1.0, 0.0]])
        q = x @ x.T
        plans = b.rank(np.array([1.0, 0.01, 0.5, 0.2]), q, q, 2)
        self.assertEqual(plans["cut-joint"]["drop"], [0, 3])
        self.assertEqual(plans["cut-isolated"]["drop"], [2, 3])
        self.assertEqual(plans["cut-energy"]["drop"], [1, 3])
        self.assertEqual(plans["cut-joint"]["check"], 0.0)
        self.assertRaises(ValueError, b.choose, q, 4)

    def test_coordinate_descent(self):
        rng = np.random.default_rng(196710)
        for _ in range(8):
            a = rng.normal(size=(11, 7))
            q = a @ a.T
            drop = b.choose(q, 5)
            self.assertEqual(drop[-1], 10)
            for i in drop[:-1]:
                for j in set(range(11)) - set(drop):
                    other = [j if k == i else k for k in drop]
                    self.assertGreaterEqual(b.cost(q, other) + 1e-9, b.cost(q, drop))

    def test_layout(self):
        self.assertEqual(b.WIDTH, 6144)
        self.assertEqual(3244981248 - b.SAVED, 2692905984)
        self.assertEqual(1858489248 - b.BYTES, 1572387744)
        self.assertRaises(ValueError, b.validate, [])

    def test_mask_is_physical_deletion_and_rolls_back(self):
        from types import SimpleNamespace

        import torch

        import block_response as response

        layer = SimpleNamespace(
            mlp=SimpleNamespace(down_proj=torch.nn.Linear(11, 4, bias=False))
        )
        engine = SimpleNamespace(
            model=SimpleNamespace(model=SimpleNamespace(layers=[layer]))
        )
        m = layer.mlp.down_proj
        x = torch.arange(33).reshape(3, 11).float()
        keep = torch.tensor([0, 2, 4, 7, 9])
        before = m(x)
        after = torch.nn.functional.linear(x[:, keep], m.weight[:, keep])
        with response.mask(engine, [keep], [0]):
            self.assertTrue(torch.equal(m(x), after))
        self.assertTrue(torch.equal(m(x), before))
        with self.assertRaises(IndexError), response.mask(engine, [keep], [0, 1]):
            self.fail()
        self.assertTrue(torch.equal(m(x), before))
        self.assertFalse(m._forward_hooks)

    def test_new_inputs(self):
        import block_response as response
        import block_trial as t
        import live_reserve as live

        panels = response.questions()
        prompts = {q.prompt for panel in panels.values() for q in panel}
        self.assertEqual(len(prompts), 72)
        self.assertFalse(prompts.intersection(q.prompt for q in t.r.items()))
        policies = list(live.trials((k, "reserve") for k in b.KEYS))
        for key, job in zip(b.KEYS, policies, strict=True):
            self.assertIn(b.DONE, job.requires)
            self.assertEqual(live.portable_format(key), key)
            self.assertEqual(t.e.rev.student_file(key), b.path(key))

    def test_cpu_concurrency_study(self):
        from unittest.mock import patch

        import block_cpu as single

        self.assertEqual(len(single.questions()), 24)
        self.assertEqual(len({i // 18 for i in single.INDICES}), 4)
        self.assertNotEqual(single.job().marker, single.gpu_job().marker)
        for k in single.t.FILES:
            self.assertIn(single.t.r.marker(k, "direct"), single.gpu_job().requires)
        with (
            patch.object(single.e.rev, "fingerprint", return_value="test"),
            patch.object(single.e, "checksum", return_value="server"),
        ):
            a = single.setup(single.t.h.LEAD)
            b = single.setup(single.t.h.LEAD, True)
            self.assertEqual(a.pop("threads"), 3)
            self.assertIsNone(b.pop("threads"))
            self.assertEqual(a, b)

    def test_coordinate_ancestry(self):
        import block_response as s

        plans = [{"cut-energy": {"drop": list(range(b.KEEP, b.COUNT))}}]
        (ids,) = s.coordinates(plans, "cut-energy", "cpu")
        self.assertEqual(ids.tolist(), list(range(b.WIDTH)))

    def test_pair_rebuilds_both_orderings(self):
        import block_pair as p

        def records(value):
            return [
                {
                    key: {
                        "drop": list(range(b.KEEP, b.COUNT)),
                        "fit": value,
                        "check": 0.01,
                    }
                    for key in b.KEYS
                }
                for _ in range(b.f.N)
            ]

        choice = range(1, 20)
        left, right = records(0.10), records(0.12)
        data = p.merge(left, right, choice)
        for i in range(b.f.N):
            self.assertEqual(data["energy"][i], left[i] if i in choice else right[i])
            self.assertEqual(data["plain"][i], right[i] if i in choice else left[i])
        self.assertRaises(ValueError, p.merge, left, right, range(7))

    def test_two_additional_width_controls(self):
        import block_trial as t
        import live_reserve as live
        import paired_files as more

        self.assertEqual(set(more.ORDERS.values()), {"energy", "plain"})
        self.assertEqual(more.job().marker, b.EXTRA_DONE)
        self.assertTrue(set(t.FILES).isdisjoint(more.ORDERS))
        jobs = list(t.jobs()) + list(live.trials((k, "reserve") for k in more.ORDERS))
        for k in more.ORDERS:
            self.assertEqual(live.portable_format(k), k)
            self.assertEqual(t.e.rev.student_file(k), b.path(k))
            ready = [j for j in jobs if k in j.key]
            self.assertEqual(len(ready), 5)
            self.assertTrue(all(b.EXTRA_DONE in j.requires for j in ready))
