import unittest
from types import SimpleNamespace

import dense_super as s
import dense_super_tap as t


class TeacherIntervention(unittest.TestCase):
    def test_schedule(self):
        req = [[7, 2, 3], [8, 3], [4, 5, 6, 1]]
        self.assertEqual(t.positions(req, req[2] + req[0] + [0, 0]), [(2, 3), (0, 6)])
        self.assertEqual(t.positions(req, req[1]), [(1, 1)])
        for seq in ([7, 2], req[1] + req[1], [8, 3, 4], []):
            with self.assertRaises(ValueError):
                t.positions(req, seq)

    def test_hook(self):
        import numpy as np
        import torch

        class Block(torch.nn.Module):
            def forward(self, h):
                return h + 1, h + 2

        model = SimpleNamespace(
            layers=[Block() for _ in range(88)], embed_tokens=torch.nn.Identity()
        )
        requests = [[11, 12], [13, 14, 15], [16, 17], [18, 19, 20]]
        flat = torch.tensor(requests[1] + requests[0] + requests[3] + requests[2])
        x = torch.arange(10).float().reshape(-1, 1).expand(-1, t.D)

        def collect():
            model.embed_tokens(flat)
            return [model.layers[i](x) for i in t.LAYERS]

        record = t.Tape(model, requests, -1, b"")
        before = collect()
        values = np.frombuffer(record.close(), dtype="<f4").reshape(4, 4, t.D)
        np.testing.assert_array_equal(values[:, 0, 0], [11, 7, 21, 17])
        vals = np.random.default_rng(376).normal(size=values.shape).astype("<f4")
        _, delta = s.patch(vals, "remove", (43, 21))
        _, inv = s.patch(vals, "add", (43, 21))
        _, control = s.patch(vals, "scramble", (43, 21))
        a, b, c = [
            np.frombuffer(u, dtype="<f4").reshape(4, -1) for u in (delta, inv, control)
        ]
        np.testing.assert_array_equal(a, -b)
        np.testing.assert_allclose(np.linalg.norm(a), np.linalg.norm(c), rtol=1e-5)
        applied = vals[:, 1] + a
        np.testing.assert_allclose(
            applied[0] + applied[3], applied[1] + applied[2], atol=1e-6
        )
        rec = t.Tape(model, requests, 43, delta)
        during = collect()
        self.assertEqual(rec.close(), b"")
        replay = collect()
        for i, (old, new) in enumerate(zip(before, replay, strict=True)):
            torch.testing.assert_close(old, new, rtol=0, atol=0)
            torch.testing.assert_close(old[1], during[i][1], rtol=0, atol=0)
        changed = during[1][0] - before[1][0]
        np.testing.assert_allclose(changed[[4, 2, 9, 7]].numpy(), a, atol=1e-6)
        self.assertEqual(changed[[0, 1, 3, 5, 6, 8]].abs().sum().item(), 0)

    def test_select(self):
        scores = {k: [1.0, -1.0] for k in s.conditions(s.p.FIT)}
        scores["44"] = [0.1, 0]
        scores["88"] = [1.9, -2]
        s.confirm(scores, s.p.FIT, 2)
        self.assertEqual(
            s.selection(
                scores, [SimpleNamespace(yes=True), SimpleNamespace(yes=False)]
            ),
            [43, 21],
        )
        scores[s.REPLAY] = [-0.1, -1]
        with self.assertRaises(ValueError):
            s.confirm(scores, s.p.FIT, 2)


class TransferTests(unittest.TestCase):
    def test_interaction_only(self):
        import numpy as np

        import dense_super_fit as f

        base = np.array([1.0, 3.0, 5.0, 7.0] * 4)
        change = np.outer([1, -2, 4, 5], [1, -1, -1, 1]).ravel()
        np.testing.assert_array_equal(f.interaction(base), np.zeros((4, 4)))
        y = f.targets(base + change, base)
        self.assertEqual(set(y), set(f.ARMS))
        np.testing.assert_allclose(y[f.CAUSE], y[f.CROSS])
        self.assertFalse(np.allclose(y[f.CAUSE], y[f.RAW]))
        np.testing.assert_allclose(np.sort(abs(y[f.CAUSE])), np.sort(abs(y[f.RANDOM])))
        for v in y.values():
            self.assertAlmostEqual(np.sqrt(np.mean(v * v)), f.SCALE)
        with self.assertRaises(ValueError):
            f.targets(base + change, base + change)
        with self.assertRaises(ValueError):
            f.interaction(base[:-1])

    def test_protection(self):
        import numpy as np

        import dense_super_fit as f

        rng = np.random.default_rng(347)
        x = rng.normal(size=(32, 108))
        g = rng.normal(size=(18, 108))
        y = f.targets(rng.normal(size=len(x)), rng.normal(size=len(x)))
        base = rng.normal(size=len(x))
        results = f.solve(x, g, base, y)
        self.assertEqual(len({v.tobytes() for v, _ in results.values()}), 4)
        for k, (v, info) in results.items():
            self.assertEqual(v.dtype, np.float16)
            self.assertLess(info["guard"], 0.01)
            self.assertLess(info["estimate_rmse"], 0.25)
            self.assertAlmostEqual(
                info["estimate_rmse"], np.sqrt(np.mean((base + x @ v - y[k]) ** 2))
            )
        with self.assertRaises(ValueError):
            f.solve(x, g, base[:-1], y)

    def test_teacher_retention(self):
        import dense_super_report as r

        group = [SimpleNamespace(yes=v > 0) for v in [1, -1, -1, 1] * 2]
        ref = [1, -1, -1, 1, 1, -1, 1, 1]
        orig = [1, 1, -1, 1, 1, -1, -1, 1]
        student = [1, -1, -1, 1, 1, 1, -1, 1]
        self.assertEqual(
            r.compare(group, student, orig, ref, list(range(8))),
            [7, 1, 1, 1, 1, 1, 1, 6, 1, 1, 0],
        )

    def test_fresh_generation_queue(self):
        import dense_cross_direct as d
        import dense_super_fit as f

        q = list(d.jobs())
        self.assertEqual([v.marker for v in q[1:]], [d.marker(k) for k in d.ORDER])
        self.assertEqual(set(f.ARMS), set(d.DISTILLED))
        for k, v in zip(d.ORDER, q[1:], strict=True):
            if k in d.DISTILLED:
                self.assertIn(f.marker(d.trial.RESET), v.requires)
                self.assertEqual(d.adapter(k), f.path(k))
                self.assertEqual(d.width(k), d.trial.SMALL)
            else:
                self.assertNotIn(f.marker(d.trial.RESET), v.requires)
        self.assertIn(d.marker(d.DISTILLED[-1]), q[-1].requires)
        self.assertIsNone(d.adapter(d.FINAL))

    def test_tool_stack(self):
        import numpy as np

        import dense_super_tools as m

        rng = np.random.default_rng(57)

        def sample(n):
            return {
                m.A: rng.normal(size=(n, m.p.D)).astype("<f2"),
                m.B: rng.normal(size=(m.p.D, n)).astype("<f2"),
            }

        old = sample(4)
        z = rng.normal(size=m.p.D)

        def apply(h):
            if not h:
                return np.zeros_like(z)
            return h[m.B].astype("d") @ (h[m.A].astype("d") @ z) * (8 / len(h[m.A]))

        for change in (sample(1), {}):
            merged = m.merge(old, change)
            np.testing.assert_allclose(
                apply(merged), apply(old) + apply(change), rtol=1e-10, atol=1e-10
            )
        with self.assertRaises(ValueError):
            m.merge(old, sample(2))

    def test_replay_variation(self):
        values = {k: [1.0, -0.1] for k in s.conditions(s.p.FIT)}
        other = {**values, s.REPLAY: [1.0, 0.2]}
        with self.assertRaises(ValueError):
            s.confirm(other, s.p.FIT, 2)
        self.assertEqual(s.drift(values[s.OPEN], other[s.REPLAY]), 1)
        self.assertEqual(s.average([values, other], s.p.FIT, 2)[s.REPLAY], [1.0, 0.05])
        with self.assertRaises(ValueError):
            s.average([values], s.p.FIT, 2)
        with self.assertRaises(ValueError):
            s.average([values, {**other, s.OPEN: [1.0, float("nan")]}], s.p.FIT, 2)

    def test_effect_must_repeat(self):
        import dense_super_report as r

        data = {k: [1, -1, -1, 1] for k in s.conditions(s.p.A)}
        data["remove"] = [0] * 4
        items = [SimpleNamespace(yes=v > 0) for v in data[s.OPEN]]

        def report(other):
            return "\n".join(r.replicates({"runs": [data, other]}, s.p.A, items))

        self.assertIn("Both repeats cleared", report(data))
        self.assertIn("repeat failed", report({**data, "scramble": [0] * 4}))
        noisy = report({**data, s.REPLAY: [-1, 1, 1, -1]})
        self.assertIn("repeat failed", noisy)
        self.assertIn("varied", noisy)
        self.assertIn("| Plain runs | 4 |", noisy)

    def test_one_axis(self):
        import dense_super_lens as l

        v = [1.0, 0.0]
        h = [[3 * x, 4 * x + 2] for x in l.SIGN]
        scores, a, b = l.quartet(h, v, 1e-5)
        self.assertEqual((a, b), (9, 25))
        self.assertEqual(len(scores), 4)
        for k, (full, parallel, other, cut) in zip(l.SIGN, scores, strict=True):
            self.assertGreater(k * full, 0)
            self.assertGreater(k * other, 0)
            self.assertEqual(parallel, 0)
            self.assertEqual(cut, 0)
        with self.assertRaises(ValueError):
            l.quartet(h[:3], v, 1.0e-5)

    def test_intervention_targets(self):
        import dense_super_report as r

        a = [3, 1, 1, 3, -2, 2, 2, -2]
        x = r.joint(a)
        self.assertEqual(x, [1, -2])
        self.assertEqual(r.similarity(x, [2, -4]), ("1.000000", "2.0000", "1.0000"))
        self.assertEqual(r.similarity(x, [-1, 2])[0], "-1.000000")
        self.assertEqual(r.similarity(x, [0, 0]), ("—", "0.0000", "1.0000"))
        for bad in (a[1:], [], a + [float("inf")] * 4):
            with self.assertRaises(ValueError):
                r.joint(bad)
        data = {
            "scores": {s.OPEN: a, "remove": [2] * len(a)},
            "pair": [87, 21],
            "runs": [{s.REPLAY: a}, {s.REPLAY: [-z for z in a]}],
        }
        effect, repeat = r.alignment(data, s.p.A)
        self.assertIn("88 | 1.000000", effect)
        self.assertIn("Ordinary repeats | -1.000000", repeat)

    def test_transfer_thresholds(self):
        import dense_super_report as r

        perfect = [1, -1, -1, 1] * 3
        items = [SimpleNamespace(yes=z > 0) for z in perfect]

        def miss(*ids):
            return [-v if j in ids else v for j, v in enumerate(perfect)]

        controls = {k: miss(0, 4, 8, 9) for k in (r.p.PLAIN, *r.f.ARMS)}
        controls[r.f.CAUSE] = miss(1, 5, 9)
        values, ok = r.matched(items, controls)
        self.assertTrue(ok)
        self.assertEqual(values[1:4], [7, 3, 2])
        tied = {**controls, r.f.CROSS: miss(0, 4, 8)}
        self.assertFalse(r.matched(items, tied)[1])
        fewer = {**controls, r.p.PLAIN: miss(0, 1, 2, 3)}
        self.assertFalse(r.matched(items, fewer)[1])
