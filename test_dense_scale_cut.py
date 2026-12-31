"""Regression checks for physical group removal, storage and matched readout."""

from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np

import dense_scale_cut_report as report
import dense_scale_cut_trace as t
import dense_scale_cut_trial as q

d, f = t.d, t.f


class Scaling(TestCase):
    def test_pair_accounting(self):
        yes, no = t.s.CODES["ab"]
        prompts = [
            SimpleNamespace(
                uid=i,
                group=i // 2,
                side=i % 2,
                direction=1,
                code="ab",
                kind="test",
                answer=[yes, no][i % 2],
            )
            for i in range(8)
        ]
        answers = [
            (i, token, 1, i != 7, 0)
            for i, token in enumerate([yes, no, no, yes, yes, yes, yes, no])
        ]
        self.assertEqual(report.premise_pairs(prompts, answers), [1, 1, 1, 1])
        self.assertRaises(ValueError, report.premise_pairs, prompts, answers[::-1])

    def test_select(self):
        rows = np.random.default_rng(811).standard_normal((9, 7))
        g = rows @ rows.T
        picked, _ = f.select(g, 4)
        dropped = set(range(9)).difference(picked)

        def error(values):
            return np.square(rows[list(values)].sum(axis=0)).sum()

        self.assertEqual(len(dropped), 5)
        for a in picked:
            for b in dropped:
                self.assertLessEqual(error(dropped), error(dropped - {b} | {a}) + 1e-11)
        self.assertRaises(ValueError, f.select, g, 9)

    def test_fit(self):
        rng = np.random.default_rng(616)
        x = rng.normal(size=(3, 8, 5)).astype("f")
        lost = rng.normal(size=(8, 5)).astype("f")
        full = x.sum(axis=0) + lost
        views = [(np.arange(8), None), (np.arange(4), np.arange(4, 8))]
        result = f.solve(x, lost, views, full)
        for i in range(5):
            a = x[:, :, i].T.astype(float)
            b = lost[:, i].astype(float)
            n = np.linalg.norm(full.astype(float))
            m = np.linalg.norm((full[:4] - full[4:]).astype(float))
            design = np.vstack([a / n, (a[:4] - a[4:]) / m])
            y = np.r_[b / n, (b[:4] - b[4:]) / m]
            penalty = np.sum(design**2) * f.LAMBDA / 3
            target = np.linalg.lstsq(
                np.vstack([design, np.sqrt(penalty) * np.eye(3)]),
                np.r_[y, np.zeros(3)],
                rcond=None,
            )[0]
            np.testing.assert_allclose(
                result[i], target.clip(-f.BOUND, f.BOUND), atol=1e-6
            )

    def test_scale(self):
        a = np.array([0.0, -1.0, 0.09375], dtype="<f2")
        b = f.corrected(a, np.array([0.3, -0.111, 0.4]))
        self.assertEqual(b.dtype, np.float16)
        np.testing.assert_array_equal(f.corrected(a, f.effective(a, b)), b)
        self.assertRaises(ValueError, f.corrected, a, np.array([1.0, 1.0, np.inf]))

    def test_splits(self):
        with mock.patch.object(
            f, "states", side_effect=lambda z, k, a, b: np.arange(a, b)[:, None]
        ):
            fit = f.samples(3, False)
            held = f.samples(3, True)
        self.assertEqual((len(fit), len(held)), (672, 768))
        self.assertEqual((held[0, 0], held[384, 0]), (288, 384))
        self.assertEqual((fit[287, 0], fit[-1, 0]), (287, 383))

    def test_adapter(self):
        x = np.arange(4 * d.HIDDEN).reshape(4, -1)
        layers = {f"blk.{i}.ffn_down.weight.lora_a": x for i in [*range(14), 23]}
        mask = [{"keep": list(range(1, f.KEEP + 1))}] * 23
        out = d.restrict(layers, mask)
        for i, k in enumerate(layers):
            np.testing.assert_array_equal(out[k], x[:, 256:5120] if i < 14 else x)
        self.assertEqual(d.PARAMETERS, 2278835968)
        self.assertEqual(d.WIDTHS, [4864] * 23 + [8448] * 3)
        self.assertEqual(d.DROPPED, 322)

    def test_immutable_codes(self):
        keep = list(range(f.KEEP))
        raw = np.zeros((2, f.GROUPS, f.SIZE), dtype="u1")
        raw[:, :, 109] = 60

        def tensor(data, n):
            return SimpleNamespace(
                name="blk.5.ffn_down.weight",
                data=data,
                n_bytes=data.nbytes,
                shape=(n * f.BLOCK, 2),
                tensor_type=SimpleNamespace(name="Q3_K"),
            )

        before = tensor(raw, f.GROUPS)
        with (
            mock.patch.object(f, "W", 2),
            mock.patch.object(f, "get_delta", return_value=np.full((2, f.KEEP), 0.125)),
        ):
            after = tensor(d.subset(before, 5, keep, "fit"), f.KEEP)
            mask = {5: {"keep": keep}}
            self.assertEqual(d.audit(before, after, mask, "fit"), 2 * f.KEEP)
            after.data[0, 2, 34] = 1
            self.assertRaises(ValueError, d.audit, before, after, mask, "fit")

    def test_signs(self):
        case = SimpleNamespace(direction=True, code="ba", answer=t.s.CODES["ba"][0])
        vals = [[1, -1], [1, 0]]
        self.assertEqual(
            t.sign_stats([case] * 2, vals, vals, [[0, 0]] * 2, [[0, 1]] * 2),
            [2, 1, 1, 2, 1, 1, 1, 0],
        )

    def test_schedule(self):
        items = [a for k in q.MODES for a in q.jobs(k)]
        self.assertEqual(len(items), 21)
        self.assertTrue(all(f.TEST in a.requires for a in items))
        native = list(t.jobs())
        self.assertEqual(len(native), 9)
        self.assertTrue(all(a.marker in native[-2].requires for a in native[:-2]))
        self.assertIn(native[-2].marker, native[-1].requires)
        self.assertEqual(len({a.key for a in items + native}), 30)
