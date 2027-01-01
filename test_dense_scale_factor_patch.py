"""Mechanical and end-point tests for crossed-component interventions."""

from itertools import pairwise, product
from types import SimpleNamespace
from unittest import TestCase

import dense_scale_factor_patch_report as r

p = r.trial
native = p.native


def questions():
    return [
        SimpleNamespace(
            code="ba",
            group=0,
            side=i,
            direction=j,
            answer="B" if i == j else "A",
            uid=2 * i + j,
        )
        for i, j in product(range(2), repeat=2)
    ]


class PatchTest(TestCase):
    def test_inverse_and_components(self):
        import numpy as np

        rng = np.random.default_rng(914)
        src = rng.normal(size=(4, 17)).astype("f").tolist()
        donor = rng.normal(size=(4, 17)).astype("f").tolist()
        swapped = np.asarray(list(p.corrections(src, donor)))
        self.assertEqual(swapped.shape, (4, 7, 17))
        np.testing.assert_array_equal(swapped[:, 0], src)
        np.testing.assert_array_equal(swapped[:, 6], donor)
        np.testing.assert_allclose(
            swapped[:, 5] + swapped[:, 4], 2 * np.array(src), atol=1e-12
        )
        for k in range(4):
            want = p.a.components([src])
            want[:, k] = p.a.components([donor])[:, k]
            np.testing.assert_allclose(
                p.a.components([swapped[:, k + 1]]), want, atol=1e-12
            )
        self.assertRaises(ValueError, list, p.corrections(src[:3], donor))

    def test_order(self):
        qs = questions()
        self.assertEqual(p.groups(qs[::-1]), [[3, 2, 1, 0]])
        self.assertRaises(ValueError, p.groups, qs + qs)
        self.assertRaises(ValueError, p.groups, qs[:-1])
        qs[0].answer = "A"
        self.assertRaises(ValueError, p.groups, qs)

    def test_choices(self):
        qs = questions()
        rows = []
        for i in range(4):
            target = int(i in (0, 3))
            logit = [0.0] * 8
            logit[target] = 2
            logit[4] = 3
            # The right BA symbol beats its alternate but loses to YES.
            z = [*logit, p.tr.c.trace.x.TARGETS[target], 2, p.tr.c.trace.x.TARGETS[4]]
            rows.append([z] * len(native.ARMS))
        binary, vocab, out, pos, avg = r.evaluate(qs, rows, "before")
        self.assertEqual(tuple(map(len, binary)), (4, 2, 1))
        self.assertEqual(tuple(map(len, vocab)), (0, 0, 0))
        self.assertEqual((out, pos, avg), (4, 1, 2))
        rows[0][0][1] = 0
        self.assertEqual(tuple(map(len, r.evaluate(qs, rows, "before")[0])), (3, 1, 0))

    def test_checks(self):
        before = [2, 0, 0, 0, 0, 0, 0, 0, 1349, 2]
        z = p.REC.pack(*before, 1349)
        n = len(native.ARMS)
        valid = z * n
        self.assertEqual(len(p.decode(valid * 2, [before], [0])), 1)
        self.assertRaises(ValueError, p.decode, valid, [before], [0])
        self.assertRaises(ValueError, p.decode, valid, [before[::-1]], [])
        bad = p.REC.pack(*before, 1398)
        for i in [0, 1, 2, 5, 8]:
            packet = z * i + bad + z * (n - i - 1)
            self.assertRaises(ValueError, p.decode, packet, [before], [])
        self.assertRaises(ValueError, p.decode, valid + packet, [before], [0])

    def test_all_criteria(self):
        hit = {k: [{1, 2}, {1}, set()] for k in r.ARMS}
        hit["all"] = [{1, 2}, {1}, {1, 2}]
        hit["product"] = [{1, 2}, {1}, {1}]
        self.assertTrue(r.passed(hit))
        for key in ("inverse", "mean", "premise", "instruction", "before"):
            self.assertFalse(r.passed(hit | {key: hit["product"]}))
        for idx in [0, 1, 2]:
            row = list(hit["product"])
            row[idx] = set()
            self.assertFalse(r.passed(hit | {"product": row}))

    def test_build_and_deps(self):
        code = native.source()
        self.assertEqual(code.count("ggml_backend_tensor_set("), 1)
        self.assertIn("if(s==45)", code)
        self.assertIn("state.writes == int(k>0 && k<8)", code)
        jobs = list(p.jobs())
        self.assertEqual(len(jobs), 7)
        for x, y in pairwise(jobs):
            self.assertIn(x.marker, y.requires)
            self.assertIn(p.a.READY, y.requires)
            self.assertIn(".local/gpu.lock", y.command)


class SpecificityTest(TestCase):
    def test_foreign(self):
        import dense_scale_factor_specificity as s

        qs = []
        for kind, g in product(("items", "flips"), range(3)):
            for q in questions():
                q.kind = kind
                q.group = f"{kind}-{g}"
                qs.append(q)
        by = p.groups(qs)
        self.assertEqual(s.unrelated(qs, by), {0: 3, 1: 4, 2: 5, 3: 0, 4: 1, 5: 2})
        self.assertRaises(ValueError, s.unrelated, qs, by[1:])

    def test_composition(self):
        import dense_scale_factor_specificity as s

        x = [[1, 1], [1, 1], [1, 1], [5, 1]]
        y = [[0, 1], [0, 1], [0, 1], [0, 13]]
        rows = list(s.variants(x, y, (2, 1), (0, 1)))
        for slot, target in enumerate(
            [(1, 0), (0, 3), (3, 1), (1, 1), (2, 0), (0, 0), (3, 0)]
        ):
            self.assertEqual(s.interaction([v[slot] for v in rows]), target)
        other = list(s.variants(x[2:] + x[:2], y[2:] + y[:2], (2, 1), (0, 1)))
        self.assertEqual([v[4:] for v in rows], [v[4:] for v in other[2:] + other[:2]])

    def test_conditions(self):
        import dense_scale_factor_specificity_report as s

        counts = {
            "copy": (20, 6, 3),
            "foreign": (21, 5, 2),
            "average": (18, 4, 2),
            "double": (18, 5, 0),
            "before": (17, 4, 0),
            "erase": (17, 2, 0),
        }
        self.assertEqual(s.verdict(counts), [True, True])
        counts["foreign"] = (18, 4, 3)
        counts["erase"] = (16, 4, 1)
        self.assertEqual(s.verdict(counts), [False, False])
