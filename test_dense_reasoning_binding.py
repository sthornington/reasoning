import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import dense_reasoning_binding_factors as factors
import dense_reasoning_binding_replay as replay
import dense_reasoning_binding_swap as inter
import dense_reasoning_game_budget as policy

test, edit, g = inter.test, inter.e, inter.g
d, f = edit.d, edit.f


class TestBinding(unittest.TestCase):
    def test_hybrid_budget_cannot_skip_incorrect_exits(self):
        cases = g.cases(g.PLAIN, g.b.FORMS[0])[:4]
        direct = [(v.move, 2, True) for v in cases[::2]]
        old = [(cases[0].move, 10, True), ("", 768, False)]
        # The first answer is wrong and the second timed out. Both must be reused.
        replies = [(cases[1].target, 7, True), ("", 768, False)]
        earned, previous = policy.plan(cases, direct, old, replies)
        self.assertEqual(len(earned), 4)
        self.assertEqual(list(previous), earned[:2])
        self.assertEqual(list(previous.values()), replies)
        self.assertEqual([key for key in earned if key not in previous], earned[2:])
        # A mixed run never borrows a follow-up it did not earn.
        earned, _ = policy.plan(cases, old, direct, replies * 2)
        self.assertEqual(len(earned), 2)

    def setUp(self):
        self.colors = tuple(frozenset((i % 8, (i + 1) % 8)) for i in range(24))

    def test_room_pair_word_holdouts(self):
        for split, size in zip(d.SPLITS, (23, 21, 15), strict=True):
            for case, keep in d.folds(self.colors, split):
                self.assertEqual(len(keep), size)
                self.assertNotIn(case, keep)
                if split != d.ROOM:
                    self.assertTrue(
                        all(self.colors[j] != self.colors[case] for j in keep)
                    )
                if split == d.WORDS:
                    self.assertTrue(
                        all(not self.colors[j] & self.colors[case] for j in keep)
                    )
        with self.assertRaises(ValueError):
            list(d.folds([frozenset([1])] * 24, d.WORDS))

    def test_two_bits_and_crossfit(self):
        room, target = d.labels(self.colors)
        goal, pos = target[:, :2].T
        order = np.tile(np.repeat([1, -1, -1, 1], 48), 2)
        self.assertTrue(np.array_equal(goal, pos * order))
        self.assertEqual(d.score(pos, goal), [192, 24, 0, 0, 24, 0])
        self.assertEqual(d.score(goal, goal), [384, 24, 24, 24, 24, 24])
        self.assertTrue(np.all(np.bincount(room) == 16))
        x = np.column_stack([goal, pos, order])
        res = d.crossfit(d.kernel(x), self.colors, d.WORDS)
        self.assertTrue(np.array_equal(np.sign(res[:, :2]), target[:, :2]))
        # The product recovers the sign even with no exit score in the inputs.
        with patch.object(d, "inventory", return_value=self.colors):
            check = f.holdouts(x[:, 1:])
        self.assertEqual(check["product"][-1], 24)
        self.assertEqual(check["direct"][-1], 0)

    def test_materialized_product_and_sign_reversal(self):
        rng = np.random.default_rng(203)
        weights = rng.normal(size=(5, f.W)) * 0.025
        x = rng.normal(size=(192, f.W))
        observed = {}
        for arm in (f.PRODUCT, f.DIRECT, f.SLOT, f.NEGATIVE):
            a, b = f.terms(weights, arm)
            gate, up = f.materialize(a, b)
            h = f.activation(x, gate, up)
            actual = (h[:, ::2] - h[:, 1::2]).reshape(len(x), 2, 4).sum(2)
            expected = (x @ a.T) * (x @ b.T) * f.FACTOR**2
            self.assertLess(
                np.linalg.norm(actual - expected) / np.linalg.norm(expected), 0.03
            )
            observed[arm] = actual
            np.testing.assert_array_equal(f.negate(f.negate(gate)), gate)
        for result in observed.values():
            np.testing.assert_array_equal(result[:, 1], observed[f.PRODUCT][:, 1])
        self.assertLess(
            np.linalg.norm(observed[f.PRODUCT][:, 0] + observed[f.NEGATIVE][:, 0]),
            0.04 * np.linalg.norm(observed[f.PRODUCT][:, 0]),
        )

    def test_output_projection_on_fixed_quantization_grid(self):
        rng = np.random.default_rng(586)
        w = rng.normal(size=(11, f.W)) * 0.02
        ix = np.array([1, 2])
        dual = np.linalg.solve(w @ w.T, w)[ix]
        step = rng.normal(size=(f.W, f.COUNT)).astype("f") * 0.0004
        codes = f.outputs(step, w, dual, ix, 0.61)
        result = (codes * step).T @ w[ix].T
        self.assertEqual(codes.dtype, np.int8)
        self.assertEqual(np.sign(result[:, 0]).tolist(), [1, -1] * 4 + [-1, 1] * 4)
        np.testing.assert_allclose(result[:, 0] + result[:, 1], 0, atol=0.002)

    def test_patch_round_trip_three_blocks(self):
        rng = np.random.default_rng(34)
        a = [rng.integers(0, 256, n, dtype=np.uint8) for n in (37, 13, 25)]
        v = [u ^ 31 for u in a]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(edit, "ROOT", Path(tmp)),
        ):
            path = Path(tmp) / "student"
            blocks = []
            with path.open("wb") as fp:
                for array in a:
                    fp.write(b"pad")
                    blocks.append([fp.tell(), len(array), edit.p.digest(array)])
                    fp.write(array)
            record = edit.store(f.PRODUCT, a, v)
            doc = {"blocks": blocks, "edits": {f.PRODUCT: record}}
            before = path.read_bytes()
            with patch.object(edit.runtime(), "verified", return_value=doc):
                edit.swap(path, f.PRODUCT, False)
                self.assertEqual(
                    path.read_bytes(), b"".join(b"pad" + u.tobytes() for u in v)
                )
                edit.swap(path, f.PRODUCT, True)
                self.assertEqual(path.read_bytes(), before)
                with self.assertRaises(ValueError):
                    edit.swap(path, f.PRODUCT, True)

    def test_counterfactual_changes_one_or_both_bits(self):
        self.assertEqual(len(inter.inventory()), 384)
        for piece in test.SETS:
            for layout, form in g.parts():
                cases = test.game(piece).cases(layout, form)
                self.assertEqual(len(cases), 48)
                self.assertTrue(all(v.target in "AB" for v in cases))
        self.assertEqual(
            len(set(test.game("colors").prompts()) & set(test.game("nouns").prompts())),
            0,
        )
        self.assertIn("Failed activation rollback", inter.source())
        self.assertIn("ffn_norm-25", edit.capture.source())

    def test_causal_statistic_sign_and_room_grouping(self):
        labels = ["A", "B"] * 96
        examples = [
            [[1, z * (1 if label == "A" else -1), 1] for z in (3, -3, -2, 2, 2, 1, 2)]
            for label in labels
        ]
        out = list(inter.summarize(examples, labels))
        self.assertEqual(out, [("signal", 5, 5, 5, 24), ("relabel", 3, 3, 3, 24)])

    def test_switch_inactive_midpoint_and_plateau(self):
        s = test.switch
        w = np.zeros((3, f.W))
        w[0, 0], w[1, 1], w[2, 2] = 1, 1, 1
        x = np.zeros((4, f.W))
        x[:, 0] = [-1, 0, 0.8, 1.5]
        x[:, 1:3] = 1
        a = s.responses(x, *s.build(*w))
        both = (a[:, ::2] - a[:, 1::2]).reshape(len(x), 2, 4).sum(2)
        response = (both[:, 0] - both[:, 1]) / f.FACTOR**2
        np.testing.assert_allclose(response, [0, 0, 0.5, 1], atol=0.04)

    def test_jobs(self):
        jobs = [
            d.job(),
            edit.capture.job(),
            *edit.jobs(),
            *replay.jobs(),
            factors.u.job(),
            *test.switch.jobs(),
            factors.job(),
            *policy.jobs(),
            *test.jobs(),
            *inter.jobs(),
        ]
        self.assertEqual(len(jobs), 74)
        self.assertEqual(len({job.marker for job in jobs}), len(jobs))
        self.assertEqual(len({job.key for job in jobs}), len(jobs))
        self.assertIn(edit.capture.DONE, jobs[2].requires)
        self.assertIn(edit.DONE, jobs[3].requires)
        self.assertIn(inter.IDS, jobs[-1].requires)
