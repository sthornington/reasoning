"""Guard the width change, control selection and real inference dependencies."""

import unittest

import dense_stream_trial as trial

pack = trial.p
plan = pack.plan


class StreamTests(unittest.TestCase):
    def test_choice_minimizes_worst_change_separately(self):
        table = [[0.2] * 8 for _ in range(12)]
        table[3][:4] = [0.01] * 4
        table[5][4:] = [0.05] * 4
        table[1][4:] = [0.01, 0.01, 0.01, 0.11]
        table[8][6] = 0.72
        result = plan.choose(table)
        self.assertEqual(
            (result[plan.ENERGY], result[plan.PAIR], result[plan.WORST]), (3, 5, 8)
        )
        self.assertNotIn(result[plan.RANDOM], (3, 5, 8))
        self.assertEqual(result, plan.choose(table))
        table[4][3] = float("nan")
        with self.assertRaises(ValueError):
            plan.choose(table)

    def test_read_uses_smaller_rms_denominator(self):
        import numpy as np

        x = np.ones((3, plan.FULL))
        g = np.arange(1, plan.FULL + 1, dtype=float)
        x[:, : plan.CUT] = 20
        eps = 1e-5
        y = plan.reads(x, g, eps, 0)
        self.assertEqual(y.shape, x.shape)
        self.assertFalse(y[:, : plan.CUT].any())
        self.assertTrue(
            np.allclose(y[:, plan.CUT :], g[None, plan.CUT :] / np.sqrt(1 + eps))
        )
        self.assertFalse(
            np.allclose(plan.reads(x, g, eps)[:, plan.CUT :], y[:, plan.CUT :])
        )
        self.assertEqual(x[0, 0], 20)

    def test_check_surviving_bits_even_at_partition_boundaries(self):
        import numpy as np

        for dtype in ("f4", "u1", "f2"):
            x = np.arange(12 * 24, dtype=dtype).reshape(12, 24)
            for axis in (0, 1):
                for j in (0, 1, 4, 11):
                    b = pack.keep(x, axis, j)
                    self.assertTrue(pack.matches(x, b, axis, j))
                    b[-1, -1] = 0
                    self.assertFalse(pack.matches(x, b, axis, j))
                    self.assertFalse(pack.matches(x, b[:-1], axis, j))
        x = np.zeros((24, 3), dtype="f4")
        b = pack.keep(x, 0, 5)
        b[0, 0] = -0.0
        self.assertFalse(pack.matches(x, b, 0, 5))

    def test_storage_and_identity(self):
        self.assertEqual(pack.PARAMS - pack.SMALL, 270415104 + 16 * plan.CUT * 4)
        self.assertEqual(pack.EXPECTED[plan.ENERGY], pack.EXPECTED[plan.PAIR])
        self.assertEqual(pack.paths(pack.RESET), pack.paths(pack.BASE))
        self.assertEqual(len({pack.paths(k) for k in pack.ARMS}), 3)
        self.assertNotEqual(pack.paths(plan.RANDOM), pack.paths(pack.BASE))
        with self.assertRaises(ValueError):
            pack.paths(plan.ENERGY)

    def test_per_skill_losses_cannot_cancel(self):
        parent = {"a": {1, 2}, "b": {3}}
        scores = {
            pack.BASE: parent,
            plan.PAIR: parent,
            plan.RANDOM: {"a": {1}, "b": {3}},
        }
        self.assertTrue(trial.compare(scores, parent, plan.RANDOM))
        scores[plan.PAIR] = {"a": {1, 2, 4, 5}, "b": set()}
        self.assertFalse(trial.compare(scores, parent, plan.RANDOM))
        with self.assertRaises(ValueError):
            trial.compare(scores, {"b": {3}}, plan.RANDOM)

    def test_every_reasoning_run_follows_its_action_test(self):
        jobs = {j.marker: j for j in trial.jobs()}
        for k in pack.ORDER:
            tools = trial.marker(k, trial.TOOLS)
            think = trial.marker(k, trial.THINK)
            self.assertIn(tools, jobs[think].requires)
            self.assertNotEqual(think, tools)
            self.assertEqual(trial.stage().marker(k, trial.TOOLS), tools)
        self.assertIn(
            trial.load.DONE, jobs[trial.marker(pack.BASE, trial.TOOLS)].requires
        )

    def test_learning_states_alone_can_hide_lost_switches(self):
        import numpy as np

        import dense_stream_reconstruct as r

        data = np.full((256, 1), 1000.0)
        data[::2] += 1
        pred = np.full((256, 1), 1000.0)
        x = r.recovered(data, pred)
        self.assertGreater(min(x[:4]), 0.999)
        self.assertEqual(x[4:], [0.0] * 4)
        self.assertEqual(r.recovered(data, data), [1] * 8)
        with self.assertRaises(ValueError):
            r.recovered(pred, data)

    def test_normalized_fit_and_negative_control(self):
        import numpy as np

        import dense_stream_reconstruct as r

        rng = np.random.default_rng(421)
        x = rng.normal(size=(512, 5))
        y = 3 * x
        a, b = r.stack(x, y, r.TRUE)
        s, t = r.stack(x, y, r.SHAM)
        self.assertTrue(np.allclose(s[:512], a[:512]))
        self.assertFalse(np.allclose(a[512:], s[512:]))
        self.assertAlmostEqual(np.sum(a * a), 8.0)
        self.assertTrue(np.allclose(b, 3 * a))
        self.assertTrue(np.allclose(t, 3 * s))
        g, h = r.stack(x, y, r.STATE)
        self.assertEqual(len(g), 512)
        prediction = r.solve(g, h, x[:5])
        self.assertTrue(np.allclose(prediction, y[:5], rtol=0.003, atol=0.001))

    def test_all_groups_and_changes_must_improve(self):
        import dense_stream_reconstruct as r

        def item():
            return {r.TRUE: [0.8] * 8, r.STATE: [0.7] * 8, r.SHAM: [0.6] * 8}

        data = {str(j): [item() for _ in range(52)] for j in r.GROUPS}
        self.assertTrue(r.summarize(data)[1])
        for row in data["4"]:
            row[r.SHAM][7] = 0.8
        self.assertFalse(r.summarize(data)[1])
        data["4"].pop()
        with self.assertRaises(ValueError):
            r.summarize(data)

    def test_fold_preserves_multiplication_order_and_precision(self):
        import numpy as np

        import dense_stream_fold as f

        rng = np.random.default_rng(771)
        x = rng.normal(size=(80, 18))
        y = x @ rng.normal(size=(18, 8))
        w = rng.normal(size=(32, 8))
        a, b = f.factors(x, y)
        l, r = f.projected(a, b, w)
        exact = f.recon.solve(x, y, x) @ w.T
        self.assertEqual(l.dtype, np.float16)
        self.assertEqual(r.dtype, np.float16)
        self.assertLess(
            np.linalg.norm(exact - (x @ l.T) @ r.T) / np.linalg.norm(exact), 0.001
        )
        with self.assertRaises(ValueError):
            f.projected(a, b, np.zeros_like(w))

    def test_fold_reads_do_not_modify_tied_table_or_first_attention(self):
        import dense_stream_fold as f

        names = [name for i in range(51) for name in f.keys(i)]
        self.assertEqual(len(set(names)), 127)
        self.assertIn("blk.0.ffn_gate.weight", names)
        self.assertNotIn("blk.0.attn_v.weight", names)
        self.assertIn("blk.25.attn_v.weight", names)
        self.assertIn("blk.25.ffn_up.weight", names)
        self.assertNotIn("token_embd.weight", names)
        self.assertEqual(f.PARAMS, 7604224)
        with self.assertRaises(ValueError):
            f.keys(51)

    def test_real_direction_needs_both_controls_and_reading(self):
        import dense_stream_fold_trial as st

        def record(n):
            return {"search": set(range(n)), "reading": {1, 4}}

        results = {
            st.BEFORE: record(12),
            st.fold.recon.TRUE: record(24),
            st.fold.recon.SHAM: record(23),
            st.fold.recon.STATE: record(20),
        }
        self.assertTrue(st.criterion(results))
        results[st.fold.recon.SHAM] = record(24)
        self.assertFalse(st.criterion(results))
        results[st.fold.recon.SHAM] = record(20)
        results[st.fold.recon.TRUE]["reading"] = {1, 5}
        self.assertFalse(st.criterion(results))

    def test_fold_dependencies_and_unedited_reference(self):
        import dense_stream_fold_trial as st

        jobs = {j.marker: j for j in st.jobs()}
        self.assertEqual(len(jobs), 22)
        for k in st.fold.LAYOUTS:
            for task in (trial.TOOLS, trial.THINK):
                self.assertEqual(st.marker(k, st.BEFORE, task), trial.marker(k, task))
                zero = st.marker(k, st.fold.ZERO, task)
                reset = st.marker(k, st.RESTORE, task)
                self.assertNotEqual(reset, zero)
                self.assertEqual(st.stage(k).marker(st.RESTORE, task), reset)
                for m in st.fold.EDITS[1:]:
                    saved = st.marker(k, m, task)
                    self.assertIn(zero, jobs[saved].requires)
                    self.assertIn(saved, jobs[reset].requires)
                    self.assertEqual(st.paths(k, m)[0], pack.paths(k)[0])
                    self.assertNotEqual(st.paths(k, m)[1], pack.paths(k)[1])
