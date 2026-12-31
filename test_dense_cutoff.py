import unittest
from io import BytesIO

import dense_cutoff_direction as direction
import dense_cutoff_report as r

fresh, trial, rank = r.fresh, r.trial, r.rank


class Cutoff(unittest.TestCase):
    def test_actual_digit_projection(self):
        import numpy as np

        a = np.zeros((10, 128))
        a[2, 1] = 2
        a[5, 1] = 5
        states = np.ones((2, 128))
        states[1, 1] = 3
        want, cut = np.array([5, 2]), np.array([2, 5])
        self.assertEqual(direction.contribution(states, want, cut, a), [3, -9])
        with self.assertRaises(ValueError):
            direction.contribution(states, want, want, a)

    def test_match_sign_excludes_ties(self):
        vals = {
            key: {
                i: (0, 0, 0, value) for i, value in zip((0, 1, 24), scores, strict=True)
            }
            for key, scores in (
                ("unchanged", (0, 0, 0)),
                ("zero", (-3, 0, 3)),
                ("double", (2, 0, 1)),
            )
        }
        result = direction.compare([4, 0, -2], vals, [0, 1, 24])
        self.assertEqual(result, [1, 1, 1, 1, 2, 1, 1])

    def test_rank_sign_and_layer(self):
        grid = [[0.5] * 32 for _ in range(26)]
        grid[7][1] = grid[7][3] = 5.0
        grid[7][2] = -0.1
        grid[11][6] = -10.0
        grid[11][7] = 0.0
        self.assertEqual(rank.choose(grid), [[7, 1, 5.0], [7, 2, -0.1], [11, 6, -10.0]])
        grid[9][5] = float("nan")
        with self.assertRaises(ValueError):
            rank.choose(grid)

    def test_orientation(self):
        import numpy as np

        data = np.zeros((2, 4096))
        projection = np.zeros((10, 4096))
        projection[5, 129] = 2.0
        projection[4, 129] = -3.0
        data[:, 129] = [5, 1]
        data[:, 128] = [3, 8]
        a, b = np.array([5, 4]), np.array([4, 5])
        self.assertEqual(rank.scores(data, projection, a, b), [0, 10] + [0] * 30)
        self.assertEqual(rank.scores(data + 5, projection, b, a), [0, -10] + [0] * 30)
        with self.assertRaises(ValueError):
            rank.scores(data, projection, a, a)

    def test_new_controls(self):
        rows = list(fresh.blocks())
        self.assertEqual(len({q["user"] for j, k, q in rows}), 192)
        for i, (j, k, q) in enumerate(rows):
            self.assertEqual(j, i // 12)
            self.assertEqual(
                k, ["same", "conflict", "equal"][int(i % 12 >= 8) + int(i % 12 >= 10)]
            )
            self.assertEqual(q["step"], q["left" if q["early"] else "right"])
            self.assertIn("2018-", q["user"])
            self.assertEqual("reported maximum depth" in q["user"], j >= 8)
            self.assertEqual(
                q["gold"] == "YES", (" over " in q["user"]) == (q["step"] > 0)
            )
            self.assertEqual(q["value"] == rows[i ^ 1][2]["value"], k == "equal")
            self.assertEqual(q["gold"] == rows[i ^ 1][2]["gold"], k != "conflict")
            if k == "same":
                flip = j * 12 + ((i % 12) ^ 2)
                self.assertEqual(q["value"], rows[flip][2]["value"])
                self.assertEqual(q["gold"], rows[flip][2]["gold"])
                self.assertNotEqual(q["step"], rows[flip][2]["step"])

    def test_patch_offsets(self):
        fmt = r.native.FMT
        bank, out = BytesIO(), BytesIO()
        for i in range(12):
            for off, val in [(0, i), (trial.tap.WIDTH - trial.tap.Q, i + 20)]:
                start = 4 * ((i * 26 + 2) * trial.tap.WIDTH + off + trial.tap.D * 5)
                bank.seek(start)
                bank.write(fmt.pack(*([val] * 128)))
        trial.patches(
            bank, out, [(0, label) for label in ["same"] * 8 + ["conflict"] * 4], 2, 5
        )
        scalars = [v[0] for v in fmt.iter_unpack(out.getvalue())]
        self.assertEqual(scalars[:4], [4, -4, 0, 40])
        self.assertEqual(scalars[32:36], [10, 6, 0, 56])

    def test_signed_prediction(self):
        mid = [(1, 0, 1, 0), (0, 0, 1, 0)]
        high = [(1, 0, 1, 1)] * 2
        low = [(0, 0, 1, -1)] * 2
        target = {"unchanged": mid, "zero": high, "double": low}
        ref = {"zero": mid}
        ids = [0, 1]
        self.assertTrue(r.decision(target, ref, ids, "positive"))
        self.assertFalse(r.decision(target, ref, ids, "negative"))
        self.assertFalse(r.decision(target, target, ids, "positive"))
        target.update(zero=low, double=high)
        self.assertTrue(r.decision(target, ref, ids, "negative"))
        target.update(zero=mid)
        self.assertFalse(r.decision(target, ref, ids, "negative"))

    def test_isolation(self):
        self.assertNotEqual(
            fresh.tap.marker(fresh.PEAK), fresh.original.marker(fresh.PEAK)
        )
        self.assertEqual(len({x.marker for x in (*fresh.jobs(), *trial.jobs())}), 11)
        for arm in fresh.ARMS:
            self.assertTrue(fresh.marker(arm).is_relative_to(fresh.data.ROOT))
            study, _ = fresh.stage(arm)
            self.assertIs(study.tap, fresh.tap)
            self.assertIs(study.data, fresh.data)
        self.assertIs(trial.tap, fresh.original)
