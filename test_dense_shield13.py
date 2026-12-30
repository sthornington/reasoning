"""Check the native layer observer, fit controls and independent scoring."""

import unittest
from io import BytesIO

import dense_shield13_trial as trial

obs, m = trial.f.obs, trial.m


class Capture(unittest.TestCase):
    def test_replay_checks_input_and_scores(self):
        stats = obs.p.STAT
        data = [stats.pack(*([float(i)] * 6)) for i in range(obs.N)]
        blob = b"".join(data[j] * 2 for j in (*range(obs.N), *obs.REPEATS))
        ref = [list(stats.unpack(x)) for x in data[-obs.u.N :]]
        out = BytesIO()
        obs.split(BytesIO(blob), out, 1, ref)
        self.assertEqual(out.getvalue(), b"".join(data))
        for changed in (
            blob[:-1],
            blob + b"x",
            blob[:-1] + b"\0",
            blob[:-48] + b"x" + blob[-47:],
        ):
            with self.assertRaises(ValueError):
                obs.split(BytesIO(changed), BytesIO(), 1, ref)
        with self.assertRaisesRegex(ValueError, "observer"):
            obs.split(BytesIO(blob), BytesIO(), 1, ref[::-1])

    def test_schedule(self):
        import campaign

        jobs = [j for j in campaign.plan() if j.key.startswith("shield-")]
        self.assertEqual(len(jobs), 41)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        for j in trial.study.jobs(trial.v.THINK):
            k = next(k for k in trial.a.LAYOUTS if "-" + k + "-" in j.key)
            self.assertIn(
                trial.study.marker(k, trial.st.RESET, trial.v.TOOLS), j.requires
            )
            self.assertIn(
                trial.t.study.marker(k, trial.p.EDIT, trial.v.THINK), j.requires
            )
            self.assertIn(trial.marker(k), j.requires)


class Regression(unittest.TestCase):
    def test_split_and_position_weights(self):
        import torch

        x = torch.arange(obs.N).reshape(-1, 1, 1).expand(-1, 6, 1)
        train, held = m.panels(x)
        self.assertEqual([len(train[k]) for k in m.TASKS], [384, 92, 128])
        self.assertEqual([len(held[k]) for k in m.TASKS], [192, 92, 64])
        ix = [
            v
            for batch in (train, held)
            for seq in batch.values()
            for v in seq[:, 0, 0].tolist()
        ]
        self.assertEqual(sorted(ix), list(range(obs.N - obs.u.N)))
        group = torch.ones(3, 6, 1, dtype=torch.double)
        weights = m.flatten(group).square().view(3, 6).sum(0)
        torch.testing.assert_close(weights, weights.new_tensor([0.5] + [0.1] * 5))
        with self.assertRaises(ValueError):
            m.panels(x[:999])

    def test_conflicting_game_and_tool_target(self):
        import torch

        eye = torch.eye(16, dtype=torch.double)

        def group(i, j):
            return eye[[i, j], None, :].expand(-1, 6, -1)

        train = {m.REASON: group(1, 3), m.PLAY: group(2, 4), m.SEARCH: group(0, 2)}
        base = torch.full((4, 16), 0.25, dtype=torch.double)
        full = base + 1
        updates, (_, scale, match) = m.learn(train, base, full)
        self.assertGreater(scale, 0)
        self.assertLess(scale, 1)
        self.assertAlmostEqual(match, 1, delta=0.001)
        out = torch.arange(36, dtype=torch.double).view(9, 4)
        errors = m.measure(train, base, full, out, updates)
        self.assertLess(errors[m.JOINT][1], errors[m.NO_PLAY][1])
        self.assertGreater(errors[m.JOINT][2], errors[m.TOOLS][2])
        z = m.flatten(train[m.PLAY])
        self.assertAlmostEqual(
            m.power(z, full, out).item(), (z @ full.T @ out.T).square().sum().item()
        )
        self.assertAlmostEqual(m.weighted([0.1, 0.3, 0.8]), 0.5)
        with self.assertRaises(ValueError):
            m.learn(train, base, base)
        with self.assertRaises(ValueError):
            m.measure(train, base, full, out * 0, updates)


class Overlap(unittest.TestCase):
    def test_earlier_gains_and_new_losses(self):
        from dense_shield13_report import overlap

        self.assertEqual(
            overlap({1, 2, 3, 4, 5}, {1, 2, 3}, {1, 4, 7}, {2, 4, 5, 7}),
            ("1/1", "1/2", 2, 1, 2),
        )
        self.assertEqual(overlap(set(), {1}, {3}, {2}), ("–", "–", 0, 0, 0))
