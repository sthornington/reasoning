import io
import struct
import unittest

import rule_vote_project as p
import rule_vote_project_eval as e


class ProjectionTest(unittest.TestCase):
    def test_within_group_offsets_and_controls(self):
        import numpy as np

        rng = np.random.default_rng(317)
        target = np.linspace(-2, 2, 216)
        m = rng.normal(size=216)
        hard = np.sign(target) * 2
        changes = p.targets(target, hard, m)
        self.assertEqual(set(changes), set(p.MODES) - {"drop"})
        np.testing.assert_allclose(changes["hard"] + m, hard)
        np.testing.assert_allclose(changes["extra"], changes["contrast"])
        fixed = changes["contrast"].reshape(24, 9)
        np.testing.assert_allclose(fixed.mean(axis=1), (target - m).mean())
        np.testing.assert_allclose(np.diff(fixed), np.diff((target - m).reshape(24, 9)))
        shuffle = changes["shuffle"] + m
        np.testing.assert_allclose(
            np.sort(shuffle.reshape(24, 9)), target.reshape(24, 9)
        )
        self.assertFalse(np.allclose(target, shuffle))
        self.assertRaises(ValueError, p.targets, target[:-1], hard, m)

    def test_svd_and_logit_targets(self):
        import numpy as np

        rng = np.random.default_rng(97)
        z = rng.normal(size=(216, 252))
        a, b = rng.normal(size=(4, 252)) / 30, rng.normal(size=(24, 4)) / 12
        ca, cb = p.truncate(z, a, b)
        y = z @ a.T @ b.T
        residual = y - z @ ca.T @ cb.T
        sv = np.linalg.svd(y, compute_uv=False)
        self.assertAlmostEqual(np.linalg.norm(residual), sv[3])
        h = rng.normal(size=(4, 24))
        np.testing.assert_allclose(
            h @ p.write_direction(h), [0.5, -0.5, 0, 0], atol=1.0e-9
        )
        states = rng.normal(size=(216, 24))
        m = states @ (h[0] - h[1]) / p.rms(states)
        soft = np.clip(np.sin(m) * 2, -2, 2)
        hard = 2 * np.sign(m)
        for name, (na, nb) in zip(
            p.MODES, p.fit(z, states, m, h, a, b, soft, hard), strict=True
        ):
            self.assertEqual(len(na), 8 if name == "extra" else 4)
            expected = states + 8 / len(na) * (z @ na.T) @ nb.T - 2 * (z @ a.T) @ b.T
            direct = expected @ (h[0] - h[1]) / p.rms(expected)
            computed = p.score(z, states, m, h, a, b, na, nb)
            np.testing.assert_allclose(computed, direct, atol=1e-9)
            if name in ("hard", "soft"):
                self.assertGreater(
                    int(
                        np.sum(
                            np.sign(computed)
                            == np.sign(hard if name == "hard" else soft)
                        )
                    ),
                    200,
                )
            if name == "drop":
                self.assertFalse(na[-1].any())
                self.assertFalse(nb[:, -1].any())

    def test_roles_and_prerequisites(self):
        import campaign
        import rule_anchor_trial as t

        plan = list(campaign.plan())
        by_key = {j.key: j for j in plan}
        self.assertEqual(len(by_key), len(plan))
        for job in (*e.rapid_jobs(), *e.further_jobs()):
            self.assertEqual(job, by_key[job.key])
        for s in p.STUDIES:
            self.assertIn(s.reset, t.PACKED_RESETS)
            self.assertIn(s, t.PACKED_STUDIES)
            for k in s.ARMS:
                self.assertEqual(t.family(k), (s, s.reset))
                self.assertIn(e.marker(s, k, "gpu"), e.native_job(s, s.reset).requires)
                self.assertIn(e.third_file(s, k), e.third_job(s, s.reset).requires)
                for panel in t.PANELS:
                    self.assertIn(t.job(k, panel).key, by_key)
                self.assertIn(t.marker(k, "direct"), t.job(s.reset, "direct").requires)
        self.assertEqual(len(e.ids("cpu")), 144)
        self.assertTrue(set(e.ids("cpu")) < set(e.ids("gpu")))

    def test_native_output_validation(self):
        prefix = struct.pack("<4f", 0, 1, 31, -1)
        reply = struct.pack("<4i", 2, 2, e.v.NO, 2) + b"NO"
        self.assertEqual(e.decode(io.BytesIO(prefix + reply), 1)[0][1], "NO")
        self.assertRaises(ValueError, e.decode, io.BytesIO(prefix + reply + b"x"), 1)
        self.assertRaises(
            ValueError,
            e.decode,
            io.BytesIO(struct.pack("<4f", 2, 1, 31, -1) + reply),
            1,
        )
