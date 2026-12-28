"""Check single-projection scale editing and all deployment task dependencies."""

import unittest

import numpy as np

import month_pack as p


class Pack(unittest.TestCase):
    def test_scale(self):
        data = np.arange(660, dtype=np.int64).astype(np.uint8).reshape(6, 110)
        scales = data[:, 108:].view("<f2")
        scales[:] = 2.0
        for _, gain in p.EDITS.values():
            result = p.pg.replace_scales(data, np.full((2, 3), gain))
            self.assertTrue(np.array_equal(result[:, :108], data[:, :108]))
            self.assertTrue(np.all(result[:, 108:].view("<f2") == 2 * gain))
            self.assertTrue(np.all(scales == 2))

    def test_schedule(self):
        import campaign
        import gate_trial
        import work_repeat

        jobs = list(campaign.plan())
        pos = {job.marker: i for i, job in enumerate(jobs)}
        for n in p.t.WIDTHS:
            for guide in p.GUIDES:
                pack = p.job(n, guide)
                i = pos[pack.marker]
                self.assertEqual(pack, jobs[i])
                self.assertLess(pos[pack.requires[0]], i)
                for key in p.keys(n, guide):
                    self.assertEqual(p.t.receipt(key), pack.marker)
                    self.assertEqual(p.guide(p.t.role(key)[1]), guide)
                    self.assertLess(i, pos[work_repeat.z.marker(key)])
                    self.assertLess(
                        pos[work_repeat.z.marker(key)], pos[work_repeat.marker(key)]
                    )
                    self.assertLess(i, pos[gate_trial.t.marker(key, "direct")])
                    for mode in gate_trial.t.MODE:
                        self.assertLess(i, pos[gate_trial.marker(key, mode)])
