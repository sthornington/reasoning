from unittest import TestCase
from unittest.mock import patch

import rule_band as b
import rule_band_fit as fit


class BandTests(TestCase):
    def test_log_probability_accounting(self):
        import math

        from rule_band_report import contributions

        def values(logit, mass=1):
            return [0, math.log((math.exp(logit) + 3) / mass), logit, 0.0, 0.0, 0.0]

        one = [values(1), values(1)]
        stats = contributions(values(0), one, values(2), 0)
        self.assertLess(stats[1], 0)
        self.assertAlmostEqual(stats[2], 0)
        self.assertAlmostEqual(stats[3], 0)
        observed = contributions(values(0), one, values(0, 0.5), 0)
        self.assertLess(observed[2], 0)
        self.assertAlmostEqual(observed[3], math.log(0.5))
        self.assertAlmostEqual(observed[-1], math.log(0.5))
        self.assertAlmostEqual(sum(observed[:-1]), observed[-1])

    def test_matched_halves(self):
        import rule_band_report as r

        halves = list(r.halves())
        self.assertEqual(len(halves), 12)
        self.assertEqual(len({tuple(a) for _, a, _ in halves}), 12)
        for group, a, z in halves:
            self.assertEqual(len(a), 48)
            self.assertEqual(len(z), 48)
            self.assertEqual(set(a + z), set(range(96)))
            for left in a[::4]:
                self.assertTrue(set(range(left, left + 4)).issubset(a))
            if group == "Exhibits":
                self.assertEqual(len({i // 16 for i in a}), 3)
                self.assertTrue(0 in a)

    def test_split(self):
        import rule_band_report as r

        ids = [4, 5, 6, 7]
        labels = [0, 0, 1, 2, 0, 0, 1, 3]
        outputs = [[i] for i in (4, 4, 5, 6, 4, 5, 5, 7)]
        self.assertEqual(r.openings(ids, outputs, labels), (2, 2, 1, 2, 2, 1))
        fit, check, same, other = map(set, r.indices().values())
        self.assertEqual(check, same | other)
        self.assertFalse(same & other)
        self.assertFalse(fit & check)
        self.assertEqual(fit | check, set(range(288)))
        self.assertEqual(len(other), 96)

    def test_logits_and_rollback(self):
        line = f"512 {b.SIZE}\n19267 1488 57445 14089\n0 0 6 8.2 4 3 -1 3\nRESTORED 1"
        result = b.parse(line, 1, [0])
        self.assertEqual(result["values"]["0"], [[6, 8.2, 4.0, 3.0, -1.0, 3.0]])
        for old, new in (
            ("RESTORED", "FAILED"),
            ("8.2", "nan"),
            ("8.2", "3"),
            ("0 0 6", "1 0 6"),
            ("1488", "20"),
        ):
            self.assertRaises(ValueError, b.parse, line.replace(old, new), 1, [0])

    def test_bias(self):
        labels = [0, 0, 1, 3, 0, 0, 1, 2]
        original = [[0, 5, 0, 0, 0, 0] for _ in labels]
        changed = [[0, 6, 2, 3, -1, 4] for _ in labels[:4]] + [
            [0, 5, 4, 4, 4, 4] for _ in labels[4:]
        ]
        before = b.scores(original, changed, labels)
        self.assertEqual(before[0], 0.0)
        self.assertGreater(before[1], 0)
        for i, k in enumerate(labels):
            changed[i][k + 2] += 1.0
        after = b.scores(original, changed, labels)
        self.assertAlmostEqual(after[0], 0.625)
        self.assertAlmostEqual(after[1], before[1] + 1)
        self.assertRaises(ValueError, b.scores, original, changed[:-1], labels)
        self.assertRaises(ValueError, b.scores, original, changed, labels[::-1])

    def test_ranking(self):
        effects = [(i, -i) for i in range(33)]
        masks = b.choose(effects)
        self.assertEqual(masks, b.choose(effects))
        self.assertEqual(masks["centered12"], 2047 << 22)
        self.assertEqual(masks["loss12"], 2047)
        self.assertEqual(masks["reverse12"], 2047)
        self.assertTrue(all(i.bit_count() == 11 for i in masks.values()))
        self.assertRaises(ValueError, b.choose, effects[:-1])

    def test_splice(self):
        a, bits = bytes(range(18)), bytes(range(52, 70))
        with patch.multiple(b, WIDTH=3, GROUPS=3, UNIT=2, FULL=7, SIZE=18):
            self.assertEqual(fit.splice(a, bits, 0), a)
            self.assertEqual(fit.splice(a, bits, 7), bits)
            result = fit.splice(a, bits, 5)
            self.assertEqual(
                result,
                bytes((bits if j % 6 not in (2, 3) else a)[j] for j in range(18)),
            )
            self.assertRaises(ValueError, fit.splice, a, bits[:-1], 5)
            self.assertRaises(ValueError, fit.splice, a, bits, 8)

    def test_work(self):
        import rule_band_work as w
        import rule_joint_year as year

        self.assertIn(b.SCAN, fit.job().requires)
        for arm in b.ARMS:
            self.assertIn(fit.DONE, year.trial.job(arm, "direct").requires)
            self.assertIn(fit.DONE, year.trial.job(arm, "fresh").requires)
            self.assertIn(year.trial.marker(arm, "direct"), year.job(arm).requires)
        self.assertTrue(set(b.ARMS).issubset(w.ARMS))
        self.assertEqual(len(w.ARMS), len(set(w.ARMS)))
        for arm in w.ARMS:
            job = w.job(arm)
            self.assertIn(year.trial.marker(arm, "direct"), job.requires)
            self.assertEqual(job.command[-2:], ("rule_band_work.py", arm))
            self.assertEqual(len(job.requires), 3)
            self.assertNotEqual(job.marker, year.trial.marker(arm, "direct"))
