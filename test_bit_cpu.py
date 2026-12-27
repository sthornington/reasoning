import unittest
from unittest.mock import patch

import bit_cpu as study
import bit_cpu_report as report


class SingleSlot(unittest.TestCase):
    def setUp(self):
        self.questions = list(
            study.relay_depth.sequences("depth_precision", study.SEED, 20, (2, 4, 6))
        )
        self.rows = [
            {
                "uid": q.uid,
                "first": i < 5,
                "done": i != 4,
                "right": i < 3 or i == 5,
                "tokens": 3,
                "elapsed": 1.0,
            }
            for i, q in enumerate(self.questions)
        ]

    def test_completion_and_depth(self):
        self.assertEqual(report.counts(self.rows), [5, 179, 4, 1, 3, 1, 0])
        changed = [dict(r, right=i in (0, 1, 6, 7)) for i, r in enumerate(self.rows)]
        self.assertEqual(report.paired(self.rows, changed)[:4], (2, 2, 2, "+0.00"))
        self.assertRaises(ValueError, report.paired, self.rows, changed[::-1])
        self.assertRaises(ValueError, report.counts, self.rows[:-1])

    def test_independent_changes(self):
        self.assertEqual(report.sensitivity(self.rows, self.questions), [1, 1, 1, 0])
        self.assertRaises(
            ValueError, report.sensitivity, self.rows, self.questions[::-1]
        )
        for r in self.rows:
            r["right"] = True
        self.assertEqual(
            report.sensitivity(self.rows, self.questions), [60, 60, 60, 60]
        )

    def test_integrity(self):
        spec = {"tag": "fresh"}
        data = {"spec": spec, "rows": self.rows, "digest": study.digest(self.rows)}
        with patch.object(study, "groups", return_value={"fresh": self.questions}):
            self.assertEqual(study.checked(data, spec), self.rows)
            self.assertRaises(ValueError, study.checked, data, {**spec, "threads": 5})
            self.rows[4]["right"] = True
            self.assertRaises(ValueError, study.checked, data, spec)
            data["digest"] = study.digest(self.rows)
            self.assertRaises(ValueError, study.checked, data, spec)

    def test_two_instruction_controls(self):
        # A response that ignores the start can score once per depth.
        for final, target in ((True, 20), (False, 60)):
            replies = []
            for i, (q, r) in enumerate(zip(self.questions, self.rows, strict=True)):
                step = 6 if final else 2 + 2 * (i // 3 % 3)
                output = q.prefix.splitlines()[step - 1].split(",")[0].split()[-1]
                replies.append(dict(r, right=output == q.gold))
            self.assertEqual(sum(r["right"] for r in replies), target)
            self.assertEqual(
                report.joint_changes(replies, self.questions), (set(), set())
            )

    def test_two_instruction_retention(self):
        def score(correct):
            data = [dict(r, right=i in correct) for i, r in enumerate(self.rows)]
            return report.joint_changes(data, self.questions)

        self.assertEqual(score({0, 1, 3}), ({(0, 1, 3)}, set()))
        self.assertEqual(score({0, 4, 8, 9, 10, 11}), (set(), set()))
        three, four = score({0, 1, 3, 4})
        self.assertEqual(len(three), 4)
        self.assertEqual(four, {(0, 1, 3, 4)})
        changed, _ = score({0, 1, 3, 6})
        self.assertEqual(three & changed, {(0, 1, 3)})
        self.assertEqual(tuple(map(len, score(range(180)))), (720, 180))
        self.questions[4] = self.questions[4]._replace(box=self.questions[0].box)
        self.assertRaises(ValueError, report.joint_changes, self.rows, self.questions)

    def test_independent_families(self):
        old = list(study.relay_depth.generate("depth_fit"))
        with patch.object(
            study.d.m, "panels", return_value={"replication": old[-180:]}
        ):
            study.groups.cache_clear()
            self.addCleanup(study.groups.cache_clear)
            fresh = study.groups()["fresh"]
            self.assertEqual(len({q.prefix for q in fresh}), 20)
            self.assertTrue({q.prefix for q in fresh}.isdisjoint(q.prefix for q in old))
            for i in range(0, 180, 3):
                self.assertEqual(len({q.gold for q in fresh[i : i + 3]}), 3)

    def test_common_successes(self):
        base = [dict(r, right=i in (0, 1, 5, 10)) for i, r in enumerate(self.rows)]
        changed = [dict(r, right=i in (1, 2, 5, 6, 8)) for i, r in enumerate(self.rows)]
        self.assertEqual(report.common(self.rows, base, changed), [4, 3, 2, 1, 0, 1, 1])
        self.assertRaises(ValueError, report.common, self.rows, base, changed[::-1])
