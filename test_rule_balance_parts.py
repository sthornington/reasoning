"""Check the paired arithmetic intervention, scoring and teacher dependencies."""

import re
from unittest import TestCase
from unittest.mock import patch

import rule_balance_parts as p


class Parts(TestCase):
    def test_product_transfer_matches_histories_before_counting(self):
        old = {"full": {1, 4}, "sum": {1, 2, 3}, "product": {2, 4, 5}, "both": {2, 4}}
        now = {
            "full": {1, 2, 3, 5, 6},
            "sum": {2, 5, 6},
            "product": {4, 5},
            "both": {5},
        }
        stats, rescued = p.transfer(old, now)
        self.assertEqual(stats, [5, 4, 1, 3, 3, 1, 1, 1, 2])
        self.assertEqual(rescued, [(1, 1), (1, 1), (1, 1), (11, 1)])
        self.assertEqual(p.transfer(old, old)[0], [2, 0, 0, 1, 0, 0, 2, 0, 0])
        self.assertRaises(ValueError, p.transfer, old, {**now, "full": {p.N}})

    def test_arithmetic_epochs_follow_their_controls(self):
        import campaign

        markers = [job.marker for job in campaign.sequence_jobs()]
        for role in p.REPAIRS:
            self.assertEqual(markers.count(p.marker(role)), 1)
            self.assertLess(
                markers.index(p.t.family(role)[0].DONE), markers.index(p.marker(role))
            )
        for role in p.t.math_guard.ARMS:
            self.assertLess(
                markers.index(p.marker(p.REPAIRS[0])), markers.index(p.marker(role))
            )
            self.assertLess(
                markers.index(p.products.marker(role)), markers.index(p.marker(role))
            )

    def test_pair_outcomes_use_complete_integers(self):
        def response(s, correct=False, done=True):
            return {"pred": s, "correct": correct, "done": done}

        self.assertEqual(p.classify(response("8", True), response("7", True)), "exact")
        self.assertEqual(p.classify(response(" 23 "), response("22")), "offset")
        self.assertEqual(p.classify(response("0"), response("-1")), "offset")
        self.assertEqual(p.classify(response("8", True), response("8")), "flat")
        self.assertEqual(p.classify(response("7"), response("8")), "other")
        for malformed in ("007", "+7", "7.0", "7 screws", "7\n8", "", "-0"):
            self.assertEqual(p.classify(response("8"), response(malformed)), "format")
        self.assertEqual(
            p.classify(response("bad"), response("", done=False)), "unfinished"
        )

    def test_answers_are_invariant(self):
        cases = p.cases()
        self.assertEqual(p.digest(cases), p.TASKS)
        self.assertEqual(len({q.prompt for q in cases}), 8 * p.N)
        factors = set()
        for i in range(p.N):
            group = cases[8 * i : 8 * i + 8]
            answers = [q.answer for q in group[:2]]
            self.assertEqual(int(answers[0]), 1 + int(answers[1]))
            self.assertEqual([q.answer for q in group], answers * 4)
            self.assertEqual([q.domain for q in group[::2]], list(p.PARTS))
            for q in group:
                numbers = list(map(int, re.findall(r"[0-9]+", q.prompt)))
                if q.domain in ("full", "sum"):
                    start = numbers[0] * numbers[1]
                    factors.add(tuple(sorted(numbers[:2])))
                    used = numbers[2:]
                else:
                    start = numbers[0]
                    used = numbers[1:]
                self.assertEqual(len(used), 5 if q.domain in ("full", "product") else 2)
                self.assertEqual(start - sum(used), int(q.answer))
        self.assertEqual(len(factors), p.N)
        self.assertRaises(ValueError, p.validate, {"digest": p.PIN, "ids": []})

    def test_both_is_not_union(self):
        hits = {"full": {0, 1}, "product": {1, 2}, "sum": {1, 3}, "both": {0, 1, 2, 4}}
        self.assertEqual(p.compare(hits, {0, 3}), [2, 1, 1, 1, 2, 2, 4, 1, 1])
        self.assertRaises(ValueError, p.compare, hits, {p.N})

    def test_schedule_and_pair_validation(self):
        first, teacher, wide, *others = p.jobs()
        self.assertEqual(first.marker, p.INPUTS)
        self.assertEqual(
            len({j.marker for j in (teacher, wide, *others)}), len(p.ROLES)
        )
        for job in others:
            self.assertTrue(
                {p.INPUTS, teacher.marker, wide.marker} <= set(job.requires)
            )
        cases = p.cases()
        rows = [
            {
                "uid": q.uid,
                "domain": q.domain,
                "pred": q.answer,
                "correct": True,
                "done": True,
                "length": 7,
            }
            for q in cases
        ]
        rows[0].update(pred="-1", correct=False)
        cfg = {"role": p.TEACHER, "mode": "ordinary", "batch": 16}
        doc = {
            "rows": rows,
            "digest": p.digest(cases),
            "plan": cfg,
            "calls": [[1, [[7, "native"]] * 16] for _ in range(8)],
            "games": [],
            "buffers": {},
        }
        doc["checksum"] = p.digest(doc)
        with (
            patch.object(p, "plan", return_value=cfg),
            patch.object(p, "read", return_value=doc),
            patch.object(p, "validate"),
            patch.object(p.live, "verify_panel_inputs"),
        ):
            result, _ = p.checked(p.TEACHER)
            self.assertEqual(result["full"], set(range(1, p.N)))
            self.assertEqual(result["both"], set(range(p.N)))
            groups = p.outcomes(doc, result)
            self.assertEqual(groups["full"]["other"], {0})
            self.assertEqual(groups["product"]["exact"], set(range(p.N)))
            self.assertRaises(ValueError, p.outcomes, doc, {**result, "full": set()})
            self.assertRaises(ValueError, p.outcomes, {"rows": rows[::-1]}, result)
            self.assertRaises(ValueError, p.outcomes, {"rows": rows[:-2]}, result)
            rows[1]["length"] = 8
            self.assertRaises(ValueError, p.checked, p.TEACHER)
