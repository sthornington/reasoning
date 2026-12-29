"""Check held-out name sets, preserved truth values and paired scores."""

import itertools
import random
import unittest
from collections import Counter
from unittest.mock import patch

import campaign
import rule_structure as m
import rule_structure_report as rep


class Transfer(unittest.TestCase):
    def test_teacher_pair_groups_preserve_clue_identity_and_polarity(self):
        def panel(a, b):
            return {"A": {"pairs": set(a)}, "B": {"pairs": set(b)}}

        x, y = (0, 0), (0, 1)
        panels = {(m.SHORT, "teacher"): panel([x, y], [])}
        self.assertEqual(rep.budget_conservation(panels), [])
        panels[m.LONG, "teacher"] = panel([x], [x])
        panels[m.SHORT, m.r.BASE] = panel([y], [x, y])
        lines = rep.budget_conservation(panels)
        self.assertIn("Both /1 | 768 only /1 | 24 only /1 | Neither /45", lines[2])
        self.assertIn(f"| 24 | {m.r.MODELS[m.r.BASE]} | 3 | 0 | 1 | 1 | 1 | 1 |", lines)
        panels[m.SHORT, m.r.BASE] = panel([(m.N, 0)], [])
        self.assertRaises(ValueError, rep.budget_conservation, panels)
        panels[m.SHORT, m.r.BASE] = {"A": {"pairs": set()}}
        self.assertRaises(ValueError, rep.budget_conservation, panels)

    def test_long_driver_uses_selected_panel_before_loading_teacher(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import rule_confirm
        import rule_rewrite

        for panel in (m, rule_rewrite, rule_confirm):
            prompts = panel.requests()
            ids = {p: [j, 34] for j, p in enumerate(prompts)}
            with (
                TemporaryDirectory() as root,
                patch.object(panel, "ROOT", Path(root)),
                patch.object(m, "read", return_value={}),
                patch.object(panel, "verified", return_value={m.LONG: ids}),
                patch.object(m.r.z, "spec", return_value={"budget": m.LONG}),
                patch.object(m, "checked", return_value=({}, {})),
                patch.object(m.r.live, "run_plan") as runner,
                patch("teach_large.LargeTeacher") as load,
            ):
                panel.marker("teacher", m.SHORT).parent.mkdir(parents=True)
                panel.marker("teacher", m.SHORT).touch()
                for k in ("teacher", m.r.BASE):
                    m.run(k, m.LONG, panel)
                    args, kwargs = runner.call_args
                    self.assertEqual(args[1]["cases"], panel.CASES)
                    self.assertEqual(
                        kwargs["panel_inputs"], (panel.questions(), [], ids)
                    )
                    m.r.live.verify_panel_inputs(args[1], kwargs["panel_inputs"])
                self.assertEqual(load.call_count, 1)
                with patch.object(panel, "CASES", "different"):
                    self.assertRaisesRegex(
                        ValueError,
                        "Unmatched panel inputs",
                        m.run,
                        "teacher",
                        m.LONG,
                        panel,
                    )
                self.assertEqual(load.call_count, 1)

    def test_budget_counts_match_the_teacher_and_keep_limits_separate(self):
        def scores(a, b):
            return {"first": {"answers": a, "pairs": b, "replies": a}}

        base = scores({1, 2}, {1})
        reference = scores({1, 3}, {1, 2})
        trial = scores({2, 3, 4}, {1, 2, 3})
        states = ["closed"] * 10 + ["limit"] * 132 + ["early"] * 2
        self.assertEqual(
            rep.budget_row("Test", trial, reference, base, states),
            "| Test | 10 | 132 | 2 | 3 | 2 | 1 | 1 | 1 | 2 | 2 | 1 | 0 |",
        )
        self.assertRaises(
            ValueError, rep.budget_row, "Test", trial, reference, base, states[:-1]
        )

    def test_balanced_and_disjoint(self):
        qs = m.questions()
        self.assertEqual(len(qs), 144)
        sets = set()
        position = []
        for i in range(0, len(qs), 12):
            group = qs[i : i + 12]
            people = m.f.names.roles(group[0].prompt)
            sets.add(frozenset(people))
            position.append(tuple(people.index(v.answer) for v in group[:2]))
            for v in group:
                self.assertEqual(m.f.names.roles(v.prompt), people)
                self.assertEqual(m.solve(v.prompt)[1], v.answer)
            for j in range(4):
                self.assertEqual(len({m.solve(q.prompt)[1] for q in group[j::4]}), 1)
                self.assertEqual(m.f.names.solve(group[j].prompt), group[j].answer)
                self.assertEqual(
                    m.f.names.solve(group[j + 4].prompt), group[j + 4].answer
                )
                self.assertEqual(group[j + 8].prompt.count("one of ["), 3)
        self.assertEqual(len(sets), 12)
        self.assertCountEqual(position, list(itertools.permutations(range(4), 2)))
        for offset in range(12):
            self.assertEqual(
                Counter(q.answer for q in qs[offset::12]), Counter(m.r.NAMES)
            )
        for split in m.r.panels().values():
            for q in split:
                if q.domain == "logic":
                    self.assertNotIn(frozenset(m.f.names.roles(q.prompt)), sets)

    def test_rewrite_is_correct_per_statement(self):
        rng = random.Random(202612)
        for people in m.people_groups(rng):
            plain, opposite, mixed = m.variants(rng, people)
            self.assertEqual(sorted(len(g) for _, g in mixed), [1, 2, 2, 3])
            self.assertEqual(m.counts(people, plain), m.counts(people, mixed))
            for a, b in zip(plain, opposite, strict=True):
                self.assertEqual(m.counts(people, [a]), m.counts(people, [b]))
            self.assertEqual(sum(a != b for a, b in zip(plain, mixed, strict=True)), 2)
        bad = m.questions()[0].prompt.replace("The holder is", "The holder was", 1)
        self.assertRaises(ValueError, m.solve, bad)

    def test_families_and_invalid_replies(self):
        rows = [
            {"uid": q.uid, "pred": q.answer, "done": True, "correct": True}
            for q in m.questions()
        ]
        perfect = rep.analyze(rows)
        self.assertEqual(rep.transfer(perfect), [48, 48, 0, 0, 48, 48, 0, 0, 48, 12])
        for i in (4, 5, 8, 12):
            rows[i].update(pred="", done=False, correct=False)
        current = rep.analyze(rows)
        self.assertEqual(rep.transfer(current), [45, 45, 2, 1, 46, 46, 1, 1, 45, 10])
        self.assertEqual(
            rep.totals(current, perfect), [140, 0, 4, 69, 0, 3, 33, 0, 3, 22, 10]
        )
        a, b = perfect["Complement"], current["Complement"]
        self.assertEqual(rep.compare(a, b)[:4], [0, 2, 0, 1])
        self.assertEqual(rep.teacher(a, b, a), [48, 46, 2, 0, 24, 23, 12, 11, 0, 2])
        self.assertRaises(ValueError, rep.interval, [1] * 144)
        rows[4]["correct"] = True
        self.assertRaises(ValueError, rep.analyze, rows)
        self.assertRaises(ValueError, rep.analyze, rows[::-1])

    def test_dependency_order_and_teacher(self):
        jobs = list(campaign.plan())
        subset = [
            *m.early(),
            *(m.job(k, m.SHORT) for k in m.r.INVARIANT),
            *m.matched(),
            *(m.job(k, m.SHORT) for k in m.r.SIGNED),
            *(m.job(k, m.SHORT) for k in m.r.STRENGTH),
            *m.repeat(),
            *(m.job(k, m.LONG) for k in m.r.REFITS),
        ]
        self.assertEqual(len(subset), 30)
        self.assertEqual([j for j in jobs if "rule-structure-" in j.key], subset)
        self.assertIn(m.f.DONE, m.prepare().requires)
        for k in (*m.FILES[:-1], *m.r.REFITS):
            self.assertIn(m.direct.marker(k), m.job(k, m.SHORT).requires)
            long = m.job(k, m.LONG)
            self.assertIn(m.marker(k, m.SHORT), long.requires)
            self.assertIn(m.marker("teacher", m.LONG), long.requires)
        self.assertRaises(ValueError, m.job, "teacher", m.SHORT)
        self.assertRaises(ValueError, m.marker, m.f.g.ZERO, m.LONG)
        self.assertRaises(ValueError, m.verified, {"direct": []})
        with patch.object(m, "marker") as location:
            location.return_value.exists.return_value = False
            self.assertEqual(rep.report(), [])
