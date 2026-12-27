"""No target leakage, paired outcomes, matched probabilities and checkpoint accounting."""

import re
import unittest

import torch

from evidence_policy import ACTIONS, COUNTS, TESTS, cases, rollup
from policy_budget import panel, selected
from policy_cross import effects, projects, score
from policy_geometry import direction, geometry, match, rounded
from policy_intervention import choose, margins
from policy_train import loss_function, targets


class PolicyTests(unittest.TestCase):
    def test_matched_changes(self):
        torch.manual_seed(545)
        base = [torch.randn(31, 29, dtype=torch.bfloat16) for _ in range(3)]
        a = [torch.randn_like(x.float()) * 0.05 for x in base]
        b = [torch.randn_like(x.float()) * 0.08 for x in base]
        g = geometry(a, b)
        self.assertTrue(-1 < g["cosine"] < 1)
        for arm, key in (("short", "soft"), ("long", "keys"), ("middle", "soft")):
            move, r = direction(a, b, arm)
            self.assertEqual(g[key], r)
            measure = match(base, move, r)
            outputs = [
                rounded(x, d, measure["gain"]) for x, d in zip(base, move, strict=True)
            ]
            observed = (
                torch.cat(
                    [
                        (x.float() - y.float()).flatten()
                        for x, y in zip(base, outputs, strict=True)
                    ]
                )
                .norm()
                .item()
            )
            self.assertAlmostEqual(measure["observed"], observed, places=5)
            self.assertLess(measure["relative_error"], 0.001)
        with self.assertRaises(ValueError):
            match([torch.ones(2)], [torch.zeros(2)], 1)

    def test_multiplying_surface_forms_never_changes_the_answer(self):
        from collections import defaultdict

        qs = projects()
        old = {q.name for tag in COUNTS for q in cases(tag)}
        self.assertTrue(old.isdisjoint(q.name for q in qs))
        self.assertEqual(len(qs), 1024)
        self.assertEqual(len({q.user for q in qs}), len(qs))
        grouped = defaultdict(set)
        rows = []
        for q in qs:
            tag, i, cell, role, bit = q.uid.split("-")
            grouped[tag, i, role, bit].add(
                (q.gold, q.name, tuple(sorted(re.findall(r"\d+", q.user))))
            )
            self.assertEqual(q.user.startswith("For project"), cell[0] == "1")
            self.assertEqual("measurements, report" in q.user, cell[1] == "1")
            self.assertEqual(q.user.index(" B ") < q.user.index(" A "), cell[2] == "1")
            rows.append({"uid": q.uid, "text": q.gold, "done": cell[1] == "1"})
        self.assertTrue(all(len(g) == 1 for g in grouped.values()))
        change = effects(score(qs, rows), "both")
        self.assertEqual(change, [[0.0] * 32, [1.0] * 32, [0.0] * 32])

    def test_interaction_subtracts_main_effects(self):
        values = torch.zeros(2, 2, 2, 2, 4)
        sign = torch.tensor([1, -1])
        values[:, :, 1, :, 2] += 4
        values[:, :, :, 1, 0] += 5
        torch.testing.assert_close(margins(values, sign), torch.zeros(2, 2))
        values[:, 0, 1, :, 2] += 2
        values[:, 1, :, 1, 0] += 3
        torch.testing.assert_close(
            margins(values, sign), torch.tensor([[2.0, 3.0], [2.0, -3.0]])
        )
        opts = choose(list(range(26)), list(reversed(range(26))))
        self.assertEqual(opts["top"], [25, 24, 23, 22, 21, 20])
        self.assertEqual(set(opts["norm"]), set(opts["weak"]))

    def test_budget_panel(self):
        data = panel()
        self.assertEqual(len({r.uid for r in data}), 192)
        for tag in TESTS:
            ids = selected(tag)
            self.assertEqual(sorted(i % 4 for i in ids), [0, 0, 1, 1, 2, 2, 3, 3])
            rows = [
                {"uid": q.uid, "done": True, "text": q.gold}
                for q in data
                if q.uid.startswith(tag + "-")
            ]
            self.assertEqual(sum(rollup(tag, rows, ids)["all"].values()), 8)
            with self.assertRaises(ValueError):
                rollup(tag, rows, ids[::-1])

    def test_split_integrity(self):
        seen = set()
        for tag, n in COUNTS.items():
            qs = cases(tag)
            count = 8 if tag in ("map", "replicate") else 12
            self.assertEqual(len(qs), count * n)
            self.assertEqual(len({r.uid for r in qs}), len(qs))
            self.assertEqual(len({r.user for r in qs}), len(qs))
            projects = {q.name for q in qs}
            self.assertTrue(seen.isdisjoint(projects))
            seen.update(projects)
            for start in range(0, len(qs), count):
                group = qs[start : start + count]
                self.assertEqual(
                    [r.role for r in group[:8:2]], ["spent", "seek", "closed", "read"]
                )
                for a, b in zip(group[:8:2], group[1:8:2], strict=True):
                    self.assertEqual(
                        sum(x != y for x, y in zip(a.user, b.user, strict=True)), 1
                    )
                    if a.role in ("spent", "seek"):
                        self.assertEqual(a.gold, b.gold)
                    else:
                        self.assertEqual({a.gold[0], b.gold[0]}, {"A", "B"})
                for i in (0, 1, 4, 5):
                    self.assertEqual(
                        group[i].user.replace("remaining: 0", "remaining: 1"),
                        group[i + 2].user,
                    )
                if count == 12:
                    for bit in (0, 1):
                        q, found, absent = (
                            group[2 + bit],
                            group[8 + bit * 2],
                            group[9 + bit * 2],
                        )
                        self.assertEqual(q.gold, "F " + q.name)
                        for branch in (found, absent):
                            self.assertEqual(
                                branch.user.split("\nF ")[0], q.user.rsplit("\n", 1)[0]
                            )
                        self.assertEqual(absent.gold, "U")
                        self.assertNotIn(found.gold.split()[1], q.user)
            for r in qs:
                if r.gold[0] not in ("A", "B"):
                    continue
                report = r.user.split("returned: ")[-1]
                self.assertIn(r.gold.split()[1], report)
                a, b = (int(re.search(rf"{key} (\d+)", report)[1]) for key in "AB")
                self.assertEqual(
                    r.gold[0], "A" if (a > b) == ("higher" in r.user) else "B"
                )

    def test_abstention_and_reading_cannot_replace_tool_use(self):
        tag = TESTS[0]
        rows = [{"uid": q.uid, "done": True, "text": q.gold} for q in cases(tag)]
        self.assertEqual(sum(rollup(tag, rows)["all"].values()), COUNTS[tag])
        rows[2]["done"] = False
        metrics = rollup(tag, rows)
        for key in ("seek", "retrieved", "withheld", "all"):
            self.assertEqual(metrics[key][0], 0)
        for key in ("read", "closed", "found", "absent", "spent"):
            self.assertEqual(metrics[key][0], 1)
        with self.assertRaises(ValueError):
            rollup(tag, rows[::-1])

    def test_within_label_control(self):
        examples = cases("fit")[:48]
        record = {
            "rows": [
                {"uid": q.uid, "scores": [-0.2, -0.5, -0.03 * i, -0.1]}
                for i, q in enumerate(examples)
            ]
        }
        labels, soft = targets(examples, record, "soft", "cpu")
        _, control = targets(examples, record, "shuffled", "cpu")
        for j in range(len(ACTIONS)):
            a, b = soft[labels == j], control[labels == j]
            torch.testing.assert_close(a.sort(dim=0).values, b.sort(dim=0).values)
            self.assertTrue((a != b).any(dim=1).all())
        ids = [3, 6, 1, 7]
        objective = loss_function(ids, labels, soft)
        picked = (3, 0, 2)
        correct = torch.tensor(ids)[labels[list(picked)]]
        logits = torch.ones(3, 12, requires_grad=True)
        objective(picked, logits, correct).backward()
        self.assertEqual(logits.grad[:, 0].abs().sum().item(), 0)
        with self.assertRaises(ValueError):
            objective(picked, logits, correct + 1)
