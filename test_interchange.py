import copy
import unittest
from types import SimpleNamespace

import torch

import interchange as task
import interchange_fit as fit
from policy_public import job as tool
from reasoning_guard import job as guard


class InterchangeTests(unittest.TestCase):
    def test_family_and_recoding(self):
        task.check_sets()
        original = task.groups("test")[:128]
        recoded = task.groups("test")[128:]
        self.assertEqual(len(original), len(recoded))
        self.assertEqual({g["kind"] for g in task.groups("fit")}, set(task.TRAIN))
        self.assertEqual(sum(g["kind"] == "gap" for g in original), 32)
        for g, h in zip(original, recoded, strict=True):
            for x, y in zip(g["rows"], h["rows"], strict=True):
                self.assertEqual(x["user"].split("\n")[0], y["user"].split("\n")[0])
                self.assertEqual(
                    g["letters"].index(x["gold"]), h["letters"].index(y["gold"])
                )
            for i, j in [(0, 1), (2, 3)]:
                a, b = g["rows"][i], g["rows"][j]
                self.assertEqual(
                    sum(x != y for x, y in zip(a["user"], b["user"], strict=True)), 1
                )
                self.assertEqual(a["gold"] == b["gold"], i == 2)

    def test_scores_require_free_complete_replies(self):
        v = [[r["gold"], 1, True] for g in task.groups("test") for r in g["rows"]]
        self.assertEqual(sum(task.hits(v)[1]), 1024)
        v[0] = ["", 8, False]
        v[1][0] += " extra"
        self.assertEqual(sum(task.hits(v)[1]), 1022)
        with self.assertRaises(ValueError):
            task.hits(v[:-1])
        v[0] = ["A", 8, False]
        with self.assertRaises(ValueError):
            task.hits(v)

    def test_effect_control_and_sign(self):
        for g in task.groups("repeat"):
            s = 1 if g["rows"][0]["gold"] == "A" else -1
            self.assertEqual(task.effect(g, [0] * 4, [-s, s, -s, s]), (1, 1, 0))
            self.assertEqual(task.effect(g, [0] * 4, [-s, s, 0, 0]), (1, 0, 1))

    def test_swap_gradients_and_rollback(self):
        proj = torch.nn.Identity()
        layer = SimpleNamespace(self_attn=SimpleNamespace(o_proj=proj))
        x = torch.arange(8.0).reshape(8, 1, 1).requires_grad_(True)
        with task.swap(layer):
            y = proj(x)
            self.assertEqual(y.flatten().tolist(), [1, 0, 3, 2, 5, 4, 7, 6])
        y[0].sum().backward()
        self.assertEqual(x.grad.flatten().tolist(), [0, 1, 0, 0, 0, 0, 0, 0])
        self.assertIs(proj(x), x)
        with self.assertRaises(ValueError), task.swap(layer):
            proj(x[:6])
        self.assertFalse(proj._forward_hooks)

    def test_control_preserves_delta_multiset(self):
        n = task.N["fit"]
        delta = [[i + 1] * 4 for i in range(3 * n)]
        teacher = {"best": 2, "fit": {"base": [[0] * 4] * (3 * n), "2": delta}}
        start = copy.deepcopy(teacher)
        a, b = fit.targets(teacher, "paired")
        u, v = fit.targets(teacher, "offset")
        self.assertEqual(a, u)
        self.assertEqual(b, delta)
        self.assertEqual(start, teacher)
        for i in range(0, len(delta), n):
            self.assertCountEqual(b[i : i + n], v[i : i + n])
        self.assertTrue(all(x != y for x, y in zip(b, v, strict=True)))

    def test_objective_needs_both_outputs(self):
        target = torch.tensor([[2.0, -2.0, 2.0, 2.0]])
        direction = -target
        base = target.clone().requires_grad_(True)
        observed = torch.ones_like(base, requires_grad=True)
        plain = fit.objective("ordinary", base, None, target, direction)
        match = fit.objective("paired", base, base + direction, target, direction)
        loss = fit.objective("paired", base, observed, target, direction)
        self.assertTrue(torch.equal(plain, match))
        self.assertGreater(loss, match)
        loss.backward()
        self.assertGreater(observed.grad.norm(), 0)
        self.assertGreater(base.grad.norm(), 0)

    def test_choice_mass_controls_out_of_set_tokens(self):
        choices = torch.tensor([[0, 1]])
        x = torch.tensor([[1.0, 2.0, 9.0]], requires_grad=True)
        loss = task.choice_loss(x, choices)
        loss.backward()
        self.assertGreater(x.grad[0, 2], 0)
        self.assertTrue((x.grad[0, :2] < 0).all())
        self.assertAlmostEqual(
            float(loss.detach()),
            float(task.choice_loss(x.detach(), choices.flip(1))),
            places=6,
        )
        self.assertLess(
            task.choice_loss(torch.tensor([[1.0, 2.0, -9.0]]), choices), loss
        )
        self.assertEqual(
            fit.objective("mass", x, None, x.detach(), None),
            fit.objective("ordinary", x, None, x.detach(), None),
        )

    def test_dependencies(self):
        for arm in fit.ARMS:
            job = fit.job(arm)
            self.assertEqual(
                set(job.requires), {task.output("small"), task.output("dense")}
            )
            for make in (guard, tool):
                self.assertIn(job.marker, make(fit.name(arm)).requires)


class DeploymentTests(unittest.TestCase):
    def test_both_alphabets_needed(self):
        from interchange_report import compare, sets

        outcomes = [
            [r["gold"], 1, True] for g in task.groups("test") for r in g["rows"]
        ]
        old = sets(outcomes)
        self.assertEqual((128, 128, 128), (len(old["both"]), old["flip"], old["same"]))
        outcomes[2] = ["", task.LIMIT, False]
        outcomes[512] = ["", task.LIMIT, False]
        outcomes[516] = ["", task.LIMIT, False]
        now = sets(outcomes)
        self.assertEqual(
            (127, 126, 126), (len(now["AB"]), len(now["XY"]), len(now["both"]))
        )
        self.assertEqual(compare(old["both"], now["both"])[:3], (126, 2, 0))

    def test_generation_order_and_budget(self):
        from interchange_export import Reader

        msg = [("s", "u"), ("s", "v")]
        raw = [
            {
                "tokens": [78, 2],
                "index": i,
                "stop_type": "eos",
                "truncated": False,
                "tokens_predicted": 2,
            }
            for i in range(2)
        ]
        client = SimpleNamespace(
            tokens=lambda s, v: [1, 2, 3],
            request=lambda endpoint, *args, **kw: (
                raw if endpoint == "/completion" else {"content": "B"}
            ),
        )
        reader = Reader(client)
        self.assertEqual(reader.generate(msg, 8), [("B", 1, True)] * 2)
        self.assertEqual(reader.all_ids, [[1, 2, 3]] * 2)
        with self.assertRaises(ValueError):
            reader.generate(msg, 9)
        raw.reverse()
        with self.assertRaises(ValueError):
            reader.generate(msg, 8)


class ExplicitRules(unittest.TestCase):
    def test_thresholds_and_direction(self):
        import re

        import entry_rule

        for i, g in enumerate(entry_rule.groups("explicit")):
            inverted = entry_rule.groups("reverse")[i]
            for x, y in zip(g["rows"], inverted["rows"], strict=True):
                self.assertEqual(
                    x["user"].replace("is below", "is at least"), y["user"]
                )
                self.assertNotEqual(x["gold"], y["gold"])
                a, b, n = map(int, re.findall("[0-9]+", x["user"]))
                self.assertNotIn(n, (a, b))
                selected = x["user"].split("Can ")[1].split()[0]
                first = x["user"].split("belongs to ")[1].split(".")[0]
                self.assertEqual(
                    x["gold"] + " = yes" in x["user"],
                    (a if first == selected else b) < n,
                )

    def test_option_only_no_teacher_gradient(self):
        observed = torch.tensor([[0.7, -0.2]], requires_grad=True)
        target = torch.tensor([[-4.5, 2.1]])
        for data in [target, -target]:
            value = fit.objective("choices", observed, None, data, None)
            grad = torch.autograd.grad(value, observed)[0]
            self.assertEqual(grad.abs().sum().item(), 0)
        self.assertEqual(
            fit.objective("self", observed, None, target, None),
            fit.objective("mass", observed, None, target, None),
        )


class ConditionedLabels(unittest.TestCase):
    def test_reversing_label_meaning_never_changes_the_premises(self):
        import pair_review

        panels = pair_review.queries()
        for x, y in zip(panels["as_trained"], panels["reversed"], strict=True):
            self.assertEqual(pair_review.changed(y), x)
            for a, b in zip(x["rows"], y["rows"], strict=True):
                self.assertEqual(
                    a["user"].rsplit("\n", 1)[0], b["user"].rsplit("\n", 1)[0]
                )
                self.assertNotEqual(a["gold"], b["gold"])
                self.assertEqual(
                    a["gold"] + " = yes" in a["user"], b["gold"] + " = yes" in b["user"]
                )

    def test_flip_and_stability_are_joint_maxima(self):
        import pair_labels as p

        for v in ([5, 2, 4, -1], [-4, 1, -3, 2], [-9, -1, 1, 6]):
            labels = p.signs(v, True)
            a, b, c, d = labels
            self.assertEqual(a, -b)
            self.assertEqual(c, d)

            def score(assignment, values=v):
                return sum(x * y for x, y in zip(assignment, values, strict=True))

            candidates = [(x, -x, y, y) for x in (-4, 4) for y in (-4, 4)]
            self.assertEqual(score(labels), max(map(score, candidates)))
            self.assertEqual([x > 0 for x in p.signs(v, False)], [x > 0 for x in v])
        for v in ([1, 1, 1, 2], [1, 2, -1, 1], [1, float("nan"), 2, 1]):
            with self.assertRaises(ValueError):
                p.signs(v, True)

    def test_pair_teacher_has_no_answer_key_input(self):
        from unittest.mock import patch

        import pair_labels as p

        donor = {"fit": {"base": [[2, 3, 4, -1]]}}
        with patch.object(task, "groups", side_effect=AssertionError("read answers")):
            self.assertEqual(p.labels("paired14", donor), [[-4, 4, 4, 4]])
            self.assertEqual(p.labels("paired_self", donor), [[-4, 4, 4, 4]])
            self.assertEqual(p.labels("single14", donor), [[4, 4, 4, -4]])
        self.assertEqual(p.reference("paired_self"), "small")
        self.assertEqual(p.reference("paired14"), "dense")

    def test_matched_controls(self):
        import interchange_export as e
        import pair_labels as p
        from order_deploy import marker
        from pair_report import accuracy

        correct = p.labels("true_labels", None)
        self.assertEqual(accuracy(correct), [576, 48, 48, 48, 144])
        jobs = list(e.jobs(p.ARMS))
        self.assertEqual(len(jobs), 4)
        for a, j in zip(p.ARMS, jobs, strict=True):
            self.assertIn(a, fit.WITH_OPTIONS)
            self.assertIn(fit.record(a), j.requires)
            self.assertIn(marker("parent", "BF16"), j.requires)
            self.assertIn(fit.record(a), guard(fit.name(a)).requires)
            self.assertEqual(j.marker, e.done(a))

    def test_transfer_breakdown(self):
        import order_report as report
        import order_transfer as transfer

        answers = [[q["gold"], 1, True] for g in transfer.groups() for q in g["rows"]]
        self.assertEqual(report.breakdown(answers), (512, 512, 64, 64, 64))
        answers[256] = ["invalid", 2, True]
        answers[7] = ["", 8, False]
        self.assertEqual(report.breakdown(answers), (510, 510, 63, 63, 62))
        self.assertEqual(report.difference(set(), set())[-1], "No differences observed")
