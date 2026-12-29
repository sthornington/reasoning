from types import SimpleNamespace
from unittest import TestCase

import rule_recover_native as native
import rule_recover_steps as steps


class Breakdown(TestCase):
    def test_balances(self):
        a = steps.calculation("12 groups of 11. Subtract 1, 4. Remove 20", "107", 0)
        b = steps.calculation("12 groups of 11. Subtract 1, 4. Remove 21", "106", 1)
        self.assertEqual(a[0]["finish"], "12*11=132. 132-1-4=127. 127-20")
        self.assertEqual(b[0]["changed"], "12*11=132. 132-1-4=130. 130-21")
        self.assertEqual(b[2], "109")
        self.assertRaises(ValueError, steps.calculation, "12 11 1 4 20", "108", 0)

    def test_fixed_width(self):
        x, _, y, *_ = steps.calculation("10 10 2 1", "97", 0)
        self.assertEqual(y, "94")
        self.assertEqual(len(x["changed"]), len(x["finish"]))

    def test_scored_without_work(self):
        cases = [
            (str(i), [34], *steps.calculation("10 10 2 " + str(1 + i), str(97 - i), i))
            for i in range(2)
        ]
        data = {}
        for stage in steps.STAGES:
            rows = []
            for case in cases:
                path = case[2]["changed" if stage == "changed" else "finish"]
                answer = case[4] if stage == "changed" else case[3]
                rest = path[len(case[2][stage]) :]
                ids = steps.tokens(rest) + [35] + steps.tokens(answer) + [2]
                rec = steps.observe(case, stage, answer, ids)
                self.assertEqual(len(rec), 9)
                rows.append(rec)
            data[stage] = rows
        result = steps.score(data, cases)
        self.assertEqual(result["free"]["counts"], [2] * 6)
        self.assertEqual(result["finish"]["pairs"], 1)
        self.assertEqual(result["changed"]["shifted"], {0, 1})
        self.assertEqual(result["changed"]["counts"], [2, 2, 2, 2, 0, 0])
        data["changed"][0][7] = True
        self.assertRaises(ValueError, steps.score, data, cases)

    def test_admission(self):
        reply = SimpleNamespace(done=True, text="7", state="closed", tokens=5)
        self.assertIsNone(native.accepted([9, 8, 35, 1055, 2], reply, "6"))
        self.assertEqual(native.accepted([9, 8, 35, 1055, 2], reply, "7"), [9, 8])
        reply.state = "limit"
        self.assertIsNone(native.accepted([9, 8, 35, 1055, 2], reply, "7"))
        self.assertRaises(ValueError, native.paired, [[100, 2], None, None, None], 1)
        self.assertRaises(ValueError, native.paired, [[100, 20], None], 1)

    def test_pair_replacement(self):
        saved = [[9, 7], [8, 5], [1, 7], None]
        kept = native.paired(saved, 1)
        self.assertEqual(kept["ordering"], {})
        initial = [[[], [[[n, 34], [8, 9, 35, 100 + n, 2]] for n in range(12)]]]
        new = native.replace(initial, kept, tuple(native.SKILLS))
        a, b = initial[0][1], new[0][1]
        self.assertEqual([j for j in range(12) if a[j] != b[j]], [4, 5])
        self.assertEqual(b[4][1], [9, 7, 35, 104, 2])
        self.assertEqual([v[0] for v in a], [v[0] for v in b])
        self.assertEqual([v[1][-3:] for v in a], [v[1][-3:] for v in b])


class DistillTests(TestCase):
    def test_unchanged_answer(self):
        import rule_recover_self as s

        a = (
            steps.tokens("11*10=110. 110-1-4-9=96. 96-8")
            + [35]
            + steps.tokens(" 88")
            + [2]
        )
        wanted = (
            steps.tokens("11*10=110. 110-1=109. 109-4=105. 105-9=96. 96-8")
            + [35]
            + steps.tokens(" 88")
            + [2]
        )
        self.assertEqual(s.expand(a), wanted)
        self.assertRaises(ValueError, s.expand, a[:-2] + [1049, 2])
        self.assertRaises(ValueError, s.expand, [1048] + a)
        self.assertEqual(
            s.training_groups(list(range(12))),
            ([0, 1, 2, 3, 8, 9, 10, 11], [4, 5], [6, 7]),
        )
        self.assertRaises(ValueError, s.training_groups, [1])

    def test_activation_and_rollback(self):
        import torch

        import rule_recover_residual as r
        import rule_recover_self as s

        group = [([1, 10, 34], [40, 31, 2]), ([2, 12, 3, 34], [40, 2])]
        a, _ = r.indices(group, "input", "cpu")
        b, _ = r.indices(group, "work", "cpu")
        self.assertEqual(a[1].tolist(), [0, 1, 0, 1, 2])
        self.assertEqual(b[1].tolist(), [2, 3, 4, 3, 4])
        self.assertRaises(ValueError, r.positions, group, "label")
        layer = torch.nn.Identity()
        base = torch.arange(30.0).view(2, 5, 3)
        ref = -base
        states = {}
        with r.patch(layer, b, ref[b]), r.capture([layer], [0], states):
            got = layer(base)
        self.assertTrue(torch.equal(got[a], base[a]))
        self.assertTrue(torch.equal(got[b], ref[b]))
        self.assertTrue(torch.equal(states[0], got))
        self.assertTrue(torch.equal(layer(base), base))
        self.assertAlmostEqual(float(s.normalized_error(got[b], base[b])), 4, places=5)
        self.assertAlmostEqual(
            float(s.normalized_error(got[a], 2 * base[a])), 0, places=5
        )

    def test_selection_uses_stronger_control_and_first_half_only(self):
        import rule_recover_residual as r

        def group(target):
            rows = [[q, k, [1.0] * 4, [3.0] * 4] for q in r.PHASES for k in r.SITES]
            rows[0][2:] = [[0.0] * 4, [0.0] * 4]
            rows[target][2:] = [[0.5] * 4, [2.0] * 4]
            return {
                "base": [2.0] * 4,
                "parent": [0.1] * 4,
                "digits": 36,
                "trials": rows,
            }

        parts = [group(2), group(4)]
        self.assertEqual(r.selection(parts), ["input", 25])
        self.assertEqual(r.selection(parts[::-1]), ["work", 19])
        self.assertRaises(ValueError, r.summarize, parts[:1])
        parts[0]["trials"][0][2][0] = float("nan")
        self.assertRaises(ValueError, r.summarize, parts)

    def test_deployment_dependencies(self):
        import rule_recover_self as s

        t = steps.trial
        self.assertEqual(tuple(s.SKILLS), s.fit.FAMILIES["self"])
        jobs = list(t.followup(steps.BASE, "self"))
        self.assertEqual(len({j.key for j in jobs}), 21)
        self.assertIn(s.residual.DONE, jobs[0].requires)
        for j in jobs[1:]:
            self.assertIn(s.fit.marker(steps.BASE, "self"), j.requires)
            if j.command[-1] == "fresh":
                self.assertIn(t.marker(steps.BASE, t.SELF_RESET, "year"), j.requires)
        self.assertRaises(ValueError, t.marker, "sequence8", "self-math", "direct")

    def test_earlier_steps(self):
        import rule_recover_prefix as p

        expr, _, _, n, last = steps.calculation("10 10 2 1 3 4 5", "85", 0)
        items = list(p.variants(expr, n, last))
        self.assertEqual(len(set(items[0][0])), 1)
        self.assertEqual(items[-1][1], "90")
        self.assertEqual(items[-1][0][1], "10*10=100. 94-4=")
        self.assertEqual(p.label(steps.tokens("90."), "90"), "correct")
        self.assertEqual(p.label(steps.tokens("90"), "90"), "invalid")
        self.assertEqual(p.label(steps.tokens("901."), "90"), "wrong")

    def test_residual_training_only_moves_selected_segment(self):
        from unittest.mock import patch

        import torch

        import rule_recover_self as s
        from rule_recover_residual import indices

        group = [[[1, 34], [9, 2]]] * 12
        layer = torch.nn.Identity()
        trainable = torch.nn.Parameter(torch.ones(2, 3, 2))
        spec = {}
        for phase in s.residual.PHASES:
            ix, _ = indices(group[4:6], phase, "cpu")
            ref = torch.zeros_like(trainable[ix])
            ref[:, 0] = 1
            spec[phase] = (0, ix, ref, torch.tensor(1.0))
        f = SimpleNamespace(refs={0: spec}, best="work")

        def objective(engine, samples, reason):
            return layer(trainable).sum() * 0 + 1

        with (
            patch.object(s.fit, "group_loss", objective),
            patch.object(s.m.base.core, "layers_of", return_value=[layer]),
        ):
            for method, expected in [
                ("self-best", [False, True, True]),
                ("self-other", [True, False, False]),
                ("self-both", [False] * 3),
            ]:
                trainable.grad = None
                result = s.Study.update(f, None, method, 0, (group, group))
                self.assertAlmostEqual(result[1], 1, places=6)
                self.assertEqual(trainable.grad.any(dim=-1)[0].tolist(), expected)
                self.assertEqual(len(layer._forward_pre_hooks), 0)

    def test_repeated_context_controls(self):
        import rule_recover_repeat as r

        q = SimpleNamespace(prompt="13 12 8 4 3 9 12", answer="120")
        probes = r.contexts(q, 0)
        self.assertEqual(tuple(probes), r.MODES)
        self.assertEqual(probes["first"][1], "148")
        self.assertEqual(probes["chain"][1], "132")
        self.assertEqual(probes["changed"][1], "133")
        self.assertEqual(probes["unaided"], ([], "120"))
        self.assertTrue(probes["example-last"][0][-6:] == probes["chain"][0][-6:])
        self.assertNotEqual(probes["example-last"][0], probes["chain"][0])
        self.assertTrue(probes["chain"][0][-1] == steps.tokens("=")[0])
        self.assertEqual(
            len({len(probes[k][0]) for k in ("chain", "changed", "example-last")}), 1
        )
        q.answer = "121"
        self.assertRaises(ValueError, r.contexts, q, 0)

    def test_repeated_groups_paired(self):
        import rule_recover_repeat as r

        cases = [(1, [], {}), (2, [], {})]
        d = {m: [[1, "correct"], [2, "wrong"]] for m in r.MODES}
        d["changed"] = [[1, "wrong"], [2, "correct"]]
        self.assertEqual(r.score(d, cases)["changed"]["both"], 0)
        d["changed"].reverse()
        self.assertRaises(ValueError, r.score, d, cases)
        self.assertEqual(len(tuple(r.jobs())), 4)
        self.assertEqual(len(tuple(r.jobs(True))), 6)

    def test_secondary_draw_design(self):
        import rule_recover_holdout as h

        initial = set(h.FILES)
        self.assertFalse(initial & set(h.FOLLOWUPS))
        self.assertEqual(len(initial), 10)
        self.assertEqual(set(h.FOLLOWUPS), set(h.REFERENCES))
        for task in h.trials(h.FOLLOWUPS):
            key = task.command[-1]
            control = h.REFERENCES[key]
            self.assertIn(control, initial)
            self.assertIn(h.marker(control), task.requires)
            self.assertIn(h.marker(h.FILES[-1]), task.requires)
            self.assertIn(h.marker(h.TEACHER), task.requires)
            initial.add(key)
        self.assertEqual(len(initial), 19)
