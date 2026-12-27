import unittest

import torch

import selective_edit as e


class SelectiveTests(unittest.TestCase):
    def test_input_choice(self):
        a = torch.ones(2, 3, dtype=torch.float64)
        target = torch.diag(torch.tensor([3.0, 0.0, 1.0], dtype=a.dtype))
        protected = torch.diag(torch.tensor([0.0, 3.0, 2.0], dtype=a.dtype))
        result = e.fit_inputs(a, target, protected, protected)
        torch.testing.assert_close(result, a @ target / (3 + 3 * e.RIDGE))
        self.assertRaises(
            ValueError, e.fit_inputs, a, target, protected[:-1], protected
        )
        self.assertRaises(
            ValueError, e.fit_inputs, a, target * 0, protected * 0, protected * 0
        )

    def test_override_removes_on_failure(self):
        module = torch.nn.Linear(4, 3, bias=False)
        x = torch.randn(4, 4)
        y = module(x).detach()
        w = torch.randn_like(module.weight)
        for physical in (False, True):
            with (
                self.assertRaises(RuntimeError),
                e.override({"m": module}, {"m": w}, physical),
            ):
                self.assertTrue(
                    torch.equal(module(x), torch.nn.functional.linear(x, w))
                )
                raise RuntimeError("deliberate")
            self.assertTrue(torch.equal(module(x), y))

    def test_independent_prompts(self):
        groups = [e.examples(s) for s in ("fit", "check")]
        self.assertEqual(
            [list(map(len, g)) for g in groups], [[144, 128, 32], [72, 64, 16]]
        )
        texts = [r["user"] for g in groups for part in g[:2] for r in part]
        work = [q.prompt for g in groups for q in g[2]]
        self.assertEqual(len(set(texts + work)), len(texts + work))

    def test_matched_norm(self):
        module = torch.nn.Linear(5, 4, bias=False)
        with torch.no_grad():
            module.weight.zero_()
        a = torch.arange(1, 41, dtype=torch.float32).view(8, 5)
        b = torch.eye(4, 8)
        target = torch.diag(torch.arange(1, 6, dtype=torch.float32))
        data = e.weights(module, a, b, [target, torch.eye(5), torch.eye(5)])
        initial, selective, scale = (data[k] for k in ("full", "selective", "scale"))
        torch.testing.assert_close(initial, e.s.GAIN * (b @ a))
        torch.testing.assert_close(scale.norm(), selective.norm())
        torch.testing.assert_close(scale / scale.norm(), initial / initial.norm())
        self.assertFalse(torch.allclose(scale, selective))
        self.assertFalse(module.weight.count_nonzero())

    def test_revision_counterfactuals(self):
        import re

        import route_revision as revision
        from selective_report import revision_scores

        correct = []
        cached = []
        for i, t in enumerate(revision.fresh()):
            start, n = re.search(
                r"Begin on (\w). Where are you immediately after step (\d)", t.prompt
            ).groups()
            answer = start
            for line in t.prefix.splitlines()[: int(n)]:
                answer = dict(re.findall(r"([A-Z]) -> ([A-Z])", line))[answer]
            self.assertEqual(t.gold, answer)
            correct.append({"done": True, "answer": answer})
            cached.append(correct[i - i % 2])
        self.assertEqual(revision_scores(correct)[0], [192, 0, 48, 48, 48, 16])
        self.assertEqual(revision_scores(cached)[0], [144, 0, 48, 0, 0, 0])
        correct[0] = {"done": False, "answer": ""}
        self.assertEqual(revision_scores(correct)[0], [191, 1, 47, 48, 47, 15])

    def test_revision_jobs(self):
        import route_revision as v

        jobs = list(v.jobs())
        self.assertEqual(len(set(v.STUDENTS.values())), 8)
        self.assertEqual(len({j.key for j in jobs}), 18)
        self.assertEqual(len({j.marker for j in jobs}), 18)
        for k in v.STUDENTS:
            direct = next(j for j in jobs if j.marker == v.marker(k, "direct"))
            long = next(j for j in jobs if j.marker == v.marker(k, "deliberating"))
            self.assertIn(direct.marker, long.requires)
            self.assertIn(v.TEACHER, long.requires)
            self.assertNotIn(v.TEACHER, direct.requires)
