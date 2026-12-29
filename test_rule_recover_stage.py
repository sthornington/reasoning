import copy
from unittest import TestCase

import rule_recover_stage as s


class Rebuild(TestCase):
    def test_full_distribution_gradient(self):
        import torch

        torch.manual_seed(81)
        x = torch.randn(5, 7, requires_grad=True)
        y = torch.randn(5, 7, requires_grad=True)
        labels = torch.tensor([1, 3, 0, 2, 4])
        weight = torch.tensor([0.0, 0.1, 0.3, 0.4, 0.2])
        loss, hard, soft = s.objective(x, labels, weight, y)
        self.assertAlmostEqual(
            float(loss.detach()), float((hard + soft).detach()) / 2, places=6
        )
        loss.backward()
        target = torch.nn.functional.one_hot(labels, 7)
        expected = weight[:, None] * (
            x.detach().softmax(1) - 0.5 * (y.detach().softmax(1) + target)
        )
        torch.testing.assert_close(x.grad, expected)
        self.assertIsNone(y.grad)
        self.assertAlmostEqual(s.objective(x, labels, weight, x)[2].item(), 0, places=6)
        self.assertAlmostEqual(
            s.objective(x, labels, weight, None)[0].item(), hard.item()
        )
        self.assertRaises(ValueError, s.objective, x, labels, weight, y[:2])

    def test_two_stages_use_one_adapter(self):
        import torch

        torch.manual_seed(87)
        a, b, c, d = (
            torch.randn(2, 4, 5),
            torch.randn(2, 7, 4),
            torch.randn(2, 4, 5),
            torch.randn(2, 7, 4),
        )
        pairs = s.join(list(zip(a, b)), list(zip(c, d)))
        x = torch.randn(6, 5)
        fn = s.fit.down_lora.adapter
        for i, (u, v) in enumerate(pairs):
            torch.testing.assert_close(
                fn(x, u, v), fn(x, a[i], b[i]) + fn(x, c[i], d[i])
            )
        self.assertRaises(ValueError, s.join, [(a[0], b[0])], [(c[0, :2], d[0])])

    def test_certification(self):
        def fake(i, k):
            return {
                "parameters": s.size(k),
                "bytes": s.size(k) * 2 + 512,
                "sha256": str(i),
                "losses": [[0.0, 1.0]] * (43 if k in (s.HARD, s.SOFT) else 44),
                "soft": [[4, 0 if k == s.SOFT else 1, 2.0, 2.0]] * 8,
                "intact": [[4, 1, 2.0, 2.0]] * 8,
            }

        data = {
            "files": {k: fake(i, k) for i, k in enumerate(s.ARMS)},
            "checks": [[0.0, 0.0]] * 16,
        }
        s.validate(data)
        for fault in [
            {"bytes": 1},
            {"losses": []},
            {"parameters": 1},
            {"soft": [[4, 4, 2.0, 2.0]] * 8},
            {"intact": [[4, 1, 2.0, float("nan")]] * 8},
        ]:
            broken = copy.deepcopy(data)
            broken["files"][s.GUARD].update(fault)
            self.assertRaises(ValueError, s.validate, broken)

    def test_paths_and_rollback(self):
        import rule_recover_holdout as h

        t = h.trial
        jobs = list(t.followup(s.BASE, "stage")) + list(h.trials(h.STAGED))
        self.assertEqual(len({j.marker for j in jobs}), 23)
        self.assertEqual(jobs[0].marker, s.DONE)
        for name in s.ARMS:
            for panel in t.live.PANELS:
                reset = t.job(s.BASE, t.ROLLBACK["stage"], panel)
                self.assertIn(t.marker(s.BASE, name, panel), reset.requires)
                self.assertIn(reset.marker, t.job(s.BASE, name, "fresh").requires)
            job = next(h.trials([name]))
            self.assertIn(t.marker(s.BASE, name, "fresh"), job.requires)
        self.assertRaises(ValueError, s.fit.marker, "sequence8", "stage")

    def test_optimistic_completion_respects_known_wrong_answers(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        import rule_recover_holdout as h
        from skills_probe import digest

        flags = [(1, 1), (1, 1), (1, 1), (0, 0), (1, 0), (0, 0), (1, 1), (1, 1)]
        cases = [
            SimpleNamespace(
                uid=f"{i // 2}-{i % 2}",
                domain="evidence" if i >= 6 else "order",
                answer="x",
            )
            for i in range(len(flags))
        ]
        data = {
            "digest": digest(cases),
            "rows": [
                {
                    "uid": q.uid,
                    "domain": q.domain,
                    "done": bool(ok),
                    "correct": bool(right),
                    "pred": "x" if right else ("y" if ok else ""),
                }
                for q, (ok, right) in zip(cases, flags, strict=True)
            ],
            "calls": [(1.0, [(10, "closed" if ok else "limit") for ok, _ in flags])],
            "games": [],
        }
        scores = {"answers": 5, "groups": {"evidence": {"3"}}, "pairs": {"0", "3"}}
        teacher = {**scores, "pairs": {"0", "1", "2", "3"}}
        with (
            patch("rule_sequence_games.partition", return_value=[0] * 9),
        ):
            self.assertEqual(
                h.completion_row("x", data, scores, teacher, cases, []),
                "| x | 5 | 2 | 2 | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |",
            )
