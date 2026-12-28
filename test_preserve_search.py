"""Verify paired reasoning constraints, selection replay, and physical trial ordering."""

import unittest

import torch

import preserve_search as s

p = s.p


def score(v=1):
    return {
        "answers": [[i == 0, 1.0 if i < 2 else -1.0] for i in range(p.N)],
        "actions": [
            [v, v, i == 0, i == 0] + ([v, False, False] if i % 4 >= 2 else [])
            for i in range(48)
        ],
    }


class Constraints(unittest.TestCase):
    def test_cooperation_counts_use_decisions_not_losses(self):
        from preserve_report import screen

        good = score(0.5)
        bad = score(0.1)
        bad["actions"][0][3] = False
        data = {
            "initial": score(),
            "options": [
                {"indices": ids, "score": value}
                for ids, value in (
                    ([0], good),
                    ([1], good),
                    ([2], bad),
                    ([0, 1], bad),
                    ([1, 2], good),
                    ([0, 2], bad),
                )
            ],
        }
        self.assertEqual(list(screen(data)), [(3, 3, 2, 2, 0, 0), (3, 3, 1, 1, 1, 1)])

    def test_identical_counts_different_successes(self):
        old = score()
        new = score(0.2)
        new["answers"][:4] = [[False, -1.0], [True, 1.0], [False, 1.0], [False, 1.0]]
        new["actions"][0], new["actions"][1] = new["actions"][1], new["actions"][0]
        self.assertEqual(p.losses(old, new), [1, 0, 1, 1])
        self.assertEqual(p.losses(new, old), [1, 0, 1, 1])
        new["answers"][1][1] = float("nan")
        self.assertRaises(ValueError, p.metrics, new)

    def test_match_count_and_fallback(self):
        baseline = score(2)
        compatible = score()
        loses = score(0.3)
        loses["answers"][0][0] = False
        better = score(0.2)
        better["answers"][1][1] = 0.0
        a = {"indices": [1, 2], "score": better}
        b = {"indices": [0], "score": loses}
        c = {"indices": [1], "score": compatible}
        self.assertEqual(s.choose(baseline, [a, b, c]), (c, b))
        original, control = s.choose(baseline, [a, b])
        self.assertEqual((original["indices"], control), ([], a))
        self.assertEqual(s.choose(score(), [c])[0]["indices"], [])

    def test_cooperation_can_rescue_failed_singles(self):
        def trial(ids):
            item = score(1 / (1 + len(ids)))
            if len(ids) == 1 or len(ids) > 2:
                item["actions"][0][3] = False
            return item

        moves = list(range(8))
        data = s.search(moves, trial)
        self.assertEqual(len(data["options"]), 8 + 26)
        picked, control = s.replay(data, moves)
        self.assertEqual(picked["indices"], [0, 1])
        self.assertEqual(control, picked)
        data["options"][-1]["indices"].reverse()
        self.assertRaises(ValueError, s.replay, data, moves)

    def test_pair_token_positions_and_termination(self):
        candidates = [([9, 8, 7], [1, 2, 3], 1, 4)] * p.N
        inp, labels, layout = next(p.batches(candidates, 0, 8, "cpu"))
        x, (rows, cols) = inp
        self.assertEqual(x[rows[1], : cols[1] + 1].tolist(), [9, 8, 7, 1])
        logits = torch.nn.functional.one_hot(labels, 8).float()
        logits[2, 5] = 2
        logits[4, 4] = 3
        self.assertEqual(
            p.answers(logits, labels, layout)[:3], [[False, 1], [False, -2], [True, 1]]
        )
        self.assertRaises(ValueError, p.answers, logits, labels, layout[1:])

    def test_reserved_questions_and_order(self):
        import campaign

        self.assertEqual(
            p.digest(p.questions()),
            "912dccfa8aae0f4c0dd4455b05d45ccc5478fd6aeb0a22ca16bb3df90a520098",
        )
        jobs = list(campaign.plan())
        pos = {j.key: i for i, j in enumerate(jobs)}
        self.assertEqual(len(pos), len(jobs))
        for n in s.t.WIDTHS:
            for guide in s.ARMS:
                task = s.job(guide, n)
                self.assertLess(pos[f"argument-{n}-{guide}"], pos[task.key])
                for model in s.keys(guide, n):
                    self.assertEqual(s.t.receipt(model), task.marker)
                    for kind in (
                        "state-tool-direct",
                        "independent-direct",
                        "independent-deliberating",
                        "layer-reserve",
                        "work-repeat",
                    ):
                        self.assertLess(pos[task.key], pos[kind + "-" + model])

    def test_replays_fewer_than_five_candidates(self):
        for n in range(6):
            pool = list(range(n))
            data = s.search(pool, lambda ids: score(1 / (1 + len(ids))))
            self.assertEqual(len(data["options"]), 2**n - 1)
            for result in s.replay(data, pool):
                self.assertEqual(result["indices"], pool)
