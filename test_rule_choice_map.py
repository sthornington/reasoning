from unittest import TestCase
from unittest.mock import patch

import rule_anchor_trial as trial
import rule_choice_files as f
import rule_product_alone as alone
from test_rule_product_trade import toy

c = f.c


def decision(*success):
    return [[i in success, 0.3] for i in range(c.SIZE)]


def prediction(math, tool):
    return dict(zip(c.SKILLS, (decision(*math), decision(*tool)), strict=True))


class Choice(TestCase):
    def test_complete_and_stop(self):
        import torch

        from transfer import batch

        b = batch([([3, 5], [6, 4, 2]), ([4], [1, 2])], 0, "cpu")
        logits = torch.eye(7)[b[1][-1]]
        logits[2, 5] = 2
        self.assertEqual(c.hits(c.score(logits, b)), {1})
        logits[2, 5] = 0
        logits[3, 5] = 2
        self.assertEqual(c.hits(c.score(logits, b)), {0})
        logits[3, 5] = float("nan")
        self.assertRaises(ValueError, c.score, logits, b)

    def test_balanced_loss(self):
        x = [0, 1, 2]
        base = prediction(x, x)
        best = prediction([1, 2], [0, 1])
        bad = prediction([2], [*x, 4, 5])
        self.assertLess(c.rank(base, best), c.rank(base, bad))
        self.assertEqual(c.rank(base, bad)[:3], (2, 2, -2))
        kept, missing = list(range(24)), list(range(24, 32))
        with patch.object(c.g, "partitions", return_value=(kept, missing)):
            ind = dict.fromkeys(c.singles(), bad)
            ind["4"] = best
            ind["31"] = best
            combos = c.combinations(base, ind)
            self.assertEqual(combos["trim"], [[0, 1, 4], []])
            self.assertEqual(combos["r0-a0"], [[0, 1, 4], [24, 25, 31]])
            self.assertEqual(len(combos), 7)
            self.assertRaises(ValueError, c.gather, [0], [32])
            self.assertRaises(ValueError, c.gather, [0, 0], [30])

    def test_audit(self):
        prior = {
            "selection": {"remove-low": [2, 3, 4], "restore-high": [25, 26, 27]},
            "files": {},
        }
        base = prediction([1], [2])
        with patch.object(
            c.g, "partitions", return_value=(list(range(24)), list(range(24, 32)))
        ):
            singles = dict.fromkeys(c.singles(), base)
            choices = c.combinations(base, singles)
            choices.update(
                {"swap": [[2, 3, 4], [25, 26, 27]], "prior-trim": [[2, 3, 4], []]}
            )
            tests = dict.fromkeys(choices, base)
            tests["r2-a1"] = prediction([1, 2], [2])
            cohorts = {
                key: {
                    "baseline": base,
                    "tests": tests,
                    "singles": singles if key == "selection" else {},
                }
                for key in c.STAGES
            }
            data = {
                "choices": choices,
                "winner": "r2-a1",
                "cohorts": cohorts,
                "files": {},
            }
            for name, ref, key in zip(
                f.ARMS, ("trade-high", "trim-only"), ("r2-a1", "trim"), strict=True
            ):
                prior["files"][ref] = {
                    "bytes": 80,
                    "parameters": 40,
                    "widths": [24],
                    "adapter": 10,
                }
                data["files"][name] = {
                    **prior["files"][ref],
                    "tests": dict.fromkeys(c.STAGES, tests[key]),
                }
            f.validate(data, prior)
            data["winner"] = "r0-a0"
            self.assertRaises(ValueError, f.validate, data, prior)
            data["winner"] = "r2-a1"
            data["files"][f.ARMS[0]]["tests"]["check"] = base
            self.assertRaises(ValueError, f.validate, data, prior)

    def test_replay_and_rollback(self):
        import torch

        e, batch, wide, old = toy()
        batch[1][2, :] = 2
        with (
            torch.no_grad(),
            patch.object(c, "SITE", 0),
            patch.object(c.t.cut, "BLOCK", 2),
            patch.object(c.g, "partitions", return_value=([0, 1, 2, 3], [4, 5])),
        ):
            initial, _ = c.matrix_set(wide, old, [[], []])
            layer = c.q.core.layers_of(e)[0]
            c.q.core.assign(layer, initial)
            batches = dict.fromkeys(c.SKILLS, batch)
            change = [[1], [4]]
            _, records = c.survey(
                e, batches, wide, old, {c.TRIPLES[0]: change, "trim": [[1], []]}
            )
            self.assertNotEqual(records["baseline"], records["tests"][c.TRIPLES[0]])
            with self.assertRaises(RuntimeError), c.patch(e, wide, old, [[1], []]):
                self.assertEqual(layer.mlp.down_proj.in_features, 6)
                raise RuntimeError
            self.assertEqual(layer.mlp.down_proj.in_features, 8)
            with c.q.fit.attach(e, [0], [old]):
                self.assertEqual(c.measure(e, batches), records["baseline"])

    def test_jobs(self):
        self.assertIn(c.t.DONE, f.job().requires)
        self.assertEqual(len(list(trial.deployments(f, trial.CHOICE_RESET))), 8)
        for arm, j in zip(f.ARMS, alone.jobs(f.ARMS), strict=True):
            self.assertEqual(j.requires, (f.DONE, alone.marker("teacher")))
            self.assertEqual(alone.paths(arm), (f.model(arm), f.path(arm)))
            self.assertIn(
                trial.marker(f.PARENT, "fresh"), trial.job(arm, "fresh").requires
            )
