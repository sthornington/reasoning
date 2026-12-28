"""Counterfactual pairing, direct deletion, and independent behavior checks."""

import unittest

import torch

import campaign
import capacity_live as live
import channel_contrast as c


class TestContrast(unittest.TestCase):
    def test_partners_and_marginals(self):
        ordinary = torch.arange(136 * 16).view(-1, 1)
        start = 1000 + torch.arange(64).view(-1, 1)
        for rotated in (False, True):
            raw, early, late, tools = c.groups(ordinary, start, rotated)
            self.assertIs(raw, ordinary)
            last = ordinary[15::16]
            for a, changes in ((start, early), (last[:64], late)):
                partners = a[::2] - changes
                self.assertEqual(
                    sorted(partners.flatten().tolist()), a[1::2].flatten().tolist()
                )
                for i, v in enumerate(partners):
                    actual = i // 4 * 4 + (i + rotated) % 4
                    self.assertEqual(int(v), int(a[actual * 2 + 1]))
            for i, diff in enumerate(tools):
                right = 88 + i // 24 * 24 + (i + 2 * rotated) % 24
                self.assertEqual(int(diff), int(last[64 + i] - last[right]))

    def test_exchanges_predict_recomputed_losses(self):
        rng = torch.Generator().manual_seed(734)
        a, b, w = (
            torch.randn((n, 32), generator=rng, dtype=torch.float64)
            for n in (136 * 16, 64, 12)
        )
        # Correlate adjacent channel pairs with opposing output directions.
        for x in (a, b):
            x[:, 1::2] += x[:, ::2] * 0.95
        w[:, 1::2] -= w[:, ::2]
        base = c.j.d.ordered_keep(
            torch.arange(32), a.square().sum(0) * w.square().sum(0), 17
        ).tolist()
        outputs = list(c.plans(a, b, w, base, base))
        self.assertEqual(len(outputs), 2)
        for rotated, (idx, details) in enumerate(outputs):
            self.assertEqual(c.j.replay(base, details["steps"], 32), idx.tolist())
            self.assertEqual(details["joint"], [1.0] * 4)
            self.assertTrue(details["steps"])
            self.assertLess(details["final"], 2)

            def ratio(x, idx=idx):
                def residual(kept):
                    return ((x @ w.T - x[:, kept] @ w[:, kept].T) ** 2).sum().item()

                return residual(idx) / residual(base)

            for mode, key in ((False, "matched"), (rotated, "fitted")):
                for x, value in zip(c.groups(a, b, mode), details[key], strict=True):
                    self.assertAlmostEqual(ratio(x), value)
        with self.assertRaises(ValueError):
            list(c.plans(a, b, w, base[::-1], base))

    def test_all_panels_follow_selection(self):
        plan = list(campaign.plan())
        self.assertEqual(set(c.m.CONTRAST), set(c.GROUP))
        for n, source in c.SOURCES.items():
            task = c.job(n)
            self.assertEqual(plan.count(task), 1)
            self.assertEqual(task.requires, (source.DONE,))
            self.assertLess(plan.index(source.job()), plan.index(task))
            for panel in live.PANELS:
                for trial in live.jobs(panel, c.keys(n)):
                    self.assertIn(c.marker(n), trial.requires)
                    self.assertEqual(plan.count(trial), 1)
                    self.assertLess(plan.index(task), plan.index(trial))

    def test_earlier_rows_keep_the_sequence_and_shift_only_endpoints(self):
        ids = torch.cat([torch.arange(64), torch.arange(136)])
        pos = torch.arange(200) + 25
        rows, cols = c.positions((ids, pos), timing=False)
        r, t = c.positions((ids, pos), timing=True)
        self.assertTrue(torch.equal(rows, r[:-200]))
        self.assertTrue(torch.equal(cols, t[:-200]))
        self.assertTrue(torch.equal(ids, r[-200:]))
        self.assertTrue(torch.equal(pos - 16, t[-200:]))
        self.assertTrue(torch.equal(cols[:-64][15::16], pos[64:]))
        self.assertTrue(torch.equal(cols[-64:], pos[:64]))
        with self.assertRaises(ValueError):
            c.positions((ids.flip(0), pos), timing=True)
        pos[0] = 15
        with self.assertRaises(ValueError):
            c.positions((ids, pos), timing=True)

    def test_distinct_states_are_scored_on_true_pairs(self):
        rng = torch.Generator().manual_seed(927)
        raw, start, earlier, w = [
            torch.randn(n, 16, generator=rng, dtype=torch.float64)
            for n in (136 * 16, 64, 200, 7)
        ]
        endpoints = torch.cat([start, raw[15::16]])
        initial = c.j.d.ordered_keep(
            torch.arange(16), raw.square().sum(0) * w.square().sum(0), 8
        ).tolist()
        true = c.groups(raw, start, False)
        results = list(c.plans(raw, start, w, initial, initial, earlier=earlier))
        for (idx, info), pts in zip(results, (endpoints, earlier), strict=True):
            states = c.states(raw, pts)
            self.assertTrue(torch.equal(states[1], pts[:64]))
            self.assertTrue(torch.equal(states[2], pts[64:128]))
            self.assertTrue(
                torch.equal(states[3], torch.cat([pts[128:176], pts[152:]]))
            )
            for name, group in (("matched", true), ("fitted", states)):
                for v, score in zip(group, info[name], strict=True):
                    full = v @ w.T
                    loss = (full - v[:, idx] @ w[:, idx].T).square().sum()
                    ref = (full - v[:, initial] @ w[:, initial].T).square().sum()
                    self.assertAlmostEqual(score, float(loss / ref))

    def test_timing_requires_frozen_original_at_same_width(self):
        plan = list(campaign.plan())
        self.assertEqual(set(c.m.TIMING), set(c.TIMING))
        for n in c.SOURCES:
            job = c.job(n, timing=True)
            self.assertEqual(job.requires, (c.marker(n),))
            self.assertLess(plan.index(c.job(n)), plan.index(job))
            self.assertEqual(plan.count(job), 1)
            for panel in live.PANELS:
                for q in live.jobs(panel, c.keys(n, timing=True)):
                    self.assertIn(job.marker, q.requires)
                    self.assertLess(plan.index(job), plan.index(q))
                    self.assertEqual(plan.count(q), 1)


class GameBreakdown(unittest.TestCase):
    def test_identical_prompt_with_mixed_outcomes_and_strict_final(self):
        from capacity_report import game_breakdown

        cases = [("ABC", "123", "123")] * 6
        # An unseen target change must not split identical second-turn prompts.
        cases[1] = ("ABC", "123", "231")
        records = [
            {"moves": "A", "done": True, "correct": False},
            {"moves": "AB", "done": True, "correct": False, "final": "B, C, A"},
            {"moves": "AB", "done": True, "correct": False, "final": "BCA"},
            {"moves": "AB", "done": True, "correct": True, "final": "ABC"},
            {"moves": "AB", "done": True, "correct": False, "final": "ABD"},
            {"moves": "AB", "done": False, "correct": False, "final": ""},
        ]
        self.assertEqual(
            game_breakdown(records, cases), [6, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
        )
        del records[2]["final"]
        self.assertEqual(game_breakdown(records, cases)[-4:], ["–", "–", "–", 1])

    def test_reject_missing_or_inconsistent_game_scores(self):
        from capacity_report import game_breakdown

        layouts = [("ABC", "123", "123")]
        with self.assertRaises(ValueError):
            game_breakdown([], layouts)
        with self.assertRaises(ValueError):
            game_breakdown(
                [{"moves": "AB", "done": True, "correct": True, "final": "BCA"}],
                layouts,
            )
