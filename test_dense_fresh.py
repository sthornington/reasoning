"""Test draw isolation, file prerequisites and shuffled token identities."""

import unittest
from unittest.mock import patch

import dense_fresh_trial as t

f, b = t.f, t.b


class Fresh(unittest.TestCase):
    def setUp(self):
        f.panel.cache_clear()
        self.addCleanup(f.panel.cache_clear)
        self.seeds = (190122, 820133)
        with patch.object(f, "excluded", return_value=set()):
            self.qs, self.games = f.panel(self.seeds)

    def test_overlap(self):
        self.assertEqual(len(self.games), 24)
        self.assertEqual(len(self.qs), 224)
        self.assertRaises(ValueError, f.panel, (12345, 12347))
        f.panel.cache_clear()
        with patch.object(f, "excluded", return_value={self.qs[-1].prompt}):
            self.assertRaises(ValueError, f.panel, self.seeds)

    def test_inputs(self):
        prompts = t.live.pr.prompts(self.qs, self.games)
        ids = [[j, 34] for j in range(len(prompts))]
        reg = {
            "binary": "binary",
            "files": {"parent-dual": {"model": "a", "adapter": "b"}},
            "budget": 768,
            "order": t.digest(b.indices(b.CHANGED)),
        }
        study = (
            (self.qs, self.games, dict(zip(prompts, ids, strict=True))),
            {"data": reg},
            t.digest((prompts, ids)),
        )
        with patch.object(t.p, "built", return_value={"binary": "binary"}):
            plans, positions = t.views("parent", "dual", study)
            a, z = (plans[key] for key in t.p.ORDERS)
            self.assertEqual(a[0]["inputs"], z[0]["inputs"])
            self.assertNotEqual(a[0]["cases"], z[0]["cases"])
            self.assertNotEqual(a[0]["layouts"], z[0]["layouts"])
            self.assertEqual(
                [positions[t.live.DIRECT, q.prompt] for q in z[1][0]],
                b.indices(b.CHANGED)[0],
            )
            ids[0][0] = 54
            self.assertRaises(ValueError, t.views, "parent", "dual", study)
        with patch.object(t.p, "built", return_value={"binary": "other"}):
            self.assertRaisesRegex(
                ValueError, "Changed comparison", t.views, "parent", "dual", study
            )

    def test_jobs(self):
        prep, teacher = f.jobs()
        self.assertIn(prep.marker, teacher.requires)
        files = list(t.jobs())
        self.assertEqual(len({j.marker for j in files}), 6)
        for (k, arm), job in zip(f.FILES, files, strict=True):
            self.assertIn(teacher.marker, job.requires)
            self.assertIn(f.reference(k, arm), job.requires)
            self.assertIn(f.SEAL, job.requires)
            self.assertEqual(job.command[0], "flock")

    def test_two_draws_cannot_hide_losses(self):
        import dense_fresh_report as r

        parent = (b.K, b.DUAL)
        edit = (b.K, b.JOINT)
        cut = (f.LAYOUTS[1], b.DUAL)

        def scores(a, z, games):
            return {
                **{key: set() for key in r.SKILLS},
                "draw 1": set(a),
                "draw 2": set(z),
                "order": set(a + z),
                "unaided": set(a + z),
                "games": set(games),
            }

        gold = scores("ab", "cd", "xy")
        results = {
            parent: scores("a", "c", "x"),
            edit: gold,
            cut: scores("a", "c", "y"),
        }
        stable = dict.fromkeys(results, True)

        def summary():
            return [
                line.split("|")[-2].strip()
                for line in r.comparisons(results, gold, stable)
                if line.startswith(("| Edit", "| Cut"))
            ][:2]

        self.assertEqual(summary(), ["pass", "fail"])
        results[edit] = scores("ab", "cd", "y")
        results[cut] = scores("a", "c", "x")
        self.assertEqual(summary(), ["fail", "pass"])
        results[edit] = scores("a", "cd", "x")
        self.assertEqual(summary(), ["fail", "pass"])
        stable[parent] = False
        results[edit] = gold
        self.assertEqual(summary(), ["fail", "fail"])
