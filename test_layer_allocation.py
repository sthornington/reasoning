import unittest

import layer_allocation as a
import layer_reserve as reserve
import layer_runtime as rt
import layer_trial as t


class LayerAllocation(unittest.TestCase):
    def test_recovery_is_paired(self):
        self.assertEqual(
            reserve.transitions(set("abcde"), set("abcf"), set("af"), set("bdeg")),
            ["1/2", "2/2", 1, 1],
        )

    def test_deliberating_adapter_pairs(self):
        jobs = list(reserve.jobs(reserve.ADAPTERS))
        self.assertEqual(len({j.marker for j in jobs}), 5)
        existing = {j.marker for j in reserve.lora.jobs()} | {
            j.marker for j in reserve.jobs()
        }
        for k, job in zip(reserve.ADAPTERS, jobs, strict=True):
            self.assertEqual(job.marker, reserve.marker(k))
            self.assertNotIn(job.marker, existing)
            self.assertIn(reserve.lora.DONE, job.requires)
            self.assertIn(reserve.marker(t.BASE), job.requires)
            self.assertIn(reserve.marker("teacher"), job.requires)
            self.assertIn(reserve.lora.marker("cut"), job.requires)
        self.assertRaises(ValueError, list, reserve.jobs(("teacher",)))

    def test_deliberation_boundary_vs_unfinished(self):
        record = {
            "plan": {"role": "cut-joint"},
            "rows": [
                {"length": 744, "done": True, "correct": True},
                {"length": 768, "done": False, "correct": False},
                {"length": 45, "done": True, "correct": False},
            ],
            "calls": [
                [1.2, [(744, "limit"), (768, "limit"), (45, "early")]],
                [0.1, [(270, "closed")]],
            ],
        }
        self.assertEqual(reserve.completion(record), [1, "519.0", 0, 2, 1, 1])
        record["rows"][0]["length"] += 1
        self.assertRaises(ValueError, reserve.completion, record)

    def test_equal_budget(self):
        old = [list(range(24, 33)) for _ in range(26)]
        plans = {
            "Top four": [0, 1, 14, 24],
            "Bottom four": [4, 9, 10, 15],
            "Random four": [14, 20, 21, 25],
        }
        self.assertEqual(
            a.allocate(old, list(range(19)), plans),
            a.allocate(old, list(reversed(range(19))), plans),
        )
        data = a.allocate(old, list(range(19)), plans)
        self.assertEqual(set(data), set(a.ARMS))
        donors = set(range(19)).difference(*plans.values())
        self.assertEqual(sum(map(len, data["donors"])), 30 * 9)
        for arm, label in a.PLACEMENTS.items():
            moved = data["move-" + arm]
            raised = data["add-" + arm]
            self.assertEqual(sum(map(len, moved)), 26 * 9)
            self.assertEqual(sum(map(len, raised)), 22 * 9)
            for i in range(26):
                if i in plans[label]:
                    self.assertEqual(moved[i], [])
                    self.assertEqual(raised[i], [])
                elif i in donors:
                    self.assertEqual(moved[i], data["move-high"][i])
                    self.assertEqual(moved[i], data["donors"][i])
                    self.assertEqual(moved[i], list(range(33 - len(moved[i]), 33)))
                    self.assertGreater(len(moved[i]), 9)
                else:
                    self.assertEqual(moved[i], old[i])
        self.assertRaises(ValueError, a.allocate, old, [], plans)
        self.assertRaises(
            ValueError,
            a.allocate,
            old,
            list(range(19)),
            {**plans, "Top four": [2, 2, 6, 8]},
        )
        self.assertRaises(ValueError, a.allocate, old[:-1], list(range(19)), plans)

    def test_private_build_and_replay(self):
        text = "for (int i = 0; i < n_layer; ++i) {\n        auto & layer = layers[i];"
        changed = rt.per_layer(text)
        self.assertEqual(changed.count("hparams.n_ff(i)"), 1)
        self.assertRaises(ValueError, rt.per_layer, changed)
        self.assertRaises(ValueError, rt.per_layer, text + text)
        baseline = dict.fromkeys(("rooms", "measure", "tools", "logic", "rules"), 1)
        agreement = t.agreement(baseline, {**baseline, "measure": 2})
        self.assertFalse(agreement["measure"])
        self.assertEqual(sum(agreement.values()), 4)

    def test_schedule(self):
        jobs = [*a.jobs(), *t.jobs()]
        self.assertEqual(len({job.marker for job in jobs}), len(jobs))
        for job in jobs:
            if job.key.startswith("allocate-") and job.marker != a.marker(a.CONTROL):
                self.assertIn(a.m.DONE, job.requires)
            if job.key.startswith("layer-trial-move") or job.key.startswith(
                "layer-trial-add"
            ):
                self.assertIn(t.marker(a.CONTROL), job.requires)
                self.assertIn(
                    a.marker(job.key.removeprefix("layer-trial-")), job.requires
                )
