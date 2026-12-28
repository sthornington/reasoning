"""Test mapped sites, state pairing, strict transfer criteria and worker dependencies."""

import copy
import unittest
from unittest.mock import patch

import month_depth as d
from skills_probe import digest


def sample():
    (late, early), adjacent = d.sites("student")

    def profile(effect=0, correct=12):
        return {
            "pair": "c" * 64,
            "margin": [4 - effect, -2 + effect] * 24,
            "correct": [v for i in range(24) for v in (True, i < correct)],
        }

    return {
        "selected": [late, early],
        "raw": profile(2),
        "scan": {late: profile(4, 15), early: profile(2)},
        "control": {site: profile(2) for site in (late, early)},
        "adjacent": {k: profile(3) for k in adjacent},
        "edits": {
            late: {"lower": profile(2), "raise": profile(2)},
            early: {"lower": profile(3, 14), "raise": profile(2)},
        },
    }


class MonthDepth(unittest.TestCase):
    def test_sites(self):
        for role, ids in zip(d.c.DEPTH, ((23, 8), (30, 11), (36, 12)), strict=True):
            selected, adjacent = d.sites(role)
            self.assertEqual(selected, [f"mlp-{v}" for v in ids])
            self.assertEqual(len(set(selected + adjacent)), 6)

    def test_predictions_and_ceiling(self):
        r = sample()
        self.assertEqual(d.summarize(r)[0][-2:], ["Yes", "Yes"])
        self.assertEqual(d.summarize(r)[1], [12, 15, 3, 0, "Yes"])
        self.assertEqual(d.summarize(r)[2][-1], "Yes")
        late, early = r["selected"]
        r["adjacent"]["mlp-24"] = r["scan"][late]
        r["edits"][early]["lower"]["correct"][0] = False
        r["scan"][late]["correct"][1] = False
        a, b, c = d.summarize(r)
        self.assertEqual(a[-2:], ["Yes", "No"])
        self.assertEqual(b[-1], "No")
        self.assertEqual(c[-1], "No")
        r["raw"]["correct"] = [True] * 48
        self.assertEqual([t[-1] for t in d.summarize(r)[1:]], ["No"] * 2)
        r["scan"][late] = r["raw"]
        r["edits"][early]["lower"] = r["raw"]
        self.assertEqual([t[-1] for t in d.summarize(r)[1:]], ["Ceiling"] * 2)

    def test_verify(self):
        sites, nearby = d.sites("student")
        cfg = {"sites": sites, "adjacent": nearby}
        data = {p: sample() for p in d.m.PANELS}

        def check():
            return d.verify({"spec": cfg, "data": data, "digest": digest(data)}, cfg)

        self.assertEqual(check(), data)
        del data["repeat"]["adjacent"]["mlp-7"]
        self.assertRaises(ValueError, check)
        data["repeat"] = copy.deepcopy(data["original"])
        data["repeat"]["adjacent"]["mlp-7"]["margin"].pop()
        self.assertRaises(ValueError, check)

    def test_effect_signs_in_report(self):
        from pathlib import Path

        with (
            patch.object(d, "marker", return_value=Path(__file__)),
            patch.object(d, "checked", return_value={"original": sample()}),
        ):
            rows = d.report()
        self.assertIn(
            "| 3B | original | scan | mlp-23 | -2.000 | +2.000 | 24 | 0 | 0 | 15 | 3 | 0 |",
            rows,
        )
        self.assertEqual(sum("| adjacent |" in line for line in rows), 12)
        self.assertEqual(sum("| ×0.75 |" in line for line in rows), 6)

    def test_dependencies(self):
        import campaign

        jobs = list(campaign.plan())
        positions = {job.marker: i for i, job in enumerate(jobs)}
        for job in d.jobs():
            self.assertEqual(job, jobs[positions[job.marker]])
            for prior in job.requires:
                self.assertLess(positions[prior], positions[job.marker])
