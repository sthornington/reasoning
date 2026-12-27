"""The recorded source stays fixed while the required decision changes."""

import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import research_trial as trial
import threshold_shift as replay
from skills_probe import digest
from width_study import read


class ThresholdTest(unittest.TestCase):
    def test_controls(self):
        base = list(trial.cases())
        self.assertEqual(base, list(trial.cases(7)))
        self.assertTrue(all(x["q"].endswith(" 7.0?") for x in base))
        with self.assertRaises(ValueError):
            list(trial.cases(8.4))
        for cut in replay.CUTS:
            for ref, test in zip(base, trial.cases(cut), strict=True):
                self.assertEqual(
                    {**ref, "q": ref["q"].replace("7.0?", str(cut) + "?")}, test
                )

    def test_three_actions_with_known_boundary(self):
        items = list(trial.cases())
        catalog = {
            k: {"month": k, "magnitude": 6.5, "id": "mock"}
            for k in trial.MONTHS.values()
        }
        snap = digest([items, catalog, trial.CARDS, trial.SYSTEM])

        async def call(method, **kwargs):
            if method == "peak_event":
                self.assertEqual(set(kwargs), {"month"})
                return catalog[kwargs["month"]]
            self.assertEqual(method, "search_facts")
            self.assertEqual(set(kwargs), {"query"})
            idx = trial.TOPICS.index(kwargs["query"].removesuffix(" exhibit"))
            return [{"text": trial.CARDS[idx]}]

        # A policy always treating the value as above the threshold must
        # succeed at equality and fail on the other side.
        class Fixed:
            def generate(self, prompts, limit):
                result = []
                for (_, q), entry in zip(prompts, items, strict=True):
                    if "Catalog card" not in q:
                        answer = "FACT " + entry["name"]
                    elif "USGS" not in q:
                        answer = "WEB " + entry["month"]
                    else:
                        answer = (
                            ("YES " if entry["above"] else "NO ")
                            + entry["card"]
                            + " 6.5"
                        )
                    result.append((answer, 5, True))
                return result

        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(trial, "OUT", Path(root)),
        ):
            records = {}
            for cut in replay.CUTS:
                asyncio.run(
                    trial.assess(
                        Fixed(),
                        call,
                        str(cut),
                        snapshot=snap,
                        include_staged=False,
                        cutoff=cut,
                    )
                )
                for m in replay.MODES:
                    records["test", cut, m] = read(
                        Path(root) / str(cut) / (m + ".json")
                    )["rows"]
            for mode in replay.MODES:
                counts, fetched, complete = replay.counts(records, "test", mode)
                self.assertEqual(counts, [24, 0])
                self.assertEqual(len(fetched), 12)
                self.assertEqual(complete, set())
            with self.assertRaises(RuntimeError):
                asyncio.run(
                    trial.assess(
                        Fixed(),
                        call,
                        "other",
                        snapshot="wrong",
                        include_staged=False,
                        cutoff=6.5,
                    )
                )
            with self.assertRaises(ValueError):
                asyncio.run(
                    trial.assess(
                        Fixed(), call, "other", include_staged=False, cutoff=6.5
                    )
                )

    def test_launches(self):
        jobs = {j.key: j for j in replay.jobs()}
        self.assertEqual(len(jobs), 6)
        self.assertNotIn("flock", jobs["threshold-replay-teacher"].command)
        for k in replay.deploy.NAMES:
            j = jobs["threshold-replay-" + k]
            self.assertIn("flock", j.command)
            self.assertIn(replay.deploy.marker(k, replay.deploy.FMT), j.requires)
