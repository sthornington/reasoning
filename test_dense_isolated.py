from unittest import TestCase
from unittest.mock import patch

import dense_isolated_report as report
import dense_isolated_trial as i


class Isolated(TestCase):
    def test_no_hidden_adapter(self):
        k = i.f.LAYOUTS[0]
        with (
            patch.object(i.v, "config", side_effect=lambda *a: {"adapter": "old"}),
            patch.object(i.edit, "records", return_value={"files": {k: "new"}}),
            patch.object(i, "read", return_value={"digest": "abc"}),
        ):
            for m in i.ORDER:
                tools = i.config(i.key(k, m), i.v.TOOLS)
                reason = i.config(i.key(k, m), i.v.THINK)
                if m == i.ONLY:
                    self.assertEqual(tools["adapter"], "new")
                    self.assertEqual(reason["adapter"], "new")
                else:
                    self.assertIsNone(tools["adapter"])
                    self.assertNotIn("adapter", reason)

    def test_effective_product_is_unchanged(self):
        import numpy as np

        s = i.edit.s
        l, r = s.f.f.names(s.d.SITE)
        rng = np.random.default_rng(28)
        a, b, x, y = [
            rng.normal(size=shape).astype("<f2")
            for shape in ((4, 16), (9, 4), (4, 16), (9, 4))
        ]
        prior = {l: a, r: b, "other": a}
        merged = s.add_rows(prior, x, y)
        alone = i.edit.extract(prior, merged)
        self.assertEqual(set(alone), {l, r})
        self.assertTrue(
            np.allclose(
                merged[r].astype(float) @ merged[l],
                2 * b.astype(float) @ a + alone[r].astype(float) @ alone[l],
            )
        )
        merged[r][0, 0] += 1
        with self.assertRaises(ValueError):
            i.edit.extract(prior, merged)

    def test_lengths(self):
        rows = [
            {"correct": True, "done": True, "length": j}
            for j in [24, 25, 740, 741] * 56
        ]
        self.assertEqual(report.lengths({"rows": rows})[:-1], [224, 224, 382.5, 56, 56])
        with self.assertRaises(ValueError):
            report.lengths({"rows": rows[:-1]})

    def test_requires_stable_baseline(self):
        jobs = [*i.jobs(i.v.TOOLS), *i.jobs(i.v.THINK)]
        self.assertEqual(len({j.key for j in jobs}), 12)
        for k in i.f.LAYOUTS:
            for task in (i.v.TOOLS, i.v.THINK):
                prev = (
                    i.edit.DONE
                    if task == i.v.TOOLS
                    else i.marker(k, i.REOPEN, i.v.TOOLS)
                )
                for m in i.ORDER:
                    job = next(j for j in jobs if j.marker == i.marker(k, m, task))
                    self.assertIn(prev, job.requires)
                    prev = job.marker

    def test_reordered_jobs_cover_all_files_exactly_once(self):
        import dense_reason_order as r

        hot, later = r.sequence()
        old = [*r.active.u.jobs(i.v.THINK), *r.active.transfer.jobs(i.v.THINK)]
        self.assertEqual(len(hot), 4)
        self.assertEqual(len(hot) + len(later), len(old))
        self.assertEqual(
            {(x.marker, x.command, x.key) for x in old},
            {(x.marker, x.command, x.key) for x in hot + later},
        )
        completed = set()
        markers = {x.marker for x in old}
        for item in hot + later:
            self.assertTrue((set(item.requires) & markers) <= completed)
            completed.add(item.marker)
        for live, both in zip(hot[::2], hot[1::2], strict=True):
            self.assertIn(live.marker, both.requires)
            self.assertEqual(live.command[-2], i.f.LIVE)
            self.assertEqual(both.command[-2], r.active.shared.SHARED)
