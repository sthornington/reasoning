"""Counterfactual isolation, task scoring and order checks with no stored output."""

import unittest
from unittest.mock import patch

import dense_boundary_trial as b
import dense_number_boundary_report as report

c = b.cases


def rows():
    return [
        [f"{q['gold']} {q['card']} {q['value'] / 10:.1f}", 9, True] for q in c.cases()
    ]


def data(actions):
    return {
        "trials": {
            k: {
                "rows": [list(x) for x in actions],
                "tokens": sum(x[1] for x in actions),
                "seconds": 1.0,
            }
            for k in b.e.ORDERS
        },
        "buffers": dict.fromkeys(("adapter", "model", "KV", "compute"), 3.0),
    }


class Boundaries(unittest.TestCase):
    def setUp(self):
        # Synthetic stand-in for the independent catalog listing.
        mock = patch.object(b.e.v.search.season.b, "load")
        self.addCleanup(mock.stop)
        mock.start().return_value.TOPICS = ["independent"]

    def test_cases(self):
        items = list(c.cases())
        self.assertEqual(len(items), 240)
        self.assertEqual(len({q["user"] for q in items}), 240)
        self.assertEqual(len({q["value"] for q in items if q["step"] == 0}), 12)
        self.assertEqual(sum(q["gold"] == "YES" for q in items), 120)
        a = rows()
        result = c.assess(a, 24)
        self.assertEqual(len(result["groups"]), 60)
        self.assertEqual(len(result["answered"]), 120)
        self.assertFalse(result["flips"])
        a[0][0] = a[0][0].replace("NO", "YES")
        result = c.assess(a, 24)
        self.assertEqual(len(result["groups"]), 59)
        self.assertEqual(len(result["flips"]), 1)
        a[0][0] = a[0][0][:3] + " 000 6.2"
        self.assertEqual(len(c.assess(a, 24)["grounded"]), 239)
        a[0][2] = False
        self.assertEqual(len(c.assess(a, 24)["answered"]), 119)
        a[0][1] = 25
        with self.assertRaises(ValueError):
            c.assess(a, 24)

    def test_edits(self):
        samples = []
        for q in c.cases():
            p = [
                1,
                17,
                q["identity"],
                int(q["above"]),
                q["side"] + 5,
                q["value"] // 10,
                q["value"] % 10,
                34,
                35,
                6566,
                1058,
            ]
            samples.append([p, c.n.YES if q["gold"] == "YES" else c.n.NO])
        c.validate(samples)
        samples[0][0][2] = 55
        with self.assertRaises(ValueError):
            c.validate(samples)

    def test_runtime(self):
        actions = rows()
        samples = data(actions)
        cfg = {"arm": "dual"}
        b.validate(cfg, samples, actions)
        with self.assertRaises(ValueError):
            b.validate(cfg, samples, actions[::-1])
        samples["trials"][b.e.ORDERS[1]]["rows"][0][0] = "YES 111 5.3"
        with self.assertRaises(ValueError):
            b.validate(cfg, samples)
        samples["trials"] = dict(
            zip(["24", "768"], samples["trials"].values(), strict=True)
        )
        b.validate({"arm": b.TEACHER}, samples)
        samples["trials"]["24"]["tokens"] = 0
        with self.assertRaises(ValueError):
            b.validate({"arm": b.TEACHER}, samples)

    def test_paired_reports(self):
        perfect = rows()
        high = c.assess(perfect, 24)
        perfect[0][0] = "bad"
        low = c.assess(perfect, 24)
        lines = report.describe({"Teacher 24": high, b.u.D: high, b.u.UNION: low})
        self.assertTrue(
            any(
                "union | dual | Whole | Teacher 24 | 24 | 0 | 1 | -1 |" in l
                for l in lines
            )
        )
        for paragraph in "\n".join(lines).split("\n\n"):
            if paragraph.startswith("|"):
                self.assertEqual(len({s.count("|") for s in paragraph.splitlines()}), 1)

    def test_flips_require_grounding(self):
        replies = rows()
        replies[0][0] = replies[0][0].replace("NO", "YES")
        replies[3][0] = replies[3][0].replace("YES", "NO")
        outcomes = report.flip_direction(replies)
        self.assertEqual(outcomes[-10, True]["opposes"], 1)
        self.assertEqual(outcomes[-10, False]["follows"], 1)
        replies[3][0] = "NO 000 9.9"
        self.assertEqual(report.flip_direction(replies)[-10, False]["missing"], 1)

    def test_registered(self):
        jobs = list(b.jobs())
        self.assertEqual(len({a.key for a in jobs}), 9)
        self.assertTrue(all(c.READY in j.requires for j in jobs[1:]))
        self.assertTrue(all(j.marker in jobs[-1].requires for j in jobs[2:-1]))
