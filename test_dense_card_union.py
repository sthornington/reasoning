"""Offline checks of weight selection, switches, scoring, reversal and control order."""

import unittest
from unittest.mock import patch

import dense_card_report as report

n, u = report.n, report.u
base = [4, 5, 8, 17, 21, 22]
two = [0, 4, 8, 17, 21, 25]
union = sorted(set(base) | set(two))


class Stub:
    def __init__(self):
        self.states = []
        self.calls = []

    def set(self, mode):
        self.states.append(mode)

    def batch(self, requests):
        self.calls.append(len(requests))
        return [(q, 2, True) for _, q in requests]


def record(role):
    changes = (
        0
        if role in (n.STATIC, n.RESET)
        else 2
        if role in (n.ALWAYS_C, n.ALWAYS_X)
        else 5
    )

    def order():
        def group(k):
            return {
                "rows": [
                    {
                        "uid": k,
                        "actions": [["facts", "name", 3], ["answer", "answer", 4]],
                    }
                ],
                "tokens": 7,
                "seconds": 1.0,
            }

        return {
            "data": {"first": group("A"), "second": group("B"), "buffers": {}},
            "changes": [1] * changes,
        }

    return {k: order() for k in n.ORDERS}


class Union(unittest.TestCase):
    def test_same_evidence(self):
        a, b, c = [("Search A", key, "both") for key in ("a", "b", "c")]
        answers = {
            (tag, (who, condition, above)): "YES"
            for tag, who, condition in (a, b, c)
            for above in (True, False)
        }
        answers["Search A", ("b", "both", False)] = "NO"
        self.assertEqual(report.pairs(answers), {a, b, c})
        trials = {u.D: ({a, b, c}, {a}, {}), u.UNION: ({a, b, c}, {b}, answers)}
        lines = report.common_pairs(trials, {a, b})
        self.assertIn("| union | 2 | 1 | 1 | 1 | 1 | 1 |", lines)

    def test_paired_catalogs(self):
        groups = [{("Search A", "a")}, {("Search B", "b")}]
        a = ("Search A", ("a", 1, True))
        b = ("Search B", ("b", 3, False))
        c = ("Search B", ("b", 5, False))
        self.assertEqual(
            report.paired_changes({a, b}, {c}, {a, b, c}, groups), (2, 1, 1, "+1 to +1")
        )
        self.assertEqual(
            report.paired_changes({b}, {c}, {a, b, c}, groups), (1, 1, 0, "+0 to +0")
        )
        with self.assertRaises(ValueError):
            report.paired_changes({b}, set(), {b}, groups[:1])

    def test_coverage(self):
        spec = u.shape(union)
        prior = u.p.shape(base)
        self.assertEqual(spec["parameters"], 2820942848)
        self.assertEqual(
            spec["parameters"] - prior["parameters"], 2 * 2560 * (3 * 3072 + 4)
        )
        self.assertEqual(
            spec["payload"] - prior["payload"],
            2 * 10 * 3072 * 3 * 110 + 2 * 4 * 2560 * 2,
        )
        for bad in (two, union[::-1], union[:-1] + [26], union[:-1] + [24]):
            with self.assertRaises(ValueError):
                u.shape(bad)

    def test_choices(self):
        values = {
            u.d.REPAIR: {j: [[j, 0, 0]] for j in range(26)},
            u.d.HARM: {j: [[5 if j in (3, 7) else 0, 1, 1]] for j in range(26)},
        }
        plans = u.choices(base, two, values)
        self.assertEqual(plans[u.UNION], union)
        self.assertEqual(set(plans[u.HEAL]) - set(base), {23, 25})
        self.assertEqual(set(plans[u.LOW]) - set(base), {0, 2})
        self.assertEqual(set(plans[u.DAMAGE]) - set(base), {3, 7})
        self.assertEqual(len({u.shape(v)["parameters"] for v in plans.values()}), 1)
        with self.assertRaises(ValueError):
            u.choices(base, base, values)

    def test_switch_layout(self):
        keep = [list(range(23)) for _ in range(26)]
        spec = n.switch_spec(base, two, keep).splitlines()
        self.assertEqual(spec[0], "4")
        rows = [list(map(int, q.split())) for q in spec[1:]]
        self.assertEqual([x[0] for x in rows], [0, 25, 5, 22])
        self.assertTrue(all(x[1:] == list(range(23, 33)) for x in rows))
        keep[25].pop()
        with self.assertRaises(ValueError):
            n.switch_spec(base, two, keep)

    def test_policy_observes_turn_only(self):
        for order in n.ORDERS:
            engine = Stub()
            policy = n.Policy(engine, n.FORWARD, order)
            for count in (17, 5, 2):
                requests = [("system", str(j)) for j in range(count)]
                self.assertEqual(
                    [x[0] for x in policy.generate(requests, 24)],
                    [k for _, k in requests],
                )
            self.assertEqual(engine.calls, [12, 5, 5, 2])
            self.assertEqual(engine.states, [2, 1, 1])
            self.assertEqual(policy.tokens, 48)
            with self.assertRaises(ValueError):
                policy.generate(requests, 24)

    def test_action_boundary(self):
        self.assertEqual(n.action("ACTION 4 1 46414354"), ("FACT", 4, True))
        self.assertEqual(n.action("ACTION 24 0 -"), ("", 24, False))
        for line in (
            "ACTION 23 0 -",
            "ACTION 24 0 33",
            "X 4 1 23",
            "ACTION -1 1 -",
            "ACTION 1 2 -",
        ):
            with self.assertRaises(ValueError):
                n.action(line)

    def test_validation(self):
        def sample():
            return {
                "working": n.HOST,
                "runs": {role: record(role) for role in n.POLICIES},
                "buffers": {},
            }

        cfg = {"file": u.UNION}
        with patch.object(n.v, "groups", return_value={}):
            self.assertEqual(set(n.validate(cfg, sample())), set(n.POLICIES))
            for role in (n.RESET, n.FORWARD, n.REVERSE, n.ALWAYS_C):
                data = sample()
                for info in data["runs"][role].values():
                    info["data"]["second"]["rows"][0]["actions"][-1][1] = "drift"
                with self.assertRaises(ValueError):
                    n.validate(cfg, data)
            bad = sample()
            bad["runs"][n.ALWAYS_X]["reverse"]["data"]["first"]["rows"][0]["actions"][
                0
            ][1] = "new"
            with self.assertRaises(ValueError):
                n.validate(cfg, bad)
            bad = sample()
            bad["runs"][n.FORWARD]["first"]["changes"].pop()
            with self.assertRaises(ValueError):
                n.validate(cfg, bad)

    def test_schedule(self):
        jobs = list(n.jobs())
        lookup = {q.marker: q for q in jobs}
        for k in (u.X, u.C):
            self.assertIn(n.marker(k), lookup[n.marker(u.UNION)].requires)
        for job in n.transfers():
            self.assertNotIn(job.marker, lookup)
            self.assertIn(job.requires[0], lookup)
        panels = list(report.panel.jobs())
        self.assertTrue(all(q.marker in panels[-1].requires for q in panels[:-1]))
