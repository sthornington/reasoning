from itertools import pairwise, product
from unittest import TestCase

import dense_three_subset_report as report

sessions, trial, plan = report.transfer, report.trial, report.plan
panel, export = trial.panel, trial.export


class SubsetTests(TestCase):
    def test_opposing_responses_cancel(self):
        gram = [[1, -0.99, 0], [-0.99, 1, 0], [0, 0, 0.1]]
        rows = plan.restrict([gram] * 7, [0, 1, 2])
        self.assertAlmostEqual(sum(map(sum, rows[0])), 1.0)
        costs = plan.layer(rows, 2)
        self.assertEqual(costs[1][1], (2,))
        self.assertEqual(costs[2][1], (0, 1))
        self.assertEqual(costs[2][2], (0, 2))
        self.assertAlmostEqual(costs[2][0], 1 / 6)

    def test_protect_worst_view(self):
        a = [[1, 0], [0, 2]]
        b = [[8, 0], [0, 2]]
        rows = plan.restrict([a] * 6 + [b], [0, 1])
        self.assertEqual(plan.layer(rows, 1)[1][1], (1,))
        self.assertRaises(ValueError, plan.restrict, [a] * 7, [0, 0])
        self.assertRaises(ValueError, plan.restrict, [[[0]]] * 7, [0])
        self.assertRaises(ValueError, plan.layer, rows, 2)

    def test_allocations_match_brute_force(self):
        costs = [[0], [0, 0.7, 0.71], [0, 0.3, 0.9], [0, 0.4, 0.55]]
        choices = [[(v, (), ()) for v in c] for c in costs]
        result = plan.allocate(choices, (1, 2, 3, 4, 5, 6))
        for n, v in result.items():
            best = min(
                (sum(c[i] for c, i in zip(costs, ids, strict=True)), ids)
                for ids in product(*(range(len(c)) for c in costs))
                if sum(ids) == n
            )
            self.assertEqual(v, best[1])
        self.assertRaises(ValueError, plan.allocate, choices, (7,))

    def test_frozen_inputs_and_width_bound(self):
        kept = [tuple(range(n)) for n in plan.SIZES]
        self.assertEqual(plan.remaining(kept, []), kept)
        self.assertEqual(len(plan.remaining(kept, [[1, k] for k in range(12)])[1]), 4)
        for bad in (
            [[0, 1]],
            [[2, 1], [2, 1]],
            [[1, k] for k in range(13)],
            [[1, 16]],
            [[-1, -1]],
        ):
            self.assertRaises(ValueError, plan.remaining, kept, bad)

    def test_exact_storage(self):
        base = {"parameters": 90_000_000, "bytes": 30_000_000}
        a = export.sizes(base, [[1, 0]])
        b = export.sizes(base, [[2, 0]])
        self.assertEqual(30_000_000 - a[1], 2816 * 330)
        self.assertEqual(a[0] - b[0], 1024)
        self.assertEqual(a[1] - b[1], 2048)
        self.assertEqual(len({export.head(a) for a in plan.ORDER}), 1)
        self.assertEqual(sessions.model(plan.RESET), plan.BASE)

    def test_distractor(self):
        qs = panel.examples([[f"N{i}W{j}" for j in range(3)] for i in range(36)])
        self.assertEqual(len(qs), 192)
        for i, q in enumerate(qs):
            self.assertEqual(q["gold"], qs[i ^ 8]["gold"])
            self.assertEqual(q["gold"], qs[i ^ 4]["gold"])
            self.assertNotEqual(q["gold"].split()[0], qs[i ^ 1]["gold"].split()[0])
            self.assertNotEqual(q["gold"].split()[0], qs[i ^ 2]["gold"].split()[0])
        short = trial.pilot(qs)
        self.assertEqual(len(short), 48)
        for i, q in enumerate(short):
            self.assertEqual(q["gold"], short[i ^ 2]["gold"])
        for k in (1, 4, 8):
            bad = [dict(q) for q in qs]
            bad[k]["gold"] = qs[k ^ 1]["gold"]
            self.assertRaises(ValueError, panel.validate, bad)

    def test_resample_by_family(self):
        qs = [{"subject": k // 2} for k in range(24)]
        self.assertEqual(
            report.change(qs, set(range(0, 24, 2)), set(range(24))), (0, 12, 12, 12, 12)
        )
        self.assertEqual(
            report.change(qs, set(range(0, 24, 2)), set(range(1, 24, 2))),
            (12, 12, 0, 0, 0),
        )

    def test_order_and_gates(self):
        work = [
            plan.job(),
            export.job(),
            *trial.jobs(),
            *panel.jobs(),
            *sessions.jobs(sessions.LOGIC),
            *sessions.jobs(sessions.TOOLS),
        ]
        self.assertEqual(len(work), 29)
        self.assertEqual(len({x.marker for x in work}), len(work))
        self.assertEqual(len({x.key for x in work}), len(work))
        self.assertIn(plan.READY, export.job().requires)
        for p in sessions.PANELS:
            jobs = list(sessions.jobs(p))
            self.assertIn(trial.marker(trial.GPU, plan.RESET), jobs[0].requires)
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
        self.assertIn("constexpr bool gpu=false;", trial.program(trial.runner.TOOLS))

    def test_route_interventions(self):
        r = report.route
        code = r.program(trial.runner.TOOLS)
        self.assertIn("if(arm&1) decision[24]=1;", code)
        self.assertIn("if(arm&2) slot=2;", code)
        self.assertIn("bridge.arm=j<768 ? j%4 : 0", code)
        self.assertEqual(len(list(r.jobs())), 7)
        self.assertIn(trial.marker(trial.GPU, plan.RESET), list(r.jobs())[1].requires)
        item = r.TRACE.pack(2, 0, 1, 2, 3, 57445, 0.8, 0.2)
        seq = [[1, 2, 3, 4]] * 192
        self.assertEqual(len(r.audit(item * 800, seq)), 192)
        other = r.TRACE.pack(1, 0, 1, 2, 3, 57445, 0.8, 0.2)
        for bad in (item * 799, item + other + item * 798, item * 799 + other):
            self.assertRaises(ValueError, r.audit, bad, seq)

    def test_latent_sign_even_with_closed_gate(self):
        q = {"user": "a\nb\nSample month 2021-02.", "gold": "NO 890 6.3", "cutoff": 65}

        def tokens(s):
            return [
                1045 if c == "-" else 1046 if c == "." else 1048 + int(c) for c in s
            ]

        date = tokens("2021-02")
        seq = tokens("6.5") + date + tokens("890") + date + tokens("6.3")
        self.assertEqual(
            report.signals(q, seq, (1, 3, 0, 20, 10, 14089, 0.15, 1)),
            (False, False, False, True, True, True, True, True),
        )
        self.assertRaises(ValueError, report.position, seq, "2021-02")
