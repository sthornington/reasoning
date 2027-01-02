from unittest import TestCase

import dense_three_branch_swap_report as report

t, q, n = report.trial, report.q, report.n


def sample(label, top=True):
    i = report.LABELS.index(label)
    return (
        n.TOKENS[i] if top else 2,
        1 if top else 10,
        *(int(j == i) for j in range(7)),
    )


def perfect():
    cases = q.panel()
    rows = []
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        x, y = sample(a.target), sample(b.target)
        rows += [x, y] + [x, y] * 8 + [y, x] * 7
    for s in (q.PLAY, q.SEARCH, q.SEARCH):
        rows.extend(
            sample(r.move[-1]) for r in cases if r.skill == s and r.version == 0
        )
    return b"".join(t.ROW.pack(*v) for v in rows) + t.STATS.pack(1, 1024)


class BranchSwapTests(TestCase):
    def test_active_trace(self):
        raw = perfect()
        result = t.decode(raw)
        data, moves, sec, rss = report.analyze(result)
        self.assertEqual((sec, rss), (1, 1))
        for skill in q.SKILLS:
            hits, tallies, swap = data[skill]
            self.assertEqual(len(hits), 48)
            self.assertEqual(tallies, (48, 48, 24, 24, 0, "0.000"))
            self.assertEqual(swap[7], (0, 0, 0, "0.0000"))
            self.assertEqual(swap[8], (24, 0, 24, "2.0000"))
        self.assertTrue(
            all(a and b and g == 0 for rows in moves.values() for a, b, g in rows)
        )
        self.assertEqual(
            {k: len(v) for k, v in moves.items()}, {q.SEARCH: 24, q.PLAY: 24}
        )

    def test_cannot_score_a_tie_or_leaked_target(self):
        allowed = report.options(q.READ)
        self.assertEqual(report.outcome((2, 1, 0, 0, 0), allowed), -1)
        self.assertEqual(
            report.decision(sample("YES", False), "YES", allowed), (False, True, 9)
        )
        self.assertRaises(ValueError, report.decision, sample("X"), "X", allowed)
        self.assertRaises(ValueError, report.options, "extra")
        self.assertRaises(ValueError, report.opening, q.panel(), [])

    def test_final_layer_and_logit_checks(self):
        raw = perfect()
        self.assertRaises(ValueError, t.decode, raw[1:])
        self.assertRaises(ValueError, t.decode, raw[:-16] + t.STATS.pack(0, 1024))
        for corrupted in [
            t.ROW.pack(2, 1, float("nan"), 0, 0, 0, 0, 0, 0),
            t.ROW.pack(2, 1, 2, 0, 0, 0, 0, 0, 0),
            t.ROW.pack(2.5, 1, 0, 0, 0, 0, 0, 0, 0),
            t.ROW.pack(n.TOKENS[0], 1, 0, 0, 0, 0, 0, 0, 0),
            raw[t.ROW.size : 2 * t.ROW.size],
        ]:
            self.assertRaises(ValueError, t.decode, corrupted + raw[t.ROW.size :])

    def test_preference_does_not_require_two_correct(self):
        items = []
        cases = [v for v in q.panel() if v.skill == q.MATH]
        for a, b in zip(cases[::2], cases[1::2], strict=True):

            def biased(v):
                return (2, 11, 10, int(v.target == "NO"), 0, 0, 0, 0, 0)

            x, y = biased(a), biased(b)
            items.append((a, b, [x] + [y] * 15, [y] + [x] * 15))
        _, scores, _ = report.pairs(q.MATH, items)
        self.assertEqual(scores[:5], (0, 24, 0, 24, 0))

    def test_prompts_and_native_program(self):
        lines = iter(t.request().splitlines())
        self.assertEqual(int(next(lines)), 408)
        for group in t.groups():
            self.assertEqual(int(next(lines)), len(group))
            for v in group:
                self.assertEqual(list(map(int, next(lines).split())), [len(v), *v])
        self.assertEqual(list(lines), [])
        src = n.program(n.runner.TOOLS)
        self.assertNotIn("bridge.choose", src)
        self.assertIn("Final swap failed", src)
        self.assertEqual(src.count("ggml_backend_tensor_set"), 1)
        self.assertRaises(ValueError, n.program, n.runner.LOGIC)

    def test_dependencies(self):
        jobs = list(t.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 16)
        self.assertEqual(len({j.key for j in jobs}), 16)
        self.assertEqual({j.marker for j in jobs[1:]}, set(report.milestones()))
        for c in t.MODELS:
            run = [j for j in jobs if j.key.startswith("branch-swap-" + c + "-")]
            self.assertIn(t.z.marker(c, t.fit.RESET), run[0].requires)
            self.assertIn(run[1].marker, run[2].requires)
            self.assertIn(run[0].marker, run[1].requires)
