import importlib.util
import struct
import tempfile
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

import dense_three_policy_report as report

t, n, p, q, fit = report.t, report.n, report.p, report.q, report.fit


class ActionTests(TestCase):
    def test_transfer(self):
        self.assertTrue(p.validate())
        for a, b in zip(p.panel(p.FRESH), p.panel(p.CHANGED), strict=True):
            self.assertNotEqual(a.user, b.user)
            self.assertEqual(a._replace(user=b.user), b)
            if a.skill == q.SEARCH:
                self.assertLess(
                    a.user.index(a.move[-1] + " serves"),
                    b.user.index(b.move[-1] + " serves"),
                )
            elif a.skill == q.PLAY:
                self.assertLess(
                    a.user.index(a.move + " works"), b.user.index(b.move + " works")
                )
        self.assertNotEqual(
            p.reference(p.FRESH).marker(p.ref.DIRECT), p.ref.marker(p.ref.DIRECT)
        )
        self.assertRaises(ValueError, p.panel, "fake")

    def test_teacher_changes(self):
        prompts = p.all_requests(q.panel())
        labels = [i % 2 for i in range(len(prompts))]
        rows = q.panel()
        assignments = dict(zip(prompts, labels, strict=True))
        traces = []
        for i in range(0, len(rows), 2):

            def logits(x):
                k = assignments[q.follow(x) if x.move else (x.system, x.user)]
                return [1, 1, float(k == 0), float(k == 1), 0, 0, 0, 0, 0]

            a, b = map(logits, rows[i : i + 2])
            traces.append(([a] * 7 + [b] * 9, [b] * 7 + [a] * 9))
        d = fit.choose(traces, labels)
        self.assertEqual(d["site"], 6)
        self.assertEqual(d["changes"], 168)
        self.assertEqual(d["toward"][-1], 168)
        self.assertRaises(ValueError, fit.choose, traces, [1] * 384)

    def test_decisions(self):
        for i, label in enumerate(p.ACTIONS):
            self.assertEqual(
                t.act(tuple(int(k == i) for k in range(9))), (label, 1, True)
            )
        for scores in [(0,) * 9, (1, 2), (1,) * 8 + (float("inf"),)]:
            self.assertRaises(ValueError, t.act, scores)

    def test_runtime(self):
        src = n.program(n.runner.TOOLS)
        self.assertNotIn("bridge.choose", src)
        self.assertNotIn("labels[]", src)
        self.assertIn("scores[c]=s/norm+weights[c][width]", src)
        self.assertEqual(fit.head("intact", fit.SELECT), fit.head("intact", fit.RESET))
        self.assertEqual(n.HEAD, 101416)
        self.assertEqual(n.K, len(p.ACTIONS))
        self.assertEqual(n.SITES, 15)

    def test_episode(self):
        split = p.FRESH
        rows = p.panel(split)
        oracle = {(v.system, v.user): v.move or v.target for v in rows}
        oracle.update({q.follow(v): v.target for v in rows if v.move})

        def simulate(path, files, seq, head):
            rep = n.z.trial.stage.b.d.source.repeats(len(seq))
            answers = [oracle[r] for r in seq]
            data = [
                n.FLOATS.pack(*(float(x == label) for x in p.ACTIONS))
                for label in answers
            ]
            ids = [f"1 17 11 18 17 9 8 {i}\n" for i in range(len(seq))]
            path.write_bytes(
                b"".join(data + [data[i] for i in rep])
                + struct.pack("<dd", 1.0, 1024.0)
            )
            path.with_suffix(".ids").write_text("".join(ids + [ids[i] for i in rep]))

        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(n, "collect", simulate),
            patch.object(t, "path", lambda c, a, s, k: Path(td) / f"{k}.bin"),
        ):
            c = n.MODELS[0]
            first = t.episode(c, fit.SELECT, split, files=[])
            self.assertEqual(first, t.episode(c, fit.SELECT, split))
            summary = report.decisions(first[1])
            self.assertEqual(sum(len(v[0]) for v in summary.values()), 336)
            self.assertEqual(summary[q.PLAY][-1], 24)
            oracle.update({(v.system, v.user): "YES" for v in rows if v.move})
            missed = report.decisions(t.episode(c, fit.SELECT, split, files=[])[1])
            for skill in q.INTERACTIVE:
                self.assertEqual(missed[skill], (set(), set(), 0))

    @skipUnless(
        importlib.util.find_spec("numpy"), "Numpy fit runs in the offline container"
    )
    def test_fitted_weights(self):
        import numpy as np

        x = np.zeros((28, n.D))
        x[:27, :9] = np.tile(np.eye(9), (3, 1))
        ids = list(range(9)) * 3 + [-1]
        w = fit.solve(x, ids)
        self.assertEqual(w.shape, (9, 2817))
        self.assertEqual(len(fit.pack(3, w)), n.HEAD)
        self.assertEqual(
            ((x[:27] @ w[:, :-1].T) + w[:, -1]).argmax(1).tolist(), ids[:-1]
        )
        self.assertTrue(np.array_equal(w, fit.solve(x, ids)))
        self.assertFalse(np.array_equal(w, fit.solve(x, ids, True)))

    def test_plan(self):
        items = list(t.jobs())
        self.assertEqual(len(items), 16)
        self.assertEqual(len({x.key for x in items}), 16)
        self.assertEqual(len({x.marker for x in items}), 16)
        self.assertEqual(len(set(report.milestones())), 32)
        for c in n.MODELS:
            reset = next(x for x in items if x.marker == t.marker(c, fit.RESET))
            self.assertIn(t.marker(c, fit.LONG), reset.requires)

    def test_same_training_turns_and_permutation(self):
        c = report.common
        groups = c.groups()
        self.assertEqual(len(groups), 384)
        self.assertEqual(len(set(groups)), 9)
        a, b = [i % 9 for i in range(384)], [(i + 2) % 9 for i in range(384)]
        a[2], b[9] = -1, -1
        labels = c.aligned(a, b, groups)
        for answers in labels.values():
            self.assertEqual([i for i, v in enumerate(answers) if v < 0], [2, 9])
        self.assertEqual(labels[c.FINAL], labels[c.DEEP])
        self.assertNotEqual(labels[c.ORDERED], labels[c.DEEP])
        for group in set(groups):

            def within(k, target=group):
                return sorted(
                    v for v, g in zip(labels[k], groups, strict=True) if g == target
                )

            self.assertEqual(within(c.ORDERED), within(c.DEEP))
        self.assertRaises(ValueError, c.aligned, a, b[:-1], groups)
        for model in n.MODELS:
            self.assertEqual(c.head(model, c.DIRECT), c.head(model, c.RESET))
            self.assertNotEqual(c.fit_marker(model), fit.marker(model))
            self.assertEqual(len(list(c.jobs(model))), 6)

    def test_free_reference_isolation(self):
        control = report.free
        jobs = list(control.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 3)
        for split in p.TEST:
            held = control.stage(split, False)
            self.assertEqual(held.panel.panel(), p.panel(split))
            self.assertNotEqual(held.ROOT, n.z.ROOT)
            self.assertNotEqual(
                control.stage(split, True).ROOT, p.reference(split).ROOT
            )
            self.assertNotEqual(
                control.marker(control.FULL, split), control.source.DONE
            )

    def test_conservation_counts_keep_distinct_skills_and_pairs(self):
        full = {(r.skill, r.pair, r.version): (True, True) for r in p.panel(p.FRESH)}
        partial = dict(full)
        partial[q.MATH, 0, 0] = (True, False)
        partial[q.ORDER, 0, 0] = (True, False)
        full[q.GRID, 0, 0] = (True, False)
        out = report.metrics(
            {("3B", "free", "fresh"): (full,), ("intact", "long", "fresh"): (partial,)}
        )
        self.assertIn(
            "| intact | long | fresh | 335 | 333 | 2 | 1 | 167 | 165 | 2 | 1 |", out
        )
