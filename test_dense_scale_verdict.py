import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

import dense_scale_verdict_fresh as fresh
import dense_scale_verdict_report as report
from dense_scale_verdict_report import fit, live, p, trial, v, w
from skills_probe import digest


def reply(tokens):
    return {
        "tokens": tokens,
        "tokens_predicted": len(tokens),
        "truncated": False,
        "stop_type": "eos" if tokens[-1] == 2 else "limit",
    }


class TestRules(unittest.TestCase):
    def test_symbols(self):
        for index, (x, y) in enumerate(p.n.PAIRS):
            code = "word" if index >= 2 else "ba"
            for token in (x, y):
                self.assertEqual(live.transform([12, token, 11], live.DROP), [12, 11])
                self.assertEqual(
                    live.transform([12, token, 11], live.NEIGHBOR), [token, 11]
                )
                self.assertEqual(
                    live.transform([12, token, 11], live.KEEP), [12, token, 11]
                )
                self.assertEqual(
                    live.transform([token, 11, 12], live.DROP), [token, 11, 12]
                )
                self.assertEqual(live.transform([x, y], live.DROP), [x])
                self.assertEqual(live.transform([token], live.NEIGHBOR), [token])
                q = NS(kind="load", code=code)
                a = v.eligible(
                    q, [123, token, 11], [1, 4, 6, 7, 34, *live.END], v.KINDS
                )
                self.assertEqual(a[:2], ([1, 4, 6, 7, 34, 123], index))
                self.assertIsNone(
                    v.eligible(q, [token, 11, 12], [1, 4, 6, 7, 34, *live.END], v.KINDS)
                )

    def test_discards_answer(self):
        for tail in ([1065], [1066, 1065]):
            seq = [99, 1349, 35, *tail, 2]
            h = live.work(reply(seq))
            self.assertEqual(h, ([99, 1349], len(seq), "closed"))
        self.assertEqual(live.work(reply([77, 2])), ([77], 2, "early"))
        self.assertEqual(live.work(reply([77] * live.CAP))[-1], "limit")
        with self.assertRaises(ValueError):
            live.work(reply([2, 3, 2]))

    def test_runner_roundtrip(self):
        ids = [[1, 23, 34, *live.END]]
        qs = [NS(uid="a")]

        class Portable:
            def __init__(self, c, k, mode):
                self.mode = mode

            def complete(self, signals, k, cache_prompt):
                if cache_prompt:
                    raise AssertionError
                if self.mode == "deliberating":
                    return [reply([45, 1349, 35, 1066, 2])]
                return [reply([1065, 2])]

            def decode(self, r, k):
                return "A", 1, True

        with (
            patch.object(live.runner, "joined", return_value=(qs, ids)),
            patch.object(w.e.pr, "Portable", Portable),
        ):
            doc = live.generate(None)
        doc.update(inputs=digest(ids), seconds=12.0, buffers={"buffer": 1})
        roundtrip = json.loads(json.dumps(doc))
        self.assertEqual(digest(doc), digest(roundtrip))
        live.check_data(qs, ids, roundtrip)
        for method in live.METHODS:
            self.assertEqual(roundtrip["rows"][method][0][2], 10)
        roundtrip["prefixes"][0][1] += 20
        with self.assertRaises(ValueError):
            live.check_data(qs, ids, roundtrip)

    def test_limits(self):
        ids = [[1, 23, 34, *live.END]]

        class Direct:
            def complete(self, seq, budget, cache_prompt):
                if budget != live.LIMIT or cache_prompt:
                    raise AssertionError
                return [None]

            def decode(self, r, budget):
                return "", budget, False

        self.assertEqual(
            live.finish(
                Direct(), ids, [([77] * live.CAP, live.CAP, "limit")], live.DROP
            )[0][1],
            768,
        )
        with self.assertRaises(ValueError):
            live.transform([], "oracle")

    def test_different_answers(self):
        self.assertEqual(
            fit.outcomes([NS(code=c) for c in ("ba", "ab", "word")], [1, 1, -1]),
            [-1, 1, -1],
        )
        with self.assertRaises(ValueError):
            fit.outcomes([NS(code="ab")], [0])

    def test_decisions(self):
        def sets(*counts):
            return [set(range(n)) for n in counts]

        vals = {"a": sets(10, 3, 3, 1), "b": sets(10, 3, 3, 2)}
        self.assertTrue(report.passes(vals, "b", ["a"]))
        for case in [(15, 4, 4, 1), (15, 2, 4, 2), (15, 4, 2, 2)]:
            vals["b"] = sets(*case)
            self.assertFalse(report.passes(vals, "b", ["a"]))


class TestMeasuredEdits(unittest.TestCase):
    def test_gradient(self):
        qs = [NS(kind="x", code="word", direction=0)] * 4
        y = fit.targets(qs, [1, -1, 1, -1], np.array([2, -1, -3, 5]), np.ones(4))
        np.testing.assert_array_equal(y[fit.TEACH], [1, -2, 4, -4])
        np.testing.assert_array_equal(y[fit.MIRROR], -y[fit.TEACH])
        np.testing.assert_array_equal(y[fit.TIE], [-2, 1, 3, -4])
        with self.assertRaises(ValueError):
            fit.targets(qs, [1] * 4, np.zeros(4), np.zeros(4))

    def test_projection(self):
        rng = np.random.default_rng(22)
        x = rng.normal(size=(12, 32))
        y = rng.normal(size=(12, 4))
        g = rng.normal(size=(4, 32))
        solution, info = fit.solve(x, np.vstack([g, g]), y)
        self.assertEqual(info[:2], [4, 4])
        self.assertLess(np.max(np.abs(g @ solution)), 1e-7)
        self.assertLess(np.linalg.norm(x @ solution - y), np.linalg.norm(y))
        with self.assertRaises(ValueError):
            fit.solve(x, np.eye(32), y)

    def test_change_weights(self):
        x = np.ones((6, 4))
        axes = np.ones((4, fit.d.f.W))
        base = {
            fit.b.A: np.zeros((16, 6), dtype=np.float16),
            fit.b.B: np.ones((fit.d.f.W, 16), dtype=np.float16),
        }
        stored = fit.modified(base, x, axes)
        self.assertTrue(np.all(stored[fit.b.B][:, :4] == 1))
        a, b = fit.d.weights(stored)
        np.testing.assert_allclose(a @ b, x @ axes)
        self.assertTrue(np.all(base[fit.b.A] == 0))
        with self.assertRaises(ValueError):
            fit.modified(stored, x, axes)

    def test_replay_corruption(self):
        mask = p.STRIDE - p.REC.size - p.VEC.size
        rows = []
        signal = [[p.VEC.pack(*([s * 0.5] * fit.d.f.W)) for s in p.ORDER]]
        for x in signal[0]:
            rows.append(bytes(mask) + x + bytes(p.REC.size))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(v, "sample", return_value=[(0, [], 0, "A")]),
            patch.object(p, "shifts", return_value=signal),
        ):
            path = Path(tmp) / "test.bin"
            path.write_bytes(b"".join(rows))
            p.validate("test", path)
            for i in (
                0,
                mask + 1,
                p.STRIDE + mask + 1,
                2 * p.STRIDE + 3,
                4 * p.STRIDE - 1,
            ):
                buf = bytearray(b"".join(rows))
                buf[i] ^= 1
                path.write_bytes(buf)
                with self.assertRaises(ValueError):
                    p.validate("test", path)

    def test_jobs(self):
        tasks = [
            v.job(),
            p.n.job(),
            p.axes.job(),
            *p.jobs(),
            fit.job(),
            *live.jobs(),
            *trial.jobs(),
            *fresh.jobs(),
        ]
        self.assertEqual(len({x.key for x in tasks}), len(tasks))
        future = {x.marker for x in tasks}
        self.assertEqual(len(future), len(tasks))
        for item in tasks:
            self.assertTrue(not future.intersection(item.requires))
            future.remove(item.marker)
        self.assertEqual(fresh.runner.joined, fresh.joined)
        self.assertEqual(
            live.runner.joined.__wrapped__.__code__.co_filename,
            w.joined.__wrapped__.__code__.co_filename,
        )
        self.assertIsNot(live.runner.joined, fresh.joined)
        self.assertEqual(w.ZERO, "zero")
        self.assertEqual(fresh.review.w.ZERO, fresh.c.BASE)
        self.assertEqual(
            fresh.runner.config.__globals__["setup"].__globals__["deployment"],
            fresh.deployment,
        )
        self.assertEqual(len(fresh.generate(71)[fresh.t.s.TEST]), 384)
        self.assertEqual(p.n.code().count("ggml_backend_tensor_set(t,value.data()"), 1)

    def test_three_size_table(self):
        from dense_scale_verdict_fresh_report import report as render

        qs = fresh.generate(91)[fresh.t.s.TEST]
        answers = [[q.uid, q.answer, 3, True, "closed"] for q in qs]
        a = {"rows": answers, "seconds": 2.0, "buffers": {"model": 100.0}}
        b = {
            **a,
            "rows": dict.fromkeys(live.METHODS, answers),
            "pre": 0.5,
            "post": dict.fromkeys(live.METHODS, 1.0),
        }
        obj = NS(checked=lambda *args: a)
        study = NS(student=lambda: obj, teacher=lambda: obj)
        with (
            patch.object(fresh, "checked", return_value=b),
            patch.object(fresh, "study", return_value=study),
            patch.object(fresh, "questions", return_value=qs),
            patch.object(
                fresh,
                "deployment",
                return_value=("x", {"parameters": 100, "bytes": 120}, []),
            ),
            patch(
                "dense_scale_verdict_fresh_report.marker",
                return_value=NS(is_file=lambda: True),
            ),
        ):
            lines = render()
        self.assertIn(
            "| 120B | ordinary | 384 | 96 | 96 | 96 | 32 | 0 | 96 | 96 | 96 | 96 |",
            lines,
        )
        self.assertEqual(lines[0].count("failed."), 5)
        self.assertEqual(sum("padded drop" in x for x in lines), 20)

    def test_guide_tools(self):
        import dense_scale_verdict_tools_report as tools
        from route_revision import report_identifiers

        with report_identifiers():
            scope = tools.t
            jobs = list(scope.jobs())
            self.assertEqual(len(jobs), 12)
            self.assertEqual(len({x.marker for x in jobs}), 12)
            self.assertTrue(set(tools.milestones()) <= {job.marker for job in jobs})
            for job in jobs:
                self.assertIn(scope.SCRIPT.name, job.command)
                self.assertIn(trial.writer.marker(w.WRITE, fit.RELOAD), job.requires)
            for name in scope.PANELS:
                self.assertEqual(scope.stage(name).t.deployment, scope.deployment)
                self.assertIsNot(scope.stage(name), scope.parent.panel(name).stage())

    def test_position_audit(self):
        q = NS(uid="a", kind="parcel", code="ba", answer="B")
        x = [1, 98, 99, 23, 34, *live.END]
        old = {"rows": [["a", "A", 31, True, "early"]], "work": [[7, 1349, 13]]}
        new = {"rows": [["a", "b", 31, True, "early"]], "work": [[7, 1398, 13]]}
        checks = report.audit_rows([q], [x], old, new)
        self.assertEqual(checks["before symbol", "gained"], 1)
        self.assertEqual(checks["code", "ba"], 1)
        self.assertEqual(report.audit_rows([q], [x], old, old)["same", "all"], 1)
        new["work"][0][0] = 8
        self.assertEqual(report.audit_rows([q], [x], new, old)["other", "lost"], 1)
        with self.assertRaises(ValueError):
            report.audit_rows([q], [], old, new)
