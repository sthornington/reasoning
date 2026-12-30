"""Falsification tests for intervention assignments, scoring and exact packing."""

import itertools
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import dense_head_factor as m
import dense_head_factor_report as report


class LayerTest(unittest.TestCase):
    def test_directions_and_negative_control(self):
        def constant(number):
            return {key: [number, number, 1] for key in m.metric_keys()}

        plan = {"benefit": [1, -1] * 13, "scale": [1, 1]}
        scores = {k: constant(0.5) for k in (*m.PARENTS, *m.NEW)}
        for name, parent, i, _ in m.switches(plan["benefit"]):
            scores[name] = constant(
                0.5 - (1 if parent == m.LOCAL else -1) * 0.1 * plan["benefit"][i]
            )
        self.assertEqual(sum(r[-1] for r in report.changes(plan, scores)), 8)
        scores[m.PICK] = constant(0.4)
        scores[m.PICK][m.t.d.PARTS[-1]][0] = 0.6
        lines = report.results(plan, scores)
        self.assertTrue(any("passed the full comparison" in r for r in lines))
        scores[m.PICK][m.t.d.PARTS[0]][1] = 0.5
        lines = report.results(plan, scores)
        self.assertTrue(any("failed the full comparison" in r for r in lines))
        for table in "\n".join(lines).split("\n\n"):
            if table.startswith("|"):
                self.assertEqual(
                    len({line.count("|") for line in table.splitlines()}), 1
                )

    def test_orthogonality(self):
        rows = m.design()
        self.assertEqual(len(set(map(tuple, rows))), 64)
        self.assertFalse(any(abs(sum(row)) == m.N for row in rows))
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a, [-v for v in b])
        for a, b in itertools.combinations(zip(*rows, strict=True), 2):
            self.assertEqual(sorted(Counter(zip(a, b, strict=True)).values()), [16] * 4)

    def test_interactions(self):
        rows = m.design()

        # Add known large interactions between pairs of blocks.
        def cost(x):
            return 80 + 3 * x[2] - 2 * x[1] + 9 * x[2] * x[17] + 17 * x[1] * x[3]

        costs = [cost(r) for r in rows]
        expected = [0] * 26
        expected[1] = 4
        expected[2] = -6
        self.assertEqual(m.effects(costs), expected)
        self.assertEqual(m.strongest(expected), [2, 1, 0, 3])
        self.assertEqual(m.arrangements(expected)[m.PICK], [-1, 1] + [-1] * 24)
        errors = {str(j): [[c / 200, c / 100]] * 3 for j, c in enumerate(costs)}
        errors.update({key: [[0.5, 1]] * 3 for key in m.PARENTS})
        result = m.learn(errors)
        self.assertEqual(result["benefit"], result["halves"][0])
        for observed, wanted in zip(result["benefit"], expected, strict=True):
            self.assertAlmostEqual(observed, wanted / 100)
        with self.assertRaises(ValueError):
            m.effects(costs[:-1])
        errors.pop("3")
        with self.assertRaises(ValueError):
            m.learn(errors)

    def test_trial_order(self):
        benefits = list(range(-15, 11))
        controls = m.arrangements(benefits)
        self.assertEqual(sum(controls[m.PICK]), sum(controls[m.ROTATE]))
        self.assertEqual(controls[m.PICK], [-x for x in controls[m.REVERSE]])
        arms = list(m.switches(benefits))
        self.assertEqual(len(arms), 8)
        for _, parent, i, row in arms:
            self.assertEqual(
                [j for j, v in enumerate(row) if v != m.PARENTS[parent][j]], [i]
            )
        with patch.object(m, "plan", return_value={"benefit": benefits}):
            runs = list(m.schedule(True))
            self.assertEqual(len(runs), 15)
            self.assertEqual(len(list(m.schedule(False))), 68)
            self.assertEqual(runs[-1][1], m.PARENTS[m.LOCAL])

    def test_histories(self):
        ids = m.calibration(list(range(768)))
        self.assertEqual(len(set(ids)), 256)
        for stage in range(4):
            block = ids[stage * 64 : (stage + 1) * 64]
            self.assertTrue(all(x // 128 == stage for x in block))
            self.assertEqual([j % 8 for j in block], list(range(8)) * 8)
            if stage < 3:
                self.assertEqual([v % 128 for v in block], ids[:64])
        self.assertEqual(m.combine([[2, 3, 4, 5], [4, 2, 6, 7]]), [6 / 16, 0.5, 12])

    def test_identity_and_rollback(self):
        sources = {-1: b"a" * 130, 1: b"b" * 130}
        spans = [[i * 5 + j, i * 5 + j + 2, i] for i in range(26) for j in (0, 3)]
        target = bytearray(sources[-1])
        for row in m.design():
            m.mix(target, sources, spans, row)
            for i, col in enumerate(row):
                v = sources[col][:2]
                self.assertEqual(target[5 * i : 5 * i + 5], v + b"a" + v)
        m.mix(target, sources, spans, [-1] * 26)
        self.assertEqual(target, sources[-1])
        with self.assertRaises(ValueError):
            m.mix(target, sources, spans, [0] * 26)

    def test_resume_and_detect_changed_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "wide"
            base.write_bytes(b"w" * 130)
            spans = [[i * 5 + j, i * 5 + j + 2, i] for i in range(26) for j in (0, 3)]
            paths = {name: root / name for name in m.PARENTS}
            for key, value in zip(paths, (b"a", b"b"), strict=True):
                paths[key].write_bytes((value * 2 + b"a" + value * 2) * 26)
            files = {k: {"model": m.checksum(p)} for k, p in paths.items()}
            seen = []

            def fake_native(pair, args, ids, log):
                self.assertEqual(len(ids), 256)
                seen.append(m.checksum(pair[0]))
                if len(seen) == 6:
                    raise InterruptedError
                args[-1].write_bytes(seen[-1].encode())
                return {"model": 1}

            with (
                patch.multiple(m, ROOT=root, FIT=root / "fit.json", BYTES=64),
                patch.object(m, "signature", return_value={"run": 1}),
                patch.object(m, "layout", return_value={"spans": spans}),
                patch.object(m.s.c.d, "inputs", return_value=list(range(768))),
                patch.object(m.out, "checked", return_value=files),
                patch.object(m.out, "file", side_effect=paths.__getitem__),
                patch.object(m.s, "verify", return_value=(base, None)),
                patch.object(m.s, "call", side_effect=fake_native),
                redirect_stdout(StringIO()),
            ):
                with self.assertRaises(InterruptedError):
                    m.measure(False)
                self.assertFalse(m.FIT.exists())
                early = m.logits(m.LOCAL, m.TRIAL)
                data = early.read_bytes()
                early.write_bytes(b"x" * 64)
                with self.assertRaisesRegex(ValueError, "prediction record"):
                    m.measure(False)
                early.write_bytes(data)
                m.measure(False)
                self.assertEqual(len(seen), 69)
                self.assertEqual(seen[5], seen[6])
                self.assertEqual(len(m.records(False, True)), 68)
                self.assertEqual(seen[-1], seen[1])
                self.assertTrue(
                    all(m.checksum(paths[k]) == files[k]["model"] for k in paths)
                )
