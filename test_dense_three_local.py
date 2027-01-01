"""Single-model projection controls including the channel map and the one-pass constraint."""

import struct
from itertools import pairwise
from pathlib import Path
from unittest import TestCase

import dense_three_local_trial as t

r, f = t.runner, t.fit


class TestLocal(TestCase):
    @staticmethod
    def fixture():
        pick = [1, 2, 11, 16]
        stride = f.ROW.size + 8 * f.H
        original = bytearray(2 * stride)
        for off in (0, stride):
            for j, k in enumerate(pick):
                struct.pack_into("<e", original, off + f.ROW.size + 8 * k + 2 * j, 1)
        new = original.copy()
        for off, values in ((0, (2, 4, -4, -2)), (stride, (10, 10, 10, 10))):
            for j, v in enumerate(values):
                struct.pack_into("<e", new, off + 2 * j * f.W, v)
        return original, new, (0, stride), pick

    def test_mapping(self):
        src, dst, offsets, pick = self.fixture()
        gate, up = f.projection(src, dst, offsets, pick)
        self.assertEqual(gate[:: f.W], [1, 2, -2, -1])
        self.assertEqual(up[:: f.W], [5] * 4)
        pair, mean, error = f.shrink(gate, up)
        self.assertEqual(error, [0, 0])
        self.assertEqual(pair[:: f.W], [1, 2])
        self.assertEqual(mean[0], 5)
        gate[0] += 2
        up[0] += 4
        pair, mean, err = f.shrink(gate, up)
        self.assertEqual(pair[0], 2)
        self.assertEqual(mean[0], 6)
        self.assertTrue(all(0 < x < 1 for x in err))
        for a, b in ((pair, mean), (gate, up), ([], up), (gate, []), ([], mean)):
            raw = f.encode(a, b)
            self.assertEqual(len(raw), 8 + 4 * (len(a) + len(b)))
            self.assertEqual(
                struct.unpack_from("<ii", raw), (len(a) // f.W, len(b) // f.W)
            )
        with self.assertRaises(ValueError):
            f.encode(mean, pair)

    def test_reject_parent_changes(self):
        src, dst, offsets, pick = self.fixture()
        for channels in (pick[::-1], [-1, 1, 2, 4], [1, 2, 10, 16]):
            with self.assertRaises(ValueError):
                f.projection(src, dst, offsets, channels)
        dst[-1] = 1
        with self.assertRaises(ValueError):
            f.projection(src, dst, offsets, pick)
        src[-1] = 1
        with self.assertRaises(ValueError):
            f.projection(src, dst, offsets, pick)

    def test_decoder(self):
        for kind in r.KINDS:
            code = r.program(kind)
            self.assertEqual(
                code.count("llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)"), 1
            )
            self.assertIn("bridge.initial=(step==0)", code)
            self.assertNotIn("b.value=b.forced", code)
            self.assertIn("if(b.initial) b.value+=", code)
            self.assertIn("seen==7", code)
        self.assertIn("External signal forbidden", r.program(r.LOGIC))

    def test_schedule(self):
        for p in t.PANELS:
            tasks = list(t.jobs(p))
            self.assertEqual(
                [j.marker for j in tasks], [t.marker(p, a) for a in f.ORDER]
            )
            self.assertIn(f.READY, tasks[0].requires)
            self.assertIn(t.prior(p, t.base.fit.BASE), tasks[0].requires)
            self.assertTrue(all(isinstance(x, Path) for x in tasks[0].requires))
            for x, y in pairwise(tasks):
                self.assertIn(x.marker, y.requires)
        self.assertEqual(f.head(f.RESET), f.head(f.BASE))
        self.assertEqual(len({f.head(a) for a in f.ORDER[:-1]}), len(f.ORDER) - 1)
        self.assertNotEqual(t.stage(t.REPLAY), t.stage(t.CROSS))
        for p in t.PANELS[:2]:
            z = t.stage(p)
            self.assertEqual(z.gain.head(f.FULL), f.head(f.FULL))
            self.assertEqual(z.runner.EXE, r.native(r.LOGIC).EXE)
            self.assertNotEqual(z.runner.EXE, t.base.prior.runner.EXE)
            self.assertEqual(z.fit.deployment, f.deployment)

    def test_measurement(self):
        from dense_three_local_report import agreement

        replies = [[1, 2], [0]]
        self.assertEqual(
            agreement(replies, [2, -1], replies, [2, -1]), ("0.00000", 2, 2)
        )
        self.assertEqual(
            agreement(replies, [-2, 1], replies[::-1], [2, -1]), ("2.00000", 0, 0)
        )
        with self.assertRaises(ValueError):
            agreement(replies, [2], replies, [2])
        with self.assertRaises(ValueError):
            agreement(replies, [2, -1], replies, [2, float("nan")])

    def test_session_engine(self):
        z = t.evidence()
        engine = z.Engine.generate.__globals__
        self.assertEqual(engine["binary"](11), r.native(r.TOOLS).EXE)
        self.assertEqual(engine["b"].vector(f.FULL), f.head(f.FULL))
        self.assertEqual((z.b.PAD, z.b.RESET), (f.BASE, f.RESET))

    def test_factorial(self):
        from dense_three_local_report import contrasts, strength

        target = set(range(16))
        arms = [{i for i in target if i & k} | {32} for k in (1, 2, 4, 8)]
        groups = contrasts(target, *arms)
        self.assertTrue(all(row[1:] == (4, 1, 1, 1, 1) for row in groups))
        observed = contrasts({0, 1}, {0}, {0}, {0}, {1})
        self.assertEqual(observed[0], ("gained", 1, 1, 0, 0, 0))
        self.assertEqual(observed[1], ("lost", 1, 0, 0, 0, 1))
        self.assertEqual(strength([3], [4], [5], [6]), (1, 2, 3, 0))
        self.assertEqual(strength([3], [4], [5], [3]), (1, 2, 0, 3))
        with self.assertRaises(ValueError):
            strength([1], [2, 3], [4], [5])
        with self.assertRaises(ValueError):
            strength([1], [2], [3], [float("nan")])
