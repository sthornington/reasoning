import itertools
import struct
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

import dense_three_unit_report as r

z, f, panel = r.z, r.fit, r.panel
cap, bias = f.cap, r.bias


class ComparisonTests(TestCase):
    def setUp(self):
        self.names = [[f"Family{j}x{i}" for i in range(3)] for j in range(36)]

    def test_panel_matched(self):
        calibration, test = [
            panel.validate(panel.examples(self.names, b), b) for b in (False, True)
        ]
        self.assertEqual((len(calibration), len(test)), (384, 192))
        self.assertFalse(
            any(word in q["user"] for word in panel.NOVEL for q in calibration)
        )
        for qs in (calibration, test):
            for i, q in enumerate(qs):
                self.assertEqual(qs[i ^ 4]["gold"], q["gold"])
                self.assertNotEqual(qs[i ^ 1]["gold"].split()[0], q["gold"].split()[0])
                self.assertEqual(qs[i ^ 2]["gold"].split()[1:], q["gold"].split()[1:])
        test[1] = {**test[1], "user": "drift"}
        self.assertRaises(ValueError, panel.validate, test, True)

    def test_teaching_views(self):
        records = panel.examples(self.names, False)
        with patch.object(panel, "panel", return_value=records):
            questions = panel.queries(True)
            self.addCleanup(panel.queries.cache_clear)
            self.assertEqual(len(questions), 768)
            self.assertEqual(questions[:384], records)
            self.assertIn("decreasing", questions[384]["user"])
            self.assertIn("increasing", questions[385]["user"])

    def test_scores(self):
        qs = panel.examples(self.names, True)
        exact = [(q["gold"], True) for q in qs]
        signs, hits = r.score(qs, exact)
        self.assertEqual(signs, hits)
        self.assertEqual(len(r.chunks(hits, hits)), 48)
        self.assertEqual(len(r.paired(hits, hits, 2)), 96)
        exact[0] = (qs[0]["gold"], False)
        exact[2] = (qs[0]["gold"], True)
        good, complete = r.score(qs, exact)
        self.assertEqual((len(good), len(complete)), (191, 190))
        self.assertEqual(len(r.chunks(complete, hits)), 47)
        self.assertEqual(len(r.paired(complete, hits, 2)), 95)
        self.assertEqual(len(r.paired(complete, hits, 1)), 94)
        self.assertRaises(ValueError, r.chunks, hits, hits - {0})

    def test_layout(self):
        raw = bytearray(f.SIZE)
        struct.pack_into("<iff", raw, f.POLICY, 36, 0.35, 48)
        key = struct.pack("<176f", *range(1, 177))
        op = struct.pack("<529f", *range(1, 530))
        result = f.install(bytes(raw), key, op)
        self.assertEqual(f.subset(result), key)
        self.assertEqual(result[f.TAIL :], op)
        self.assertEqual(f.install(result, bytes(704), bytes(2116)), raw)
        with self.assertRaises(ValueError):
            f.install(raw, key[:-1], op)
        shifted = bias.shift(result, -1)
        self.assertEqual(shifted[:-4], result[:-4])
        self.assertEqual(struct.unpack("<f", shifted[-4:])[0], 528)
        self.assertRaises(ValueError, bias.shift, result, 3)

    def test_context(self):
        x = np.random.default_rng(3).normal(size=(8, 8, 176)).astype(np.float32)
        observed = f.context(x, np.arange(8))
        for i, r0 in enumerate(x):
            rows = [(1, 0, 0, 0, *u) for u in r0]
            self.assertTrue(
                np.allclose(observed[i], r.drift.features(rows, i), atol=2e-7)
            )
        self.assertRaises(ValueError, f.context, x, np.arange(8) + 1)

    def test_location(self):
        scores = np.ones((6, 3))
        target = np.arange(6) % 3
        x = np.zeros((6, 3, 176))
        x[np.arange(6), target, 2] = 1.0
        correction = f.location(x, scores, target)
        self.assertTrue(np.array_equal((scores + x @ correction).argmax(1), target))
        self.assertRaises(ValueError, f.location, x, scores, target + 4)

    def test_reader(self):
        src = cap.program(cap.RUNNER.TOOLS)
        self.assertIn("portion.push_back", src)
        self.assertNotIn("reply.push_back", src)
        ids = [
            1,
            17,
            64,
            64,
            64,
            1054,
            1046,
            1053,
            33,
            1055,
            1046,
            1055,
            34,
            35,
            6566,
            1058,
        ]
        self.assertEqual(
            cap.check_input(ids, {"gold": "YES 521 7.7", "cutoff": 65}), (5, 9)
        )
        self.assertRaises(
            ValueError, cap.check_input, ids, {"gold": "YES 521 7.7", "cutoff": 54}
        )

    def test_extrema_do_not_imply_a_shared_threshold(self):
        mask = set(range(4))
        a, b = r.ceilings([1, 1, 1, 1], {0, 2}, {1, 3}, mask)
        self.assertEqual(a, (2, 1, 0, 0))
        self.assertEqual(b, (4, 2, 2, 1))
        self.assertRaises(ValueError, r.ceilings, [float("nan")], {0}, set(), {0})

    def test_branch_order(self):
        self.assertEqual(bias.branches([1, -2], [1, 2], [3, 4]), ([1, 4], [3, 2]))
        self.assertRaises(ValueError, bias.branches, [0], [1], [2])
        self.assertRaises(ValueError, bias.branches, [1, 2], [1], [2])
        self.assertEqual(
            r.drift.measures([(2, 1), (1, -1), (-2, -3)])[:5], [3, 3, 1, 1, 1]
        )

    def test_schedule(self):
        tasks = [
            panel.job(),
            *cap.jobs(),
            f.job(),
            z.held_job(),
            bias.job(),
            r.deliberation.job(),
            *(j for p in z.PANELS for j in z.jobs(p)),
        ]
        self.assertEqual(len(tasks), len({j.marker for j in tasks}))
        self.assertEqual(len(tasks), 25)
        self.assertEqual(bias.job().marker, bias.READY)
        for p in z.PANELS:
            for before, after in itertools.pairwise(z.jobs(p)):
                self.assertIn(before.marker, after.requires)
            self.assertIn(
                z.prior.marker(p, z.prior.fit.RECEIPT), next(z.jobs(p)).requires
            )

    def test_long_schedule(self):
        qs = panel.examples(self.names, True)
        with patch.object(panel, "panel", return_value=qs):
            self.addCleanup(r.deliberation.prompts.cache_clear)
            jobs = r.deliberation.prompts()
            self.assertEqual(len({q.uid for q in jobs}), 192)

    def test_never_publish_partial_set(self):
        with patch.object(
            z,
            "marker",
            side_effect=lambda p, a: SimpleNamespace(is_file=lambda: a == f.INTENT),
        ):
            self.assertRaises(ValueError, r.sessions.available, z.TOOLS)
