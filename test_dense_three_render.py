import struct
from unittest import TestCase

import dense_three_render_report as report

fit = report.fit
z = report.z


class RenderTests(TestCase):
    def test_paired_overlap_counts_each_family_once(self):
        qs = [{"subject": i // 2} for i in range(24)]
        fields = report.contrast(qs, {0, 1, 2, 6}, {2, 3, 7})
        self.assertEqual(fields[:6], (4, 3, 1, 2, 3, 1))
        self.assertEqual(fields[-2:], (1, 1))

    def test_correct_tokens_can_become_invalid_words(self):
        qs = [{"gold": "YES 123 4.5"}, {"gold": "NO 123 5.2"}]
        data = [([57445, 1049, 2], "YES1"), ([14089, 2], "NO")]
        self.assertEqual(report.openings(qs, data), (2, 2, 1))
        self.assertRaises(ValueError, report.openings, qs, data[:1])

    def test_change_only_detector(self):
        x = bytearray(fit.export.reader.SIZE)
        p = fit.export.reader.POLICY
        struct.pack_into("<iff", x, p, 46, 0.35, 48)
        pos = 16 + 2816 * 4 + 12 + (4 * 2816 + 20 * 8448) * 4
        self.assertEqual(fit.OFFSET, pos)
        stop = pos + 4 * 8448
        struct.pack_into("<ii", x, stop, 5, 0)
        self.assertRaises(ValueError, fit.install, x)
        values = [(k - 4096) / 1024 for k in range(8448)]
        struct.pack_into("<8448f", x, pos, *values)
        saved = fit.install(x)
        self.assertEqual(len(saved), len(x))
        self.assertEqual(saved[:pos], x[:pos])
        self.assertEqual(saved[stop:], x[stop:])
        self.assertEqual(
            struct.unpack_from("<8448f", saved, pos), tuple(2 * v for v in values)
        )
        self.assertRaises(ValueError, fit.install, x[:-1])
        struct.pack_into("<f", x, pos, float("inf"))
        self.assertRaises(ValueError, fit.install, x)

    def test_actual_predicted_fields(self):
        tokens = list(range(100, 130))
        trace = (2, 1, 8, 12, 3, 57445, 0.6, 1.0)
        original = [57445, 2]
        out = [57445, 1032, 103, 104, 105, 1032, 112, 113, 114, 2]
        report.check_render(tokens, trace, original, out, 2)
        report.check_render(tokens, trace, original, original, 1)
        for bad in ([14089] + out[1:], out[:-1], out[:3] + [107] + out[4:]):
            self.assertRaises(
                ValueError, report.check_render, tokens, trace, original, bad, 2
            )
        self.assertRaises(
            ValueError, report.check_render, tokens, trace, original, out, 1
        )
        self.assertRaises(
            ValueError, report.check_render, tokens, (0, *trace[1:]), original, out, 2
        )
        self.assertRaises(ValueError, report.check_render, tokens, trace, [2], out, 2)
        report.check_render(tokens, trace, [2], [2], 2)

    def test_same_first_word_and_rollback(self):
        data = [([57445, 2], "YES")]
        other = [([14089, 2], "NO")]
        fit.verify(fit.BASE, data, data)
        for a in (fit.BASE, fit.RESET, fit.BOTH, fit.FORMAT):
            self.assertRaises(ValueError, fit.verify, a, data, other)
        self.assertRaises(ValueError, fit.verify, fit.WEIGHT, [], data)
        self.assertEqual(fit.head(fit.FORMAT), fit.head(fit.BASE))
        self.assertEqual(fit.head(fit.WEIGHT), fit.head(fit.BOTH))
        self.assertNotEqual(fit.head(fit.WEIGHT), fit.head(fit.FORMAT))
        self.assertIs(fit.binary(fit.BASE), fit.binary(fit.RESET))
        self.assertIs(fit.binary(fit.BOTH), fit.binary(fit.FORMAT))

    def test_controls_and_provenance(self):
        for kind in (fit.runner.TOOLS, fit.runner.LOGIC):
            code = fit.program(kind)
            self.assertIn("bridge.slot==2 && bridge.decision[24]>=0.7f", code)
            self.assertIn("size_t c=bridge.pick(0),v=bridge.pick(4)", code)
            self.assertEqual(code.count("bridge.choose(p,best)"), 1)
        jobs = [*fit.jobs(), z.build(), *z.jobs(z.LOGIC), *z.jobs(z.TOOLS)]
        self.assertEqual(len(jobs), 63)
        self.assertEqual(len({j.key for j in jobs}), len(jobs))
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for p in z.PANELS:
            for j in z.jobs(p):
                self.assertIn(z.previous.marker(p, fit.plan.RESET), j.requires)
                self.assertIn(z.logic.BUILD, j.requires)
        self.assertIn(fit.route.marker(fit.plan.RESET), jobs[2].requires)
        self.assertIn(fit.READY, jobs[2].requires)
