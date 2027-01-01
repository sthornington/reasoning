import struct
import unittest

import dense_three_order_report as order
import dense_three_time_report as report

s = report.study


class StepTests(unittest.TestCase):
    def test_layout(self):
        parent = bytearray(s.f.LENGTH + 8 + 9 * 4 * s.f.source.W)
        struct.pack_into("<i", parent, s.POLICY, 4)
        edited = bytearray(parent)
        edited[s.ROWS] = b"b" * (3 * s.f.WIDTH)
        proposed = s.install(bytes(parent), bytes(edited))
        for a, raw in proposed.items():
            mask = a in (s.MASK, s.COMBINED)
            self.assertEqual(len(raw), len(parent) + (0 if mask else 101376))
            self.assertEqual(
                struct.unpack_from("<i", raw, s.POLICY)[0], 6 if mask else 5
            )
            self.assertEqual(raw[s.ROWS], (edited if a in s.OPEN else parent)[s.ROWS])
            if not mask:
                self.assertEqual(
                    raw[len(parent) :], (parent if a in s.OPEN else edited)[s.ROWS]
                )
        edited[-1] = 10
        with self.assertRaises(ValueError):
            s.install(bytes(parent), bytes(edited))

    def test_both_programs(self):
        for k in s.runner.KINDS:
            src = s.runner.program(k)
            self.assertIn("timing==5) row=later[j].data()", src)
            self.assertIn("timing==6) {result[j]=0; continue;}", src)
            self.assertIn("decision.begin()+begin", src)
            self.assertIn("bridge.initial=(step==0)", src)
            self.assertNotIn("timing==", s.runner.parent.program(k))

    def test_causal_recomposition(self):
        old = ((9, 10), "x")
        new = ((9, 11), "y")
        omit = ((9, 12), "z")
        raw = dict(
            zip(
                s.ORDER,
                ([v] for v in (old, new, old, new, omit, omit, old)),
                strict=True,
            )
        )
        s.validate(raw)
        for name, value in (
            (s.FIRST, new),
            (s.LATER, old),
            (s.RESET, new),
            (s.MASK, old),
            (s.FIRST, ((8, 11), "q")),
        ):
            with self.assertRaises(ValueError):
                s.validate({**raw, name: [value]})

    def test_teacher_direction_and_actual_choice(self):
        # A positive change in log odds need not change the most likely token.
        values = []
        for k in (0, 0, 0, 0, 1, 1, 2, 2):
            logits = [-1.0, -8.0, -8.0, -15.0]
            logits[k] += 0.1
            values.append(["test", order.coach.TOKENS[0], *logits])
        self.assertEqual([r[2:] for r in order.teacher_shifts(values)], [(2, 2, 0)] * 3)
        with self.assertRaises(ValueError):
            order.teacher_shifts(values[1:])

    def test_jobs(self):
        jobs = [s.runner.job()]
        for c in s.cap.CUTS:
            jobs.extend(s.jobs(c))
            self.assertEqual(s.head(c, s.RESET), s.head(c, s.BASE))
            self.assertEqual(s.trial.trial.runner, s.runner)
            self.assertEqual(s.sessions.engine.runner, s.runner)
            self.assertIs(s.trial.trial.inputs, s.earlier.inputs)
            self.assertIn(s.trial.marker(c), [j.marker for j in jobs])
        self.assertEqual(len({j.key for j in jobs}), 37)
        self.assertEqual(len({j.marker for j in jobs}), 37)
