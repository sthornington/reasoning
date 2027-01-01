"""Controls for location learning, free generation and teacher-forced diagnostics."""

from unittest import TestCase

import numpy as np

import dense_three_address_report as r

f, t = r.f, r.t


class AddressTests(TestCase):
    def test_changing_only_the_name(self):
        rows = list(t.pairs.examples())
        self.assertEqual(len(rows), 144)
        for i in range(0, len(rows), 3):
            group = rows[i : i + 3]
            self.assertEqual([p for q, p, v in group], [0, 1, 2])
            self.assertEqual(len({q["user"].split("\n", 1)[1] for q, p, v in group}), 1)
            self.assertEqual(len({q["user"].splitlines()[0] for q, p, v in group}), 3)
            values = group[0][2]
            self.assertTrue(
                all(len(set(col)) == 3 for col in zip(*values, strict=True))
            )

    def test_location_with_padding_and_noncard_distractor(self):
        x = np.zeros((3, 6, 2), np.float32)
        key = np.array([1, 0])
        slots = np.array([[1, 2, 3]] * 3)
        lengths = np.array([5] * 3)
        x[range(3), [1, 2, 3], 0] = 1
        x[:, 5, 0] = 100
        self.assertEqual(f.evaluate(x, slots, lengths, key, 0), [3, 1, 3, 1])
        x[2, 4, 0] = 2
        self.assertEqual(f.evaluate(x, slots, lengths, key, 0), [2, 0, 3, 1])
        self.assertEqual(f.evaluate(x, slots + 1, lengths, key, 1), [2, 0, 3, 1])

    def test_fit_recovers_shared_feature(self):
        x = np.zeros((6, 4, 3), np.float32)
        positions = np.arange(6) % 3
        x[np.arange(6), positions, 2] = 1
        lengths = np.array([4] * 6)
        key = f.optimize(x, positions, lengths)
        self.assertTrue(np.array_equal((x @ key).argmax(axis=1), positions))
        self.assertRaises(ValueError, f.optimize, x, positions + 4, lengths)

    def test_gate_false_positive_and_mistimed_copy(self):
        scores = np.array([[0, 0, 0], [1, 0, 0], [0, 0.5, 0], [1, 0, 0]])
        self.assertEqual(f.gate.measure(scores, np.array([0, 0, 2, 3])), [1, 1, 1])
        self.assertRaises(ValueError, f.gate.normalize, np.zeros((2, 4)))

    def test_no_credit_for_forced_command(self):
        y = [100, 1032, 1051, 1052, 1053, 2]
        raw = [((2,), "")] * 3
        suffix = [(tuple(y[2:]), "")] * 3
        self.assertEqual(r.held(raw, suffix, [y] * 3), [0, 0, 0, 3, 3, 3, 0, 1])
        self.assertRaises(ValueError, r.held, raw, suffix, [y] * 2)
        suffix[1] = ((y[2], 2), "")
        raw[1] = (tuple(y), "")
        self.assertEqual(r.held(raw, suffix, [y] * 3), [1, 1, 1, 3, 2, 2, 0, 0])

    def test_shared_program_and_restore(self):
        for mode in (t.MAIN, t.TOOLS):
            src = t.program(mode)
            self.assertIn("llama_model_n_layer(model) == 19", src)
            self.assertEqual(src.count("bridge.choose(p,best)"), 1)
            self.assertEqual(src.count("bridge.history.push_back("), 2)
            self.assertIn("scores.size()==history.size()", src)
        self.assertEqual(f.path(f.BASE), f.path(f.RESET))
        self.assertEqual(f.BYTES, 112656)
        self.assertIs(r.tools.stage().Engine.generate.__globals__["b"].vector, f.path)

    def test_layout_alignment(self):
        layout = r.layout
        groups = [
            (
                list(range(i * 72, (i + 1) * 72)),
                list(range(360 + i * 72, 360 + (i + 1) * 72)),
            )
            for i in range(5)
        ]
        for i, expected in enumerate(groups):
            self.assertEqual(layout.groups(list(range(720)), i), expected)
        self.assertRaises(ValueError, layout.groups, list(range(719)), 0)
        line = next(t.pairs.examples())[0]["user"].splitlines()[1]
        for tag in layout.tags:
            self.assertIn(line.split()[-1][:-1], layout.modify(line, tag))
