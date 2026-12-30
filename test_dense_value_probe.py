import unittest
from unittest.mock import patch

import dense_value_score as d

p, v, s = d.p, d.v, d.s


class ValueExperiments(unittest.TestCase):
    def test_first_answer(self):
        import numpy as np

        rng = np.random.default_rng(335)
        ref = rng.normal(size=(256, 11))
        candidate = ref.copy()
        candidate[:112] = 0
        candidate[224:] = (
            candidate[224:].reshape(16, 2, -1)[:, ::-1].copy().reshape(32, -1)
        )
        result = d.responses(ref, candidate)
        self.assertAlmostEqual(result["first"][1], 1)
        self.assertEqual(result["second"], [0, 0, 0])
        self.assertAlmostEqual(result["negation"][1], 4)
        self.assertRaises(ValueError, d.responses, ref[:-2], candidate[:-2])
        self.assertRaises(ValueError, d.responses, ref * 0, candidate)

    def test_blocks(self):
        segments = (
            [(s.VALUES, 14, 0, 0, 1), (s.KEYS, 15, 1, 1, 2)]
            + [(s.VALUES, 15, i, i, i + 1) for i in (2, 3, 4)]
            + [(s.KEYS, 16, 5, 5, 6)]
        )
        with patch.object(s, "split", return_value=segments):
            raw = bytes(6)
            p.protected(raw, bytes([0, 0, 1, 1, 1, 2]), [])
            for idx in (0, 1, 2, 3, 4):
                bad = bytearray([0, 0, 1, 1, 1, 2])
                bad[idx] ^= 1
                self.assertRaises(ValueError, p.protected, raw, bad, [])

    def test_decisions(self):
        record = {a: {k: [0.5, 1, 0] for k in d.PARTS} for a in p.modes(s.LOCAL)}
        values = {v.EDIT: [0.9, 1, 0], v.REVERSE: [1.1, 1, 0]}
        doc = {"values": values, "effects": record}
        for mode in (v.ONE, v.EDIT):
            for part in d.PARTS[:2]:
                record[mode][part] = [0.25, 0.8, 0]
        self.assertTrue(all(d.decisions(doc).values()))
        record[v.TWO]["second"][0] = 0.25
        record[v.REVERSE]["first"][1] = 0.5
        values[v.EDIT][0] = 1
        self.assertFalse(any(d.decisions(doc).values()))

    def test_states_and_adapters(self):
        with patch.object(s, "files", return_value=(("model", "adapter"), None)):
            for k in v.CUTS:
                self.assertEqual(p.condition(k, s.RESET), p.condition(k, s.SELF))
                self.assertEqual(p.condition(k, p.BACK), p.condition(k, s.RAW))
                for arm in v.WEIGHTS:
                    self.assertEqual(
                        p.condition(k, arm), (("model", v.dest(k, arm)), "-")
                    )
                for arm in v.STATES:
                    self.assertEqual(
                        p.condition(k, arm), (("model", "adapter"), v.dest(k, arm))
                    )
        self.assertRaises(ValueError, p.condition, s.WIDE, v.EDIT)
        jobs = list(p.jobs())
        self.assertEqual({q.marker for q in jobs[2:]}, set(d.job().requires))
