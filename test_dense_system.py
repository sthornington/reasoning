"""System-only attention swaps, paired probability changes and rollback checks."""

import struct
import unittest

import dense_system as s
import dense_system_probe as d


def bank(tokens, fill):
    pack = struct.pack
    n = len(tokens)
    raw = pack("<4I", 0xAF143CD8, 0, 12, n)
    raw += b"".join(pack("<3i", j, 1, 0) for j in range(n))
    raw += pack("<4I", 0, 26, 0, 0)
    raw += (pack("<iQ", 1, 4) + bytes([fill]) * (4 * n)) * 52
    raw += pack("<11I", *([0] * 11))
    return pack(f"<i{n}ii", n, *tokens, len(raw)) + raw


class State(unittest.TestCase):
    def test_delimiters(self):
        self.assertEqual(s.boundary([1, 17, 420, 18, 3, 455, 2]), (1, 17, 420, 18, 3))
        for seq in ([1, 17, 18, 2, 3], [1, 17, 18, 3], [1, 2, 18, 3, 5], [1, 17, 5]):
            self.assertRaises(ValueError, s.boundary, seq)

    def test_replacements(self):
        seq = [(1, 17, 18, 3), (1, 17, 6, 18, 3)]
        a, z = (b"".join(bank(x, y) for x in seq) for y in (11, 22))
        parts = s.combinations(a, z, seq)
        for key, _, lo, mid, hi in s.split(a, seq):
            other = s.VALUES if key == s.KEYS else s.KEYS
            self.assertEqual(parts[key][lo:hi], z[lo:hi])
            self.assertEqual(parts[other][lo:hi], a[lo:hi])
            self.assertEqual(parts[s.FIRST][lo:hi], z[lo:mid] + a[mid:hi])
            self.assertEqual(parts[s.REST][lo:hi], a[lo:mid] + z[mid:hi])
        self.assertRaises(ValueError, s.combinations, a, a, seq)
        self.assertRaises(ValueError, s.combinations, a, z + bytes(1), seq)
        self.assertRaises(ValueError, s.combinations, a, z, list(reversed(seq)))

    def test_native_contract(self):
        code = s.source()
        self.assertEqual(code.count("j=bank.install(ctx,i,p)"), 1)
        self.assertIn('mode=="play"', code)
        self.assertIn("SystemState::read_seq(ctx)==x.kv", code)
        self.assertIn("!compared[id]", code)

    def test_chained(self):
        jobs = list(s.jobs()) + list(d.jobs())
        self.assertEqual(len({j.key for j in jobs}), 8)
        for k in s.LAYOUTS:
            j = next(x for x in jobs if x.marker == d.marker(k))
            self.assertIn(s.marker(k), j.requires)
            self.assertIn(j.marker, jobs[-1].requires)
            self.assertEqual(d.modes(k)[-1], s.RESET)

    def test_square_root_contrast(self):
        import numpy as np

        ref = np.arange(256 * 3).reshape(256, 3) % 7
        ref = ref.astype(float)
        self.assertEqual(d.summarize(ref, ref + 500), [[0, 0, 0]] * 4)
        constant = np.zeros_like(ref)
        for level, err, _ in d.summarize(ref, constant):
            self.assertTrue(0 < level < 1)
            self.assertAlmostEqual(err, 1)
        self.assertRaises(ValueError, d.summarize, constant, ref)
        changed = ref.copy()
        changed[:192:2], changed[1:192:2] = ref[1:192:2], ref[:192:2]
        result = d.summarize(ref, changed)
        for level, err, _ in result[:3]:
            self.assertGreater(level, 0)
            self.assertAlmostEqual(err, 4)
        self.assertEqual(result[3], [0, 0, 0])
