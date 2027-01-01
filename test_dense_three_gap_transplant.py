"""Control which weights can change and isolate the comparison from fitting."""

from itertools import pairwise
from unittest import TestCase

import dense_three_gap_transplant as z


class TransferTest(TestCase):
    def test_frozen_bytes(self):
        raw = b"0123456789"
        changes = [(7, b"78", b"BB"), (1, b"12", b"AA")]
        self.assertEqual(z.transfer(raw, changes), b"0AA3456BB9")
        for wrong in (
            (7, b"78", b"JJ"),
            (4, b"5", b"T"),
            (5, b"5", b"56"),
            (3, b"3", b"3"),
            (9, b"90", b"HI"),
        ):
            with self.assertRaises(ValueError):
                z.transfer(raw, changes + [wrong])

    def test_no_new_fit(self):
        jobs = list(z.jobs())
        self.assertIn(z.fit.READY, jobs[0].requires)
        self.assertIn(z.parent.READY, jobs[0].requires)
        self.assertIn(z.fresh.DEST, jobs[1].requires)
        self.assertEqual(
            z.ORDER, ("centered", "late", "tokens", "permuted", "short", "restore")
        )
        self.assertEqual([j.marker for j in jobs[1:]], [z.marker(a) for a in z.ORDER])
        for x, y in pairwise(jobs):
            self.assertIn(x.marker, y.requires)
        self.assertEqual(z.stage().gain.BASE, z.BASE)
        self.assertEqual(z.stage().requests, z.fresh.requests)
        self.assertEqual(z.stage().fit.head(z.BASE), z.stage().fit.head(z.fit.MATCH))
        self.assertEqual(z.fresh.stage().gain.BASE, z.fit.BASE)
        self.assertFalse(
            {j.marker for j in jobs}.intersection(j.marker for j in z.fresh.jobs())
        )
        with self.assertRaises(ValueError):
            z.deployment(z.fit.BASE)
