"""Protect disjoint edits and check what counts as additional success."""

from itertools import pairwise
from unittest import TestCase

import dense_three_compose_report as r

f, z = r.fit, r.trial


class Compose(TestCase):
    def test_composition(self):
        a = b"12345678"
        b = b"02345679"
        c = b"12xx5678"
        self.assertEqual(f.join(a, b, c, 2, 4), b"02xx5679")
        for req, key in (
            (b"12ax5678", c),
            (b, b"12xx5679"),
            (b, c[:-1]),
            (a, c),
            (b, a),
        ):
            with self.assertRaises(ValueError):
                f.join(a, req, key, 2, 4)

    def test_added(self):
        self.assertEqual(r.joint({1, 2}, {1, 3}, {1, 4}, {2, 3, 5}), [3, 2, 1, 1, 2, 1])

    def test_dependencies(self):
        for panel in z.PANELS:
            jobs = list(z.jobs(panel))
            self.assertEqual(jobs[-1].marker, z.marker(panel, f.RESET))
            self.assertTrue(all(f.READY in j.requires for j in jobs))
            for a, b in pairwise(jobs):
                self.assertIn(a.marker, b.requires)
        self.assertIn(z.fresh.marker(f.RESET), next(z.jobs(z.FRESH)).requires)
        self.assertEqual(
            z.marker(z.TOOLS, f.REQUEST), z.request.marker(z.TOOLS, f.REQUEST)
        )
        self.assertEqual(
            z.marker(z.TOOLS, f.IDENTIFIER),
            z.axis.trials().stage().sessions().marker(f.IDENTIFIER),
        )
        self.assertNotEqual(
            z.marker(z.TOOLS, f.BASE), z.request.marker(z.TOOLS, f.BASE)
        )
        self.assertEqual(
            {j.command[-1] for j in z.jobs(z.TOOLS)}, {f.BASE, *f.EDITS, f.RESET}
        )
        self.assertEqual(set(z.independent().ORDERS[z.FRESH]), set(f.ORDER))
