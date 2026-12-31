"""Safety checks for exchanging only verified first actions on the same question."""

import unittest
from unittest.mock import patch

import dense_source_cross_report as rep

x = rep.x


def paths(first, other=None):
    return [[{"uid": "u", "actions": [first] + ([other] if other else [])}]]


class Crossed(unittest.TestCase):
    def test_disjoint_losses(self):
        self.assertEqual(
            rep.limits({1, 2, 3, 4}, {1, 2, 3, 5}, {1, 2, 5}, {1, 4, 5}),
            [3, 1, 2, 1, 1, 1],
        )
        with self.assertRaises(ValueError):
            rep.limits({1}, {1}, set(), {1})

    def test_roundtrip(self):
        book = x.g.t.task.book
        for kind, key in [
            ("facts", book.TOPICS[0]),
            ("web", next(iter(book.MONTHS.values()))),
            ("answer", "NO 101 7.1"),
            ("invalid", ""),
            ("cutoff", ""),
        ]:
            text, n, done = x.response([kind, key, 23], book)
            self.assertEqual(x.g.e.parse(text, done, book), [kind, key])
            self.assertEqual(n, 23)
        for invalid in (
            ["web", "no such month", 2],
            ["invalid", "other", 2],
            ["cutoff", "", 25],
        ):
            with self.assertRaises(ValueError):
                x.response(invalid, book)

    def test_single_intervention(self):
        donor = paths(["invalid", "", 3])
        src = x.g.e.Student
        actual = [("NO 111 7.1", 10, True)]
        first = ([("s", "q")], [("", 3, True)], [["answer", "NO 111 7.1", 10]])
        with (
            patch.object(src, "__init__", return_value=None),
            patch.object(src, "generate", return_value=actual),
            patch.object(x, "openings", return_value=first),
        ):
            make = x.factory(donor, donor)
            engine = make(None, "direct", 12)
            with self.assertRaises(ValueError):
                engine.generate([("wrong", "q")], 24)
            self.assertEqual(engine.generate(first[0], 24), first[1])
            self.assertEqual(engine.generate(first[0], 24), actual)

    def test_hold_first_action(self):
        error = ["invalid", "", 3]
        call = ["facts", "A", 3]
        a, b = paths(call, error), paths(call, ["cutoff", "", 24])
        x.confirm(a, b, False)
        self.assertEqual(rep.compare(a, b), (1, 1, 1))
        self.assertEqual(rep.compare(a, a), (1, 1, 0))
        self.assertEqual(rep.compare(b, paths(["facts", "B", 3], error)), (1, 0, 0))
        self.assertEqual(rep.compare(paths(error), b), (0, 0, 0))
        for bad in (paths(call), paths(error), paths(["facts", "B", 3], error)):
            with self.assertRaises(ValueError):
                x.confirm(a, bad, False)
        with self.assertRaises(ValueError):
            x.confirm(a, b, True)
        with self.assertRaises(ValueError):
            x.confirm(paths(error), paths(error, error), False)

    def test_all_pairs_have_controls(self):
        jobs = list(x.jobs())
        self.assertEqual(
            {j.marker for j in jobs}, {x.marker(a, b) for a in x.ARMS for b in x.ARMS}
        )
        for j, (a, b) in zip(jobs, x.PAIRS, strict=True):
            self.assertIn(x.original(a), j.requires)
            self.assertIn(x.original(b), j.requires)
            if a != b:
                self.assertIn(x.marker(a, a), j.requires)
                self.assertIn(x.marker(b, b), j.requires)

    def test_isolated_runs_keep_diagonals_and_supersede_mixed_outputs(self):
        for before, after, (a, b) in zip(
            x.jobs(), rep.iso.jobs(), x.PAIRS, strict=True
        ):
            self.assertEqual(before.requires, after.requires)
            self.assertEqual(before.key, after.key)
            self.assertEqual(before.marker == after.marker, a == b)
            self.assertEqual(
                after.command[-3],
                "dense_source_cross.py" if a == b else "dense_source_isolated.py",
            )
            self.assertEqual(after.command[-2:], (a, b))
