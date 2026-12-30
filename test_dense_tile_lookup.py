from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dense_tile_lookup_report as r
from inquiry import write

u, b, t = r.u, r.b, r.t


class LookupTests(TestCase):
    def test_only_exact_ordered_calls_can_start_a_success(self):
        stages = {k: k for k in r.pairs.audit.CODES}
        self.assertEqual(
            r.starts(stages),
            {"later", "extra", "invalid", "citation", "verdict", "success"},
        )
        with self.assertRaises(ValueError):
            r.starts({"new": "unknown"})
        self.assertEqual(r.changes({"a", "b"}, {"b", "c", "d"}), (2, 1, 1))

    def test_directions_and_denominators(self):
        arms = {b.BASE: {1, 2}, "pair": {4}, "pair-early": {3, 4}, "pair-late": {2, 3}}
        rows = [x for x in r.cross(arms) if x.startswith("| pair |")]
        self.assertEqual(
            rows,
            [
                "| pair | Local | 2 | 2 | 1 | 1 | 0 |",
                "| pair | Edited | 2 | 1 | 0 | 1 | -1 |",
            ],
        )
        self.assertFalse(r.cross({b.BASE: {1, 2}}))

    def test_each_cross_is_tied_to_the_internal_experiment(self):
        jobs = list(u.jobs())
        self.assertEqual(len(jobs), 7)
        for j, key in enumerate(u.ORDER):
            self.assertEqual(jobs[j].marker, u.marker(key))
            self.assertIn(t.marker(b.BASE, u.MODE), jobs[j].requires)
            self.assertIn(u.tail.READY, jobs[j].requires)
            if j:
                self.assertIn(jobs[j - 1].marker, jobs[j].requires)
            if key != u.RESET:
                self.assertIn(u.tail.marker(key), jobs[j].requires)
        with self.assertRaises(ValueError):
            u.marker("pair")
        with self.assertRaises(ValueError):
            u.config("pair-late", t.v.THINK)

    def test_exact_replay_includes_failed_actions(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "one.json"
            data = {
                "data": {
                    k: {"rows": [{"actions": [["invalid", "", 4]]}]}
                    for k in ("first", "second")
                }
            }
            write(path, data)
            other = Path(root) / "two.json"
            write(other, data)
            with (
                patch.object(t, "marker", return_value=path),
                patch.object(t, "checked"),
                patch.object(u, "config", return_value={}),
                patch.object(t.t, "groups", return_value={"search": set()}),
            ):
                self.assertEqual(u.checked(u.RESET, file=other), {"search": set()})
                data["data"]["first"]["rows"][0]["actions"][0][2] = 5
                write(other, data)
                with self.assertRaises(ValueError):
                    u.checked(u.RESET, file=other)
