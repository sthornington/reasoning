import unittest

import dense_stream_stages as s


class SearchStagesTests(unittest.TestCase):
    def test_flipped_decisions_versus_fixed_path(self):
        old = dict(
            enumerate(
                [
                    "first",
                    "right",
                    "answer",
                    "later",
                    "right",
                    "answer",
                    "invalid",
                    "right",
                    "extra",
                ]
            )
        )
        new = dict(
            enumerate(
                [
                    "right",
                    "first",
                    "right",
                    "later",
                    "answer",
                    "answer",
                    "right",
                    "right",
                    "answer",
                ]
            )
        )
        counts, changes, failures = s.compare(old, new)
        self.assertEqual(counts, [9, 8, 1, 1, 4, 3, 2, 4, 2, 2])
        self.assertEqual(changes, [[1, 0, 0, 1, 1], [1, 0, 0, 1, 0]])
        self.assertEqual(failures, [1, 1, 0, 3, 0])

    def test_only_matching_ids_with_known_first_failure_allowed(self):
        for new in ({2: "right"}, {1: "unknown"}, {}):
            with self.assertRaises(ValueError):
                s.compare({1: "first"}, new)

    def test_catalogs_do_not_overlap(self):
        data = {(s.CATALOGS[i % 2], i): "right" for i in range(192)}
        sets = s.panels(data)
        self.assertEqual(sets["A"] | sets["B"], data)
        self.assertTrue(sets["A"].keys().isdisjoint(sets["B"]))
        data.popitem()
        with self.assertRaises(ValueError):
            s.panels(data)
