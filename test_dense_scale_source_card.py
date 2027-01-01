import unittest

import dense_scale_source_card_report as r


class RecordPlacement(unittest.TestCase):
    def test_position_and_format(self):
        lines = ["task?", "A Catalog card 4", "B Catalog card 2", "USGS day", "action?"]
        card = "Amber exhibit. Sample month 2001-10. Catalog card 456."
        variants = r.card.variants("rules", lines, card)
        self.assertEqual(len(set(variants)), 5)
        self.assertNotIn(card, variants[0])
        self.assertLess(variants[1].index(card), variants[1].index("A Catalog"))
        self.assertGreater(variants[3].index(card), variants[3].index("B Catalog"))
        self.assertTrue(all("Service note 456." in variants[i] for i in (2, 4)))
        for line in ("Amber subject?", "subject 2001-10?"):
            with self.assertRaises(ValueError):
                r.card.variants("rules", [line, *lines[1:]], card)

    def test_two_controls_both_places(self):
        a, b = r.card.s.SOURCES
        yes, no = sorted(r.EARLY)
        e, c = r.score([a, yes, a, no, b, b, yes, b, b, 4], [a, b])
        self.assertEqual(e, [set(), {0, 1}, set(), {0}, set()])
        self.assertEqual(c, [{0, 1}, set(), {0, 1}, {1}, set()])
        self.assertTrue(r.passed(e))
        e[4] = {1}
        self.assertFalse(r.passed(e))
        with self.assertRaises(ValueError):
            r.score([a, b], [a])

    def test_grouped(self):
        keys = [i // 6 for i in range(72)]
        self.assertEqual(r.grouped(keys, {0, 6, 7}, {1, 2, 9}), [1, 10, 1])
        with self.assertRaises(ValueError):
            r.grouped(keys[1:], set(), set())

    def test_scheduler(self):
        prep, measure = r.card.jobs()
        self.assertIn(prep.marker, measure.requires)
        self.assertEqual(r.card.READY, measure.marker)
        self.assertEqual(r.card.N, 720)
        self.assertEqual(len(set(r.card.DUP)), 30)
