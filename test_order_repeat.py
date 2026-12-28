"""Validate order-only contrasts and keep the two inequality signs from canceling."""

import unittest

import order_repeat as r


class SecondCatalog(unittest.TestCase):
    def test_matched_prompts(self):
        panels = r.prompts()
        known = {p for k in r.f.LAYOUTS for p in r.f.panel(k)}
        for panel in panels.values():
            self.assertEqual(len(panel), 24)
            self.assertFalse(known.intersection(panel))
            for first, last in zip(panel[::2], panel[1::2], strict=True):
                self.assertEqual(first[0], last[0])
                self.assertNotEqual(first[1], last[1])
                self.assertCountEqual(first[1].splitlines(), last[1].splitlines())
        tasks = list(r.jobs())
        self.assertEqual(len(tasks), 2)
        for item in tasks:
            self.assertEqual(item.requires, tuple(r.f.marker(k) for k in r.f.MODELS))
            self.assertEqual(item.marker, r.marker(item.command[-1]))

    def test_magnitude_before_averaging(self):
        data = {
            name: {k: [x] * 12 for k in ("base", *r.LABELS, *r.RANDOM)}
            for name, x in zip(r.PANELS, (2.0, -4.0), strict=True)
        }
        r.validate(data)
        self.assertEqual(r.absolute(data, "base"), [3.0] * 12)
        data["changed"]["strong"][0] = float("nan")
        self.assertRaises(ValueError, r.validate, data)
        del data["changed"]["strong"]
        self.assertRaises(ValueError, r.validate, data)
        self.assertRaises(ValueError, r.validate, {"changed": data["reverse"]})


if __name__ == "__main__":
    unittest.main()
