from unittest import TestCase

import dense_rollback as r
import dense_shared_audit as audit


class Guard(TestCase):
    def test_controls_match(self):
        off = dict.fromkeys(
            (
                "model",
                "inputs",
                "batch",
                "mode",
                "controller",
                "runtime",
                "registration",
            ),
            1,
        )
        off.update(budget=768, role="before")
        on = {
            **off,
            "role": "after",
            "adapter": "test",
            "experiment": 1,
            "widths": [1],
            "driver": "active",
            "trial": r.v.THINK,
        }
        r.verify_config(off, on)
        for key in set(off) - {"role"}:
            with self.assertRaises(ValueError):
                r.verify_config(off, {**on, key: 2})
        with self.assertRaises(ValueError):
            r.verify_config(off, {**on, "extra": 0})

    def test_opening_is_an_exact_action(self):
        ids = [("Search A", 0), ("Search B", 1), ("Search B", 2), ("Search B", 3)]
        start = dict(zip(ids, ("success", "key", "citation", "source"), strict=True))
        end = dict(zip(ids, ("verdict", "success", "success", "format"), strict=True))
        self.assertEqual(audit.compare(start, end), (3, 1, 0, 1, 1, 1, 0, 2))
        with self.assertRaises(ValueError):
            audit.compare(start, {})
        with self.assertRaises(ValueError):
            audit.compare(start, dict.fromkeys(ids, "missing"))
