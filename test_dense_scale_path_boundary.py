"""Controls for equal-length work exchanges and paired agreement."""

from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase

import dense_scale_path_boundary as b


class TestBoundary(TestCase):
    def test_only_exclude_unequal(self):
        def pair(idx, n0, n1):
            return [
                (
                    SimpleNamespace(
                        side=i, answer=i, group=idx, code="ab", direction=0
                    ),
                    [50 + i] * n + [34, 35, 6566, 1058],
                )
                for i, n in enumerate((n0, n1))
            ]

        good = pair(0, 15, 15)
        self.assertEqual(b.aligned(good + pair(1, 14, 15)), good)
        self.assertRaises(ValueError, b.aligned, good[::-1])
        self.assertRaises(ValueError, b.aligned, good[:1])
        good[0][1][1:] = [12]
        self.assertRaises(ValueError, b.aligned, good)

    def test_recovery_and_loss(self):
        def rows(target, base, last):
            values = []
            for i, a in enumerate(target):
                obs = dict.fromkeys(b.ARMS, base[i])
                obs.update(full=a, opposite=target[i ^ 1], last=last[i])
                values.append(obs)
            return values

        pair = rows([4, 7, 9, 9], [4, 7, 8, 8], [7, 4, 9, 9])
        doc = b.measures(
            pair * len(b.LABELS),
            [k for k in b.LABELS for _ in range(2)],
            [4, 7, None, 9],
        )
        self.assertEqual(doc["summary"]["1"]["last"], [4, 2, 2, 2, 2, 1, 0, 1])
        self.assertEqual(doc["direct"]["last"], [3, 2, 1, 1, 2])
        b.validate(doc["direct"], b.ARMS, 4)
        scores = doc["summary"]["1"]
        b.validate(scores, b.ARMS, 4)
        for key, index, value in (
            ("last", 6, 1),
            ("base", 1, 4),
            ("opposite", 7, 0),
            ("full", 2, 3),
        ):
            bad = deepcopy(scores)
            bad[key][index] = value
            self.assertRaises(ValueError, b.validate, bad, b.ARMS, 4)
        self.assertRaises(ValueError, b.measures, pair, ["0"], [])

    def test_order(self):
        first, repeat = list(b.jobs())
        self.assertIn(first.marker, repeat.requires)
        self.assertIn(b.d.READY, first.requires)
        self.assertIn(b.tail.BUILD, first.requires)
        self.assertIn(b.trial.sealed().marker(b.trial.c.RESET), first.requires)
        self.assertNotIn(first.marker, first.requires)
        self.assertEqual(first.command[-2:], (b.SCRIPT.name, "first"))
        self.assertEqual(repeat.command[-2:], (b.SCRIPT.name, "repeat"))
        self.assertRaises(ValueError, b.marker, "invalid")
