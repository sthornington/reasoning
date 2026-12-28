import re
import unittest
from collections import Counter

import register_trial as r


class Register(unittest.TestCase):
    def test_keys(self):
        data = {}
        for split, qs in r.panels().items():
            data[split] = []
            for _, text, gold in qs:
                *entries, question = text.splitlines()
                target = re.search(r"\d+", question)[0]
                active = [s for s in entries if re.search(r"\d+", s)[0] == target]
                found = (
                    2
                    if not active
                    else int(active[0].split()[-1][:-1] != question.split()[-1][:-1])
                )
                self.assertEqual(gold, found)
                data[split].append([r.digest(text), gold, 2])
        full = r.score(data)
        for split, sc in full.items():
            n = 24 if split == r.TRAINS else 12
            self.assertEqual(
                (sc["known"], sc["absent"], sc["extra"], sc["complete"]),
                (n * 4, n * 2, 0, n),
            )
        for values in data.values():
            for item in values:
                item[1] = 2
        for split, sc in r.score(data).items():
            n = 24 if split == r.TRAINS else 12
            self.assertEqual(
                (sc["known"], sc["absent"], sc["extra"], sc["complete"]),
                (0, n * 2, n * 4, 0),
            )
        data[r.TRAINS][0][0] = "invalid"
        self.assertRaises(ValueError, r.score, data)

    def test_train_pairs(self):
        qs = r.trains()
        orders = Counter()
        for i in range(0, len(qs), 6):
            rows = qs[i : i + 6]
            for j in (0, 3):
                source = rows[j][1].split()
                for offset in (1, 2):
                    altered = rows[j + offset][1].split()
                    self.assertEqual(
                        sum(a != b for a, b in zip(source, altered, strict=True)), 1
                    )
            board = rows[0][1].splitlines()[:-1]
            names = [re.search(r"\d+", s)[0] for s in board]
            ids = [re.search(r"\d+", rows[0][1].splitlines()[-1])[0]]
            ids.append(
                next(
                    re.search(r"\d+", s)[0]
                    for s in board
                    if s.split()[-1][:-1] == rows[3][1].split()[-1][:-1]
                )
            )
            orders[tuple(names.index(num) for num in ids)] += 1
        self.assertEqual(len(orders), 6)
        self.assertEqual(set(orders.values()), {4})
