import unittest

import omission_map as m


class Omission(unittest.TestCase):
    def test_pairs(self):
        for split in m.SPLITS:
            rows = m.panel(split)
            self.assertEqual(len(rows), 75)
            for i in range(0, 72, 3):
                triple = rows[i : i + 3]
                true, absent, sham = [row[1].split() for row in triple]
                self.assertEqual(
                    sum(a != b for a, b in zip(true, absent, strict=True)), 1
                )
                self.assertEqual(
                    sum(a != b for a, b in zip(true, sham, strict=True)), 1
                )
                self.assertEqual(
                    sum(a != b for a, b in zip(absent, sham, strict=True)), 2
                )
                self.assertEqual([v[-1] for v in triple], [i // 3 % 2, 2, i // 3 % 2])
        choices = m.choose([{"contrast": [i] * 12} for i in range(26)])
        self.assertEqual(choices["Top four"], [22, 23, 24, 25])
        self.assertEqual(choices["Bottom four"], list(range(4)))
        self.assertEqual(choices["Remove top four"], list(range(22)))

    def test_score(self):
        import torch

        labels = [v[-1] for v in m.panel(m.SPLITS[0])]
        logits = torch.nn.functional.one_hot(torch.tensor(labels), 4).float() * 3
        out = m.measure(logits, [0, 1, 2])
        self.assertEqual(
            [out[k] for k in ("known", "missing", "extra", "groups", "copy")],
            [48, 24, 0, 12, 3],
        )
        logits[:, 2] += 8
        changed = m.measure(logits, [0, 1, 2])
        torch.testing.assert_close(
            torch.tensor(out["contrast"]), torch.tensor(changed["contrast"])
        )
        self.assertEqual(
            [changed[k] for k in ("known", "missing", "extra", "groups", "copy")],
            [0, 24, 48, 0, 1],
        )
