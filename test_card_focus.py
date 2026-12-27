import unittest
from unittest.mock import patch

import torch

import card_focus as c


class CardFocus(unittest.TestCase):
    def test_matching(self):
        all_inputs = set()
        for split in c.SPLITS:
            prompts = c.pairs(split)
            self.assertEqual(len(prompts), 24)
            all_inputs.update(prompts)
            for j in range(0, len(prompts), 4):
                batch = [text.splitlines() for system, text in prompts[j : j + 4]]
                self.assertTrue(all(len(row) == 3 for row in batch))
                self.assertEqual(batch[0][0], batch[1][0])
                self.assertEqual(batch[2][0], batch[3][0])
                self.assertNotEqual(batch[0][0], batch[2][0])
                self.assertEqual(batch[0][1], batch[2][1])
                self.assertEqual(batch[1][1], batch[3][1])
                for pos, row in enumerate(batch):
                    self.assertEqual(
                        row[0].split()[1][:-1] == row[1].split()[0],
                        pos in (0, 3) and split != "unrelated",
                    )
        self.assertEqual(len(all_inputs), 72)

    def test_interaction_and_counterbalancing(self):
        offset = torch.tensor([8.0, 10.0, 15.0, 17.0])
        self.assertEqual(c.interaction(offset).item(), 0)
        x = torch.tensor([-1.0, 1.0, 1.0, -1.0])
        self.assertEqual(c.interaction(x + offset).item(), 2.0)
        with patch.object(c, "FACT", (0, 1)), patch.object(c, "WEB", (2, 3)):
            v = torch.stack((x, x - 1, -x, -x - 1), dim=1)
            self.assertEqual(c.summary(v)["whole"], 1)
            self.assertEqual(c.summary(v, True)["correct"], 2)
            self.assertAlmostEqual(c.summary(v)["contrast"], 4.0)
            v[:, 0] = 10
            self.assertEqual(c.summary(v)["whole"], 0)
            self.assertEqual(c.summary(v, True)["whole"], 1)

    def test_site_selection(self):
        delta = {
            f"blk.{i}.{kind}_norm.weight": i - 4.1
            for kind in c.n.SITES
            for i in range(26)
        }
        groups = c.select(delta)
        self.assertEqual(c.select(dict(reversed(list(delta.items())))), groups)
        self.assertEqual(len(set().union(*groups.values())), 18)
        self.assertEqual({int(k.split(".")[1]) for k in groups["top"]}, {23, 24, 25})
        self.assertEqual({int(k.split(".")[1]) for k in groups["quiet"]}, {3, 4, 5})
        self.assertRaises(ValueError, c.select, {})
        self.assertRaises(ValueError, c.select, dict(delta, other=float("nan")))
        self.assertEqual(len(list(c.trials())), 4)
        self.assertRaises(ValueError, c.path, "gain-before")

    def test_matched_practice(self):
        import card_practice as p

        clean = [
            {
                "user": f"Exhibit {c.e.task.TOPICS[0]}. Question {i}\nState",
                "gold": "WEB 2024-03",
            }
            for i in range(190)
        ]
        with patch.object(c.n, "lessons", return_value=(list(range(288)), clean)):
            groups = p.curriculum()
            for a, b in zip(groups[1], groups[2], strict=True):
                self.assertEqual(a["gold"], b["gold"])
                q, extra, state = b["user"].splitlines()
                self.assertEqual(q + "\n" + state, a["user"])
                self.assertNotEqual(extra.split()[0], c.e.task.TOPICS[0])
        batches = list(p.schedule())
        self.assertEqual(len(batches), 24)
        self.assertEqual(len({i for b in batches for i in b[:6]}), 144)
        self.assertEqual(
            sorted(i for b in batches for i in b[6:]), list(range(288, 668))
        )
        for b in batches:
            m = (len(b) - 6) // 2
            self.assertEqual([i + 190 for i in b[6 : 6 + m]], b[6 + m :])
        self.assertEqual(len(list(c.trials(trained=True))), 6)

    def test_first_error_priority(self):
        import card_failures as detail

        q = {
            "name": "X",
            "month": "2023-01",
            "card": "828",
            "above": True,
            "need": "both",
        }
        cat = {"2023-01": {"magnitude": 7.4}}
        actions = [
            ["facts", "X", 6],
            ["web", "2023-01", 7],
            ["answer", "YES 828 7.4", 10],
        ]
        expected = {
            "source": (0, "web", "2023-01"),
            "key": (1, "web", "2023-02"),
            "extra": (2, "web", "2023-01"),
            "invalid": (1, "invalid", ""),
            "cutoff": (0, "cutoff", ""),
            "identifier": (2, "answer", "NO 123 7.1"),
            "value": (2, "answer", "NO 828 7.1"),
            "decision": (2, "answer", "NO 828 7.4"),
        }
        for why, (pos, kind, key) in expected.items():
            self.assertEqual(
                detail.reason(q, actions[:pos] + [[kind, key, 3]], cat), why
            )
        self.assertEqual(detail.reason(q, actions, cat), "pass")
        self.assertEqual(set(expected) | {"pass"}, set(detail.REASONS))
