"""Independent assignment solver and deployment-stage tests."""

import itertools
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import binding_routes as b
import cognition
import parcel_fit as p
import parcel_report as report


class Routing(unittest.TestCase):
    def test_labels_and_controls(self):
        layouts = set()
        for group in b.groups():
            labels = []
            for hidden, shown, gold in group:
                keys = hidden.splitlines()[0].split(" are ")[1].strip(".").split()
                for question, n in ((hidden, 2), (shown, 3)):
                    obs = re.findall(r"Parcel (\w) goes to bay (\d)", question)
                    self.assertEqual(len(obs), n)
                    possible = [
                        v
                        for v in itertools.permutations(keys)
                        if all(v[int(i) - 1] == x for x, i in obs)
                    ]
                    self.assertEqual(len(possible), 1)
                    order = re.findall(r"\d", question.splitlines()[-1])
                    self.assertEqual(
                        gold, "".join(possible[0][int(x) - 1] for x in order)
                    )
                    self.assertEqual(
                        p.single(question).splitlines()[-1].split("?")[0][-1], order[0]
                    )
                layouts.add(frozenset(keys))
                labels.append(gold)
            self.assertNotEqual(labels[0][0], labels[1][0])
            self.assertEqual(labels[2][0], labels[3][0])
            self.assertNotEqual(labels[2], labels[3])
        self.assertEqual(len(layouts), 64)
        self.assertFalse(layouts & set(map(frozenset, b.RESERVED)))
        self.assertTrue(
            all("parcel" not in q.lower() for _, q, _, _ in p.probes()["Trains"])
        )

    def test_exclude_whole_groups(self):
        records = [[[a, 4, True] for _, _, a in group] for group in b.training()]
        records[0][0][0] = ""
        records[1][1][-1] = False
        good, ids = b.verify(records)
        self.assertEqual(good, 126)
        self.assertEqual(ids, list(range(2, 32)))
        with patch.object(b, "checked", return_value=(good, ids, records)):
            selected, rows = p.schedule()
            self.assertEqual(len(set(selected)), p.f.p.STEPS)
            self.assertTrue(set(selected) <= set(ids))
            self.assertTrue(all(len(r) == 8 for r in rows))
            self.assertTrue(all(r[0][2][0] == r[1][2] for r in rows))

    def test_assignment_swap_and_rollback(self):
        from transformers.models.ministral3.configuration_ministral3 import (
            Ministral3Config,
        )
        from transformers.models.ministral3.modeling_ministral3 import (
            Ministral3ForCausalLM,
        )

        cfg = Ministral3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            pad_token_id=0,
        )
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(8943)
            engine = SimpleNamespace(model=Ministral3ForCausalLM(cfg).eval())
            ids = torch.randint(4, 58, (48, 12))
            labels = torch.tensor([[4, 5, 6]] * 48)
            encoded = ((ids, torch.tensor([11] * 48)), labels)
            before = p.readout(engine, encoded)
            moved = p.readout(engine, encoded, [1, 2])
            self.assertTrue(torch.equal(before, p.readout(engine, encoded)))
            self.assertFalse(torch.equal(before, moved))
            self.assertEqual(len(p.effects(before, moved)), 12)
            predicted = torch.ones(12, 4, 2)
            self.assertEqual(p.accuracy(predicted), [48, 12, 12, 12])
            changed = predicted.clone()
            changed[:, :2, 0] -= 3
            changed[:, 2:, 0] += 2
            self.assertEqual(p.effects(predicted, changed), [1.0] * 12)
        sites = p.select(list(range(26)))
        self.assertEqual(sites["selected"], [22, 23, 24, 25])
        self.assertFalse(set(sites["selected"]) & set(sites["random"]))

    def test_separators_are_diagnostic_only(self):
        layout = [("ABC", "231", "123")]
        for text, valid, correct in (
            ("CAB", 1, 1),
            ("C,A,B", 1, 1),
            ("C A B", 1, 1),
            ("C, A, B", 1, 1),
            ("C B A", 1, 0),
            ("C A A", 0, 0),
            ("C,,A,B", 0, 0),
            ("cab", 0, 0),
            ("C A B.", 0, 0),
            ("CAB please", 0, 0),
            ("C\nA\nB", 0, 0),
        ):
            strict = int(text == "CAB")
            item = {"moves": "AC", "done": True, "final": text, "correct": bool(strict)}
            self.assertEqual(
                report.separators([item], layout),
                [1, strict, valid, correct, correct - strict, valid - correct],
            )
            self.assertEqual(report.stages([item], layout)[-1], strict)
            del item["final"]
            self.assertIsNone(report.separators([item], layout))

    def test_game_stage_history(self):
        layout = [("ABC", "231", "123")]
        for answer, valid, won in (("CAB", 1, 1), ("CBA", 1, 0), ("CCC", 0, 0)):
            replies = iter(("A", "C", answer))
            model = SimpleNamespace(
                generate=lambda qs, n, replies=replies: [(next(replies), 1, True)]
            )
            records = cognition.play(model, layout, record_final=True)
            self.assertEqual(report.stages(records, layout), [1, 1, 1, 1, valid, won])
            del records[0]["final"]
            self.assertEqual(report.stages(records, layout)[-2], "–")
        model = SimpleNamespace(generate=lambda qs, n: [("A", 1, True)])
        self.assertEqual(
            report.stages(cognition.play(model, layout, record_final=True), layout),
            [1, 1, 0, 0, 0, 0],
        )

    def test_dispatch(self):
        import campaign
        import layer_reserve as z

        jobs = list(campaign.plan())
        pos = {w.key: i for i, w in enumerate(jobs)}
        self.assertEqual(len(pos), len(jobs))
        self.assertLess(pos["parcel-teacher"], pos["parcel-fit"])
        for k in p.ARMS:
            self.assertEqual(z.adapter_base(k), z.adapter_base(p.PARENT))
            self.assertEqual(p.f.receipt(k), p.DONE)
            self.assertLess(pos["parcel-fit"], pos["layer-reserve-" + k])
            self.assertLess(pos["layer-reserve-" + k], pos["work-repeat-" + k])
            self.assertLess(
                pos["state-tool-direct-" + k], pos["independent-direct-" + k]
            )
