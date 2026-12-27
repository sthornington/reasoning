import tempfile
import unittest
from pathlib import Path

import torch

import norm_transfer as n


class Gains(unittest.TestCase):
    def test_equal_weight_of_domains_and_replies(self):
        loss = torch.tensor([1.0, 1.0, 7.0, 9.0, 2.0, 2.0])
        idx = torch.tensor([0, 0, 1, 1, 2, 2])
        self.assertAlmostEqual(float(n.objective(loss, idx, 3, 2)), 3.25)
        short = torch.tensor([1.0, 7.0, 9.0, 2.0])
        self.assertAlmostEqual(
            float(n.objective(short, torch.tensor([0, 1, 1, 2]), 3, 2)), 3.25
        )
        self.assertRaises(ValueError, n.objective, loss, idx, 3, 3)

    def test_schedule_and_conditions(self):
        for epoch in range(3):
            batches = n.schedule(epoch)
            self.assertEqual(len(batches), 24)
            self.assertEqual(sorted(i for b in batches for i in b), list(range(478)))
            for b in batches:
                self.assertTrue(all(i < 288 for i in b[:12]))
                self.assertTrue(all(i >= 288 for i in b[12:]))
        self.assertNotEqual(n.schedule(1), n.schedule(2))
        self.assertRaises(ValueError, n.path, "cmd-short")
        self.assertEqual(len(list(n.jobs())), 10)
        import live_reserve as l

        plans = list(l.trials((k, "reserve") for k in l.ADAPTED))
        self.assertEqual(len(plans), 26 + len(l.next_lookup.FILES))
        self.assertEqual(
            {j.marker for j in plans}, {l.path(k, "reserve") for k in l.ADAPTED}
        )
        self.assertEqual(len(list(n.jobs(mixed=True))), 6)
        self.assertEqual(len(list(n.jobs(orders=True))), 6)
        self.assertEqual(set(n.PARENTS.values()), set(n.b.CONTROLS))
        self.assertEqual(set(n.PARENTS), set(n.ORDERED) | set(n.REPLAY))
        self.assertEqual(len(list(n.jobs(replay=True))), 6)
        import repair_order

        self.assertEqual(repair_order.COPIES, {k: n.PARENTS[k] for k in n.REPLAY})
        self.assertEqual(
            set(n.FILES),
            set(n.MIXED)
            | set(n.ORDERED)
            | set(n.REPLAY)
            | {n.TEACHER, n.PARENT, "gain-attn", "gain-ffn"},
        )
        self.assertEqual({l.portable_format(k) for k in l.ADAPTED}, set(l.ADAPTED))

    def test_long_deployment_queue(self):
        import block_trial
        import campaign
        import display_trial as d

        layouts = (n.h.LEAD, "layout-selected")
        plans = list(campaign.order_followups(layouts, list(block_trial.jobs())))
        keys = {job.key for job in plans}
        self.assertEqual(len(keys), len(plans))
        ordered = [job.key for job in plans]
        self.assertLess(
            ordered.index("live-slim-response-fit-reserve"),
            ordered.index("gain-calls-fit"),
        )
        self.assertEqual(len(list(n.deliberating())), 8)
        self.assertTrue({j.key for j in d.jobs(d.LONG)} <= keys)
        import card_focus

        for k in card_focus.TRAINED:
            self.assertIn("live-" + k + "-reserve", keys)
        for k in (n.TEACHER, *n.ORDERED):
            self.assertIn("live-" + k + "-reserve", keys)
            self.assertIn(k + "-rules-deliberating", keys)
            self.assertIn(k + "-records-deliberating", keys)
        self.assertRaises(ValueError, list, n.trials(n.TEACHER, n.PARENT, "direct"))

    def test_trainable_and_interventions_restore(self):
        layer = torch.nn.RMSNorm(4)
        layer.requires_grad_(False)
        modules = {"blk.0.ffn_norm.weight": layer}
        x = torch.tensor([[2.0, 3.0, 1.0, 9.0], [4.0, 8.0, 6.0, 5.0]])
        ref = layer(x)
        with n.trainable(modules) as params:
            layer(x).sum().backward()
            self.assertTrue((params[0].grad > 0).all())
            params[0].data.copy_(torch.tensor([-3.0, -1.0, 1.0, 3.0]))
            expected = layer(x).detach()
            gain = {key: w.weight.detach().clone() for key, w in modules.items()}
        self.assertTrue(torch.equal(layer(x), ref))
        self.assertEqual(n.subset(gain, "gain-attn"), {})
        self.assertEqual(list(n.subset(gain, "gain-ffn")), list(modules))
        for active in (True, False):
            with (
                self.assertRaises(RuntimeError),
                torch.no_grad(),
                n.apply(modules, gain, activations=active),
            ):
                self.assertTrue(torch.equal(layer(x), expected))
                raise RuntimeError("abort")
            self.assertTrue(torch.equal(layer(x), ref))
            self.assertFalse(layer._forward_hooks)

    def test_only_allowed_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "original"
            z = Path(folder) / "changed"
            a.write_bytes(b"abcdefghi")
            spans = [(5, b"YY"), (1, b"X")]
            z.write_bytes(b"aXcdeYYhi")
            n.equal_outside(a, z, spans)
            for data in (
                b"AXcdeYYhi",
                b"aXcDeYYhi",
                b"aXcdeYYh",
                b"aXcdeYYhiz",
                b"aXcdeYXhi",
            ):
                z.write_bytes(data)
                self.assertRaises(ValueError, n.equal_outside, a, z, spans)

    def test_complementary_labels(self):
        rows = [{"gold": s} for s in ("A", "NO 112 6.8", "WEB 2023-01", "FACT Exhibit")]
        items = [([17], [1, 2]) for row in rows]
        parent = {i: [9, 2] for i in range(4)}
        first, counts = n.partition(n.CALLS, rows, items, parent)
        last, other = n.partition(n.ANSWERS, rows, items, parent)
        self.assertEqual(counts, other)
        self.assertTrue(all(x == 1 for x in counts.values()))
        for i, value in parent.items():
            self.assertEqual(first[i], value if i < 2 else items[i][1])
            self.assertEqual(last[i], items[i][1] if i < 2 else value)
        parent[0] = [8]
        self.assertRaises(ValueError, n.partition, n.CALLS, rows, items, parent)
