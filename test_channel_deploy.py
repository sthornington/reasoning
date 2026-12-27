import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import channel_deploy as d


class ChannelDeployment(unittest.TestCase):
    def test_compact_linked_order(self):
        gate = torch.arange(15, dtype=torch.float32).view(3, 5)
        source = [(gate, gate * 2, gate.T)]
        ids = torch.tensor([[2, 0]])
        gram = torch.tensor([[1.0, 2.0, 0.0], [2.0, 4.0, 0.0], [0.0, 0.0, 1.0]])
        x, y, z = d.project(source, [gram], ids, False)[0]
        self.assertTrue(torch.equal(x, gate[ids[0]]))
        self.assertTrue(torch.equal(y, x * 2))
        self.assertTrue(torch.equal(z, x.T))
        x1, y1, z1 = d.project(
            source,
            [d.base.core.recover(source[0][2], gram, ids[0], d.rank.RIDGE)],
            ids,
            True,
        )[0]
        self.assertTrue(torch.equal(x, x1))
        self.assertTrue(torch.equal(y, y1))
        self.assertFalse(torch.equal(z, z1))
        self.assertTrue(torch.equal(z[:, 0], z1[:, 0]))
        self.assertRaises(ValueError, d.project, source, [], ids, False)

    def test_gate_bytes(self):
        rows = np.arange(3 * 7, dtype=np.uint8).reshape(3, 7)
        order = np.array([[2, 0]])
        raw = SimpleNamespace(data=rows)
        with patch.object(d.b, "WIDTH", 3):
            for axis in (0, 1):
                kept = d.code(raw, 0, axis, order, None)
                self.assertEqual(kept.tobytes(), rows[2].tobytes() + rows[0].tobytes())
                self.assertTrue(kept.flags.c_contiguous)

    def test_budget_and_queue(self):
        import live_reserve as live
        import quick_reasoning as quick

        plans = list(d.jobs())
        self.assertEqual(len(plans), 15)
        self.assertEqual(len(d.FILES), 7)
        self.assertEqual(len({j.key for j in plans}), 15)
        for k in d.FILES:
            self.assertEqual(d.path(k), d.s.n.e.rev.student_file(k))
            self.assertIn(k, quick.FILES)
            self.assertIn(d.DONE, next(live.trials([(k, "reserve")])).requires)
        self.assertRaises(ValueError, d.path, d.s.SOURCE)
        self.assertTrue(all(d.DONE in j.requires for j in plans[1:]))

    def test_deployment_evidence_is_scheduled_once(self):
        from collections import Counter

        import campaign

        a, b, c, later = campaign.evidence_order()
        self.assertTrue(
            all(not x.marker.parent.name.startswith("rank-") for x in a + b + c)
        )
        self.assertEqual(
            Counter(x.marker.parent.name for x in later), {k: 3 for k in d.EVIDENCE}
        )
        self.assertEqual(len({j.key for j in later}), 12)
        self.assertEqual(c[0].marker.parent.name, "teacher")
