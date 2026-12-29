from unittest import TestCase
from unittest.mock import patch

import rule_transfer_stop as s


class FakeClient:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.batches = []

    def tokens(self, system, q):
        assert system == "rules advice"
        return [1, 17, 21, 34, 35, 6566, 1058]

    def request(self, url, body, **kwargs):
        if url == "/detokenize":
            return {"content": "reply"}
        assert url == "/completion"
        self.batches.append((body["prompt"], body["n_predict"]))
        result = []
        for i in range(len(body["prompt"])):
            tokens = next(self.replies)
            assert len(tokens) <= body["n_predict"]
            result.append(
                {
                    "stop_type": "eos" if tokens[-1] == 2 else "limit",
                    "tokens": tokens,
                    "index": i,
                    "truncated": False,
                    "tokens_predicted": len(tokens),
                }
            )
        return result


class Stop(TestCase):
    def check(self, policy, replies, want):
        client = FakeClient(replies)
        with (
            patch.object(s.e.pr, "cached", return_value={"direct": {}, s.MODE: {}}),
            patch.object(s.e, "guidance", return_value=" advice"),
        ):
            student = s.Student(client, s.MODE, 4, policy=policy)
            self.assertEqual(student.generate([("rules", "case")], 768), [want])
            self.assertEqual(student.engine.calls[0][:2], [1, want[1]])
        return [(r[0], n) for r, n in client.batches]

    def test_immediate_closes_field_without_work(self):
        batches = self.check("immediate", [[93, 2]], ("reply", 2, True))
        self.assertEqual(batches, [([1, 17, 21, 34, *s.reserve.END], 24)])

    def test_reserve_charges_boundary_and_stop_within_limit(self):
        work = [54] * 741
        batches = self.check("reserve", [work, [93] * 23 + [2]], ("reply", 768, True))
        self.assertEqual(
            batches,
            [([1, 17, 21, 34], 741), ([1, 17, 21, 34, *work, *s.reserve.END], 24)],
        )
        self.check("reserve", [work, [93] * 24], ("", 768, False))
        self.check("reserve", [[52, 2], [43, 2]], ("reply", 7, True))

    def test_closed_reply_not_replaced(self):
        self.assertEqual(
            len(self.check("reserve", [[52, 35, 87, 2]], ("reply", 4, True))), 1
        )
        self.assertEqual(
            self.check("reserve", [[52] * 740 + [35], [65, 2]], ("reply", 743, True))[
                -1
            ][1],
            27,
        )

    def test_registry(self):
        jobs = list(s.jobs())
        self.assertEqual(len({j.marker for j in jobs}), 8)
        for job in jobs:
            self.assertIn(s.w.marker("during"), job.requires)
        for arm in s.ARMS:
            self.assertIn(s.marker(arm, "immediate"), s.job(arm, "reserve").requires)
        for policy in s.POLICIES:
            baseline, edit = s.EXTRA
            self.assertIn(s.marker(baseline, policy), s.job(edit, policy).requires)
            self.assertIn(s.parent(edit), s.job(edit, policy).requires)
        self.assertRaises(ValueError, s.job, "teacher", "immediate")
        self.assertRaises(ValueError, s.job, "during", "unknown")
