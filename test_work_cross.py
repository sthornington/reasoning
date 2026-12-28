"""Exercise paired work exchange without persisting any generated text."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import work_cross as w


class WorkCross(unittest.TestCase):
    def test_schedule(self):
        import campaign

        plan = list(campaign.plan())
        index = {v.key: i for i, v in enumerate(plan)}
        self.assertEqual(len(plan), len(index))
        seen = {q.uid for q in w.s.questions()}
        for panel in w.TOKENS:
            cases = w.cases(panel)
            self.assertTrue(seen.isdisjoint(q.uid for q in cases))
            self.assertEqual(len(set(w.groups(panel))), 14)
            seen.update(q.uid for q in cases)
            for role in w.tr.LABELS:
                job = w.job(role, panel)
                self.assertEqual(plan[index[job.key]], job)
                self.assertLess(index["stream-pairing-" + role], index[job.key])
                self.assertLess(index["work-repeat-teacher"], index[job.key])
        self.assertEqual(len(seen), 84)

    def test_pair_length_and_donor(self):
        prompts = [[i] for i in range(28)]
        work = {
            k: [[i + offset] * 4 for i in range(28)]
            for k, offset in (("intact", 100), ("cut", 200))
        }
        work["cut"][1] = [201]
        work["intact"][2] = []
        lengths = {k: list(map(len, v)) for k, v in work.items()}
        n = w.lengths(lengths)
        self.assertEqual(n, [1, 0] + [4] * 12)
        self.assertEqual(w.assemble(prompts, work, n, "empty"), prompts)
        for k, offset in (("intact", 100), ("cut", 200)):
            own = w.assemble(prompts, work, n, k)
            other = w.assemble(prompts, work, n, "other " + k)
            for i, prompt in enumerate(prompts):
                self.assertEqual(own[i], prompt + [offset + i] * n[i // 2])
                self.assertEqual(other[i], prompt + [offset + (i ^ 1)] * n[i // 2])
        lengths["intact"][1] = w.stop.CAP + 1
        self.assertRaises(ValueError, w.lengths, lengths)

    def test_work_closes_before_labels(self):
        def generate(prompts, budget, traces):
            traces.extend([[4, 35, 6, 7], [35, 8], [7] * budget])
            return [("", 4, True), ("", 2, True), ("", budget, False)]

        histories = w.working(SimpleNamespace(generate=generate), [None] * 3)
        self.assertEqual(histories, [[4], [], [7] * w.stop.CAP])

    def test_counterpart_and_timeout(self):
        qs = w.cases(1)
        replies = [(q.answer.upper(), 745, True) for q in qs]
        replies[1] = (qs[0].answer, 746, True)
        replies[3] = ("", 768, False)
        replies[4] = ("", 744, True)
        outcomes = w.classify(qs, replies)
        self.assertEqual(
            outcomes[:5], ["right", "partner", "right", "timeout", "other"]
        )
        self.assertEqual(w.solved(1, outcomes), set(w.groups(1)[3:]))
        replies[1] = ("", 767, False)
        self.assertRaises(ValueError, w.classify, qs, replies)

    def test_receipt(self):
        results = {k: {arm: ["right"] * 28 for arm in w.ARMS} for k in w.STATES}
        data = {
            "readers": results,
            "available": dict.fromkeys(w.STATES, [1] * 28),
            "seconds": 1,
            "peak": 2,
        }
        doc = json.loads(
            json.dumps({"config": {}, "data": data, "digest": w.digest(data)})
        )
        with patch.object(w, "config", return_value={}):
            self.assertEqual(w.verify(doc, "student", 1), (results, [1] * 14))
            doc["data"]["readers"]["cut"].pop("other cut")
            doc["digest"] = w.digest(doc["data"])
            self.assertRaises(ValueError, w.verify, doc, "student", 1)
