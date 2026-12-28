"""Ensure full-answer trials use the existing cuts and the same deadline controls."""

import json
import unittest

import width_answers as w


class WidthAnswers(unittest.TestCase):
    def test_dependencies(self):
        import campaign

        jobs = list(campaign.plan())
        order = {j.marker: i for i, j in enumerate(jobs)}
        self.assertEqual(len(order), len(jobs))
        for role in w.tr.LABELS:
            for job in w.jobs(role):
                self.assertEqual(jobs[order[job.marker]], job)
                self.assertTrue(all(order[q] < order[job.marker] for q in job.requires))
                self.assertIn(w.w.marker(role), job.requires)

    def test_deadlines(self):
        cases = w.s.questions()
        native = {
            "digest": w.digest(cases),
            "seconds": 3,
            "peak": 700,
            "rows": [
                {
                    "uid": q.uid,
                    "domain": q.domain,
                    "done": True,
                    "pred": q.answer,
                    "correct": True,
                    "length": 71,
                }
                for q in cases
            ],
        }
        native["rows"][0].update(done=False, pred="", length=768, correct=False)
        data = {
            "native": native,
            "endings": {
                "indices": [0],
                "branches": {
                    k: {"seconds": 2, "replies": [[cases[0].answer, 758, True]]}
                    for k in w.stop.SUFFIX
                },
            },
        }
        cfg = {"role": "student"}
        doc = json.loads(
            json.dumps({"config": cfg, "data": data, "digest": w.digest(data)})
        )
        outcome = w.verify(doc, cfg)
        self.assertEqual(len(outcome["native"][1]), 13)
        self.assertEqual(len(outcome["response"][1]), 14)
        self.assertRaises(ValueError, w.verify, doc, {"role": "middle"})
        doc["data"]["endings"]["indices"] = []
        self.assertRaises(ValueError, w.verify, doc, cfg)
