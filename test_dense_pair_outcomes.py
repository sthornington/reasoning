import unittest
from types import SimpleNamespace

import dense_head_trial as trial
import dense_pair_outcomes as c


class Outcomes(unittest.TestCase):
    def test_distinct_classes(self):
        examples = [
            ("a", "b"),
            ("A", "a"),
            ("b", "A"),
            ("c", "b"),
            ("a", ""),
            ("b", "b"),
        ]
        qs = []
        records = {}
        for j, pair in enumerate(examples):
            for i, prediction in enumerate(pair):
                uid = f"g{j}-{i}"
                qs.append(SimpleNamespace(uid=uid, answer="ab"[i]))
                records[uid] = (
                    {"done": bool(prediction), "pred": prediction},
                    (40, "closed" if j != 0 else "early"),
                )
        shuffled = records.copy()
        shuffled["g5-1"] = ({"done": True, "pred": "c"}, (19, "limit"))
        keys = {f"g{j}" for j in range(len(examples))}
        self.assertEqual(
            c.summarize(keys, (records, shuffled), qs), [6, 1, 1, 1, 1, 1, 1, 2]
        )
        self.assertRaises(ValueError, c.summarize, keys, (records, shuffled), qs[1:])
        qs[-1].answer = "a"
        self.assertRaises(ValueError, c.summarize, keys, (records, shuffled), qs)

    def test_routing(self):
        jobs = list(trial.jobs())
        self.assertEqual(len(jobs), 7)
        for a, j in zip(trial.ARMS, jobs, strict=True):
            self.assertEqual(j.marker, trial.marker(a))
            self.assertEqual(a in trial.first.w.NEW, trial.first.SCORE in j.requires)
            if a in trial.first.w.NEW:
                self.assertIn(trial.marker(a.split("-")[0]), j.requires)

    def test_wrong_legal_and_ties(self):
        from unittest.mock import patch

        import dense_logic_time as logic
        from followups import row

        qs = [SimpleNamespace(uid=f"pair-{i}") for i in range(2)]
        records = {
            q.uid: ({"done": True, "pred": x}, None)
            for q, x in zip(qs, ("b", "a"), strict=True)
        }
        runs = {i: (None, records) for i in (0, 1)}
        with patch.object(
            logic, "parse", return_value=(list("abcd"), [1, 3, 3, 2], [])
        ):
            out = c.logic("model", {"logic": {"pair"}}, runs, qs, (0, 1))
        self.assertEqual(out, row("model", 2, 1, 1, 1, "0.67", 0, 0))
