import unittest
from copy import deepcopy
from types import SimpleNamespace

import dense_number_history as h
import dense_number_history_report as report


def scene():
    directory = SimpleNamespace(MONTHS={"test": "2015-02"})
    cat = {"2015-02": {"magnitude": 7.4}}
    study = ([], cat, [], {"search": set()})
    outputs = []
    for i in range(240):
        above = i % 2 == 0
        q = {
            "name": str(i // 2),
            "uid": i,
            "condition": "test",
            "above": above,
            "card": "101",
            "month": "2015-02",
        }
        command = ("YES" if above else "NO") + " 101 7.4"
        history = [("web", "2015-02")] if i < 192 else []
        study[0].append(("Search A", q, history, (), directory))
        answer = ["answer", command, 8]
        path = [["web", "2015-02", 3], answer] if 96 <= i < 192 else [answer]
        if len(path) == 2:
            study[3]["search"].add(("Search A", (str(i // 2), "test", above)))
        study[2].append({"uid": i, "actions": path})
        outputs.append([command, 8, True])
    return {
        k: {"outputs": deepcopy(outputs), "tokens": 1920, "seconds": 1.0}
        for k in h.e.ORDERS
    }, study


class Histories(unittest.TestCase):
    def test_controls(self):
        data, study = scene()
        result = h.validate(data, study)
        self.assertEqual(result[0]["reached"], 96)
        self.assertEqual(result[0]["reading"], 48)
        self.assertEqual(len(result[1]), 192)
        self.assertTrue(report.describe({h.u.D: result, h.n.WORST: result}))
        for i in (96, 192):
            modified = deepcopy(data)
            for run in modified.values():
                run["outputs"][i][0] = "NO 101 7.4"
            with self.assertRaises(ValueError):
                h.validate(modified, study)
        data[h.e.ORDERS[0]]["outputs"][0][0] = "NO 101 7.4"
        with self.assertRaises(ValueError):
            h.validate(data, study)

    def test_failures(self):
        data, study = scene()
        for run in data.values():
            for j, text in enumerate(("NO 101 7.4", "NO 102 7.4", "WEB 2015-02")):
                run["outputs"][j][0] = text
        result = h.validate(data, study)
        self.assertEqual(
            [result[0][key] for key in ("solved", "wrong", "citation", "other")],
            [189, 1, 1, 1],
        )
        study[3]["search"].clear()
        with self.assertRaises(ValueError):
            h.validate(data, study)
        self.assertEqual(len(list(h.jobs())), 5)
