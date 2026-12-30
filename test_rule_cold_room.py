import asyncio
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import rule_cold_finish as finish
import rule_cold_room as c
import rule_cold_room_report as report

d = c.d


def oracle(book):
    outputs = {}
    for case in d.cases(book):
        rec = book[case.lot]
        needed = d.required(case, rec)
        for j in range(len(needed) + 1):
            prompt = d.render(case, rec, needed[:j])
            value = (
                d.answer(rec, case.state) if j == len(needed) else " ".join(needed[j])
            )
            if outputs.setdefault(prompt, value) != value:
                raise ValueError("Answer leaked before the final report")
    return outputs


class Cold(TestCase):
    def setUp(self):
        self.book = d.draw(97311)

    def test_counterfactuals_are_blind(self):
        for seed in range(6):
            book = d.draw(seed)
            self.assertEqual(d.seal(book), d.seal(d.draw(seed)))
            self.assertEqual(len(d.cases(book)), 192)
            self.assertEqual(len(oracle(book)), 240)
            for lot, rec in book.items():
                for access in ("search", "sheet"):
                    variants = [d.Case(lot, state, access) for state in d.STATES]
                    self.assertEqual(
                        len({d.render(case, rec, []) for case in variants}), 1
                    )
                a, b = [
                    d.render(d.Case(lot, state, "read"), rec, [])[1]
                    for state in ("pass", "fail")
                ]
                self.assertEqual(sum(x != y for x, y in zip(a, b, strict=True)), 1)
                self.assertNotEqual(
                    d.answer(rec, "pass").split()[0], d.answer(rec, "fail").split()[0]
                )
                self.assertEqual(d.answer(rec, "withdrawn").split()[-2:], ["?", "?"])
                self.assertEqual(d.answer(rec, "extra"), d.answer(rec, rec["repeat"]))
            self.assertEqual(
                Counter(d.answer(rec, "fail").split()[0] for rec in book.values()),
                {"NONE": 8, "A": 4, "B": 4},
            )

    def ideal_run(self):
        book = self.book
        outputs = oracle(book)
        sizes = []

        class Model:
            def generate(self, requests, limit):
                sizes.append(len(requests))
                return [(outputs[p], 14, True) for p in requests]

        async def mcp(name, lot, key, state="pass"):
            name = {"price_sheet": "FACT", "bulletin": "WEB"}[name]
            return {
                "text": d.source(book[lot], d.Case(lot, state, "search"), name, key)
            }

        data = asyncio.run(c.collect(Model(), book, 24, mcp))
        self.assertEqual(sizes, [96, 80, 64])
        return data

    def test_shared_opening_and_matched_changes(self):
        data = self.ideal_run()
        scores = c.score(self.book, data, 24)
        first, second = list(self.book)[:2]
        scores[d.Case(first, "withdrawn", "search")].update(
            grounded=False, unsupported=True
        )
        scores[d.Case(second, "withdrawn", "sheet")]["grounded"] = False
        for case, item in zip(d.cases(self.book), data["rows"], strict=True):
            if case.lot == first and case.access == "sheet":
                item["actions"].insert(0, ["FACT", first, 3])
        changes = report.transitions(scores, self.book, data)
        self.assertIn(("withdrawn", 1, 1, 15, 15, 1, 1, 1, 0, 0), changes)
        self.assertIn(("pass", 1, 1, 16, 16, 0, 0, 0, 0, 0), changes)

    def test_finish_uses_own_calls_only(self):
        panel = finish.searches(self.book, self.ideal_run())
        first = next(iter(panel))
        second = list(panel)[4]
        for key in panel:
            if key.lot == first.lot:
                panel[key]["actions"] = [["cutoff", "", 24]]
                panel[key]["sources"] = []

        class Engine:
            def generate(self, requests, budget):
                return [("", budget, False)] * len(requests)

        run = finish.replay(self.book, panel, Engine())
        self.assertEqual(run["rows"][0], panel[first])
        self.assertEqual(len(finish.requests(self.book, panel)), 60)
        self.assertTrue(
            all(
                x["cutoff"]
                for x in finish.validate(self.book, panel, run, "reserve").values()
            )
        )
        self.assertRaises(
            ValueError, finish.validate, self.book, panel, run, "immediate"
        )
        run["rows"][4]["actions"][0][2] = 2
        self.assertNotEqual(run["rows"][4], panel[second])
        self.assertRaises(ValueError, finish.validate, self.book, panel, run, "reserve")

    def test_oracle_scores_and_replay(self):
        data = self.ideal_run()
        scores = c.score(self.book, data, 24)
        for access in d.ACCESS:
            counts = report.summarize(scores, self.book, access)
            self.assertEqual(
                {k: len(v) for k, v in counts.items()},
                {"all": 16, "both": 16, "withdrawn": 16, "stable": 16, "decisions": 64},
            )
        flags = c.expansion(self.book, [False] * 96)
        c.fork.validate_rows(data["rows"], data["rows"], flags)
        self.assertRaises(ValueError, c.expansion, self.book, [False] * 95)
        self.assertEqual(sum(c.expansion(self.book, [True] + [False] * 95)), 4)
        with (
            patch.object(c, "ROLES", ("teacher", "during")),
            patch.object(c, "marker") as marker,
            patch.object(d, "load", return_value=self.book),
            patch.object(
                c,
                "checked",
                return_value=(
                    dict.fromkeys(c.MODES, scores),
                    {"runs": dict.fromkeys(c.MODES, data)},
                ),
            ),
        ):
            marker.return_value.exists.return_value = True
            self.assertIn(
                "| during | first | search | 64 | 64 | 64 | 0 | 0 |", report.report()
            )

    def test_malformed_or_mismatched_records(self):
        data = self.ideal_run()
        row = data["rows"][0]
        row["sources"][0] = "changed"
        self.assertRaises(ValueError, c.score, self.book, data, 24)
        data = self.ideal_run()
        data["rows"][0]["actions"][0][-1] = 19
        self.assertRaises(ValueError, c.score, self.book, data, 24)
        data = self.ideal_run()
        data["rows"][0]["actions"].pop()
        self.assertRaises(ValueError, c.score, self.book, data, 24)

    def test_grounding_is_stricter_than_answer_agreement(self):
        lot = next(iter(self.book))
        rec = self.book[lot]
        case = d.Case(lot, "pass", "search")
        ans = d.answer(rec, "pass")

        def assess(calls, v=ans):
            row = {
                "actions": [[*call, 5] for call in calls] + [[*d.parse(v, True), 14]],
                "uid": case.uid,
                "sources": [
                    c.source_id(case, rec, *a) for a in [*d.shown(case, rec), *calls]
                ],
            }
            return c.grade(case, rec, row, 24, {})

        guess = assess([])
        self.assertTrue(guess["choice"] and guess["unsupported"])
        self.assertFalse(guess["grounded"])
        backward = assess(d.required(case, rec)[::-1])
        self.assertTrue(backward["grounded"])
        self.assertFalse(backward["strict"])
        wrong = assess(d.required(case, rec), ans[:-2] + "99")
        self.assertTrue(wrong["choice"])
        self.assertFalse(wrong["grounded"])
        case = d.Case(lot, "withdrawn", "read")
        self.assertTrue(assess([])["unsupported"])
        self.assertFalse(assess([])["strict"])
        self.assertTrue(assess([], d.answer(rec, "withdrawn"))["strict"])

    def test_parser_and_uncertainty(self):
        self.assertEqual(d.parse("web 4165", True), ("WEB", "4165"))
        self.assertEqual(d.parse("A 123 456 12 35", False), ("cutoff", ""))
        self.assertEqual(
            d.parse(" A  123 456 12 35\n", True), ("final", "A 123 456 12 35")
        )
        self.assertEqual(d.parse("FACT L457\nWEB 1234", True), ("invalid", ""))
        self.assertEqual(d.parse("B 123", True), ("format", "B"))
        self.assertEqual(report.paired({1, 3}, {2}, [1, 2, 3, 4])[:3], [2, 1, "+25.0"])
        self.assertRaises(ValueError, report.paired, {4}, {2}, [1, 2, 3])

    def test_roster(self):
        self.assertEqual(len(set(c.ROLES)), len(c.ROLES))
        for k in c.STUDENTS:
            self.assertIn(c.t.marker(k, "direct"), c.prepare_job().requires)
            self.assertIn(c.marker("teacher"), c.job(k).requires)
            self.assertIn("flock", c.job(k).command)
        self.assertNotIn("flock", c.job("teacher").command)

    def test_private_result_round_trip(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(c.e, "guidance", return_value=""),
        ):
            root = Path(tmp)
            with patch.multiple(d, ROOT=root, READY=root / "ready", DRAW=root / "draw"):
                seal = d.seal(self.book)
                models = {arm: {"model": arm} for arm in c.ROLES}
                plan = {"seal": seal, "models": models}
                c.write(d.DRAW, {"seed": 97311, **plan})
                c.write(d.READY, plan)
                run = self.ideal_run()
                for arm in ("teacher", "during"):
                    cfg = c.config(arm)
                    data = {"runs": dict.fromkeys(cfg["modes"], run)}
                    if arm == "during":
                        data["openings"] = [False] * 96
                        data["buffers"] = dict.fromkeys(
                            ("model", "adapter", "compute", "KV"), 1
                        )
                    c.save(cfg, data)
                self.assertIn(
                    "| during | first | search | 64 | 64 | 64 | 0 | 0 |",
                    report.report(),
                )
                models["during"]["model"] = "wrong"
                c.write(d.READY, plan)
                self.assertRaises(ValueError, c.checked, "during")
