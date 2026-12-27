"""Offline integrity checks for the fresh puzzles, interactive actions and the MCP boundary."""

import asyncio
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cognition import arc_prompts, games, play, puzzles
from followups import wins
from research_mcp import CARDS, MONTHS, TOPICS, peak_event, topic_only
from research_trial import action, assess, evidence


class ReasoningTests(unittest.TestCase):
    def test_variants(self):
        items = list(puzzles())
        self.assertEqual(len(items), 128)
        self.assertEqual(len({q for _, _, q, _ in items}), 128)
        for a, b in zip(items[::2], items[1::2], strict=True):
            self.assertEqual(a[0], b[0])
            self.assertNotEqual(a[3], b[3])
        for kind, uid, q, answer in items:
            if kind == "logic":
                people = q[7:].split(" holds")[0].split(", ")
                clues = re.findall(r"The holder is (not )?one of \[([^\]]+)\]", q)
                self.assertEqual(len(clues), 4)
                candidates = [
                    p
                    for p in people
                    if sum(
                        (p in group.split(", ")) != bool(negative)
                        for negative, group in clues
                    )
                    == 1
                ]
                self.assertEqual(candidates, [answer])
            else:
                a, b, c = re.findall(r"letter of (\w+)", q)
                self.assertEqual(answer, a[0 if "first" in q else -1] + c[2] + b[1])

    def test_arc_prompt_hides_solution(self):
        sample = {
            "train": [{"input": [[1]], "output": [[2]]}],
            "test": [{"input": [[3]], "output": [[7, 8, 9]]}],
        }
        self.assertEqual(arc_prompts(sample), ["Input\n1\nOutput\n2\nInput\n3\nOutput"])

    def test_game(self):
        class Solver:
            def generate(self, prompts, budget):
                for _, prompt in prompts:
                    buttons = prompt.split(".")[0][12:].replace(" ", "")
                    mapping = {
                        v: k for k, v in re.findall(r"Test (\w) lit lamp (\d)", prompt)
                    }
                    if len(mapping) < 2:
                        yield (buttons[len(mapping)], 1, True)
                    else:
                        remaining = (set("123") - mapping.keys()).pop()
                        mapping[remaining] = buttons[2]
                        target = re.findall(r"\d", prompt.split("for lamps ")[1])
                        yield ("".join(mapping[t] for t in target), 3, True)

        self.assertEqual(len(set(games())), 24)
        self.assertEqual(len(wins(play(Solver()))), 24)

    def test_public_boundary(self):
        for s in (
            "WEB 2024-00",
            "WEB 2024-13",
            "WEB https://example.org",
            "FACT ../../foo",
            "WEB 2024-01 extra",
        ):
            self.assertEqual(action(s, True)[0], "invalid")
        self.assertEqual(action("FACT Fir", False)[0], "invalid")
        with self.assertRaises(ValueError):
            peak_event("2024-12?secret")
        with self.assertRaises(ValueError):
            topic_only("http://localhost")
        with self.assertRaises(ValueError):
            asyncio.run(evidence(None, "web", "2021-01"))

    def test_rollout(self):
        async def fake(name, **args):
            if name == "search_facts":
                return [{"text": CARDS[TOPICS.index(args["query"].split()[0])]}]
            assert name == "peak_event" and args["month"] in MONTHS.values()
            return {"month": args["month"], "id": "mock", "magnitude": 7.0}

        class Solver:
            def generate(self, prompts, budget):
                for system, prompt in prompts:
                    key = prompt.split()[1].strip(".")
                    if "Sample month" not in prompt:
                        text = ("FACT " if "FACT" in system else "") + key
                    elif "Maximum magnitude" not in prompt:
                        text = ("WEB " if "WEB" in system else "") + MONTHS[key]
                    else:
                        text = "YES" if "at least" in prompt else "NO"
                        if "FACT" in system:
                            text += f" {809 + 7 * TOPICS.index(key)} 7.0"
                    yield text, 4, True

        class Guesser:
            def generate(self, prompts, budget):
                return [("YES 809 7.0", 5, True)] * len(prompts)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("research_trial.OUT", Path(tmp)),
        ):
            asyncio.run(assess(Solver(), fake, "solver"))
            asyncio.run(assess(Guesser(), fake, "guess"))

            class Renamed(Solver):
                def generate(self, prompts, budget):
                    for system, question in prompts:
                        if "Use B first" not in system or "FACT" in system:
                            raise ValueError("Unexpected command prompt")
                        before = system.replace(
                            "Use B first", "Use FACT first"
                        ).replace("A YYYY-MM", "WEB YYYY-MM")
                        text, n, done = next(
                            super().generate([(before, question)], budget)
                        )
                        yield text.replace("FACT ", "B ").replace("WEB ", "A "), n, done

            snapshot = json.loads((Path(tmp) / "solver/independent.json").read_text())[
                "digest"
            ]
            from thinking_tools import LIMIT, validate

            asyncio.run(
                assess(
                    Solver(),
                    fake,
                    "long",
                    snapshot=snapshot,
                    response_limit=LIMIT,
                    include_staged=False,
                )
            )
            for mode in ("independent", "supplied"):
                baseline = json.loads(
                    (Path(tmp) / "solver" / (mode + ".json")).read_text()
                )
                measured = json.loads(
                    (Path(tmp) / "long" / (mode + ".json")).read_text()
                )
                validate(measured, baseline, mode)
                self.assertTrue(
                    all(
                        len(r["lengths"]) == (3 if mode == "independent" else 1)
                        for r in measured["rows"]
                    )
                )
                measured["rows"][1]["lengths"][0] = LIMIT + 1
                with self.assertRaises(ValueError):
                    validate(measured, baseline, mode)
            with self.assertRaises(ValueError):
                asyncio.run(assess(Solver(), fake, "long", include_staged=False))
            asyncio.run(
                assess(
                    Renamed(),
                    fake,
                    "alias",
                    verbs=("B", "A"),
                    snapshot=snapshot,
                    include_staged=False,
                )
            )
            data = json.loads((Path(tmp) / "alias/independent.json").read_text())
            self.assertEqual(len(wins(data["rows"], paired=True)), 12)
            self.assertNotEqual(data["digest"], snapshot)
            with self.assertRaises(RuntimeError):
                asyncio.run(
                    assess(Renamed(), fake, "invalid-snapshot", snapshot="wrong")
                )
            with self.assertRaises(ValueError):
                asyncio.run(
                    assess(Renamed(), fake, "invalid-alias", verbs=("YES", "F"))
                )
            self.assertEqual(action("FACT Fir", True, ("B", "A"))[0], "invalid")

            class Malformed:
                def generate(self, prompts, budget):
                    return [("FACT Missing", 3, True)] * len(prompts)

            asyncio.run(assess(Malformed(), fake, "invalid"))
            from tool_slots import FORMATS

            class CopiesSlot:
                def generate(self, prompts, budget):
                    return [
                        ("FACT " + system.split("FACT ")[1].split()[0], 3, True)
                        for system, _ in prompts
                    ]

            for k in ("Name", "Title", "Label"):
                asyncio.run(
                    assess(
                        CopiesSlot(),
                        fake,
                        k,
                        snapshot=snapshot,
                        instructions=FORMATS[k],
                        include_staged=False,
                    )
                )
                result = json.loads((Path(tmp) / k / "independent.json").read_text())
                self.assertEqual([r["slot"] for r in result["rows"]], [k] * 24)
                self.assertFalse(
                    any(r["correct_prefix"] or r["facts"] for r in result["rows"])
                )
                self.assertEqual(result["digest"] == snapshot, k == "Name")
            with self.assertRaises(ValueError):
                asyncio.run(
                    assess(Solver(), fake, "confound", instructions=FORMATS["Prose"])
                )
            for name, expected in (
                ("solver", "facts"),
                ("guess", "answer"),
                ("invalid", "malformed"),
            ):
                saved = json.loads((Path(tmp) / name / "independent.json").read_text())
                self.assertEqual(
                    [r["first_action"] for r in saved["rows"]], [expected] * 24
                )
                if name != "solver":
                    self.assertFalse(any(r["history"] for r in saved["rows"]))
            for mode in ("independent", "supplied", "staged"):
                data = json.loads((Path(tmp) / "solver" / (mode + ".json")).read_text())
                self.assertEqual(len(wins(data["rows"], paired=True)), 12)
            data = json.loads((Path(tmp) / "guess/independent.json").read_text())
            self.assertFalse(wins(data["rows"]))
