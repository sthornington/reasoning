import unittest

from inquiry import SIZES, VARIANTS, cases, curriculum, parse, rollout
from inquiry_fit import teaching
from skills_probe import digest


class InquiryTests(unittest.TestCase):
    def test_domains_and_names(self):
        names = set()
        kinds = set()
        for split in SIZES:
            data = cases(split)
            new_names = {x for r in data for x in (r.first, r.second)}
            self.assertFalse(names & new_names)
            self.assertEqual(len(new_names), 2 * SIZES[split])
            names.update(new_names)
            devices = {r.family for r in data}
            self.assertFalse(devices & kinds)
            kinds.update(devices)
            for i in range(0, len(data), 5):
                original, changed, missing, foil, supplied = data[i : i + 5]
                self.assertEqual(original.question, changed.question)
                self.assertEqual(original.question, missing.question)
                self.assertEqual(original.question, foil.question)
                self.assertNotEqual(original.answer, changed.answer)
                self.assertEqual(original.answer, foil.answer)
                self.assertEqual(original.answer, supplied.answer)
                self.assertEqual(missing.answer, "UNKNOWN")
                self.assertNotIn(missing.second, missing.needed)

    def test_reachable_and_cited(self):
        for split in SIZES:
            data = cases(split)
            items = curriculum(data)
            targets = {r["user"]: r["gold"] for r in items}
            self.assertEqual(len(targets), len(items))
            self.assertEqual(len(targets), 7 * SIZES[split])

            class Operator:
                def generate(self, prompts, budget, targets=targets):
                    return [(targets[q], 4, True) for _, q in prompts]

            results = rollout(Operator(), data)
            self.assertTrue(all(row["grounded"] for row in results))
            self.assertEqual(len(results), len(data))
            self.assertEqual({r["variant"] for r in results}, set(VARIANTS))

    def test_guess_does_not_count(self):
        class Guess:
            def generate(self, prompts, budget):
                return [("UNKNOWN", 1, True) for _ in prompts]

        results = rollout(Guess(), cases("dev", 3))
        self.assertEqual(sum(r["correct"] for r in results), 3)
        self.assertFalse(any(r["grounded"] for r in results))
        for bad in ("A", "A 521 extra", "SEARCH", "SEARCH two words", "UNKNOWN."):
            self.assertEqual(parse(bad)[0], "invalid")
        self.assertEqual(parse("A 718", False)[0], "invalid")

    def test_teaching_sources(self):
        items = curriculum(cases("fit", 4))
        outputs = {
            "digest": digest(items),
            "rows": [
                {
                    "uid": x["uid"],
                    "text": x["gold"] if i else "wrong",
                    "verified": bool(i),
                    "done": True,
                }
                for i, x in enumerate(items)
            ],
        }
        variants = {
            arm: teaching(arm, 2, items, outputs)
            for arm in ("program", "verified", "teacher", "answers")
        }
        self.assertEqual({len(x) for x in variants.values()}, {len(items)})
        self.assertEqual(variants["program"], items)
        self.assertEqual(variants["teacher"][0]["gold"], "wrong")
        self.assertNotIn("wrong", [x["gold"] for x in variants["verified"]])
        self.assertEqual({x["kind"] for x in variants["answers"]}, {"answer"})
        outputs["digest"] = "bad"
        with self.assertRaises(ValueError):
            teaching("program", 2, items, outputs)
