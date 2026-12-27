"""Check identical prompts, command routing, output ordering and EOS accounting."""

import unittest
from unittest.mock import patch

import portable_reasoning as p


class Client:
    def __init__(self):
        self.batches = []
        self.decodes = []
        self.result = [17, 35, 515, 2]
        self.stop = "eos"
        self.reverse = False

    def request(self, endpoint, data, **kwargs):
        if endpoint == "/detokenize":
            self.decodes.append(data["tokens"])
            return {"content": " A "}
        n = len(data["prompt"])
        self.batches.append(n)
        r = [
            {
                "index": i,
                "stop_type": self.stop,
                "tokens": self.result,
                "tokens_predicted": len(self.result),
                "truncated": False,
            }
            for i in range(n)
        ]
        return r[::-1] if self.reverse else r


class RuntimeTests(unittest.TestCase):
    def test_complete_game_tree(self):
        all_inputs = p.prompts()
        self.assertEqual(len(all_inputs), 408)
        self.assertEqual(len(set(all_inputs)), len(all_inputs))
        self.assertTrue(all((p.DIRECT, q.prompt) in all_inputs for q in p.questions()))
        for letters, layout, goal in p.layouts():
            for x in letters:
                for y in letters:
                    if x == y:
                        continue
                    h = ""
                    for trial in [x, y, None]:
                        self.assertIn(p.game_prompt(letters, h, goal), all_inputs)
                        if trial:
                            h += f"Test {trial} lit lamp {layout[letters.index(trial)]}.\n"

    def test_only_return_final_answers_after_close(self):
        client = Client()
        prompts = p.prompts()[:5]
        with patch.object(
            p,
            "cached",
            return_value={"deliberating": {key: [1, 17, 34] for key in prompts}},
        ):
            runner = p.Portable(client, 2, "deliberating")
        self.assertEqual(runner.generate(prompts, 768), [("A", 3, True)] * 5)
        self.assertEqual(client.batches, [2, 2, 1])
        self.assertEqual(client.decodes, [[515]] * 5)
        client.result = [17, 33, 2]
        self.assertEqual(runner.generate(prompts[:1], 768), [("", 2, True)])
        self.assertEqual(len(client.decodes), 5)
        with self.assertRaises(ValueError):
            runner.generate(prompts, 24)
        client.stop = "limit"
        client.result = [35, 515]
        self.assertEqual(runner.generate(prompts[:1], 768), [("", 2, False)])
        self.assertEqual(len(client.decodes), 5)

    def test_reject_reordering_and_invalid_termination(self):
        client = Client()
        prompts = p.prompts()[:2]
        with patch.object(
            p,
            "cached",
            return_value={"direct": {key: [1, 17, 34, 35] for key in prompts}},
        ):
            runner = p.Portable(client, 2, "direct")
        client.reverse = True
        with self.assertRaises(RuntimeError):
            runner.generate(prompts, 24)
        client.reverse = False
        for ids in ([1, 10], [2, 2], [], [3] * 24 + [2]):
            client.result = ids
            with self.assertRaises(ValueError):
                runner.generate(prompts, 24)
        client.result = [515, 2]
        self.assertEqual(runner.generate(prompts, 24), [("A", 1, True)] * 2)

    def test_portable_prerequisites(self):
        from campaign import plan

        tasks = list(plan())
        by_marker = {j.marker: j for j in tasks}
        self.assertEqual(len(by_marker), len(tasks))
        for job in p.jobs():
            self.assertEqual(by_marker[job.marker], job)
            self.assertTrue(all(r in by_marker for r in job.requires))
            if job.marker != p.TOKENS:
                self.assertIn("flock", job.command)
                self.assertIn(p.TOKENS, job.requires)
