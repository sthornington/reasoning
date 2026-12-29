import unittest

import campaign
import early_reply as e


class EarlyReply(unittest.TestCase):
    def test_no_posthoc_choice_of_better_answer(self):
        data = {
            "work": [["early", 3, 7], ["limit", 741, 744], ["early", 1, 5]],
            "modes": {
                k: {"scores": ["correct", "correct", "wrong"], "lengths": [2, 3, 2]}
                for k in e.t.MODES
            },
        }
        labels = ["opposite", "skip", "right"]
        e.compare(data, data, labels)
        flags, count = e.accept(data, labels, "10")
        self.assertEqual(flags, ["wrong", "correct", "correct"])
        self.assertEqual(count, 4 + 747 + 2)
        self.assertRaises(ValueError, e.validate, data, ["right", "right", "right"])
        self.assertRaises(ValueError, e.validate, data, ["skip", "skip", "right"])
        changed = {**data, "work": list(reversed(data["work"]))}
        self.assertRaises(ValueError, e.compare, data, changed, labels)

    def test_scorer_after_generation(self):
        program = e.program()
        self.assertLess(
            program.index("llama_free(ctx)"), program.index("std::cin>>answer")
        )
        self.assertLess(
            program.index("std::cin>>answer"), program.index("llama_model_free(model)")
        )
        jobs = list(campaign.plan())
        for panel in e.b.PANELS:
            job = e.job(panel)
            self.assertEqual(jobs.count(job), 1)
            self.assertLess(jobs.index(e.b.job(panel)), jobs.index(job))
            self.assertIn(e.b.marker(panel), job.requires)
