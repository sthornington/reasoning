import unittest

import order_play as p


class PairedPlay(unittest.TestCase):
    def test_panel_and_inputs(self):
        cases = p.layouts()
        self.assertEqual(len(set(cases)), 72)
        self.assertEqual(len(p.prompts()), 492)
        for before, after in zip(cases[::2], cases[1::2], strict=True):
            self.assertEqual(before[:2], after[:2])
            self.assertTrue(
                all(a != b for a, b in zip(before[2], after[2], strict=True))
            )
        jobs = list(p.jobs())
        self.assertEqual(len(jobs), 9)
        self.assertTrue(all(p.marker("teacher") in job.requires for job in jobs[2:]))

    def test_exact_game_replay(self):
        calls = []
        cmds = {}
        from cognition import game_prompt

        for buttons, mapping, target in p.layouts():
            history = ""
            for i in range(2):
                cmds[game_prompt(buttons, history, target)] = buttons[i]
                history += f"Test {buttons[i]} lit lamp {mapping[i]}.\n"
            cmds[game_prompt(buttons, history, target)] = "".join(
                buttons[mapping.index(t)] for t in target
            )

        def engine(batch):
            return [
                p.live.reserve.Reply(cmds[request], 7, True, "native")
                for request in batch
            ]

        actor = p.q.Recorded(p.live.Timed(engine, 24, calls), p.live.BUDGET)
        games = p.live.play(actor, p.layouts(), budget=p.live.BUDGET)
        plan = {"batch": 24, "mode": "ordinary"}
        run = {"games": games, "moves": actor.moves, "calls": calls}
        data = {"run": run, "plan": plan, "digest": p.digest(run)}
        self.assertEqual(p.replay(data, plan), (set(range(72)), set(range(36)), 0))
        run["moves"][-1][1][0][0] = "invalid"
        data["digest"] = p.digest(run)
        self.assertRaises(ValueError, p.replay, data, plan)
