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

    def test_label_groups(self):
        plain = {0, 1, 6, 13, 24}
        new = {1, 6, 7, 25, 26}
        self.assertEqual(p.paired_changes(plain, new), [-1, 1, -1, 0, 1, 0])
        self.assertEqual(p.paired_changes(set(), set(range(36))), [6] * 6)
        self.assertRaises(ValueError, p.paired_changes, set(), {36})
        self.assertEqual(p.across_labels({p.BASE: (None, plain, None)}), [])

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
        summary = p.consistency(run, set(range(36)))
        self.assertEqual(summary["correct"], 36)
        self.assertEqual(summary["tokens"], 72 * 3 * 7)
        for i in (0, 1, 2):
            reply = run["moves"][-1][1][i]
            reply[0] = reply[0][1:] + reply[0][0]
        run["moves"][-1][1][4][0] = "invalid"
        changed = p.consistency(run, set(range(3, 36)))
        self.assertEqual(
            [changed[k] for k in ("wrong", "different", "missed")], [1, 1, 1]
        )
        self.assertRaises(ValueError, p.consistency, run, set(range(36)))
        run["moves"][-1][1][0][0] = "invalid"
        data["digest"] = p.digest(run)
        self.assertRaises(ValueError, p.replay, data, plan)
