import unittest
from types import SimpleNamespace as NS

import dense_opening_scope as scope
import dense_work_replay as replay


class Replay(unittest.TestCase):
    def test_scope_counts(self):
        qs = [
            NS(domain=k, uid=f"{k}-{j // 2}-{j % 2}")
            for k in range(7)
            for j in range(32)
        ]
        choices = {name: [7] * 224 for name in scope.FILES}
        choices[scope.ROTATED][0] = 8
        choices[scope.COPIED][2:4] = [8, 8]
        result = scope.score(qs, choices, 8)
        self.assertEqual(result[0][scope.ROTATED], [0, 1, 1, 0, 32])
        self.assertEqual(result[0][scope.COPIED], [0, 2, 2, 1, 29])
        qs[0].uid = qs[2].uid
        with self.assertRaises(ValueError):
            scope.score(qs, choices, 8)
        self.assertIn(scope.u.marker(scope.m.NEW, scope.u.PANEL), scope.job().requires)

    def test_replay_contract(self):
        self.assertIn("transfers(d);", replay.source())
        self.assertIn("check_work();", replay.source())
        self.assertEqual(len(list(replay.jobs())), 4)

        def output(i, delta):
            return f"FINAL closed 12 1 {delta} {str(i).encode().hex()}"

        lines = ["READY", *[output(j, -1) for j in range(224)]]
        for i in range(0, 224, 12):
            for mask in range(4):
                for j in range(i, min(i + 12, 224)):
                    lines.append(output(j ^ mask, 0 if not mask else -1))
        lines.append("VERIFIED")
        rows = replay.decode("\n".join(lines))
        before = [[str(j), 12, True, "closed"] for j in range(224)]
        replay.validate(rows, before)
        self.assertEqual(rows[223][-1][0], "220")
        rows[0][1][0] = "changed"
        with self.assertRaises(ValueError):
            replay.validate(rows, before)
        rows[0][1][-1] = 1
        replay.validate(rows, before)
        with self.assertRaises(ValueError):
            replay.decode("\n".join(lines[:-1] + ["INVALID"]))

    def test_both_directions(self):
        qs = [NS(answer=x) for x in "abba"]

        def reply(j, delta=-1):
            return [qs[j].answer, 12, True, "closed", delta]

        rows = [
            [reply(i), reply(i, 0), reply(i ^ 1), reply(i), reply(i)] for i in range(4)
        ]
        teacher = list("abba")
        self.assertEqual(replay.summarize(qs, teacher, rows, 1), [2, 2, 4, 0, 0, 2, 0])
        self.assertEqual(replay.summarize(qs, teacher, rows, 2), [2, 2, 0, 4, 0, 0, 2])
        self.assertEqual(replay.summarize(qs, teacher, rows, 3), [2, 2, 4, 0, 0, 2, 0])
        rows[1][1][-1] = 1
        rows[2][2][0] = "other"
        self.assertEqual(replay.summarize(qs, teacher, rows, 1), [2, 1, 1, 0, 1, 0, 0])
        with self.assertRaises(ValueError):
            replay.summarize(qs, teacher, rows, 0)
