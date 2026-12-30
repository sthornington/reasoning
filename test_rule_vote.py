import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import rule_vote_report as h

r, edit, c, hg = h.r, h.edit, h.gpu.cross, h.gpu


def raw_row():
    return (bytes(192) + bytes([1]) * 16 + struct.pack("<e", 1.0)) * 12


class Table(TestCase):
    def test_six_bit_scales_and_endpoints(self):
        raw = raw_row()
        codes = [i % 64 - 32 for i in range(3072)]
        row = edit.pack(raw, codes)
        self.assertEqual(edit.unpack(row), (codes, [1.0] * 3072))
        self.assertEqual(row[192:210], raw[192:210])
        self.assertEqual(row[0], 0)
        self.assertEqual(row[31], 255)
        self.assertEqual(row[128], 136)
        self.assertRaises(ValueError, edit.pack, raw, [32] * 3072)
        self.assertRaises(ValueError, edit.unpack, raw[1:])

    def test_quantized_holdout_and_reverse(self):
        codes = [0] * 3072
        codes[:2] = [-32, 31]
        start = edit.pack(raw_row(), codes)
        control = [1.0] * 3072
        request = [0.002] * 3072
        self.assertFalse(any(edit.rounded(start, request)[1]))
        result, delta = edit.rounded(start, request, [control])
        opposite, inv = edit.rounded(start, [-x for x in request], [control])
        self.assertEqual(delta, [-x for x in inv])
        self.assertEqual(sum(delta), 6.0)
        self.assertEqual(delta[:2], [0, 0])
        self.assertNotEqual(result, opposite)

    def test_only_declared_bytes_may_change(self):
        with TemporaryDirectory() as d:
            parent, new = Path(d) / "a", Path(d) / "b"
            parent.write_bytes(b"abcdefgh")
            edits = [(6, b"g", b"k"), (1, b"bc", b"xy")]
            new.write_bytes(b"axydefkh")
            edit.check_only(parent, new, edits)
            for value in (b"axydefki", b"axyqefkh", b"axydefsh", b"axydefk"):
                new.write_bytes(value)
                self.assertRaises(ValueError, edit.check_only, parent, new, edits)

    def test_projection_and_sign(self):
        x = list(edit.project([[2.0, 2.0, -1.0]], [[1.0, 0.0, 0.0], [2.0, 1.0, 0.0]]))
        self.assertEqual(x, [[0.0, 0.0, -1.0]])
        y, _ = edit.margin_fit([[1.0, 0.0], [0.0, 1.0]], [2.0, -1.0])
        self.assertAlmostEqual(y[0], 2 / (1 + edit.PENALTY))
        self.assertEqual(y[1], 0.0)
        self.assertRaises(ValueError, edit.margin_fit, [[0.0]], [0.0])
        self.assertEqual(h.upper([1.0, 1.0], [2.0, 0.0], [2.0, 1.0]), -0.7)

    def test_fit_indices_exclude_stable_value_and_validation(self):
        with patch.object(
            edit.f, "capture_rows", side_effect=[list(range(72)), list(range(48))]
        ):
            states, ctrl = edit.select()
        self.assertEqual(states, [i for i in range(72) if i % 6 < 4])
        self.assertEqual(ctrl, list(range(24, 48)))


class Cross(TestCase):
    def test_matches_subject_operators_and_limits(self):
        items = list(c.prompts())
        c.validate(items)
        self.assertEqual(sum(x[1] % 10 == 0 for x in c.records()), 8)
        items[9][-1]["user"] += " extra"
        self.assertRaises(ValueError, c.validate, items)

    def test_counts_whole_questions(self):
        scores = [
            (float(rec["gold"] == "YES"), float(rec["gold"] == "NO"), 100, -2.0)
            for *_, rec in c.prompts()
        ]
        sets = h.cross_sets(scores)
        self.assertTrue(all(len(x["six"]) == 24 and s == 4 for x, s in sets.values()))
        scores[2] = (1.0, 0.0, 100, 2.0)
        scores[8] = (1.0, 0.0, 100, 2.0)
        got = h.cross_sets(scores)
        self.assertEqual(len(got["Wave", "Less than"][0]["six"]), 23)
        self.assertEqual(len(got["Wave", "Below"][0]["six"]), 24)
        self.assertEqual(len(got["Quake", "Less than"][0]["six"]), 24)
        self.assertRaises(ValueError, h.cross_sets, scores[1:])
        self.assertEqual(h.changed({1, 2}, {1, 3, 4}), [2, 1, 2])

    def test_rollback_must_follow_every_edit(self):
        import rule_anchor_trial as t

        plan = list(hg.jobs())
        self.assertEqual([a.marker for a in plan], [hg.marker(k) for k in hg.ORDER])
        for arm in edit.ARMS:
            self.assertIn(hg.marker(arm), plan[-1].requires)
            self.assertIn(t.marker(arm, "direct"), t.job(edit.reset, "direct").requires)
        self.assertIn(t.marker(edit.reset, "direct"), plan[0].requires)
        self.assertEqual(t.family(edit.PARENT)[0], t.paired)
        self.assertNotEqual(edit.model(edit.ARMS[0]), edit.v.BASE)


class Finish(TestCase):
    def test_strict_judgments(self):
        import rule_vote_finish as finish

        gold = ("YES", "332", "4.3")
        for answer, done, target in [
            ("YES 332 4.30", True, "correct"),
            ("NO 332 4.3", True, "decision"),
            ("YES 332 4.4", True, "citation"),
            ("YES 323 4.30", True, "citation"),
            ("YES 332 4.3", False, "cutoff"),
            ("YES", True, "format"),
        ]:
            self.assertEqual(finish.grade([answer, 8, done], gold, 24), target)
        self.assertRaises(ValueError, finish.grade, ["YES 332 4.3", 25, True], gold, 24)

    def test_full_cases_and_overlap(self):
        import rule_vote_finish as finish

        data = {"replies": [[" ".join(gold), 7, True] for q, gold in finish.cases()]}
        wins, _ = finish.summary(data, "direct")
        self.assertEqual(len(wins["Replies"]), 432)
        self.assertEqual(len(wins["Quake Nine"]), 24)
        data["replies"][9][0] = "NO 101 0.0"
        wins, _ = finish.summary(data, "direct")
        self.assertEqual(len(wins["Wave Nine"]), 24)
        for key in ("Quake Below", "Quake Less than", "Quake Nine"):
            self.assertEqual(len(wins[key]), 23)

    def test_learners_and_teacher_enqueued(self):
        import campaign
        import rule_vote_finish as finish

        todo = [j for j in campaign.sequence_jobs() if j.key.startswith("vote-finish-")]
        self.assertEqual([j.key for j in todo], [j.key for j in finish.jobs()])
        self.assertEqual(len(todo), 9)
        for j in todo[5:]:
            self.assertIn(todo[4].marker, j.requires)

    def test_tuple_replies_keep_their_digest_after_persistence(self):
        import json
        from unittest.mock import Mock

        import rule_vote_finish as finish

        remote = Mock()
        remote.generate.return_value = [("NO 111 1.0", 8, True)] * 432
        cfg = {"batch": 432, "limit": 24, "mode": "direct", "arm": "parent"}
        result = finish.collect(remote, cfg)
        self.assertEqual(
            finish.digest(result), finish.digest(json.loads(json.dumps(result)))
        )
