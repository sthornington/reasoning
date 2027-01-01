import unittest

import dense_three_identifier_report as r

p = r.probe


class IdentifierTest(unittest.TestCase):
    def test_control_data_is_not_an_input_token(self):
        code = p.program()
        self.assertEqual(code.count("std::cin>>n>>bridge.redirect"), 1)
        self.assertLess(code.index("--n;"), code.index("bridge.history.push_back(t)"))
        self.assertNotIn("bridge.redirect", p.x.program(p.t.MAIN))
        self.assertEqual(len(list(p.jobs())), 3)

    def test_card_positions(self):
        seq = [p.DIGIT + int(v) if v != "." else 10 for v in ".451.97.653.263.12."]
        self.assertEqual(p.locations(seq, "451"), (1, 8))
        self.assertEqual(p.locations(seq, "263"), (12, 1))
        self.assertRaises(ValueError, p.locations, seq, "654")
        self.assertRaises(ValueError, p.locations, seq + seq, "451")

    def test_swap_and_restore(self):
        digits = tuple(p.DIGIT + i for i in range(1, 7))
        tokens = (57445, 1032, *digits[:3], 1032, 1050, 12, 1055, 2)
        item = tokens, "YES 123 2.7"
        steps = [
            (0, k, 1, v)
            for k, v in zip((2, 6, 15, 16, 17, 6, 19, 20, 21, 22), tokens, strict=True)
        ]
        case = p.Case("Search", list(digits), item, 0, 3, "YES", "123", 2.7)
        self.assertEqual([a[0] for a in p.requests([case])], [-1, 0, 3, -1])
        records = dict.fromkeys(p.ORDER, (item, steps))
        self.assertEqual(r.fields(case, records[p.NATURAL])["correct"], 1)
        self.assertEqual(r.copied(case, records[p.NATURAL])["requested"], 1)
        self.assertEqual(r.copied(case, records[p.NATURAL])["followed"], 1)
        change = (tokens[:2] + digits[3:] + tokens[5:], "YES 456 2.7")
        changed = [(*s[:3], v) for s, v in zip(steps, change[0], strict=True)]
        records[p.WRONG] = change, changed
        p.verify_changes(case, records)
        records[p.RESET] = records[p.WRONG]
        self.assertRaises(ValueError, p.verify_changes, case, records)
        records[p.RESET] = records[p.NATURAL]
        changed[2] = (1, 14, 1, change[0][2])
        self.assertRaises(ValueError, p.verify_changes, case, records)
