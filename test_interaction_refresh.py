"""Only fast-refresh a closed set of studies and preserve old tables."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import interaction_refresh as r


class RefreshTests(TestCase):
    def setUp(self):
        def study(name):
            return SimpleNamespace(
                TITLE=name,
                milestones=lambda: [name + ".json"],
                report=Mock(return_value=[name, "", "| " + name + " |", ""]),
            )

        self.items = [study(s) for s in ("cover", "inventory", "depth")]
        obj = SimpleNamespace(
            nuisance=SimpleNamespace(milestones=list, report=list),
            finish=SimpleNamespace(milestones=list, report=list),
            finish_tools=SimpleNamespace(milestones=list, report=list),
            route=SimpleNamespace(milestones=list, report=list),
            route_fit=SimpleNamespace(milestones=list, report=list),
            format_answers=SimpleNamespace(milestones=list, report=list),
            balance=SimpleNamespace(milestones=list, report=list),
            digit=SimpleNamespace(milestones=list, report=list),
            card=SimpleNamespace(milestones=list, report=list),
            fifth=SimpleNamespace(milestones=list, report=list),
            repetition=SimpleNamespace(milestones=list, report=list),
            address=SimpleNamespace(milestones=list, report=list),
            compare=SimpleNamespace(milestones=list, report=list),
            compare_repeat=SimpleNamespace(milestones=list, report=list),
            span=SimpleNamespace(milestones=list, report=list),
            binding=SimpleNamespace(milestones=list, report=list),
            presence=SimpleNamespace(milestones=list, report=list),
            groups=SimpleNamespace(milestones=list, report=list),
            refold=SimpleNamespace(milestones=list, report=list),
            drift_gate=SimpleNamespace(milestones=list, report=list),
            drift=SimpleNamespace(milestones=list, report=list),
            drift_transfer=SimpleNamespace(milestones=list, report=list),
            translate=SimpleNamespace(milestones=list, report=list),
            topic=SimpleNamespace(milestones=list, report=list),
            identifier=SimpleNamespace(milestones=list, report=list),
            key_transfer=SimpleNamespace(milestones=list, report=list),
            key_lock=SimpleNamespace(milestones=list, report=list),
            wind_alias=SimpleNamespace(milestones=list, report=list),
            prefixes=SimpleNamespace(milestones=list, report=list),
            short_reference=SimpleNamespace(milestones=list, report=list),
            selector_axis=SimpleNamespace(milestones=list, report=list),
            logic_profile=SimpleNamespace(milestones=list, report=list),
            logic_signals=SimpleNamespace(milestones=list, report=list),
            offsets=SimpleNamespace(milestones=list, report=list),
            threshold=SimpleNamespace(milestones=list, report=list),
            donor=SimpleNamespace(milestones=list, report=list),
            roles=SimpleNamespace(milestones=list, report=list),
            selector=SimpleNamespace(milestones=list, report=list),
            wording_transfer=SimpleNamespace(milestones=list, report=list),
            continuation=SimpleNamespace(milestones=list, report=list),
            action_transfer=SimpleNamespace(milestones=list, report=list),
            request_transfer=SimpleNamespace(milestones=list, report=list),
            name_study=SimpleNamespace(milestones=list, report=list),
            preference_study=SimpleNamespace(milestones=list, report=list),
            selection_study=SimpleNamespace(milestones=list, report=list),
            weather_study=SimpleNamespace(milestones=list, report=list),
            phase_study=SimpleNamespace(milestones=list, report=list),
            factorial_study=SimpleNamespace(milestones=list, report=list),
            after_study=SimpleNamespace(milestones=list, report=list),
            terminal_study=SimpleNamespace(milestones=list, report=list),
            compose_study=SimpleNamespace(milestones=list, report=list),
            cutoff_study=SimpleNamespace(milestones=list, report=list),
            stock_study=SimpleNamespace(milestones=list, report=list),
            budget_study=SimpleNamespace(milestones=list, report=list),
            gate_study=SimpleNamespace(milestones=list, report=list),
            thought_guard=SimpleNamespace(milestones=list, report=list),
            transport_study=SimpleNamespace(milestones=list, report=list),
            sum_study=SimpleNamespace(milestones=list, report=list),
            delivery_gap=SimpleNamespace(milestones=list, report=list),
            late_repair=SimpleNamespace(milestones=list, report=list),
            fresh_late=SimpleNamespace(milestones=list, report=list),
            late_transfer=SimpleNamespace(milestones=list, report=list),
            mode_order=SimpleNamespace(milestones=list, report=list),
            crossed_order=SimpleNamespace(milestones=list, report=list),
            mode_swap=SimpleNamespace(milestones=list, report=list),
            components=SimpleNamespace(milestones=list, report=list),
            local_skip=SimpleNamespace(milestones=list, report=list),
            crossed_reason=SimpleNamespace(milestones=list, report=list),
            sketch=SimpleNamespace(milestones=list, report=list),
            group_screen=SimpleNamespace(milestones=list, report=list),
            narrow_width=SimpleNamespace(milestones=list, report=list),
            early_width=SimpleNamespace(milestones=list, report=list),
            mask_width=SimpleNamespace(milestones=list, report=list),
            stream_width=SimpleNamespace(milestones=list, report=list),
            stop_test=SimpleNamespace(milestones=list, report=list),
            prompt_history=SimpleNamespace(milestones=list, report=list),
            relearn=SimpleNamespace(milestones=list, report=list),
            wording_check=SimpleNamespace(milestones=list, report=list),
            plane_study=SimpleNamespace(milestones=list, report=list),
            twin_study=SimpleNamespace(milestones=list, report=list),
            derivatives=SimpleNamespace(milestones=list, report=list),
            connections=SimpleNamespace(milestones=list, report=list),
            transfers_between_cuts=SimpleNamespace(milestones=list, report=list),
            wording_factors=SimpleNamespace(milestones=list, report=list),
            learned_wording=SimpleNamespace(milestones=list, report=list),
            mixed_language=SimpleNamespace(milestones=list, report=list),
            weak_comparison=SimpleNamespace(milestones=list, report=list),
            detour_errors=SimpleNamespace(milestones=list, report=list),
            matched_slopes=SimpleNamespace(milestones=list, report=list),
            record_selection=SimpleNamespace(milestones=list, report=list),
            numerical_shift=SimpleNamespace(milestones=list, report=list),
            deeper_cuts=SimpleNamespace(milestones=list, report=list),
            block_tests=SimpleNamespace(milestones=list, report=list),
            paid_repair=SimpleNamespace(milestones=list, report=list),
            new_readers=SimpleNamespace(milestones=list, report=list),
            alphabet=SimpleNamespace(milestones=list, report=list),
            command=SimpleNamespace(milestones=list, report=list),
            command_fit=SimpleNamespace(milestones=list, report=list),
            answer_steps=SimpleNamespace(milestones=list, report=list),
            answer_layout=SimpleNamespace(milestones=list, report=list),
            rule_direction=SimpleNamespace(milestones=list, report=list),
            locations=SimpleNamespace(milestones=list, report=list),
            card_prefix=SimpleNamespace(milestones=list, report=list),
            initial_requests=SimpleNamespace(milestones=list, report=list),
            recast=SimpleNamespace(milestones=list, report=list),
            domains=SimpleNamespace(milestones=list, report=list),
            record_order=SimpleNamespace(milestones=list, report=list),
            operation_time=SimpleNamespace(milestones=list, report=list),
            teacher_changes=SimpleNamespace(milestones=list, report=list),
            evidence_axes=SimpleNamespace(milestones=list, report=list),
            evidence_reader=SimpleNamespace(milestones=list, report=list),
            evidence_means=SimpleNamespace(milestones=list, report=list),
            month=SimpleNamespace(milestones=list, report=list),
            repeat_vectors=SimpleNamespace(milestones=list, report=list),
            subject=SimpleNamespace(milestones=list, report=list),
            generated_fields=SimpleNamespace(milestones=list, report=list),
            verdict=SimpleNamespace(milestones=list, report=list),
            verdict_writes=SimpleNamespace(milestones=list, report=list),
            numeric=SimpleNamespace(milestones=list, report=list),
            numeric_pairs=SimpleNamespace(milestones=list, report=list),
            local_rule=SimpleNamespace(milestones=list, report=list),
            inequality_transfer=SimpleNamespace(milestones=list, report=list),
            contrast=SimpleNamespace(milestones=list, report=list),
            contrast_reason=SimpleNamespace(milestones=list, report=list),
            polarity_transfer=SimpleNamespace(milestones=list, report=list),
            operator_depth=SimpleNamespace(milestones=list, report=list),
            frozen_transfer=SimpleNamespace(milestones=list, report=list),
            ffn_exchange=SimpleNamespace(milestones=list, report=list),
            independent_transfer=SimpleNamespace(milestones=list, report=list),
            coupled=SimpleNamespace(milestones=list, report=list),
            stopping=SimpleNamespace(milestones=list, report=list),
            key_repair=SimpleNamespace(milestones=list, report=list),
            receipts=SimpleNamespace(milestones=list, report=list),
            receipt_decisions=SimpleNamespace(milestones=list, report=list),
            unit_transfer=SimpleNamespace(milestones=list, report=list),
            mobile=SimpleNamespace(milestones=list, report=list),
            observation=SimpleNamespace(milestones=list, report=list),
            calendar_link=SimpleNamespace(milestones=list, report=list),
            subset_results=SimpleNamespace(milestones=list, report=list),
            schema_results=SimpleNamespace(milestones=list, report=list),
            independent_skills=SimpleNamespace(milestones=list, report=list),
            branch_swaps=SimpleNamespace(milestones=list, report=list),
            action_policy=SimpleNamespace(milestones=list, report=list),
            tile_control=SimpleNamespace(milestones=list, report=list),
            operand_control=SimpleNamespace(milestones=list, report=list),
            action_prefix=SimpleNamespace(milestones=list, report=list),
            action_port=SimpleNamespace(milestones=list, report=list),
            action_repeat=SimpleNamespace(milestones=list, report=list),
            receipt_language=SimpleNamespace(milestones=list, report=list),
            receipt_balance=SimpleNamespace(milestones=list, report=list),
            action_exits=SimpleNamespace(milestones=list, report=list),
            exit_mentor=SimpleNamespace(milestones=list, report=list),
            response_sort=SimpleNamespace(milestones=list, report=list),
            response_support=SimpleNamespace(milestones=list, report=list),
            four_operands=SimpleNamespace(milestones=list, report=list),
            device_motion=SimpleNamespace(milestones=list, report=list),
            lexicon_cuts=SimpleNamespace(milestones=list, report=list),
            reasoning_budgets=SimpleNamespace(milestones=list, report=list),
            transfer=SimpleNamespace(milestones=list, report=list),
            coverage=self.items[0],
            inventory=self.items[1],
            depth=self.items[2],
        )
        self.patch = patch.object(r, "three", obj)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.previous = (
            "head\n\ncover\n\n| cover |\n\ndepth\n\n| depth |\n\n"
            + r.inherit_report.TITLE
            + " suffix"
        )

    def test_new_results_preserve_adjacent_sections(self):
        text = r.recent(self.previous, {"inventory.json"})
        self.assertEqual(
            text,
            self.previous.replace(
                "\ndepth\n", "\ninventory\n\n| inventory |\n\ndepth\n"
            ),
        )
        self.assertEqual(r.recent(text, {"depth.json"}), text)

    def test_no_shortcut_for_mixed_or_unknown_updates(self):
        for changes in [set(), {"teacher.json", "depth.json"}, {"prior.json"}]:
            self.assertIsNone(r.recent(self.previous, changes))
        self.assertIsNone(r.recent("no anchor", {"depth.json"}))
        for section in self.items:
            section.report.assert_not_called()

    def test_catch_up_newly_finished_only(self):
        before = {"cover.json": 10}
        after = {**before, "inventory.json": 15}
        with patch.object(r, "snapshot", side_effect=[after, after]):
            text, markers = r.catch_up(self.previous, before)
        self.assertIn("| inventory |", text)
        self.assertEqual(markers, after)
        for unstable in ({}, {"cover.json": 20}, {**before, "unknown": 1}):
            with patch.object(r, "snapshot", return_value=unstable):
                self.assertIsNone(r.catch_up(self.previous, before))
        with patch.object(r, "snapshot", return_value=after):
            self.assertIsNone(r.catch_up(self.previous, before, retries=0))

    def test_loss_of_a_measurement_fails_closed(self):
        self.items[-1].report.return_value = ["depth", ""]
        self.assertRaises(ValueError, r.recent, self.previous, {"depth.json"})

    def test_concurrent_results_stay_eligible(self):
        before = {"old": 10}
        self.assertEqual(r.pending_boundary(before, {**before, "new": 40}, 30), 30)
        self.assertEqual(r.pending_boundary(before, {**before, "new": 30}, 30), 29)
        for invalid in ({}, {"old": 99}):
            self.assertRaises(ValueError, r.pending_boundary, before, invalid, 30)

    def test_verified_timestamp_survives_atomic_rename(self):
        import inquiry_report

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "reports").mkdir()
            path = root / "reports/cognition.md"
            inquiry_report.save_refresh(
                root, {}, {"cognition": "safe"}, verified_through=1234567890
            )
            self.assertEqual(path.stat().st_mtime_ns, 1234567890)
            self.assertEqual(path.read_text(), "safe")

    def test_later_study_does_not_refresh_earlier_ones(self):
        self.assertEqual(r.recent(self.previous, {"depth.json"}), self.previous)
        for section in self.items[:2]:
            section.report.assert_not_called()
        self.items[-1].report.assert_called_once()

    def test_pending_result_appears_only_after_rename(self):
        import os

        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "ready.json"
            pending = target.with_suffix(".pending")
            pending.write_text("{}")
            os.utime(pending, ns=(1, 1))
            with patch.object(r, "milestones", return_value=[target]):
                self.assertEqual(r.snapshot(), {})
                pending.replace(target)
                self.assertGreater(r.snapshot()[target], 1)
