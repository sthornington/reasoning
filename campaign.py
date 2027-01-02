"""Local, resumable experiment dispatcher. A fresh plan is built after each GPU job."""

import fcntl
import json
import shutil
import subprocess
import time
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cache
from pathlib import Path

from inquiry import write
from skills_probe import LAB
from width_study import METHODS, ROOT, SEEDS, WIDTHS, label, parent, stats_path

PAUSE = Path(".local/pause-checks")
STATE = ROOT / "queue.json"
FAILURES = ROOT / "failures.json"
MIN_FREE = 400 * 1024**3


@dataclass(frozen=True)
class Work:
    key: str
    marker: Path
    command: tuple
    requires: tuple = ()


def ready(p):
    return p.is_file() and p.stat().st_size > 0


def selector_transfer(study, panel):
    """Transfer reads the frozen weights and earlier controls, never the new language panel."""
    if panel not in (study.trial.TOOLS, study.trial.REPLAY):
        raise ValueError("Unknown selector transfer")
    for job in study.trial.jobs(panel):
        yield replace(
            job,
            key=job.key.replace("twin-", "selection-", 1),
            requires=(*job.requires, study.runner.native(study.runner.TOOLS).BUILD),
        )


def lookup_schedule(trial):
    # The file choices depend only on width. Resolve them once per plan,
    # without caching any files or checks in the actual experiment runner.
    schedule = trial.j.d.previous.isolate(trial)
    schedule.fit = trial.j.d.previous.isolate(trial.fit)
    schedule.fit.arms = cache(trial.fit.arms)
    return schedule


def sequence_jobs():
    import rule_anchor_flip
    import rule_anchor_trial
    import rule_balance_exchange
    import rule_balance_parts
    import rule_budget_boundary
    import rule_budget_panel
    import rule_budget_time
    import rule_cold_finish
    import rule_cold_room
    import rule_compact
    import rule_final_channels
    import rule_handoff
    import rule_joint_trial as trial
    import rule_joint_year as year
    import rule_letter_roles
    import rule_local_fidelity
    import rule_margin_trace
    import rule_product_alone
    import rule_product_digits
    import rule_recover_fit as repair
    import rule_recover_holdout
    import rule_recover_map as recovery
    import rule_recover_native
    import rule_recover_prefix
    import rule_recover_repeat
    import rule_recover_residual
    import rule_recover_steps
    import rule_recover_trial
    import rule_sequence_games as play
    import rule_sequence_transfer as transfer
    import rule_slot_rules
    import rule_station
    import rule_station_cue
    import rule_station_time
    import rule_transfer_fork
    import rule_transfer_stop
    import rule_transfer_work
    import rule_vote_allowance
    import rule_vote_bits_trial
    import rule_vote_blind
    import rule_vote_conditional
    import rule_vote_decode
    import rule_vote_finish
    import rule_vote_gpu
    import rule_vote_head
    import rule_vote_keys
    import rule_vote_normal
    import rule_vote_port
    import rule_vote_port_eval
    import rule_vote_port_inputs
    import rule_vote_position
    import rule_vote_product_trial
    import rule_vote_project_eval
    import rule_vote_rank
    import rule_vote_scope
    import rule_vote_span
    import rule_vote_span_inputs
    import rule_vote_swap
    import rule_vote_unseen
    import rule_vote_wait
    import rule_width_mix
    import rule_width_repeat
    from skills_probe import digest
    from width_study import read

    study = trial.sequence
    yield study.seq.inputs.job()
    yield study.seq.job()
    yield study.job()
    yield study.job(True)
    selected = []
    if ready(study.DONE):
        data = read(study.DONE)
        if digest(data["files"]) != data["digest"]:
            raise ValueError("Changed model metadata")
        selected = [k for k in study.ARMS if k in data["files"]]
    for arm in selected:
        yield trial.job(arm, "direct")
        yield year.job(arm)
    yield trial.requests.job()
    yield trial.requests.job(True)
    for arm in trial.requests.ARMS:
        yield trial.job(arm, "direct")
        yield year.job(arm)
    for condition in transfer.CONDITIONS:
        yield transfer.job(condition)
    for arm in selected:
        yield trial.job(arm, "fresh")
    yield trial.larger.depth.job()
    yield trial.larger.job()
    yield trial.larger.job(True)
    for arm in trial.larger.ARMS:
        yield trial.job(arm, "direct")
        yield year.job(arm)
    yield repair.lessons.job()
    for player in play.ARMS:
        yield play.job(player)
    for arm in trial.larger.ARMS:
        yield recovery.job(arm)
        yield trial.job(arm, "fresh")
        if arm == "sequence4":
            for player in play.SHORT:
                yield play.job(player)
        yield repair.job(arm)
        yield from rule_recover_trial.jobs(arm)
        if arm == "sequence4":
            yield from rule_recover_trial.openings(arm)
            yield from rule_recover_steps.jobs()
            yield rule_recover_native.job()
            yield rule_recover_residual.job()
            yield from rule_recover_prefix.jobs()
            yield from rule_recover_repeat.jobs()
    yield from rule_recover_trial.followup("sequence4", "self")
    yield rule_anchor_trial.anchor.job()
    yield rule_anchor_trial.rank.job()
    yield rule_anchor_trial.gain.job()
    yield from rule_anchor_trial.deployments(rule_anchor_trial.anchor, rule_anchor_trial.RESET)
    yield rule_anchor_trial.route.job()
    yield from rule_recover_repeat.jobs(True)
    for task in rule_recover_holdout.jobs():
        yield task
        if task.marker == rule_recover_holdout.marker(rule_recover_holdout.INTACT):
            for method in rule_anchor_trial.ARMS:
                yield rule_anchor_trial.job(method, "locked")
            yield rule_anchor_trial.narrow.job()
            yield rule_transfer_work.job("during")
            for method in rule_transfer_stop.ORIGINAL:
                yield rule_transfer_stop.job(method, "immediate")
    staged = rule_recover_trial.followup("sequence4", "stage")
    yield next(staged)
    for study, reset in (
        (rule_anchor_trial.narrow, rule_anchor_trial.NARROW_RESET),
        (rule_anchor_trial.card, rule_anchor_trial.CARD_RESET),
    ):
        if study == rule_anchor_trial.card:
            yield study.job()
        for method in (*study.ARMS, reset):
            for panel in rule_anchor_trial.live.PANELS:
                yield rule_anchor_trial.job(method, panel)
    keep = rule_anchor_trial.keep
    for method in rule_anchor_trial.narrow.ARMS:
        yield rule_anchor_trial.job(method, "fresh")
        if method == rule_anchor_trial.card.PARENT:
            yield keep.job()
            for arm in (*keep.ARMS, rule_anchor_trial.KEEP_RESET):
                for panel in rule_anchor_trial.live.PANELS:
                    yield rule_anchor_trial.job(arm, panel)
            yield rule_anchor_trial.job(keep.PARENT, "fresh")
            yield rule_station.preparation()
            yield from rule_station.jobs("direct")
            yield from rule_balance_exchange.jobs()
            yield rule_anchor_trial.prefix.job()
            yield rule_anchor_trial.stride.job()
            for arm in rule_station.roles("deliberating"):
                yield rule_station.job(arm, "deliberating")
                if arm in rule_station_cue.ROLES[rule_station_cue.ADDED]:
                    yield rule_station_cue.job(arm, rule_station_cue.ADDED)
                if arm == keep.PARENT:
                    yield rule_anchor_trial.product.job()
                    yield from rule_product_digits.jobs()
                    for student in rule_station_time.ARMS:
                        yield rule_station_time.job(student, rule_station_time.CAPS[0])
                if arm == keep.ARMS[0]:
                    yield from rule_product_alone.jobs(rule_product_alone.FIRST)
                    trade = rule_anchor_trial.trade
                    yield trade.job()
                    yield from rule_product_digits.jobs(trade.ARMS)
                    yield from rule_product_alone.jobs(trade.ARMS)
            # Check the first physical copies on reasoning and games as soon
            # as their paired tool evaluations and rollback have finished.
            choice = rule_anchor_trial.choice
            budgets = rule_anchor_trial.budget.ORIGINALS
            aligned = rule_anchor_trial.budget.ALIGNED
            for task in rule_anchor_trial.deployments(
                rule_anchor_trial.product, rule_anchor_trial.PRODUCT_RESET
            ):
                yield task
                if task.marker == rule_anchor_trial.marker("product-high", "fresh"):
                    yield choice.job()
                    yield from rule_product_alone.jobs(choice.ARMS)
                    for arm in (*choice.ARMS, rule_anchor_trial.CHOICE_RESET):
                        for panel in rule_anchor_trial.live.PANELS:
                            yield rule_anchor_trial.job(arm, panel)
                if task.marker == rule_anchor_trial.marker("grow-high", "fresh"):
                    yield budgets[0].job()
                    yield from rule_product_alone.jobs(budgets[0].ARMS)
            yield rule_budget_boundary.job("during")
            for arm in (*budgets[0].ARMS, budgets[0].reset):
                for panel in rule_anchor_trial.live.PANELS:
                    yield rule_anchor_trial.job(arm, panel)
            for role in ("shield", *budgets[0].ARMS):
                yield rule_budget_boundary.job(role)
            yield aligned[0].job()
            yield from rule_product_alone.jobs(aligned[0].ARMS)
            for arm in (*aligned[0].ARMS, aligned[0].reset):
                for panel in rule_anchor_trial.live.PANELS:
                    yield rule_anchor_trial.job(arm, panel)
            yield budgets[1].job()
            yield from rule_product_alone.jobs(budgets[1].ARMS)
            yield aligned[1].job()
            yield from rule_product_alone.jobs(aligned[1].ARMS)
            local_repair = rule_anchor_trial.local
            yield local_repair.job()
            yield from rule_product_alone.jobs(local_repair.ARMS)
            yield rule_local_fidelity.job()
            yield rule_handoff.job()
            placement = rule_anchor_trial.handoff
            yield placement.job()
            yield from rule_product_alone.jobs(placement.ARMS)
            for study, reset in (
                (placement, placement.reset),
                (local_repair, local_repair.reset),
                (budgets[1], budgets[1].reset),
                (aligned[1], aligned[1].reset),
            ):
                for arm in (*study.ARMS, reset):
                    for panel in rule_anchor_trial.live.PANELS:
                        yield rule_anchor_trial.job(arm, panel)
                if study is placement:
                    yield rule_final_channels.job()
            # Score the same new reasoning questions and games across both
            # storage budgets before returning to older deployment controls.
            mix = rule_anchor_trial.mix
            center = rule_anchor_trial.center
            contrast = rule_anchor_trial.contrast
            port = rule_anchor_trial.port
            groups = rule_anchor_trial.groups
            gates = rule_anchor_trial.gates
            pull = rule_anchor_trial.pull
            sites = rule_anchor_trial.sites
            slope = rule_anchor_trial.slope
            calc = rule_anchor_trial.calc
            tradeoff = rule_anchor_trial.tradeoff
            paired = rule_anchor_trial.paired
            spaces = rule_anchor_trial.spaces
            math_guard = rule_anchor_trial.math_guard
            compact_math = rule_anchor_trial.compact_math
            vote = rule_anchor_trial.vote
            order = (
                placement.PARENT,
                *placement.ARMS,
                contrast.ARMS[0],
                groups.STUDIES[1].PARENT,
                *groups.ARMS,
                *gates.ARMS,
                *pull.ARMS,
                *sites.ARMS,
                *slope.ARMS,
                *calc.ARMS,
                *tradeoff.ARMS,
                *paired.ARMS,
                *spaces.ARMS,
                *math_guard.ARMS,
                *rule_compact.ARMS,
                *compact_math.ARMS,
                *mix.ARMS,
                *center.ARMS,
                *contrast.ARMS[1:],
                *port.ARMS,
            )
            # Evaluate the equal-cost layouts on unaided tasks before the
            # longer backlog of unrelated repairs and generation controls.
            panel_jobs = list(rule_budget_panel.jobs(order))
            replication = (slope, paired, math_guard, rule_compact, compact_math, vote)
            transfer_panels = {
                rule_budget_panel.marker(arm)
                for study in replication
                for arm in study.ARMS
            }
            transfer_panels.add(rule_budget_panel.marker(rule_compact.PARENT))
            priority_panels = transfer_panels | {
                rule_budget_panel.marker(arm)
                for study in (tradeoff, spaces)
                for arm in study.ARMS
            }
            refit_comparisons = (paired.PARENT, *paired.ARMS)
            for job in panel_jobs:
                if job.marker in priority_panels:
                    continue
                yield job
                if job.marker == rule_budget_panel.marker(placement.ARMS[-1]):
                    yield center.job()
                    for arm in (*center.ARMS, center.reset):
                        yield rule_anchor_trial.job(arm, "direct")
                    yield rule_width_mix.job()
                    yield mix.job()
                    yield contrast.job()
                    for arm in (*contrast.ARMS, contrast.reset):
                        yield rule_anchor_trial.job(arm, "direct")
                    yield rule_width_repeat.job()
                    for arm in (*contrast.ARMS, contrast.reset):
                        yield rule_anchor_trial.job(arm, "year")
                if job.marker == rule_budget_panel.marker(contrast.ARMS[0]):
                    for role in rule_transfer_work.PROJECTION[:2]:
                        yield rule_transfer_work.job(role)
                    for role in rule_transfer_stop.EXTRA:
                        yield rule_transfer_stop.job(role, "immediate")
                    for study in groups.STUDIES:
                        yield study.job()
                        yield from rule_product_alone.jobs(study.ARMS)
                        if study is groups.STUDIES[1]:
                            yield pull.job()
                        for panel in rule_anchor_trial.live.PANELS:
                            for arm in (*study.ARMS, study.reset):
                                yield rule_anchor_trial.job(arm, panel)
                            if study is groups.STUDIES[1]:
                                for arm in (*pull.ARMS, pull.reset):
                                    yield rule_anchor_trial.job(arm, panel)
                    yield from rule_product_alone.jobs(pull.ARMS)
                    yield sites.job()
                    for arm in (*sites.ARMS, sites.reset):
                        yield rule_anchor_trial.job(arm, "direct")
                    arithmetic = list(rule_balance_parts.jobs())
                    transfer_markers = {
                        rule_balance_parts.marker(k) for k in rule_balance_parts.REPAIRS
                    }
                    for arithmetic_job in arithmetic:
                        if arithmetic_job.marker in transfer_markers:
                            continue
                        yield arithmetic_job
                        if arithmetic_job.marker == rule_balance_parts.marker(
                            slope.PARENT
                        ):
                            yield slope.job()
                            yield from rule_product_alone.jobs(slope.ARMS)
                            for arm in (*slope.ARMS, slope.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            # Check the 91 first-call timeouts on the wider student.
                            yield rule_transfer_stop.job("during", "reserve")
                            yield rule_transfer_fork.job()
                            yield rule_margin_trace.job()
                            yield tradeoff.job()
                            yield from rule_product_alone.jobs(tradeoff.ARMS)
                            for arm in (*tradeoff.ARMS, tradeoff.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            yield paired.job()
                            yield from rule_product_alone.jobs(paired.ARMS)
                            for arm in (*paired.ARMS, paired.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            yield spaces.job()
                            yield from rule_product_alone.jobs(spaces.ARMS)
                            for arm in (*spaces.ARMS, spaces.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            # Freeze the files now and test the new task family
                            # before doing more work on the familiar catalogs.
                            yield rule_cold_room.prepare_job()
                            yield rule_cold_room.job(rule_cold_room.TEACHER)
                            yield rule_cold_room.job("during")
                            yield math_guard.job()
                            yield rule_cold_finish.job("during")
                            yield from rule_product_alone.jobs(math_guard.ARMS)
                            for arm in (*math_guard.ARMS, math_guard.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            yield rule_cold_room.job(rule_cold_finish.ARMS[1])
                            yield rule_cold_finish.job(rule_cold_finish.ARMS[1])
                            for module in (rule_compact, compact_math):
                                yield module.job()
                                yield from rule_product_alone.jobs(module.ARMS)
                                for arm in (*module.ARMS, module.reset):
                                    yield rule_anchor_trial.job(arm, "direct")
                            # The CPU fitter commits its marker after verifying both tied rows.
                            for arm in (*vote.ARMS, vote.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            yield from rule_vote_gpu.jobs()
                            yield from rule_vote_swap.jobs()
                            yield rule_vote_keys.job()
                            yield rule_vote_rank.job()
                            yield rule_vote_span_inputs.job()
                            yield rule_vote_span.job()
                            complete_answers = tuple(rule_vote_finish.jobs())
                            yield from (j for j in complete_answers if j.key.endswith("-direct"))
                            yield from (j for j in complete_answers if j.key == "vote-finish-teacher")
                            yield from rule_vote_finish.attention_jobs()
                            yield from rule_vote_finish.attention_jobs(rule_vote_span)
                            yield from (j for j in complete_answers if j.key == "vote-finish-parent-deliberating")
                            for panel in ("direct", "year"):
                                for arm in (*rule_vote_rank.ARMS, rule_vote_rank.reset):
                                    yield rule_anchor_trial.job(arm, panel)
                            independent_votes = tuple(rule_vote_unseen.jobs())
                            yield from (j for j in independent_votes if j.key == "vote-independent-parent")
                            yield rule_vote_port_inputs.job()
                            yield rule_vote_port.job()
                            yield from (j for j in independent_votes if j.key.startswith("vote-independent-span-"))
                            for arm in (*rule_vote_span.ARMS, rule_vote_span.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            yield from rule_vote_port_eval.jobs("original")
                            yield rule_vote_position.prepare_job()
                            yield rule_vote_position.job()
                            yield from rule_vote_decode.jobs()
                            yield from rule_vote_port_eval.jobs("independent")
                            yield from rule_vote_head.jobs()
                            yield rule_vote_normal.job()
                            for arm in (*rule_vote_port.ARMS, rule_vote_port.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            yield from (j for j in independent_votes if j.key.startswith("vote-independent-attn-"))
                            yield from (j for j in independent_votes if j.key == "vote-independent-teacher")
                            yield from rule_vote_product_trial.early_jobs()
                            yield from rule_vote_wait.jobs()
                            yield from rule_vote_blind.jobs()
                            yield from rule_vote_conditional.early_jobs()
                            yield rule_vote_blind.teacher_job()
                            yield from rule_vote_scope.jobs()
                            yield from rule_vote_blind.diagnostic_jobs()
                            import dense_action_broad
                            import dense_action_capture
                            import dense_action_fit
                            import dense_action_parent
                            import dense_action_split
                            import dense_action_trial
                            import dense_additive_transfer
                            import dense_additive_trial
                            import dense_alias_direct
                            import dense_alias_retry
                            import dense_alias_trial
                            import dense_answer_boundary
                            import dense_atoms
                            import dense_atoms_trial
                            import dense_axis_files
                            import dense_axis_guard
                            import dense_axis_trial
                            import dense_basis_trial
                            import dense_batch_path
                            import dense_battery_cue
                            import dense_battery_trial
                            import dense_bias
                            import dense_blend_draw
                            import dense_blend_teacher
                            import dense_blind
                            import dense_boundary_trial
                            import dense_branch_audit
                            import dense_branch_parts
                            import dense_breadth
                            import dense_breadth_control
                            import dense_bridge
                            import dense_bridge_trial
                            import dense_budget_broad
                            import dense_budget_force
                            import dense_budget_gram
                            import dense_budget_intervene
                            import dense_budget_outlier
                            import dense_budget_pack
                            import dense_budget_plan
                            import dense_budget_trace
                            import dense_budget_trial
                            import dense_card_engine
                            import dense_card_joint
                            import dense_card_layers
                            import dense_card_numbers
                            import dense_card_panel
                            import dense_card_union
                            import dense_channel_native
                            import dense_channel_trial
                            import dense_citation_capture
                            import dense_clutter_capture
                            import dense_clutter_check
                            import dense_clutter_control
                            import dense_clutter_fit
                            import dense_common_gain
                            import dense_compare_cuts
                            import dense_compare_fit
                            import dense_compare_lead
                            import dense_compare_reason
                            import dense_compare_trace
                            import dense_compare_trial
                            import dense_component
                            import dense_context_trial
                            import dense_contrast
                            import dense_contrast_trial
                            import dense_copy_adapter
                            import dense_copy_trial
                            import dense_count
                            import dense_count_cross_trial
                            import dense_count_exchange
                            import dense_count_fit
                            import dense_count_rule
                            import dense_count_rule_trial
                            import dense_count_selectivity
                            import dense_count_tools
                            import dense_count_trial
                            import dense_cross_direct
                            import dense_cross_map
                            import dense_cross_order
                            import dense_cross_tools
                            import dense_cross_trial
                            import dense_cue_cut
                            import dense_cue_map
                            import dense_cue_precision
                            import dense_cue_trial
                            import dense_curve_hold
                            import dense_curve_rank
                            import dense_curve_refit
                            import dense_curve_transfer
                            import dense_curve_trial
                            import dense_cutoff_clamp
                            import dense_cutoff_direction
                            import dense_cutoff_fresh
                            import dense_cutoff_trial
                            import dense_date_policy
                            import dense_decision_files
                            import dense_decision_fit
                            import dense_deduction
                            import dense_deliberation_capture
                            import dense_deliberation_fit
                            import dense_deliberation_teacher
                            import dense_deliberation_tokens
                            import dense_deliberation_trial
                            import dense_digit_fit
                            import dense_digit_trial
                            import dense_evidence_capture
                            import dense_family_trial
                            import dense_finish_context
                            import dense_finish_edit
                            import dense_finish_probe
                            import dense_finish_site
                            import dense_finish_site_trial
                            import dense_finish_trial
                            import dense_finish_year
                            import dense_five
                            import dense_five_fit
                            import dense_five_report
                            import dense_five_rule
                            import dense_five_trial
                            import dense_flow
                            import dense_fork
                            import dense_fork_trial
                            import dense_fresh
                            import dense_fresh_trial
                            import dense_game_signed
                            import dense_gate_decision
                            import dense_head_capture
                            import dense_head_factor
                            import dense_head_first
                            import dense_head_first_score
                            import dense_head_pack
                            import dense_head_probe
                            import dense_head_sum
                            import dense_head_trial
                            import dense_history_fit
                            import dense_history_trial
                            import dense_history_year
                            import dense_holdout
                            import dense_inherit_trial
                            import dense_initial_capture
                            import dense_initial_fit
                            import dense_initial_metrics
                            import dense_input_balance
                            import dense_input_family
                            import dense_input_site
                            import dense_input_sort
                            import dense_input_trial
                            import dense_interior
                            import dense_interior_direct
                            import dense_interior_fit
                            import dense_interior_tools
                            import dense_isolated_trial
                            import dense_joint_budget_trial
                            import dense_joint_compact_trial
                            import dense_joint_deadline
                            import dense_joint_memory
                            import dense_joint_native
                            import dense_joint_prefix
                            import dense_joint_sorted_trial
                            import dense_joint_trial
                            import dense_layer_two
                            import dense_live_guard
                            import dense_live_trial
                            import dense_logic_time
                            import dense_map
                            import dense_margin
                            import dense_memory_layout
                            import dense_memory_pair
                            import dense_month_map
                            import dense_month_trial
                            import dense_narrow_trial
                            import dense_native_source
                            import dense_number_actions
                            import dense_number_history
                            import dense_number_pack
                            import dense_offset_cut
                            import dense_offset_map
                            import dense_offset_trial
                            import dense_offset_year
                            import dense_one_probe
                            import dense_opening
                            import dense_opening_broad
                            import dense_opening_cross
                            import dense_opening_games
                            import dense_opening_length
                            import dense_opening_play
                            import dense_opening_rule
                            import dense_opening_scope
                            import dense_opening_small
                            import dense_opening_trial
                            import dense_operand_axis
                            import dense_operand_trial
                            import dense_option_replay
                            import dense_origin
                            import dense_output_path
                            import dense_output_trial
                            import dense_pair_sweep
                            import dense_paired_trial
                            import dense_paired_verdict
                            import dense_parallel
                            import dense_parcel_check
                            import dense_parent_slot
                            import dense_partial
                            import dense_partial_fit
                            import dense_partial_geometry
                            import dense_partial_probe
                            import dense_partial_span
                            import dense_partial_trial
                            import dense_path_metrics
                            import dense_place_trial
                            import dense_polar_trial
                            import dense_polarity_trial
                            import dense_position_capture
                            import dense_position_fit
                            import dense_position_metrics
                            import dense_position_native
                            import dense_position_trial
                            import dense_predict_check
                            import dense_predict_pool
                            import dense_predict_trial
                            import dense_preference
                            import dense_prefix
                            import dense_preserve_trial
                            import dense_probe_expand
                            import dense_probe_switch
                            import dense_quiet_capture
                            import dense_quiet_fit
                            import dense_quiet_trial
                            import dense_radial_audit
                            import dense_ready_audit
                            import dense_ready_trial
                            import dense_reason_order
                            import dense_reasoning_binding as binding_folds
                            import dense_reasoning_binding_edit as binding_edit
                            import dense_reasoning_binding_factors as binding_factors
                            import dense_reasoning_binding_replay as binding_replay
                            import dense_reasoning_binding_swap as binding_swap
                            import dense_reasoning_binding_switch as binding_switch
                            import dense_reasoning_binding_trace as binding_gate
                            import dense_reasoning_binding_transfer as binding_challenge
                            import dense_reasoning_binding_wording as binding_wording
                            import dense_reasoning_budget as reasoning_budget
                            import dense_reasoning_choice as decision_updates
                            import dense_reasoning_choice_game as decision_game
                            import dense_reasoning_choice_swap as decision_swaps
                            import dense_reasoning_choice_trace as deployed_choices
                            import dense_reasoning_close as close_reasoning
                            import dense_reasoning_components as precision_components
                            import dense_reasoning_drift as matrix_effects
                            import dense_reasoning_game_budget as game_budget
                            import dense_reasoning_group as grouped_projections
                            import dense_reasoning_lattice as rounded_edit_pack
                            import dense_reasoning_lattice_eval as rounded_edit_eval
                            import dense_reasoning_lattice_trace as rounded_edit_inputs
                            import dense_reasoning_live as live_reserve_policy
                            import dense_reasoning_matrix as matrix_files
                            import dense_reasoning_matrix_repeat as repeat_matrices
                            import dense_reasoning_mixed as adaptive_precision
                            import dense_reasoning_native as native_format
                            import dense_reasoning_noise as projection_noise
                            import dense_reasoning_output_eval as response_change
                            import dense_reasoning_output_fit as complete_reply_fit
                            import dense_reasoning_precision as reasoning_precision
                            import dense_reasoning_projections as separate_projections
                            import dense_reasoning_protect_replay as protected_replay
                            import dense_reasoning_protect_trace as protected_examples
                            import dense_reasoning_protection as protection
                            import dense_reasoning_rank as reasoning_rank
                            import dense_reasoning_repack as repeat_packed
                            import dense_reasoning_restore as reasoning_restore
                            import dense_reasoning_rule as rule_corrections
                            import dense_reasoning_rule_fresh as new_signals
                            import dense_reasoning_rule_trace as reversible_game
                            import dense_reasoning_swap as deployed_activation_swap
                            import dense_reasoning_swap_analysis as deployed_swap_result
                            import dense_reasoning_trade as bit_trade
                            import dense_reasoning_transfer as repeat_reasoning_edit
                            import dense_reasoning_transport as runtime_transfer
                            import dense_reasoning_transport_trace as runtime_training
                            import dense_reasoning_write as single_reasoning_edit
                            import dense_rebalance
                            import dense_rebalance_teach
                            import dense_rebalance_trial
                            import dense_recall_trace
                            import dense_recall_trial
                            import dense_recover_capture
                            import dense_recover_early
                            import dense_recover_hidden
                            import dense_recover_pack
                            import dense_recover_trial
                            import dense_region_sweep
                            import dense_repack
                            import dense_repair_year
                            import dense_reply_audit
                            import dense_request_fit
                            import dense_request_order
                            import dense_request_trial
                            import dense_resident_capture
                            import dense_resident_trial
                            import dense_response_reference
                            import dense_response_trial
                            import dense_reversal_scale
                            import dense_reversal_trial
                            import dense_role_readout
                            import dense_rollback
                            import dense_rotation_cases
                            import dense_rotation_trial
                            import dense_route_attention
                            import dense_route_autonomy
                            import dense_route_boundary
                            import dense_route_duplicate
                            import dense_route_exchange
                            import dense_route_fit
                            import dense_route_graph
                            import dense_route_native
                            import dense_route_path
                            import dense_route_precision
                            import dense_route_repeat_audit
                            import dense_route_runtime
                            import dense_route_start_probe
                            import dense_route_trial
                            import dense_rule_align
                            import dense_rule_control
                            import dense_rule_deadline
                            import dense_rule_fork
                            import dense_rule_window
                            import dense_scalar
                            import dense_scale_after_fit
                            import dense_scale_after_impact
                            import dense_scale_after_trace
                            import dense_scale_after_trial
                            import dense_scale_band_trial
                            import dense_scale_bridge_capture
                            import dense_scale_bridge_trial
                            import dense_scale_carry_native as carry_native
                            import dense_scale_carry_trial as carry_trial
                            import dense_scale_command_fit
                            import dense_scale_command_trace
                            import dense_scale_command_trial
                            import dense_scale_context_broad as context_broad
                            import dense_scale_context_fit as context_fit
                            import dense_scale_context_inputs as context_inputs
                            import dense_scale_context_trial as context_trial
                            import dense_scale_curve
                            import dense_scale_cut_trace
                            import dense_scale_cut_trial
                            import dense_scale_entry
                            import dense_scale_entry_audit
                            import dense_scale_entry_broad
                            import dense_scale_entry_confirm
                            import dense_scale_entry_fit
                            import dense_scale_entry_next
                            import dense_scale_entry_trial
                            import dense_scale_exchange_trial as six_swaps
                            import dense_scale_export
                            import dense_scale_factor_analysis as factor_analysis
                            import dense_scale_factor_features as factor_features
                            import dense_scale_factor_fit as factor_fit
                            import dense_scale_factor_fresh as factor_fresh
                            import dense_scale_factor_null as factor_null
                            import dense_scale_factor_patch as factor_patch
                            import dense_scale_factor_specificity as specificity
                            import dense_scale_factor_trace as factor_states
                            import dense_scale_factor_trial as factor_trial
                            import dense_scale_factorial as factorial_six
                            import dense_scale_fit
                            import dense_scale_game_feedback as feedback_play
                            import dense_scale_inherit_anatomy as inherit_anatomy
                            import dense_scale_inherit_capture as inherit_capture
                            import dense_scale_inherit_fit as inherit_fit
                            import dense_scale_inherit_trial as inherit_trial
                            import dense_scale_location_trial
                            import dense_scale_lookup_fit as lookup_fit
                            import dense_scale_lookup_trace as lookup_trace
                            import dense_scale_lookup_trial as lookup_driver
                            import dense_scale_memory_broad as memory_broad
                            import dense_scale_memory_confirm as memory_repeat
                            import dense_scale_memory_trial as next_memory
                            import dense_scale_minimax_trial as minimax
                            import dense_scale_offset_fit
                            import dense_scale_offset_held
                            import dense_scale_offset_trace
                            import dense_scale_offset_trial
                            import dense_scale_operator_capture as operator_capture
                            import dense_scale_operator_trial as operator_trial
                            import dense_scale_pack
                            import dense_scale_path_balance_trial as split_reader
                            import dense_scale_path_boundary as path_boundary
                            import dense_scale_path_controls as path_controls
                            import dense_scale_path_trial as path_trial
                            import dense_scale_reader
                            import dense_scale_reader_sites
                            import dense_scale_reader_trace
                            import dense_scale_recipient
                            import dense_scale_recipient_trial
                            import dense_scale_response_fit as response_fit
                            import dense_scale_response_positions as response_positions
                            import dense_scale_response_probe as response_probe
                            import dense_scale_response_trial as response_trial
                            import dense_scale_response_year as response_year
                            import dense_scale_serving as serve_choice
                            import dense_scale_shelter_fit as shelter_fit
                            import dense_scale_shelter_tools as shelter_tools
                            import dense_scale_shelter_trial as shelter_trial
                            import dense_scale_sixteen_opening as opening_test
                            import dense_scale_sixteen_order_trial as group_order
                            import dense_scale_sixteen_trial as small_groups
                            import dense_scale_source_card as source_card
                            import dense_scale_source_mechanism as card_map
                            import dense_scale_source_trial as source_swap
                            import dense_scale_splice_native as splice_native
                            import dense_scale_splice_trial as splice_trial
                            import dense_scale_start
                            import dense_scale_stop
                            import dense_scale_tail
                            import dense_scale_train
                            import dense_scale_transfer
                            import dense_scale_trial
                            import dense_scale_verdict_axes as verdict_axes
                            import dense_scale_verdict_fit as verdict_fit
                            import dense_scale_verdict_fresh as verdict_fresh
                            import dense_scale_verdict_live as verdict_live
                            import dense_scale_verdict_probe as verdict_probe
                            import dense_scale_verdict_tools as verdict_tools
                            import dense_scale_verdict_trial as verdict_trial
                            import dense_scale_verdict_work as verdict_work
                            import dense_scale_work_suffix as work_suffix
                            import dense_scale_work_swap as work_swap
                            import dense_search_check
                            import dense_search_trial
                            import dense_select
                            import dense_selector_probe
                            import dense_sensitivity
                            import dense_sensitivity_trial
                            import dense_session_switch
                            import dense_shared
                            import dense_shield13_capture
                            import dense_shield13_fit
                            import dense_shield13_trial
                            import dense_signal
                            import dense_source_apply
                            import dense_source_isolated
                            import dense_source_pack
                            import dense_source_pick
                            import dense_source_swap
                            import dense_source_tap
                            import dense_source_trial
                            import dense_split_broad
                            import dense_split_trial
                            import dense_stage
                            import dense_start
                            import dense_start_repeat
                            import dense_start_scan
                            import dense_start_trial
                            import dense_start_write
                            import dense_static_reason
                            import dense_station_forecast
                            import dense_station_trial
                            import dense_stream_blend_trial
                            import dense_stream_entry
                            import dense_stream_fold_trial
                            import dense_stream_path_report
                            import dense_stream_projection
                            import dense_stream_readout
                            import dense_stream_reconstruct
                            import dense_stream_transfer
                            import dense_stream_trial
                            import dense_sufficiency_fit
                            import dense_super
                            import dense_super_fit
                            import dense_super_tools
                            import dense_survivor_capture
                            import dense_survivor_fit
                            import dense_survivor_trial
                            import dense_switch
                            import dense_switch_drift
                            import dense_switch_exchange
                            import dense_switch_fit
                            import dense_switch_pair
                            import dense_switch_pair_trial
                            import dense_switch_product
                            import dense_switch_quiet
                            import dense_switch_quiet_trial
                            import dense_switch_reason
                            import dense_switch_reason_controls
                            import dense_switch_repeat
                            import dense_switch_repeat_trace
                            import dense_switch_replay
                            import dense_switch_steps
                            import dense_switch_steps_trial
                            import dense_switch_teacher
                            import dense_switch_trace
                            import dense_switch_trial
                            import dense_system
                            import dense_system_check
                            import dense_system_probe
                            import dense_system_trial
                            import dense_thought_free
                            import dense_thought_target
                            import dense_thought_trial
                            import dense_three_absorb_trial as deeper_cuts
                            import dense_three_action_cross as action_cross
                            import dense_three_action_exit_replay as action_exits
                            import dense_three_action_exit_serve as action_mentors
                            import dense_three_action_exit_teacher as exit_teacher
                            import dense_three_action_fields as action_fields
                            import dense_three_action_port as action_port
                            import dense_three_action_prefix_trial as action_depth
                            import dense_three_action_repeat as action_repetition
                            import dense_three_action_teacher as action_teacher
                            import dense_three_action_trial as action_trial
                            import dense_three_address_layout as address_layout
                            import dense_three_address_tools as address_evidence
                            import dense_three_address_trace as address_trace
                            import dense_three_address_trial as address_trial
                            import dense_three_after_catalog as after_catalog
                            import dense_three_alphabet_trial as alphabet
                            import dense_three_answer_layout as answer_layout
                            import dense_three_answer_steps as answer_steps
                            import dense_three_axis_trial as selector_axis
                            import dense_three_balance_trial as balance_trial
                            import dense_three_binding_external as binding_external
                            import dense_three_binding_fit as binding_fit
                            import dense_three_binding_trace as binding_trace
                            import dense_three_binding_trial as binding_trial
                            import dense_three_blend_capture as single_calibration
                            import dense_three_blind_source as blind_source
                            import dense_three_blind_teacher as blind_reference
                            import dense_three_blind_trial as blind_trial
                            import dense_three_boundary as three_boundary
                            import dense_three_boundary_teacher as boundary_reference
                            import dense_three_boundary_trial as record_boundary
                            import dense_three_branch_swap as branch_swap
                            import dense_three_bridge as three_bridge
                            import dense_three_bridge_tools as bridge_tools
                            import dense_three_budget_guard as thought_guard
                            import dense_three_budget_teacher as budget_teacher
                            import dense_three_budget_trial as reasoning_budget_trial
                            import dense_three_calendar_capture as calendar_capture
                            import dense_three_calendar_fit as calendar_fit
                            import dense_three_calendar_panel as calendar_panel
                            import dense_three_calendar_sessions as calendar_sessions
                            import dense_three_calendar_swap as calendar_swap
                            import dense_three_calendar_trial as calendar_trial
                            import dense_three_calendar_write as calendar_write
                            import dense_three_card_prefix as card_prefix
                            import dense_three_card_tools as card_actions
                            import dense_three_card_trial as card_surgery
                            import dense_three_command_capture as command_capture
                            import dense_three_command_probe as command_probe
                            import dense_three_command_trial as command_trial
                            import dense_three_compare_fit as compare_fit
                            import dense_three_compare_guard as compare_guard
                            import dense_three_compare_refit as compare_refit
                            import dense_three_compare_repeat as compare_repeat
                            import dense_three_compare_tools as compare_actions
                            import dense_three_compare_trace as compare_trace
                            import dense_three_compare_trial as compare_trial
                            import dense_three_component_trial as contributions
                            import dense_three_compose_trial as compose_trial
                            import dense_three_confirm as confirm_gate
                            import dense_three_contrast_capture as contrast_capture
                            import dense_three_contrast_reason as contrast_reason
                            import dense_three_contrast_teacher as contrast_teacher
                            import dense_three_contrast_trial as contrast_trial
                            import dense_three_coverage as three_coverage
                            import dense_three_crossed_thinking as crossed_thinking
                            import dense_three_crossed_trial as crossed_modes
                            import dense_three_cutoff_fit as cutoff_fit
                            import dense_three_cutoff_trial as cutoff_trial
                            import dense_three_delivery as three_delivery
                            import dense_three_depth_tools as depth_evidence
                            import dense_three_depth_trial as depth_three
                            import dense_three_detour_trial as routes_probe
                            import dense_three_device_serve as device_trials
                            import dense_three_digit_path as digit_path
                            import dense_three_digit_trial as digit_trials
                            import dense_three_direct_reference as short_reference
                            import dense_three_direction as direction_row
                            import dense_three_domain_capture as domain_capture
                            import dense_three_domain_fit as domain_fit
                            import dense_three_domain_panel as domain_panel
                            import dense_three_domain_trial as domain_trial
                            import dense_three_donor as premise_donor
                            import dense_three_donor_fit as premise_fit
                            import dense_three_donor_guard as premise_guard
                            import dense_three_donor_trial as premise_transfer
                            import dense_three_drift as drift_fit
                            import dense_three_drift_gate as drift_gate
                            import dense_three_drift_trace as drift_trace
                            import dense_three_drift_transfer as drift_transfer
                            import dense_three_drift_trial as drift_trial
                            import dense_three_early_rank as early_rank
                            import dense_three_early_trial as early_masks
                            import dense_three_evidence_axes as evidence_axes
                            import dense_three_evidence_depth as evidence_depth
                            import dense_three_evidence_means as evidence_means
                            import dense_three_evidence_runner as evidence_reader
                            import dense_three_evidence_trial as evidence_trial
                            import dense_three_evidence_worker as session_worker
                            import dense_three_exchange_offset as ffn_offset
                            import dense_three_exchange_repeat as ffn_repeat
                            import dense_three_exchange_source as ffn_source
                            import dense_three_exchange_trial as ffn_exchange
                            import dense_three_factorial_serve as arithmetic_trials
                            import dense_three_factorial_trial as factorial_trial
                            import dense_three_fifth_tools as fifth_actions
                            import dense_three_fifth_trial as fifth
                            import dense_three_finish_tools as stop_evidence
                            import dense_three_finish_trace as finish_trace
                            import dense_three_finish_transfer as finish_transfer
                            import dense_three_finish_trial as finish_trial
                            import dense_three_first_block as first_block
                            import dense_three_format_tools as format_tools
                            import dense_three_format_trial as format_trial
                            import dense_three_frozen_trial as frozen_transfer
                            import dense_three_gain as three_gain
                            import dense_three_gap_fit as late_fit
                            import dense_three_gap_fresh as late_fresh
                            import dense_three_gap_repair as late_repair
                            import dense_three_gap_states as delivery_states
                            import dense_three_gap_tools as delivery_tools
                            import dense_three_gap_transplant as late_transfer
                            import dense_three_gap_trial as delivery_gap
                            import dense_three_gate as three_gate
                            import dense_three_gate_capture as gate_capture
                            import dense_three_gate_replay as gate_replay
                            import dense_three_gate_trial as gate_trial
                            import dense_three_gqa as group_pack
                            import dense_three_gqa_trace as group_trace
                            import dense_three_gqa_trial as group_trial
                            import dense_three_group_repair as group_repair
                            import dense_three_identifier_wind as identifier
                            import dense_three_inequality_trial as rule_transfer
                            import dense_three_inventory as shelf_trial
                            import dense_three_key_fit as key_fit
                            import dense_three_key_lock as key_lock
                            import dense_three_key_stop as key_stop
                            import dense_three_key_stop_trial as key_repair
                            import dense_three_key_trace as key_trace
                            import dense_three_key_trial as key_trial
                            import dense_three_lexicon_alphabet as alphabet_trials
                            import dense_three_lexicon_export as local_actions
                            import dense_three_lexicon_serve as lexicon_trials
                            import dense_three_local_rule_trial as inequality
                            import dense_three_local_trial as local_skip
                            import dense_three_locator as locator
                            import dense_three_locator_capture as locator_capture
                            import dense_three_logic_trial as logic_delivery
                            import dense_three_margin_trial as margin_trials
                            import dense_three_mix as mixed_training
                            import dense_three_mix_fit as mixed_fit
                            import dense_three_mix_study as mixed_sign
                            import dense_three_mix_trial as mixed_generation
                            import dense_three_mobile_capture as mobile_capture
                            import dense_three_mobile_fit as mobile_fit
                            import dense_three_mobile_panel as mobile_panel
                            import dense_three_mobile_sort as mobile_sort
                            import dense_three_mobile_trial as mobile_trial
                            import dense_three_mobile_write as mobile_write
                            import dense_three_mode_cause as handoff
                            import dense_three_mode_trial as modes
                            import dense_three_month_test as month_panel
                            import dense_three_month_trial as month_trial
                            import dense_three_mux_trial as record_selector
                            import dense_three_name_effect as name_effect
                            import dense_three_name_teacher as name_teacher
                            import dense_three_narrow_trial as narrow_trials
                            import dense_three_negation_sort as polarity_sort
                            import dense_three_negation_teacher as polarity_teacher
                            import dense_three_negation_trial as polarity_trial
                            import dense_three_nuisance_trace as shelf_trace
                            import dense_three_nuisance_trial as distractor_trial
                            import dense_three_numeric_layout as span_layout
                            import dense_three_numeric_trial as span_test
                            import dense_three_observation_fit as observation_fit
                            import dense_three_observation_order as observation_order
                            import dense_three_observation_sessions as observation_sessions
                            import dense_three_observation_trial as observation_trial
                            import dense_three_offset_teacher as premise_reference
                            import dense_three_offset_trial as premise_offset
                            import dense_three_opening as three_opening
                            import dense_three_operand_trial as operand_trials
                            import dense_three_operand_wording as operand_frames
                            import dense_three_operation_time as operation_time
                            import dense_three_operator_context as unit_panel
                            import dense_three_operator_trial as depth_operator
                            import dense_three_order_distill as order_distill
                            import dense_three_order_teacher as order_teacher
                            import dense_three_pair_trial as coupled_rows
                            import dense_three_phase_trial as phase_trial
                            import dense_three_plane_capture as readout_capture
                            import dense_three_plane_trial as residual_repair
                            import dense_three_policy_common as common_actions
                            import dense_three_policy_controls as free_policy
                            import dense_three_policy_tiles as action_tiles
                            import dense_three_policy_trial as policy_trial
                            import dense_three_port_trial as ported
                            import dense_three_preference_trial as preference_trial
                            import dense_three_prefix_fit as selector_prefix_fit
                            import dense_three_prefix_lock as selector_prefix_lock
                            import dense_three_prefix_trace as prefix_trace
                            import dense_three_prefix_trial as selector_prefix
                            import dense_three_presence_fit as presence_fit
                            import dense_three_presence_probe as presence_probe
                            import dense_three_presence_trace as presence_trace
                            import dense_three_prompt_swap as prompt_swap
                            import dense_three_prompt_trial as prompt_history
                            import dense_three_readapt_capture as new_states
                            import dense_three_readapt_trial as new_readers
                            import dense_three_reallocate as reallocated
                            import dense_three_recast as recast
                            import dense_three_recast_capture as recast_capture
                            import dense_three_recast_trial as recast_trial
                            import dense_three_receipt_capture as receipt_capture
                            import dense_three_receipt_decision as receipt_decision
                            import dense_three_receipt_fit as receipt_fit
                            import dense_three_receipt_trial as receipt_trial
                            import dense_three_receipts_balance_trial as balance_receipts
                            import dense_three_receipts_channels as channel_receipts
                            import dense_three_receipts_disconnect as adapter_receipts
                            import dense_three_receipts_held as held_receipts
                            import dense_three_receipts_inspect as inspect_receipts
                            import dense_three_receipts_position_trial as order_receipts
                            import dense_three_receipts_query as query_receipts
                            import dense_three_receipts_replay as replay_receipts
                            import dense_three_receipts_retrieve as attention_receipts
                            import dense_three_receipts_source as original_receipts
                            import dense_three_receipts_step as step_receipts
                            import dense_three_receipts_supervised as token_receipts
                            import dense_three_receipts_swap as swap_receipts
                            import dense_three_receipts_trial as open_receipts
                            import dense_three_record_order as record_order
                            import dense_three_refold as refold
                            import dense_three_refold_trace as refold_trace
                            import dense_three_refold_trial as refold_trial
                            import dense_three_reinstate as block_tests
                            import dense_three_reinstate_repeat as block_repeat
                            import dense_three_relearn_trial as relearn
                            import dense_three_render as schema_trial
                            import dense_three_render_sessions as schema_sessions
                            import dense_three_repay as paid_repair
                            import dense_three_repeat_capture as repeat_scores
                            import dense_three_repeat_fit as repeat_fit
                            import dense_three_repeat_month as repeat_month
                            import dense_three_repeat_runner as repeat_reader
                            import dense_three_repeat_trial as repeat_trial
                            import dense_three_repetition as repeats_command
                            import dense_three_rephrase as new_training_views
                            import dense_three_rephrase_trial as joint_changes
                            import dense_three_replication as three_replication
                            import dense_three_request as request_rows
                            import dense_three_request_capture as request_capture
                            import dense_three_request_probe as request_probe
                            import dense_three_request_trace as request_trace
                            import dense_three_request_trial as request_trial
                            import dense_three_response_serve as response_trials
                            import dense_three_response_support_serve as available_actions
                            import dense_three_roles as record_roles
                            import dense_three_roles_data as record_calibration
                            import dense_three_route_tools as route_tools
                            import dense_three_route_trace as route_trace
                            import dense_three_route_trial as route_trial
                            import dense_three_select_trial as selector_trials
                            import dense_three_selection_trial as selection_trial
                            import dense_three_sketch_capture as sketch_states
                            import dense_three_sketch_trial as sketches
                            import dense_three_slope_fit as slope_training
                            import dense_three_space_audit as presence_split
                            import dense_three_span_audit as span_audit
                            import dense_three_span_fit as span_fit
                            import dense_three_span_teacher as span_teacher
                            import dense_three_span_trace as span_trace
                            import dense_three_span_transfer as span_transfer
                            import dense_three_span_trial as span_trial
                            import dense_three_stop as three_stop
                            import dense_three_stream_trial as streamed
                            import dense_three_subject_apply as subject_apply
                            import dense_three_subject_capture as subject_map
                            import dense_three_subject_fit as subject_fit
                            import dense_three_subject_generate as subject_generate
                            import dense_three_subject_local as subject_local
                            import dense_three_subject_month as subject_month
                            import dense_three_subject_pool as subject_pool
                            import dense_three_subject_runner as subject_run
                            import dense_three_subject_shift as subject_shift
                            import dense_three_subject_state as subject_state
                            import dense_three_subject_trial as subject_trial
                            import dense_three_subset as subset_plan
                            import dense_three_subset_export as subset_export
                            import dense_three_subset_panel as subset_panel
                            import dense_three_subset_route as subset_route
                            import dense_three_subset_sessions as subset_sessions
                            import dense_three_subset_trial as subset_trial
                            import dense_three_sum_cases as sum_inputs
                            import dense_three_sum_fit as removal_fit
                            import dense_three_sum_trial as removal_transfer
                            import dense_three_syntax_capture as phrasing_states
                            import dense_three_syntax_study as phrasing_probe
                            import dense_three_tail_export as tail_export
                            import dense_three_tail_states as tail_states
                            import dense_three_tail_trial as tail_trial
                            import dense_three_tangent_trial as tangent
                            import dense_three_teacher_changes as teacher_changes
                            import dense_three_terminal_access as terminal_access
                            import dense_three_time_trial as timed_operations
                            import dense_three_topic as topic_cases
                            import dense_three_topic_fit as topic_fit
                            import dense_three_topic_teacher as topic_teacher
                            import dense_three_topic_trace as topic_trace
                            import dense_three_topic_trial as topic_trial
                            import dense_three_transfer as generalization
                            import dense_three_translate as translate_fit
                            import dense_three_translate_tools as translate_tools
                            import dense_three_translate_trace as translate_trace
                            import dense_three_translate_trial as translate_trial
                            import dense_three_transport as transport_signals
                            import dense_three_trial as three_trial
                            import dense_three_twin_trial as twins
                            import dense_three_unit_bias as unit_bias
                            import dense_three_unit_capture as unit_capture
                            import dense_three_unit_fit as unit_fit
                            import dense_three_unit_reason as unit_reason
                            import dense_three_unit_trial as unit_trial
                            import dense_three_verdict_trace as decision_trace
                            import dense_three_verdict_trial as decision_trial
                            import dense_three_weather_replay as weather_replay
                            import dense_three_width as bridge_width
                            import dense_three_word_fit as word_fit
                            import dense_three_word_patch as word_patch
                            import dense_three_word_replay as word_replay
                            import dense_three_word_trace as word_trace
                            import dense_three_word_trial as word_trial
                            import dense_three_wording_trial as wording
                            import dense_threshold
                            import dense_tile_calibrate
                            import dense_tile_check
                            import dense_tile_compose
                            import dense_tile_input
                            import dense_tile_lookup
                            import dense_tile_mixed
                            import dense_tile_pack
                            import dense_tile_response
                            import dense_tile_tail
                            import dense_tile_trace
                            import dense_tile_trial
                            import dense_token_choice
                            import dense_trial
                            import dense_turn
                            import dense_turn_broad
                            import dense_turn_capture
                            import dense_turn_fit
                            import dense_turn_trial
                            import dense_value_draw
                            import dense_value_lesson
                            import dense_value_order
                            import dense_value_probe
                            import dense_value_product
                            import dense_value_ranks
                            import dense_value_scope
                            import dense_value_score
                            import dense_value_sites
                            import dense_value_sixteen
                            import dense_value_tools
                            import dense_value_trial
                            import dense_value_write
                            import dense_verdict
                            import dense_verdict_basis
                            import dense_verdict_broad
                            import dense_whole
                            import dense_width_slot_trial
                            import dense_work_replay
                            import dense_write_trial
                            import season_trial

                            yield Work("intact-codes-inputs", dense_repack.FIT, ("./torch-run", "dense_repack.py", "prepare"), (dense_repack.SOURCE,))
                            yield Work("intact-codes-pack", dense_repack.DONE, ("./torch-run", "dense_repack.py", "pack"), (dense_repack.SOURCE,))
                            yield dense_repack.job()
                            yield Work("intact-codes-fit", dense_trial.edits.DONE, ("./torch-run", "dense_codes.py"), (dense_repack.TRACED, dense_repack.DONE))
                            yield Work("intact-codes-held", dense_signal.DONE, ("./torch-run", "dense_signal.py"), (dense_trial.edits.DONE,))
                            yield from rule_vote_bits_trial.early_jobs()
                            yield dense_map.job("fit")
                            yield dense_map.job("check")
                            yield from dense_select.early()
                            yield from dense_decision_files.early()
                            yield from dense_verdict.jobs()
                            yield from dense_bias.jobs()
                            yield from dense_stage.initial()
                            yield from dense_bias.compare()
                            yield from dense_blind.jobs()
                            yield from dense_stage.follow()
                            yield dense_prefix.job()
                            yield from dense_margin.jobs()
                            first_trials = tuple(dense_trial.early())
                            yield from (trial for trial in first_trials if trial.command[-1] != "year")
                            holdout_jobs = tuple(dense_holdout.jobs())
                            yield from holdout_jobs[:2]
                            yield from dense_flow.initial()
                            yield from holdout_jobs[2:3]
                            yield from dense_deduction.jobs()
                            yield from holdout_jobs[3:4]
                            yield from dense_output_trial.jobs("tools")
                            yield from dense_output_path.jobs()
                            yield from holdout_jobs[4:5]
                            yield dense_atoms.job()
                            yield from holdout_jobs[5:6]
                            yield from dense_atoms_trial.jobs()
                            yield from holdout_jobs[6:]
                            yield from dense_count.jobs()
                            yield dense_count_fit.job()
                            yield from dense_count_trial.jobs("counts")
                            yield from dense_count_trial.jobs("puzzles")
                            yield from dense_count_tools.jobs("tools")
                            yield from dense_alias_direct.jobs()
                            yield dense_five.job()
                            yield dense_five_fit.job()
                            yield from dense_alias_trial.jobs()
                            yield from dense_narrow_trial.jobs()
                            yield from dense_five_trial.jobs()
                            yield dense_five_report.probe_job()
                            whole_jobs = tuple(dense_whole.jobs())
                            yield from whole_jobs[:1]
                            yield dense_bridge.job()
                            yield from whole_jobs[4:5]
                            yield from dense_bridge_trial.jobs()
                            yield from whole_jobs[5:6]
                            yield dense_alias_retry.job()
                            yield from dense_cross_map.jobs()
                            yield from dense_cross_trial.jobs()
                            yield from dense_cross_order.jobs()
                            yield from dense_option_replay.jobs()
                            yield from dense_preference.jobs()
                            yield from dense_cross_tools.jobs()
                            yield dense_super.job()
                            yield from dense_super_fit.jobs()
                            yield from dense_super_tools.jobs()
                            yield dense_interior.job()
                            yield from dense_interior_fit.jobs()
                            yield from dense_interior_direct.jobs()
                            yield from dense_interior_tools.jobs()
                            yield from dense_component.jobs()
                            yield from dense_live_guard.jobs()
                            yield from dense_live_trial.jobs()
                            yield from dense_predict_trial.jobs()
                            yield dense_predict_check.job()
                            yield dense_predict_pool.job()
                            yield dense_thought_target.job()
                            yield from dense_thought_trial.jobs()
                            yield from whole_jobs[1:4]
                            yield from whole_jobs[6:]
                            matched = tuple(dense_thought_free.jobs())
                            separate = tuple(dense_cross_direct.jobs())
                            # Get both unedited widths on each panel before edited generation.
                            yield from matched[:2]
                            yield dense_resident_capture.job()
                            yield dense_reply_audit.job(dense_thought_free.SMALL)
                            resident_trials = tuple(dense_resident_trial.jobs())
                            stop = 1 + len(dense_resident_trial.f.ORDER)
                            yield from resident_trials[:stop]
                            answer_conditions = tuple(dense_answer_boundary.jobs())
                            yield from answer_conditions[:2]
                            yield from matched[2:3]
                            yield from resident_trials[stop:]
                            yield from dense_family_trial.jobs()
                            yield from dense_additive_trial.jobs()
                            yield dense_recover_capture.job()
                            yield dense_recover_hidden.job()
                            yield dense_recover_pack.job()
                            yield from dense_recover_trial.jobs("residual")
                            yield from dense_recover_trial.jobs("tools")
                            early_repairs = tuple(dense_recover_early.jobs())
                            yield from early_repairs[:5]
                            yield from dense_polarity_trial.jobs()
                            yield from dense_position_capture.jobs()
                            yield dense_position_fit.job()
                            yield from early_repairs[5:20]
                            position_probes = tuple(dense_position_native.jobs())
                            yield from position_probes[:2]
                            yield from early_repairs[20:]
                            yield from position_probes[2:]
                            yield dense_position_metrics.job("patch")
                            yield from dense_initial_capture.jobs()
                            yield dense_initial_fit.job()
                            yield from dense_position_trial.jobs("residual")
                            yield dense_position_metrics.job("refit")
                            yield from dense_survivor_capture.jobs()
                            yield dense_survivor_fit.job()
                            yield from dense_position_trial.jobs("tools")
                            yield from dense_position_trial.jobs("residual", first=True)
                            yield dense_initial_metrics.job()
                            route_probes = tuple(dense_route_native.jobs())
                            yield from route_probes[:2]
                            yield dense_route_fit.job()
                            yield from route_probes[2:5]
                            yield from dense_position_trial.jobs("tools", first=True)
                            yield from route_probes[5:]
                            yield dense_route_trial.score_job()
                            yield from dense_survivor_trial.jobs("residual")
                            yield dense_contrast.job()
                            yield from dense_survivor_trial.jobs("tools")
                            recalibrated = tuple(dense_route_trial.jobs("tools"))
                            first_layout = len(dense_route_trial.ORDER)
                            yield from recalibrated[:first_layout]
                            yield dense_shared.job()
                            shared_searches = tuple(dense_contrast_trial.transfer.jobs("tools"))
                            yield shared_searches[0]
                            second_cut = len(dense_contrast_trial.transfer.ORDER)
                            yield shared_searches[second_cut]
                            yield from recalibrated[first_layout:]
                            for pair in zip(shared_searches[1:second_cut], shared_searches[second_cut+1:], strict=True):
                                yield from pair
                            reasoning = tuple(dense_recover_trial.jobs("reason"))
                            yield reasoning[0]
                            year_trials = tuple(trial for trial in first_trials if trial.command[-1] == "year")
                            parent_end = dense_trial.ORDER.index(dense_repair_year.PARENT) + 1
                            yield from year_trials[:parent_end]
                            yield dense_rollback.job()
                            yield dense_isolated_trial.edit.job()
                            yield from dense_isolated_trial.jobs("tools")
                            yield dense_session_switch.job(dense_session_switch.p.BASE)
                            yield from dense_repair_year.jobs(shared=True)
                            yield dense_sensitivity.job()
                            signed = tuple(dense_sensitivity_trial.study.jobs("tools"))
                            baseline = tuple(dense_isolated_trial.jobs("reason"))
                            yield from signed[:3]
                            yield baseline[0]
                            yield from signed[3:6]
                            yield dense_scale_train.job(dense_scale_train.p.CONDITIONAL)
                            yield baseline[1]
                            yield dense_scale_train.job(dense_scale_train.p.LOCAL)
                            scale_tools = tuple(dense_scale_trial.jobs("tools"))
                            for layout, first in zip(dense_scale_train.CUTS, scale_tools[:2], strict=True):
                                yield dense_scale_export.job(layout)
                                yield first
                            yield from scale_tools[2:]
                            scale_reason = tuple(dense_scale_trial.jobs("reason"))
                            for first, layout in zip(scale_reason[:2], dense_scale_train.CUTS, strict=True):
                                yield first
                                yield dense_reversal_scale.job(layout)
                            reversal_tools = tuple(dense_reversal_trial.study.jobs("tools"))
                            yield from reversal_tools[:2]
                            yield dense_cue_map.job()
                            yield from reversal_tools[2:]
                            yield dense_cue_cut.job()
                            cue_tools = tuple(dense_cue_trial.study.jobs("tools"))
                            yield cue_tools[0]
                            yield dense_cue_precision.job()
                            yield from cue_tools[1:]
                            yield from scale_reason[2:4]
                            yield dense_offset_map.job()
                            for layout in dense_scale_train.CUTS:
                                yield dense_offset_cut.job(layout)
                            offset_tools = tuple(dense_offset_trial.study.jobs("tools"))
                            cue_reason = tuple(dense_static_reason.sorts.jobs("reason"))
                            yield from offset_tools[:2]
                            yield dense_history_fit.job(dense_scale_train.p.CONDITIONAL)
                            yield from offset_tools[2:6]
                            history_tools = tuple(dense_history_trial.jobs("tools"))
                            yield history_tools[0]
                            year_swaps = tuple(dense_offset_year.jobs())
                            yield from year_swaps[:4]
                            yield dense_history_fit.job(dense_scale_train.p.LOCAL)
                            yield from history_tools[1:]
                            yield from dense_history_year.jobs()
                            threshold = {job.key: job for job in dense_threshold.jobs()}
                            yield threshold.pop("threshold-prepare")
                            yield season_trial.job("teacher-work")
                            yield dense_tile_pack.job()
                            yield dense_tile_check.job()
                            yield from dense_tile_trace.jobs()
                            yield from dense_tile_trial.jobs("tools")
                            yield from dense_tile_tail.jobs()
                            lookups = tuple(dense_tile_lookup.jobs())
                            yield from lookups[:2]
                            yield from dense_tile_input.jobs()
                            for layout in dense_tile_input.SMALL:
                                yield dense_tile_response.job(layout)
                            for name in ("teacher", "wider", "conditional-start", "local-start"):
                                yield threshold.pop("threshold-" + name)
                            yield from dense_tile_calibrate.jobs()
                            yield dense_tile_compose.job()
                            yield from dense_tile_mixed.jobs("trace")
                            for name in ("conditional-remove", "local-remove"):
                                yield threshold.pop("threshold-" + name)
                            yield from dense_tile_mixed.jobs("tools")
                            yield from lookups[2:]
                            tile_reason = tuple(dense_tile_trial.jobs("reason"))
                            mixed_reason = tuple(dense_tile_mixed.jobs("reason"))
                            yield from mixed_reason[:1]
                            for layout in dense_quiet_capture.LAYOUTS:
                                yield dense_quiet_fit.job(layout)
                            yield from dense_quiet_capture.jobs()
                            yield from dense_quiet_trial.study.jobs("tools")
                            quiet_reason = tuple(dense_quiet_trial.study.jobs("reason"))
                            yield from quiet_reason[:1]
                            yield from dense_finish_probe.jobs()
                            yield from dense_finish_edit.jobs()
                            finish_tools = tuple(dense_finish_trial.study.jobs("tools"))
                            finish_reason = tuple(dense_finish_trial.study.jobs("reason"))
                            yield from finish_tools[:3]
                            yield from quiet_reason[3:4]
                            finish_year = tuple(dense_finish_year.jobs())
                            # Close the wider single-layer comparison before the long
                            # compact reasoning runs, preserving every replay.
                            yield from finish_tools[3::3]
                            yield from finish_reason[:1]
                            yield from finish_year[:3]
                            yield from tile_reason[:1]
                            yield from dense_shield13_fit.jobs()
                            yield from dense_shield13_capture.jobs()
                            yield from dense_shield13_trial.probes()
                            shield_tools = tuple(dense_shield13_trial.study.jobs("tools"))
                            shield_reason = tuple(dense_shield13_trial.study.jobs("reason"))
                            yield from shield_tools[:3]
                            yield from shield_tools[3::3]
                            yield from shield_reason[:1]
                            yield dense_logic_time.job(dense_shield13_trial.a.WIDE)
                            order_check = tuple(dense_request_order.jobs())
                            matched_reasoning, later_reasoning = dense_reason_order.sequence()
                            for layout_index in range(2):
                                start = 2 * layout_index
                                yield from matched_reasoning[start:start + 2]
                                yield quiet_reason[1 + layout_index]
                                yield from order_check[2 * layout_index:2 * layout_index + 2]
                                if layout_index == 0:
                                    yield from dense_batch_path.jobs()
                                    yield from dense_parallel.jobs()
                                    yield from dense_fresh.jobs()
                                    yield from dense_system.jobs()
                                    yield from dense_system_probe.jobs()
                                    yield dense_system_check.job()
                                    validate_partial, fit_partial = dense_partial_fit.jobs()
                                    yield validate_partial
                                    yield from dense_value_probe.jobs()
                                    yield dense_value_score.job()
                                    yield dense_head_capture.job()
                                    yield dense_head_pack.job()
                                    yield from dense_head_probe.jobs()
                                    yield from dense_token_choice.jobs()
                                    yield dense_head_sum.job()
                                    yield from dense_head_first.jobs()
                                    yield dense_head_first_score.job()
                                    yield from dense_fresh_trial.jobs()
                                    yield from dense_partial.jobs()
                                    yield fit_partial
                                    yield dense_partial_probe.job()
                                    computations = list(dense_partial_trial.jobs())
                                    prefixes = list(dense_system_trial.jobs())
                                    factors = list(dense_head_factor.jobs())
                                    yield factors[0]
                                    yield from computations[:2]
                                    yield dense_partial_span.job()
                                    yield dense_partial_geometry.job()
                                    yield from computations[2:]
                                    attention_trials = list(dense_head_trial.jobs())
                                    yield from attention_trials[:3]
                                    breadth = list(dense_breadth.jobs())
                                    yield from breadth[:3]
                                    yield from dense_breadth_control.jobs()
                                    yield dense_opening.job()
                                    openings = list(dense_opening_trial.jobs())
                                    yield from openings[:3]
                                    yield from breadth[3:]
                                    yield from dense_fork.jobs()
                                    broad = list(dense_opening_broad.jobs())
                                    yield broad[0]
                                    yield from openings[3:]
                                    yield dense_finish_site.job()
                                    small_starts = list(dense_opening_small.jobs())
                                    yield from small_starts[:2]
                                    yield from dense_finish_site_trial.jobs()
                                    yield from dense_count_rule.jobs()
                                    yield dense_start_write.job()
                                    rule_trials = list(dense_count_rule_trial.jobs())
                                    rule_first = {"count-rule-dual", "count-rule-self"}
                                    yield from (w for w in rule_trials if w.key in rule_first)
                                    yield dense_turn.job()
                                    compact_rule = "count-rule-" + dense_count_rule_trial.LOCAL
                                    yield next(w for w in rule_trials if w.key == compact_rule)
                                    turns = list(dense_start_trial.jobs(dense_turn))
                                    starts = list(dense_start_trial.jobs())
                                    yield turns[0]
                                    rule_openings = list(dense_opening_rule.jobs())
                                    rotated = [w for w in turns[1:] if w.key.endswith("-rotated")]
                                    yield from rotated
                                    confirmation = list(dense_five_rule.jobs())
                                    yield confirmation[0]
                                    full_actions = list(dense_turn_broad.jobs())
                                    yield from full_actions[:4]
                                    yield full_actions[4]
                                    parent_slots = list(dense_parent_slot.jobs())
                                    yield from parent_slots[:2]
                                    yield from reversed(rule_openings[:2])
                                    # Compare complete actions and games soon after the
                                    # opening transfers. Keep both matched controls queued.
                                    yield from parent_slots[2:7]
                                    # Freeze the compact correction and check its first
                                    # choices before running the longer answer controls.
                                    width_slots = list(dense_width_slot_trial.jobs())
                                    yield width_slots[0]
                                    yield dense_opening_scope.job()
                                    yield width_slots[1]
                                    yield dense_opening_cross.job()
                                    yield from (w for w in turns[1:4] if w not in rotated)
                                    work_replay = list(dense_work_replay.jobs())
                                    yield from work_replay[:2]
                                    yield dense_rule_deadline.job()
                                    # Locate and perturb the first count-sensitive choice.
                                    rule_forks = list(dense_rule_fork.jobs())
                                    yield from rule_forks[:4]
                                    yield from width_slots[4:6]
                                    yield width_slots[8]
                                    yield rule_forks[4]
                                    fork_widths = list(dense_fork_trial.jobs())
                                    yield from fork_widths[:9]
                                    # Compare the transferred wide file with the same
                                    # first token alone, then test all physical cuts.
                                    rule_controls = list(dense_rule_control.jobs())
                                    yield rule_controls[0]
                                    yield fork_widths[9]
                                    yield from dense_source_swap.jobs()
                                    yield from dense_source_pack.jobs()
                                    source_trials = list(dense_source_trial.jobs())
                                    yield from source_trials[:4]
                                    yield fork_widths[10]
                                    yield from dense_source_isolated.jobs()
                                    yield from dense_card_layers.jobs()
                                    yield dense_card_union.job()
                                    yield from dense_card_engine.jobs()
                                    yield dense_card_joint.job()
                                    yield fork_widths[11]
                                    alternate_year = list(dense_card_engine.transfers())
                                    yield alternate_year[0]
                                    boundary = list(dense_boundary_trial.jobs())
                                    yield boundary[0]  # Validate single-token changes.
                                    yield boundary[2]  # Pilot the wide reference.
                                    yield from dense_card_numbers.jobs()
                                    yield from dense_number_pack.jobs()
                                    numeric_actions = list(dense_number_actions.jobs())
                                    yield from numeric_actions[:3]
                                    yield from boundary[3:]
                                    yield from dense_number_history.jobs()
                                    axes = list(dense_operand_axis.jobs())
                                    yield from axes[:2]
                                    yield boundary[1]  # Teacher, both budgets in one load.
                                    axis_runs = list(dense_axis_trial.jobs())
                                    yield from axis_runs[:4]
                                    yield axes[2]
                                    game_pilot = list(dense_one_probe.jobs())
                                    yield from game_pilot[:2]
                                    yield axes[3]
                                    yield game_pilot[2]
                                    months = list(dense_month_map.jobs())
                                    yield from months[:2]
                                    yield from dense_deliberation_capture.jobs()
                                    yield from dense_deliberation_fit.jobs()
                                    yield months[2]
                                    verdict = dense_deliberation_trial
                                    comparisons = list(verdict.jobs(verdict.BOUND))
                                    month_trials = list(dense_month_trial.jobs())
                                    yield month_trials[0]
                                    yield from comparisons[:4]
                                    yield from month_trials[1:5]
                                    yield from comparisons[4:]
                                    yield from dense_verdict_basis.jobs()
                                    yield from dense_deliberation_tokens.jobs()
                                    basis_runs = list(dense_basis_trial.jobs(verdict.BOUND))
                                    yield from basis_runs[:4]
                                    yield from month_trials[5:]
                                    yield dense_budget_trace.job()
                                    yield dense_start_scan.job()
                                    yield from basis_runs[4:]
                                    yield dense_budget_gram.job()
                                    yield dense_budget_plan.job()
                                    yield dense_budget_pack.job()
                                    yield dense_copy_adapter.job()
                                    cost_trials = list(dense_budget_trial.jobs(verdict.BOUND))
                                    yield from cost_trials[:4]
                                    yield dense_deliberation_teacher.job()
                                    transfer = list(verdict.jobs(verdict.TRANSFER))
                                    opening_trials = list(dense_budget_force.jobs())
                                    yield from opening_trials[:5]
                                    yield from dense_budget_intervene.jobs()
                                    yield dense_budget_outlier.job()
                                    yield from dense_paired_verdict.jobs()
                                    paired_tests = list(dense_paired_trial.jobs(verdict.BOUND))
                                    yield from paired_tests[:2]
                                    switch_trials = list(dense_probe_switch.jobs())
                                    yield from switch_trials[:2]
                                    yield from paired_tests[2:4]
                                    position_trials = list(dense_layer_two.jobs())
                                    yield from position_trials[:5]
                                    yield from paired_tests[4:8]
                                    yield from position_trials[5:]
                                    yield from paired_tests[8:]
                                    start_runs = list(dense_start.jobs())
                                    yield from start_runs[:5]
                                    yield from dense_origin.jobs()
                                    copy_evals = list(dense_copy_trial.jobs(verdict.BOUND))
                                    yield from start_runs[5:14]
                                    yield from copy_evals[:3]
                                    yield from start_runs[14:17]
                                    gate_decisions = list(dense_gate_decision.jobs())
                                    yield from gate_decisions[:10]
                                    scalar = list(dense_scalar.jobs())
                                    yield from scalar[:5]
                                    yield from start_runs[17:]
                                    yield from scalar[5:9]
                                    yield from cost_trials[4:]
                                    other_layers = list(dense_start_repeat.jobs())
                                    action_traces = list(dense_action_capture.jobs())
                                    yield from other_layers[:5]
                                    yield from action_traces[:1]
                                    yield from other_layers[5:7]
                                    yield from action_traces[1:2]
                                    action_fit = list(dense_action_fit.jobs())
                                    action_runs = list(dense_action_trial.jobs(verdict.BOUND))
                                    budget_transfer = list(dense_budget_trial.jobs(verdict.TRANSFER))
                                    action_transfer = list(dense_action_trial.jobs(verdict.TRANSFER))
                                    yield from action_fit[:2]
                                    split_fit = list(dense_action_split.jobs())
                                    split_runs = list(dense_split_trial.jobs(verdict.BOUND))
                                    yield from split_fit[:2]
                                    for i in (0, 5, 15, 10, 20, 25):
                                        yield from action_runs[i:i+2]
                                        if i == 20:
                                            yield split_runs[1]
                                            yield split_runs[0]
                                    for i in (5, 10, 15, 20):
                                        yield split_runs[i+1]
                                    yield action_traces[2]
                                    yield action_fit[2]
                                    yield action_runs[2]
                                    yield action_runs[7]
                                    yield budget_transfer[0]
                                    parent_actions = list(dense_action_parent.jobs())
                                    yield from parent_actions[:3]
                                    yield budget_transfer[5]
                                    yield action_transfer[0]
                                    place = list(dense_place_trial.jobs())
                                    yield from place[:1]
                                    yield from dense_request_fit.jobs()
                                    yield from place[1:7]
                                    req_checks = list(dense_request_trial.jobs(verdict.BOUND))
                                    req_tools = list(dense_request_trial.jobs(verdict.TRANSFER))
                                    yield req_checks[0]
                                    yield req_tools[0]
                                    yield from parent_actions[3:8]
                                    yield place[7]
                                    yield place[8]
                                    yield parent_actions[8]
                                    yield from dense_turn_capture.jobs()
                                    yield from dense_turn_fit.jobs()
                                    turn_checks = list(dense_turn_trial.jobs(verdict.BOUND))
                                    moves = list(dense_turn_trial.jobs(verdict.TRANSFER))
                                    yield turn_checks[0]
                                    yield moves[0]
                                    yield from turn_checks[1:]
                                    reallocation = list(dense_rebalance.jobs())
                                    yield from reallocation[:3]
                                    rebalance_runs = dense_rebalance_trial
                                    yield rebalance_runs.exports.job(23)
                                    at_23 = list(rebalance_runs.jobs(23, verdict.BOUND))
                                    yield at_23[0]
                                    yield at_23[2]
                                    yield at_23[1]
                                    yield at_23[3]
                                    mask_transfer = list(rebalance_runs.jobs(23, verdict.TRANSFER))
                                    yield mask_transfer[0]
                                    taught = dense_rebalance_teach
                                    new_23 = {phase: list(taught.jobs(23, phase)) for phase in taught.METHODS}
                                    new_16 = {phase: list(taught.jobs(16, phase)) for phase in taught.METHODS}
                                    yield new_23[taught.CAPTURE][0]
                                    yield new_23[taught.FIT][0]
                                    for index in (3, 0, 12):
                                        yield new_23[verdict.BOUND][index]
                                    yield from req_checks[1:]
                                    yield new_23[verdict.TRANSFER][0]
                                    yield from reallocation[3:]
                                    final_context = list(dense_finish_context.jobs())
                                    yield final_context[0]
                                    yield final_context[1]
                                    yield final_context[3]
                                    yield rebalance_runs.exports.job(16)
                                    yield from rebalance_runs.jobs(16, verdict.BOUND)
                                    yield final_context[2]
                                    yield final_context[4]
                                    yield from new_16[taught.CAPTURE]
                                    yield from new_16[taught.FIT]
                                    clutter_caps = list(dense_clutter_capture.jobs())
                                    clutter_fits = list(dense_clutter_fit.jobs())
                                    yield from clutter_caps[:2]
                                    yield clutter_fits[0]
                                    yield clutter_caps[2]
                                    yield clutter_fits[1]
                                    cl_test = list(dense_clutter_control.jobs(verdict.BOUND))
                                    cl_use = list(dense_clutter_control.jobs(verdict.TRANSFER))
                                    yield cl_test[0]
                                    yield cl_use[0]
                                    extra_contexts = list(dense_clutter_check.jobs())
                                    for j in (0, 1, 3):
                                        yield extra_contexts[j]
                                    yield clutter_caps[3]
                                    yield cl_test[1]
                                    yield extra_contexts[2]
                                    yield extra_contexts[4]
                                    yield cl_use[1]
                                    yield cl_test[2]
                                    yield cl_test[6]
                                    yield extra_contexts[5]
                                    yield extra_contexts[9]
                                    yield from new_16[verdict.BOUND][:3]
                                    yield cl_use[2]
                                    yield cl_use[6]
                                    yield mask_transfer[2]
                                    yield cl_test[7]
                                    yield from dense_digit_fit.jobs()
                                    guarded = dense_digit_trial
                                    digit_checks = list(guarded.jobs(verdict.BOUND))
                                    digit_new = list(guarded.heldout())
                                    yield from digit_checks[:4]
                                    yield digit_new[0]
                                    yield digit_new[1]
                                    yield from digit_checks[4:]
                                    yield cl_test[4]
                                    yield cl_test[8]
                                    yield extra_contexts[7]
                                    yield extra_contexts[11]
                                    play_23 = list(rebalance_runs.jobs(23, rebalance_runs.PLAY))
                                    play_16 = list(rebalance_runs.jobs(16, rebalance_runs.PLAY))
                                    yield play_23[0]
                                    response = dense_response_trial
                                    yield from response.fit.jobs()
                                    answer_response = list(response.jobs(verdict.BOUND))
                                    paired_response = list(response.heldout())
                                    yield from answer_response[:2]
                                    yield from paired_response[:2]
                                    yield from answer_response[2:4]
                                    yield from paired_response[2:4]
                                    parcels = list(dense_parcel_check.jobs())
                                    yield from parcels[:5]
                                    yield dense_response_reference.job()
                                    yield parcels[15]
                                    yield new_23[taught.PLAY][0]
                                    yield from dense_pair_sweep.jobs()
                                    inheritance = list(dense_inherit_trial.sequence())
                                    yield from inheritance[:8]
                                    regional = list(dense_region_sweep.jobs())
                                    yield regional[0]
                                    selectors = list(dense_selector_probe.jobs())
                                    yield from selectors[:8]
                                    yield from inheritance[8:11]
                                    yield selectors[8]
                                    station_runs = list(dense_station_trial.sequence())
                                    yield selectors[9]
                                    yield from station_runs[:4]
                                    yield from dense_station_forecast.jobs()
                                    yield selectors[10]
                                    yield from station_runs[4:6]
                                    yield from station_runs[6:10]
                                    yield regional[3]
                                    battery_runs = list(dense_battery_trial.jobs())
                                    yield from battery_runs[:8]
                                    output_cues = list(dense_battery_cue.jobs())
                                    yield from output_cues[:4]
                                    yield from inheritance[11:14]
                                    yield from regional[1:3]
                                    yield from output_cues[4:8]
                                    preservation = list(dense_preserve_trial.sequence())
                                    yield from preservation[:4]
                                    yield from station_runs[34:36]
                                    yield from preservation[4:8]
                                    ready_runs = list(dense_ready_trial.sequence())
                                    yield from ready_runs[:2]
                                    yield from dense_ready_audit.jobs()
                                    yield from ready_runs[2:6]
                                    yield ready_runs[26]
                                    yield from preservation[8:12]
                                    donors = dense_polar_trial.training
                                    small_donor = list(dense_polar_trial.jobs(donors.SMALL))
                                    large_donor = list(dense_polar_trial.jobs(donors.LARGE))
                                    yield from small_donor[:6]
                                    yield from answer_response[4:6]
                                    yield from paired_response[4:6]
                                    yield from ready_runs[6:10]
                                    yield selectors[11]
                                    yield from large_donor[:6]
                                    operands = list(dense_operand_trial.jobs())
                                    yield from operands[:5]
                                    evidence_runs = list(dense_evidence_capture.jobs())
                                    yield from evidence_runs[:3]
                                    yield from dense_role_readout.jobs()
                                    yield from evidence_runs[3:]
                                    yield from dense_rotation_cases.jobs()
                                    yield from large_donor[26:28]
                                    rotation = list(dense_rotation_trial.sequence())
                                    yield from rotation[:4]
                                    yield from rotation[10:14]
                                    policy = list(dense_search_trial.sequence())
                                    yield from policy[:3]
                                    yield policy[26]
                                    yield from policy[3:5]
                                    yield policy[27]
                                    yield policy[5]
                                    yield from rotation[4:10]
                                    yield from dense_source_tap.jobs()
                                    yield dense_source_pick.job()
                                    query_tests = list(dense_source_apply.jobs())
                                    yield query_tests[0]
                                    yield from rotation[14:20]
                                    yield query_tests[1]
                                    yield from dense_native_source.jobs()
                                    yield from dense_citation_capture.jobs()
                                    yield from dense_cutoff_trial.jobs()
                                    yield from dense_cutoff_fresh.jobs()
                                    yield from dense_cutoff_direction.jobs()
                                    clamps = list(dense_cutoff_clamp.jobs())
                                    yield from clamps[:2]
                                    yield from rotation[21:23]
                                    yield from rotation[29:31]
                                    yield dense_branch_parts.job("original")
                                    yield dense_branch_audit.job("original")
                                    yield dense_curve_rank.job("original")
                                    yield rotation[37]
                                    yield dense_branch_parts.job("new")
                                    yield dense_branch_audit.job("new")
                                    yield dense_curve_rank.job("new")
                                    yield dense_curve_hold.job("original")
                                    yield rotation[38]
                                    yield dense_curve_hold.job("new")
                                    yield rotation[20]
                                    yield from dense_curve_trial.jobs()
                                    yield dense_curve_transfer.job()
                                    yield from dense_sufficiency_fit.jobs()
                                    yield from dense_game_signed.jobs()
                                    yield action_traces[3]
                                    yield action_fit[3]
                                    yield split_fit[3]
                                    yield from dense_memory_pair.jobs()
                                    yield from dense_curve_refit.jobs()
                                    yield from dense_memory_layout.jobs()
                                    yield from dense_value_lesson.jobs()
                                    yield from dense_value_write.jobs()
                                    yield from dense_value_trial.jobs()
                                    yield from dense_value_order.jobs()
                                    yield from dense_value_scope.jobs()
                                    yield from dense_value_product.jobs()
                                    yield from dense_value_tools.jobs()
                                    yield from dense_value_ranks.jobs()
                                    yield from dense_radial_audit.jobs()
                                    stream = tuple(dense_stream_trial.jobs())
                                    yield from (v for v in stream if v.command[-1] != "reason")
                                    yield from dense_stream_reconstruct.jobs()
                                    folds = tuple(dense_stream_fold_trial.jobs())
                                    yield from (v for v in folds if v.command[-1] != "reason")
                                    yield from dense_value_sixteen.jobs()
                                    yield from dense_stream_projection.jobs()
                                    yield from dense_stream_transfer.jobs()
                                    fresh_files = tuple(dense_value_draw.jobs())
                                    yield from fresh_files[:5]
                                    yield from dense_stream_path_report.jobs()
                                    yield from dense_stream_entry.jobs()
                                    yield from dense_stream_readout.jobs()
                                    yield from dense_date_policy.jobs()
                                    yield from dense_stream_blend_trial.joblist()
                                    new_comparison = tuple(dense_blend_draw.jobs())
                                    yield from new_comparison[:3]
                                    yield from dense_common_gain.jobs()
                                    yield dense_blend_teacher.bounded(new_comparison[3])
                                    yield from dense_context_trial.jobs()
                                    yield from dense_write_trial.jobs()
                                    yield from dense_count_cross_trial.prepare()
                                    yield from dense_count_cross_trial.jobs(dense_blend_draw.REPAIR)
                                    yield from dense_count_exchange.jobs(dense_blend_draw.REPAIR)
                                    yield from fresh_files[5:7]
                                    yield from new_comparison[4:5]
                                    yield from dense_count_cross_trial.jobs(dense_blend_draw.b.DRIFT)
                                    yield from dense_count_exchange.jobs(dense_blend_draw.b.DRIFT)
                                    structure_repair = tuple(dense_count_selectivity.jobs(dense_blend_draw.REPAIR))
                                    structure_drift = tuple(dense_count_selectivity.jobs(dense_blend_draw.b.DRIFT))
                                    yield from structure_repair[:3]
                                    yield from structure_drift[:2]
                                    bridges = tuple(dense_joint_trial.jobs())
                                    yield from bridges[:3]
                                    yield from new_comparison[5:7]
                                    yield from dense_joint_native.jobs()
                                    yield from bridges[3:9]
                                    sorted_trials = tuple(dense_joint_sorted_trial.jobs())
                                    yield from sorted_trials[:6]
                                    channel_probes = tuple(dense_channel_native.jobs())
                                    yield from bridges[9:10]
                                    yield from channel_probes[:2]
                                    yield from bridges[10:11]
                                    deadlines = tuple(dense_joint_deadline.jobs())
                                    yield from deadlines[:3]
                                    yield from channel_probes[2:]
                                    channel_trials = tuple(dense_channel_trial.jobs())
                                    yield from channel_trials[:4]
                                    yield from deadlines[3:5]
                                    memory_tests = tuple(dense_joint_memory.jobs())
                                    yield from memory_tests[:2]
                                    yield from sorted_trials[6:14]
                                    yield from memory_tests[3:4]
                                    prefix_tests = tuple(dense_joint_prefix.jobs())
                                    yield from prefix_tests[:2]
                                    yield from memory_tests[2:3]
                                    yield from prefix_tests[2:]
                                    yield from dense_opening_games.jobs()
                                    yield from dense_opening_play.jobs()
                                    yield dense_input_sort.job()
                                    yield dense_input_balance.job()
                                    yield dense_input_family.job()
                                    yield dense_input_site.job()
                                    single = tuple(dense_input_trial.jobs())
                                    boundaries = tuple(dense_route_boundary.jobs())
                                    yield from boundaries[:4]
                                    yield from single[:2]
                                    start_probes = tuple(dense_route_start_probe.jobs())
                                    yield from start_probes[:2]
                                    yield from boundaries[4:]
                                    yield from start_probes[2:]
                                    trace_paths = tuple(dense_route_path.jobs())
                                    yield from trace_paths[:2]
                                    compact = tuple(dense_joint_compact_trial.jobs())
                                    yield from compact[:3]
                                    yield from trace_paths[2:3]
                                    yield from compact[3:5]
                                    yield from dense_route_precision.jobs()
                                    runtime_trials = tuple(dense_route_runtime.jobs())
                                    yield from runtime_trials[:2]
                                    yield dense_route_graph.job(dense_route_graph.v.a.NARROW)
                                    yield from runtime_trials[2:]
                                    yield dense_route_graph.job(dense_route_graph.v.a.WIDE)
                                    autonomous = tuple(dense_route_autonomy.jobs())
                                    physical = tuple(dense_joint_budget_trial.jobs())
                                    yield from autonomous[:4]
                                    yield from dense_route_duplicate.jobs()
                                    yield from physical[:7]
                                    yield from dense_route_repeat_audit.jobs()
                                    exchanges = tuple(dense_route_exchange.jobs())
                                    yield from exchanges[:3]
                                    yield from autonomous[4:]
                                    yield from exchanges[3:]
                                    yield from dense_route_attention.jobs()
                                    yield from dense_recall_trace.jobs()
                                    yield from dense_recall_trial.jobs()
                                    yield from dense_compare_trace.jobs()
                                    yield dense_compare_fit.job()
                                    yield from dense_compare_trial.jobs()
                                    yield from physical[7:8]
                                    yield from bridges[11:13]
                                    compare_cuts = tuple(dense_compare_cuts.jobs())
                                    yield from compare_cuts[:19]
                                    yield from compact[5:6]
                                    yield dense_switch.job()
                                    yield from dense_switch_trial.jobs(dense_switch_trial.SHORT)
                                    yield dense_switch_pair.job()
                                    yield from dense_switch_pair_trial.jobs(dense_switch_trial.SHORT)
                                    yield from dense_switch_trace.jobs()
                                    yield dense_switch_drift.job()
                                    yield dense_switch_teacher.job()
                                    yield dense_switch_fit.job()
                                    yield dense_switch_product.job()
                                    yield from dense_switch_replay.jobs(dense_switch_replay.SHORT)
                                    yield from dense_switch_repeat.jobs("seal")
                                    yield from dense_switch_repeat.jobs(dense_switch_replay.SHORT)
                                    yield from dense_switch_pair_trial.jobs(dense_switch_replay.TOOLS)
                                    yield from dense_switch_replay.jobs(dense_switch_replay.TOOLS)
                                    yield from dense_switch_repeat_trace.jobs()
                                    yield dense_switch_quiet.job()
                                    for study in dense_switch_quiet_trial.MODES:
                                        yield from dense_switch_quiet_trial.jobs(study)
                                    yield from dense_switch_steps.jobs()
                                    for study in dense_switch_steps_trial.MODES:
                                        yield from dense_switch_steps_trial.jobs(study)
                                    yield from dense_switch_exchange.jobs()
                                    yield from compact[6:]
                                    yield dense_scale_fit.job()
                                    yield dense_scale_fit.job(True)
                                    yield dense_scale_pack.job()
                                    for suite in dense_scale_cut_trial.MODES:
                                        yield from dense_scale_cut_trial.jobs(suite)
                                    yield from dense_switch_reason.jobs()
                                    yield from dense_scale_tail.jobs()
                                    yield from dense_scale_bridge_capture.jobs()
                                    yield dense_scale_bridge_trial.job()
                                    yield from dense_scale_cut_trace.jobs()
                                    yield from dense_scale_location_trial.prepare()
                                    for suite in dense_scale_location_trial.MODES:
                                        yield from dense_scale_location_trial.jobs(suite)
                                    for suite in dense_scale_bridge_trial.MODES:
                                        yield from dense_scale_bridge_trial.jobs(suite)
                                    yield dense_scale_curve.job()
                                    yield dense_scale_band_trial.job()
                                    for suite in dense_scale_band_trial.MODES:
                                        yield from dense_scale_band_trial.jobs(suite)
                                    yield from dense_switch_repeat.jobs("teacher")
                                    yield dense_scale_reader.job()
                                    yield from dense_scale_reader_trace.jobs()
                                    yield dense_scale_reader_sites.job()
                                    yield dense_scale_recipient.job()
                                    for suite in dense_scale_recipient_trial.MODES:
                                        yield from dense_scale_recipient_trial.jobs(suite)
                                    yield from dense_scale_transfer.jobs("seal")
                                    yield from dense_scale_transfer.jobs(dense_scale_transfer.DIRECT)
                                    yield from dense_scale_stop.jobs()
                                    yield from dense_scale_after_trace.jobs()
                                    yield dense_scale_after_impact.job()
                                    yield dense_scale_after_fit.job()
                                    for suite in dense_scale_after_trial.MODES:
                                        yield from dense_scale_after_trial.jobs(suite)
                                    yield from dense_switch_reason_controls.jobs()
                                    yield from dense_scale_transfer.jobs(dense_scale_transfer.TEACHER)
                                    yield from dense_scale_offset_trace.jobs()
                                    yield dense_scale_offset_fit.job()
                                    yield from dense_scale_transfer.jobs(dense_scale_transfer.LONG)
                                    yield from dense_scale_start.jobs()
                                    yield from dense_scale_entry.jobs()
                                    yield dense_scale_entry_fit.job()
                                    yield from dense_scale_entry_trial.jobs(dense_scale_entry_trial.replay.TAG)
                                    yield from dense_scale_entry_audit.jobs()
                                    yield from dense_scale_entry_trial.jobs(dense_scale_transfer.LONG)
                                    yield dense_scale_entry_next.job()
                                    for suite in dense_scale_offset_trial.MODES:
                                        yield from dense_scale_offset_trial.jobs(suite)
                                    yield dense_scale_offset_held.job()
                                    for item in dense_scale_entry_confirm.jobs():
                                        yield item
                                        if item.key == "entry-confirm-120B":
                                            yield path_trial.d.tr.job()
                                            yield path_trial.d.job()
                                    yield from path_trial.jobs(path_trial.TAG)
                                    yield split_reader.balance.job()
                                    yield from split_reader.jobs(path_trial.TAG)
                                    yield from path_controls.jobs("path")
                                    yield from path_trial.jobs(path_trial.TOOLS)
                                    yield from path_controls.jobs("split-reader")
                                    yield from split_reader.jobs(path_trial.TOOLS)
                                    yield from path_trial.jobs(path_trial.CHECK)
                                    yield from small_groups.prepare()
                                    yield from small_groups.jobs(small_groups.TAG)
                                    yield from group_order.order.prepare()
                                    yield from group_order.jobs(small_groups.TAG)
                                    for suite in (small_groups.FIRST, small_groups.SECOND, small_groups.TOOLS):
                                        yield from small_groups.jobs(suite)
                                        yield from group_order.jobs(suite)
                                    yield from opening_test.jobs()
                                    yield from path_trial.jobs(dense_scale_transfer.LONG)
                                    yield from next_memory.prepare()
                                    for suite in next_memory.MODES[:-1]:
                                        yield from next_memory.jobs(suite)
                                    yield from memory_repeat.jobs(dense_scale_transfer.DIRECT)
                                    entry_comparisons = list(dense_scale_entry_broad.jobs())
                                    yield entry_comparisons[0]
                                    memory_comparisons = list(memory_broad.jobs())
                                    yield memory_comparisons[0]
                                    yield six_swaps.d.export_job()
                                    yield from six_swaps.jobs(six_swaps.TAG)
                                    yield from six_swaps.jobs(six_swaps.OTHER)
                                    feedback_tests = list(feedback_play.jobs())
                                    yield feedback_tests[0]
                                    combinations_six = list(factorial_six.jobs())
                                    yield from combinations_six[:2]
                                    yield feedback_tests[1]
                                    yield from split_reader.jobs(dense_scale_transfer.LONG)
                                    yield from minimax.d.prepare()
                                    for suite in minimax.MODES:
                                        yield from minimax.jobs(suite)
                                    yield from factor_states.jobs()
                                    yield factor_analysis.job()
                                    yield from feedback_tests[2:]
                                    inputs_by_file = list(factor_features.jobs())
                                    yield inputs_by_file[0]
                                    interventions = list(factor_patch.jobs())
                                    yield interventions[0]
                                    factor_files = list(factor_trial.jobs())
                                    first_two = 2 * (len(factor_fit.ARMS) + 1)
                                    for i, features in enumerate(inputs_by_file[1:]):
                                        yield from interventions[1 + i * 2 : 3 + i * 2]
                                        yield features
                                        if i == 0:
                                            yield from factor_fit.jobs()
                                            yield from factor_files[:first_two]
                                            yield from specificity.jobs()
                                            yield from factor_null.jobs()
                                            yield from factor_files[first_two:]
                                            yield from context_inputs.jobs()
                                            yield from context_fit.jobs()
                                            yield from context_trial.jobs()
                                            yield from response_probe.jobs()
                                            yield from response_fit.jobs()
                                            position_tests = list(response_positions.jobs())
                                            yield from position_tests[:3]
                                            yield from response_trial.jobs()
                                            yield from carry_native.pack.jobs()
                                            yield from carry_native.jobs()
                                            yield carry_trial.evaluation.job()
                                            yield from splice_native.jobs()
                                            yield splice_trial.evaluation.job()
                                            yield from factor_fresh.jobs()
                                            yield from operator_capture.jobs()
                                            yield from work_swap.jobs()
                                            operator_checks = list(operator_trial.jobs())
                                            yield operator_checks[0]
                                            broad_checks = list(context_broad.jobs())
                                            yield broad_checks[0]
                                            yield from work_suffix.jobs()
                                            yield verdict_work.job()
                                            yield verdict_axes.n.job()
                                            yield verdict_axes.job()
                                            yield from verdict_probe.jobs()
                                            yield verdict_fit.job()
                                            yield from verdict_live.jobs()
                                            yield from verdict_trial.jobs()
                                            review_jobs = list(verdict_fresh.jobs())
                                            yield from review_jobs[:2]
                                            yield from verdict_tools.jobs()
                                            yield broad_checks[1]
                                            yield shelter_fit.job()
                                            yield review_jobs[2]
                                            yield source_swap.native.job()
                                            yield from shelter_trial.jobs()
                                            swaps = list(source_swap.jobs())
                                            yield from swaps[:2]
                                            yield from inherit_capture.jobs()
                                            yield from inherit_fit.jobs()
                                            yield inherit_anatomy.job()
                                            yield from shelter_tools.jobs()
                                            yield from source_card.jobs()
                                            yield from review_jobs[3:5]
                                            yield card_map.native.job()
                                            card_checks = list(card_map.jobs())
                                            yield from card_checks[:2]
                                            yield from swaps[2:4]
                                            yield from review_jobs[5:7]
                                            serving = list(serve_choice.jobs())
                                            yield from serving[:7]
                                            lookup_jobs = list(lookup_trace.jobs())
                                            lookup_trial = lookup_schedule(lookup_driver)
                                            yield from lookup_fit.jobs()
                                            yield from lookup_jobs[:5]
                                            yield from serving[7:8]
                                            yield from three_replication.jobs()
                                            yield from lookup_trial.jobs(lookup_trace.WIDE, lookup_trial.HELD)
                                            yield from lookup_jobs[5:]
                                            yield three_trial.w.job()
                                            yield from three_trial.jobs(three_trial.DIRECT)
                                            yield from three_boundary.jobs()
                                            yield from serving[8:10]
                                            yield from three_opening.jobs()
                                            yield from three_stop.jobs()
                                            yield three_gate.job()
                                            yield from lookup_trial.jobs(lookup_trace.SMALL, lookup_trial.HELD)
                                            yield from lookup_trial.jobs(lookup_trace.WIDE, lookup_trial.service.SERVED)
                                            yield from gate_trial.jobs(three_trial.DIRECT)
                                            yield from three_trial.jobs(three_trial.TOOLS)
                                            yield from three_delivery.jobs()
                                            yield from three_gain.jobs()
                                            yield from three_bridge.jobs(three_bridge.DEV)
                                            gate_checks = list(confirm_gate.jobs())
                                            yield from gate_checks[:3]
                                            yield from three_bridge.jobs(three_bridge.FRESH)
                                            yield from gate_checks[3:11]
                                            bridge_evidence = list(bridge_tools.jobs())
                                            yield from bridge_evidence[:2]
                                            yield gate_checks[11]
                                            yield from bridge_width.jobs()
                                            yield from bridge_evidence[2:]
                                            yield from three_coverage.jobs()
                                            shelves = list(shelf_trial.jobs())
                                            yield from shelves[:-1]
                                            yield shelf_trace.job()
                                            yield from depth_three.jobs()
                                            distractors = list(distractor_trial.jobs())
                                            yield from distractors[:-1]
                                            yield from finish_trace.jobs()
                                            yield finish_trial.f.job()
                                            yield from finish_trial.jobs("keep4")
                                            yield shelves[-1]
                                            yield from route_trace.jobs()
                                            yield from finish_trial.jobs("keep7")
                                            yield from format_trial.jobs(format_trial.SHORT)
                                            yield from route_trial.jobs("keep4")
                                            yield from balance_trial.jobs(balance_trial.SHORT)
                                            yield from digit_path.jobs()
                                            deletions = list(fifth.jobs(fifth.PANEL))
                                            yield from deletions[:4]
                                            yield from address_trace.jobs()
                                            yield from address_trial.jobs()
                                            yield from address_layout.jobs()
                                            yield from compare_trace.jobs()
                                            yield compare_fit.job()
                                            yield from compare_trial.jobs()
                                            yield from compare_guard.jobs()
                                            yield compare_refit.job()
                                            yield from compare_actions.jobs()
                                            yield span_audit.job()
                                            yield from span_trace.jobs()
                                            yield span_fit.job()
                                            yield from compare_repeat.jobs()
                                            yield from binding_trace.jobs()
                                            yield binding_fit.job()
                                            bindings = list(binding_trial.jobs())
                                            yield from bindings[:2]
                                            yield presence_trace.job()
                                            yield presence_fit.job()
                                            availability = list(presence_split.jobs("presence"))
                                            yield availability[0]
                                            yield from span_trial.jobs()
                                            yield from presence_probe.jobs()
                                            yield span_teacher.job()
                                            yield from depth_evidence.jobs()
                                            general_tests = list(generalization.jobs())
                                            yield from general_tests[:2]
                                            yield from group_trace.jobs()
                                            yield group_pack.job()
                                            yield from group_trial.jobs()
                                            yield from refold_trace.jobs()
                                            transplants = list(presence_split.jobs())
                                            yield from transplants[:5]
                                            yield from availability[1:3]
                                            yield refold.job()
                                            yield from refold_trial.jobs()
                                            yield from drift_gate.jobs()
                                            yield from drift_trace.jobs()
                                            yield drift_fit.job()
                                            yield from translate_trace.jobs()
                                            yield translate_fit.job()
                                            yield from translate_trial.jobs(translate_trial.DIRECT)
                                            yield from translate_tools.jobs()
                                            yield topic_cases.job()
                                            yield from topic_trace.jobs()
                                            yield topic_fit.job()
                                            yield from translate_trial.jobs(translate_trial.TRANSFER)
                                            yield from topic_trial.jobs(topic_trial.WIND)
                                            yield from identifier.jobs()
                                            yield from key_trace.jobs()
                                            yield key_fit.job()
                                            yield from key_trial.jobs(key_trial.TOOLS)
                                            yield from key_lock.jobs()
                                            yield topic_teacher.job()
                                            yield prefix_trace.job()
                                            yield selector_prefix_fit.job()
                                            yield from selector_prefix.jobs(selector_prefix.TOOLS)
                                            yield from selector_prefix_lock.jobs()
                                            yield short_reference.job()
                                            logic_jobs = list(logic_delivery.jobs())
                                            yield from logic_jobs[:2]
                                            yield selector_axis.fit.job()
                                            axis_tools = list(selector_axis.jobs(selector_axis.TOOLS))
                                            yield from axis_tools[:2]
                                            yield from logic_jobs[2:]
                                            yield from premise_offset.fit.trace.jobs()
                                            yield premise_offset.fit.job()
                                            yield from premise_offset.jobs(premise_offset.KNOWN)
                                            yield from axis_tools[2:]
                                            yield from premise_offset.jobs(premise_offset.NEW)
                                            yield premise_reference.job()
                                            yield record_boundary.cases.job()
                                            yield record_boundary.gain.job()
                                            yield record_boundary.runner.job()
                                            yield from selector_axis.jobs(selector_axis.LOCK)
                                            yield from premise_offset.jobs(premise_offset.TOOLS)
                                            yield from record_boundary.jobs(record_boundary.REPEAT)
                                            yield premise_donor.job()
                                            yield premise_guard.job()
                                            yield premise_fit.job()
                                            yield premise_transfer.fresh.job()
                                            yield from record_boundary.jobs(record_boundary.CROSS)
                                            yield boundary_reference.job()
                                            yield from record_calibration.jobs()
                                            yield record_selector.fit.job()
                                            yield from premise_transfer.jobs(premise_transfer.FRESH)
                                            yield premise_transfer.fresh.reference_job()
                                            yield word_trace.job()
                                            yield word_fit.job()
                                            yield word_trial.fresh.job()
                                            yield from record_selector.jobs(record_selector.CROSS)
                                            yield word_replay.job()
                                            yield tail_states.job()
                                            yield from record_boundary.jobs(record_boundary.TOOLS)
                                            yield from tail_trial.jobs()
                                            yield tail_export.fit.job()
                                            yield tail_export.fresh.job()
                                            yield from action_cross.jobs()
                                            yield from premise_transfer.jobs(premise_transfer.TOOLS)
                                            yield from tail_export.jobs(tail_export.CROSS)
                                            yield from action_fields.jobs()
                                            yield from request_trace.jobs()
                                            yield from tail_export.jobs(tail_export.NEW)
                                            yield tail_export.fresh.reference_job()
                                            yield request_trial.fit.job()
                                            yield from request_trial.jobs(request_trial.FRESH)
                                            yield from name_effect.jobs()
                                            yield name_teacher.job()
                                            yield preference_trial.fit.job()
                                            yield selection_trial.fit.job()
                                            yield preference_trial.fresh.job()
                                            yield from request_trial.jobs(request_trial.DIRECT)
                                            yield from weather_replay.jobs()
                                            yield phase_trial.fit.job()
                                            yield factorial_trial.data.job()
                                            yield from request_trial.jobs(request_trial.TOOLS)
                                            yield from terminal_access.jobs()
                                            yield compose_trial.fit.job()
                                            yield from preference_trial.jobs(preference_trial.NEW)
                                            yield preference_trial.fresh.reference_job()
                                            yield cutoff_fit.job()
                                            yield cutoff_trial.stock.job()
                                            yield from selection_trial.jobs(selection_trial.NEW)
                                            yield from gate_capture.jobs()
                                            yield budget_teacher.job(budget_teacher.LONG)
                                            yield reasoning_budget_trial.fit.job()
                                            yield from gate_replay.jobs()
                                            yield from transport_signals.jobs()
                                            sum_train, sum_states, sum_exam, sum_teacher = sum_inputs.jobs()
                                            yield sum_train
                                            yield sum_states
                                            yield removal_fit.job()
                                            yield sum_exam
                                            yield from cutoff_trial.jobs(cutoff_trial.STOCK)
                                            yield cutoff_trial.stock.reference_job()
                                            yield delivery_gap.cut.job()
                                            yield delivery_gap.runner.job()
                                            yield from delivery_gap.jobs(delivery_gap.PILOT)
                                            yield from delivery_states.jobs()
                                            yield late_fit.job()
                                            yield from late_repair.jobs(late_repair.PILOT)
                                            yield from late_fresh.jobs()
                                            yield from reasoning_budget_trial.jobs(reasoning_budget_trial.STOCK)
                                            yield modes.fit.job()
                                            yield from modes.jobs(modes.PANEL)
                                            yield budget_teacher.job(budget_teacher.EXAM)
                                            yield contributions.fit.job()
                                            yield from handoff.jobs()
                                            yield from crossed_modes.cases.jobs()
                                            yield local_skip.runner.job()
                                            yield local_skip.fit.job()
                                            crossed_tests = tuple(crossed_modes.jobs())
                                            local_tests = tuple(local_skip.jobs(local_skip.REPLAY))
                                            yield from crossed_tests[:3]
                                            yield from local_tests[:3]
                                            yield from crossed_tests[3:]
                                            yield from local_tests[3:]
                                            yield from sketch_states.jobs()
                                            yield sketches.runner.job()
                                            yield sketches.fit.job()
                                            yield group_repair.screen.job()
                                            yield group_repair.job()
                                            yield narrow_trials.fit.job()
                                            yield narrow_trials.runner.job()
                                            yield narrow_trials.pilot.job()
                                            yield from early_rank.states.jobs()
                                            yield early_rank.job()
                                            yield from early_masks.fit.jobs()
                                            yield replace(streamed.fit.job(), key="packed-width-export")
                                            yield from local_skip.jobs(local_skip.CROSS)
                                            yield crossed_thinking.job()
                                            yield from sketches.jobs(sketches.CROSS)
                                            yield from narrow_trials.jobs(narrow_trials.CROSS)
                                            budget_sessions = iter(reasoning_budget_trial.jobs(reasoning_budget_trial.TOOLS))
                                            # Run the matched tool control while the CPU finishes prompt statistics.
                                            yield next(budget_sessions)
                                            yield prompt_history.plan.stats.scan.job()
                                            yield prompt_history.plan.job()
                                            yield prompt_history.export_job()
                                            yield from prompt_history.jobs(prompt_history.CROSS)
                                            yield from relearn.fitted.cap.jobs()
                                            for learner in relearn.fitted.CUTS:
                                                yield relearn.fitted.job(learner)
                                                yield from relearn.jobs(relearn.CROSS, learner)
                                            yield from readout_capture.jobs()
                                            yield from residual_repair.runner.jobs()
                                            for learner in residual_repair.fitted.CUTS:
                                                yield residual_repair.fitted.job(learner)
                                            yield from twins.calibration()
                                            yield from tangent.calibration()
                                            yield from ported.calibration()
                                            yield from wording.data.jobs()
                                            yield from wording.trials()
                                            yield from tangent.jobs(tangent.trial.WORDS[0])
                                            yield from phrasing_states.jobs()
                                            yield from phrasing_probe.jobs()
                                            yield from new_training_views.jobs()
                                            yield from joint_changes.calibration()
                                            yield from tangent.jobs(tangent.trial.WORDS[1])
                                            yield from mixed_training.jobs()
                                            yield from mixed_fit.jobs()
                                            yield from mixed_sign.jobs()
                                            yield from margin_trials.controls.first.jobs()
                                            yield from margin_trials.controls.jobs()
                                            yield from slope_training.earlier.jobs()
                                            yield from slope_training.jobs()
                                            yield from selector_trials.native_jobs()
                                            yield from joint_changes.pairs()
                                            yield from selector_trials.words()
                                            compact_checks = list(deeper_cuts.jobs())
                                            yield from (j for j in compact_checks if not j.key.startswith("absorb-reword-"))
                                            yield from block_tests.jobs()
                                            yield block_repeat.job()
                                            yield from paid_repair.jobs()
                                            compact_states = list(new_states.jobs())
                                            yield compact_states[0]
                                            yield from new_readers.jobs(new_states.CUTS[0])
                                            yield alphabet.runner.job()
                                            yield from alphabet.jobs(new_states.CUTS[0])
                                            yield from session_worker.jobs(new_states.CUTS[0])
                                            yield single_calibration.job(new_states.CUTS[0])
                                            yield command_probe.build_job()
                                            yield command_probe.job(new_states.CUTS[0])
                                            yield command_capture.build_job()
                                            yield command_capture.job(new_states.CUTS[0])
                                            command_checks = list(command_trial.jobs(new_states.CUTS[0]))
                                            yield from (j for j in command_checks if not j.key.startswith("commands-guard-"))
                                            # Test the fixed selector on independent reasoning and tools before further language variants.
                                            for learner in relearn.fitted.CUTS:
                                                yield from relearn.jobs(relearn.REPLAY, learner)
                                            yield from selector_transfer(selector_trials, selector_trials.trial.REPLAY)
                                            yield compact_states[1]
                                            yield from new_readers.jobs(new_states.CUTS[1])
                                            yield from (j for j in command_checks if j.key.startswith("commands-guard-"))
                                            yield answer_steps.build_job()
                                            yield answer_steps.job(new_states.CUTS[0])
                                            yield answer_layout.build_job()
                                            layout_checks = list(answer_layout.jobs(new_states.CUTS[0]))
                                            yield from (j for j in layout_checks if not j.key.startswith("layout-guard-"))
                                            direction_checks = list(direction_row.jobs(new_states.CUTS[0]))
                                            yield from (j for j in direction_checks if not j.key.startswith("direction-guard-"))
                                            yield locator_capture.build_job()
                                            yield locator_capture.job(new_states.CUTS[0])
                                            locator_checks = list(locator.jobs(new_states.CUTS[0]))
                                            prefix_checks = list(card_prefix.jobs(new_states.CUTS[0]))
                                            yield from locator_checks[:2]
                                            yield from prefix_checks[:3]
                                            yield from (j for j in locator_checks[2:] if not j.key.startswith("locator-guard-"))
                                            yield request_capture.job(new_states.CUTS[0])
                                            yield request_probe.build_job()
                                            yield request_probe.job(new_states.CUTS[0])
                                            request_checks = list(request_rows.jobs(new_states.CUTS[0]))
                                            yield from (j for j in request_checks if not j.key.startswith("requests-guard-"))
                                            yield from recast_capture.jobs(new_states.CUTS[0])
                                            yield recast.fit_job(new_states.CUTS[0])
                                            yield domain_panel.job()
                                            yield domain_capture.job(new_states.CUTS[0])
                                            yield domain_fit.fit_job(new_states.CUTS[0])
                                            yield from (j for j in prefix_checks[3:] if not j.key.startswith("card-prefix-guard-"))
                                            yield from alphabet.jobs(new_states.CUTS[1])
                                            yield from session_worker.jobs(new_states.CUTS[1])
                                            transfer_checks = list(recast.jobs(new_states.CUTS[0]))
                                            yield from (j for j in transfer_checks if not j.key.startswith("recast-guard-"))
                                            yield domain_panel.teacher_job()
                                            yield record_order.job()
                                            yield record_order.capture_job(new_states.CUTS[0])
                                            yield from domain_trial.jobs(new_states.CUTS[0])
                                            yield order_teacher.job()
                                            order_checks = list(order_distill.jobs(new_states.CUTS[0]))
                                            change_checks = list(teacher_changes.jobs(new_states.CUTS[0]))
                                            yield order_checks[0]
                                            yield change_checks[0]
                                            yield operation_time.job()
                                            yield from order_checks[1:6]
                                            timing_checks = list(timed_operations.jobs(new_states.CUTS[0]))
                                            yield from timing_checks[:8]
                                            yield evidence_depth.build_job()
                                            yield evidence_depth.job(new_states.CUTS[0])
                                            yield evidence_axes.job(new_states.CUTS[0])
                                            yield from change_checks[1:6]
                                            yield evidence_reader.job()
                                            evidence_tests = list(evidence_trial.jobs(new_states.CUTS[0]))
                                            yield evidence_tests[0]
                                            mean_tests = list(evidence_means.jobs(new_states.CUTS[0]))
                                            yield mean_tests[0]
                                            yield from evidence_tests[1:10]
                                            yield from month_panel.jobs()
                                            yield repeat_reader.job()
                                            yield repeat_scores.job(new_states.CUTS[0])
                                            yield repeat_fit.job(new_states.CUTS[0])
                                            repeat_tests = list(repeat_trial.jobs(new_states.CUTS[0]))
                                            yield from repeat_tests[:2]
                                            yield from mean_tests[1:7]
                                            yield subject_run.job()
                                            yield subject_map.job(new_states.CUTS[0])
                                            yield subject_fit.job(new_states.CUTS[0])
                                            subject_tests = list(subject_trial.jobs(new_states.CUTS[0]))
                                            yield from subject_tests[:4]
                                            yield subject_shift.panel.job()
                                            yield from subject_shift.jobs(new_states.CUTS[0])
                                            yield subject_pool.job(new_states.CUTS[0])
                                            yield from month_trial.jobs(new_states.CUTS[0])
                                            yield subject_state.build()
                                            yield subject_state.job(new_states.CUTS[0])
                                            yield subject_local.job(new_states.CUTS[0])
                                            yield subject_apply.build()
                                            yield subject_apply.job(new_states.CUTS[0])
                                            yield from repeat_tests[2:7]
                                            yield from subject_tests[4:9]
                                            # Check autonomous searches before more supplied histories.
                                            missing_checks = list(domain_fit.jobs(new_states.CUTS[0]))
                                            yield from (j for j in missing_checks if not j.key.startswith("domain-guard-"))
                                            yield from timing_checks[8:15]
                                            yield decision_trace.build()
                                            yield decision_trace.job(new_states.CUTS[0])
                                            yield decision_trial.fit.build()
                                            yield decision_trial.fit.job(new_states.CUTS[0])
                                            decision_jobs = list(decision_trial.jobs(new_states.CUTS[0]))
                                            yield from decision_jobs[:7]
                                            yield from evidence_tests[10:19]
                                            yield span_test.fit.build()
                                            yield span_test.fit.fit.job(new_states.CUTS[0])
                                            yield span_test.fit.job(new_states.CUTS[0])
                                            span_checks = list(span_test.jobs(new_states.CUTS[0]))
                                            yield from span_checks[:5]
                                            yield inequality.fit.fit.job(new_states.CUTS[0])
                                            yield inequality.fit.build()
                                            yield inequality.fit.job(new_states.CUTS[0])
                                            rule_checks = list(inequality.jobs(new_states.CUTS[0]))
                                            yield from rule_checks[:3]
                                            yield from rule_transfer.data.jobs()
                                            transfer_replies = list(rule_transfer.jobs(new_states.CUTS[0]))
                                            yield from transfer_replies[:3]
                                            yield from repeat_tests[7:14]
                                            yield from span_checks[5:10]
                                            yield contrast_capture.panel.job()
                                            yield contrast_capture.build()
                                            yield contrast_capture.job(new_states.CUTS[0])
                                            yield contrast_teacher.job()
                                            yield contrast_trial.fit.build()
                                            yield contrast_trial.fit.fit.job(new_states.CUTS[0])
                                            yield contrast_trial.fit.job(new_states.CUTS[0])
                                            contrast_checks = list(contrast_trial.jobs(new_states.CUTS[0]))
                                            yield from contrast_checks[:7]
                                            yield contrast_reason.job()
                                            yield polarity_trial.data.job()
                                            yield replace(polarity_trial.fit.build(), key="polarity-rule-build")
                                            yield polarity_trial.fit.fit.job(new_states.CUTS[0])
                                            yield polarity_sort.job(new_states.CUTS[0])
                                            yield polarity_trial.fit.job(new_states.CUTS[0])
                                            polarity_checks = list(polarity_trial.jobs(new_states.CUTS[0]))
                                            yield from polarity_checks[:4]
                                            yield from rule_checks[3:7]
                                            yield frozen_transfer.fresh.job()
                                            paired_sizes = [
                                                job
                                                for pair in zip(
                                                    frozen_transfer.jobs(frozen_transfer.NEW, frozen_transfer.SOURCE),
                                                    frozen_transfer.jobs(frozen_transfer.NEW, frozen_transfer.SMALL),
                                                    strict=True,
                                                )
                                                for job in pair
                                            ]
                                            yield from paired_sizes[:2]
                                            yield from transfer_replies[3:]
                                            yield from polarity_checks[4:9]
                                            yield from paired_sizes[2:6]
                                            recut = list(frozen_transfer.jobs(frozen_transfer.OLD, frozen_transfer.SMALL))
                                            yield from recut[:3]
                                            yield depth_operator.fit.fit.s.job(new_states.CUTS[0])
                                            yield ffn_exchange.screen.job()
                                            yield from ffn_exchange.jobs(ffn_exchange.TASK)
                                            yield ffn_repeat.job()
                                            yield ffn_offset.job()
                                            intercept_tests = list(ffn_offset.jobs())
                                            yield from intercept_tests[:4]
                                            independent_search = list(ffn_exchange.jobs(ffn_exchange.TOOL))
                                            independent_logic = list(ffn_exchange.jobs(ffn_exchange.LOGIC[0]))
                                            yield independent_search[0]
                                            yield ffn_source.job(ffn_exchange.TOOL)
                                            yield independent_logic[0]
                                            yield ffn_source.job(ffn_exchange.LOGIC[0])
                                            yield independent_search[1]
                                            yield independent_logic[1]
                                            yield depth_operator.fit.fit.p.job(new_states.CUTS[0])
                                            yield depth_operator.fit.fit.job(new_states.CUTS[0])
                                            yield depth_operator.fit.build()
                                            yield depth_operator.fit.job(new_states.CUTS[0])
                                            operator_tests = list(depth_operator.jobs(new_states.CUTS[0]))
                                            yield from operator_tests[:7]
                                            yield from intercept_tests[4:]
                                            yield coupled_rows.w.job()
                                            paired_rows = list(coupled_rows.jobs(ffn_exchange.LOGIC[0]))
                                            paired_tools = list(coupled_rows.jobs(ffn_exchange.TOOL))
                                            yield from paired_rows[:3]
                                            yield from paired_tools[:3]
                                            yield from paired_rows[3:6]
                                            yield from paired_sizes[6:]
                                            yield from recut[3:]
                                            yield from paired_rows[6:]
                                            yield key_stop.build_job()
                                            yield key_stop.job(key_stop.SMALL)
                                            yield key_stop.job(key_stop.BIG)
                                            yield single_calibration.job(new_states.CUTS[1])
                                            yield command_probe.job(new_states.CUTS[1])
                                            yield command_capture.job(new_states.CUTS[1])
                                            yield request_capture.job(new_states.CUTS[1])
                                            yield key_repair.fit.job()
                                            yield from key_repair.jobs(key_repair.TOOLS)
                                            yield from independent_logic[2:]
                                            yield from paired_tools[3:]
                                            later_controls = []
                                            for test in ffn_exchange.LOGIC[1:]:
                                                original = list(ffn_exchange.jobs(test))
                                                treatments = list(coupled_rows.jobs(test))
                                                yield original[0]
                                                yield ffn_source.job(test)
                                                yield from treatments[:3]
                                                later_controls.extend(treatments[3:])
                                                later_controls.extend(original[1:])
                                            yield from after_catalog.jobs()
                                            yield from receipt_capture.jobs()
                                            yield receipt_fit.job()
                                            yield from key_repair.jobs(key_repair.LOGIC)
                                            yield from receipt_trial.jobs(receipt_trial.TOOLS)
                                            yield from receipt_decision.jobs()
                                            yield from receipt_trial.jobs(receipt_trial.LOGIC)
                                            yield unit_panel.job()
                                            yield from unit_capture.jobs()
                                            yield unit_fit.job()
                                            yield unit_trial.held_job()
                                            yield unit_bias.job()
                                            unit_search = list(unit_trial.jobs(unit_trial.TOOLS))
                                            yield from unit_search[:6]
                                            yield unit_reason.job()
                                            yield from mobile_capture.jobs()
                                            yield from mobile_write.jobs()
                                            yield mobile_fit.job()
                                            yield mobile_trial.held_job()
                                            yield mobile_sort.job()
                                            yield from unit_search[6:]
                                            mobile_direct, mobile_long = mobile_panel.jobs()
                                            yield mobile_direct
                                            yield observation_fit.job()
                                            yield observation_trial.job()
                                            move_month, request_direct, request_long = observation_order.jobs()
                                            yield move_month
                                            yield from calendar_write.jobs()
                                            yield from calendar_capture.jobs()
                                            yield calendar_fit.job()
                                            yield calendar_trial.job()
                                            yield from calendar_swap.jobs()
                                            yield subset_plan.job()
                                            yield subset_export.job()
                                            host_build, *subset_runs = subset_trial.jobs()
                                            yield host_build
                                            mobile_tools = list(mobile_trial.jobs(mobile_trial.TOOLS))
                                            yield from mobile_tools[:4]
                                            yield from unit_trial.jobs(unit_trial.LOGIC)
                                            yield mobile_long
                                            yield from (j for j in subset_runs if j.key.startswith("subset-gpu-"))
                                            yield from subset_route.jobs()
                                            yield from schema_trial.jobs()
                                            yield schema_sessions.build()
                                            challenge = list(blind_trial.jobs())
                                            yield from challenge[:11]
                                            yield blind_reference.job()
                                            yield blind_source.job()
                                            branch_controls = list(branch_swap.jobs())
                                            distilled_actions = list(policy_trial.jobs())
                                            yield from branch_controls[:4]
                                            yield from distilled_actions[:8]
                                            free_491, free_431, free_3b = free_policy.jobs()
                                            yield free_491
                                            yield from common_actions.jobs("intact")
                                            yield from branch_controls[4:7]
                                            yield from distilled_actions[8:-1]
                                            yield from action_tiles.jobs("intact")
                                            yield free_431
                                            yield from common_actions.jobs("joint64")
                                            yield from action_tiles.jobs("joint64")
                                            yield free_3b
                                            yield distilled_actions[-1]
                                            operand_jobs = list(operand_trials.jobs())
                                            yield from operand_jobs[:4]
                                            yield from action_depth.jobs()
                                            yield from action_port.jobs()
                                            yield from operand_jobs[4:]
                                            yield action_tiles.teacher_job()
                                            language_trials = list(open_receipts.jobs())
                                            yield from language_trials[:-2]
                                            supervised_trials = list(token_receipts.jobs())
                                            yield from supervised_trials[:-1]
                                            yield original_receipts.job()
                                            yield from adapter_receipts.jobs()
                                            replay_actions = list(action_repetition.jobs())
                                            yield from replay_actions[:-1]
                                            yield language_trials[-1]
                                            memory_trials = list(attention_receipts.jobs())
                                            yield from memory_trials[:-1]
                                            yield from held_receipts.jobs()
                                            query_trials = list(query_receipts.jobs())
                                            yield query_trials[0]
                                            yield swap_receipts.job()
                                            yield channel_receipts.job()
                                            yield from query_trials[1:-1]
                                            order_trials = list(order_receipts.jobs())
                                            yield from order_trials[:-2]
                                            yield replay_actions[-1]
                                            exits = list(action_exits.jobs())
                                            # The teacher needs the locked questions, not the CPU traces.
                                            yield exits[0]
                                            teacher_job = next(j for j in exits if j.key == "portable-exit-teacher")
                                            yield exit_teacher.shared(teacher_job)
                                            yield from (j for j in exits[1:] if j.key != "portable-exit-teacher")
                                            yield from action_mentors.jobs()
                                            response_order = list(response_trials.jobs())
                                            yield from (trial for trial in response_order if trial.key != "portable-exit-sort-teacher")
                                            yield from (trial for trial in response_order if trial.key == "portable-exit-sort-teacher")
                                            yield next(reasoning_budget.jobs(reasoning_budget.SMALL))
                                            yield reasoning_rank.job()
                                            precision_checks = list(reasoning_precision.jobs(reasoning_budget.DIRECT))
                                            yield from precision_checks[:2]
                                            yield reasoning_restore.job()
                                            yield projection_noise.job()
                                            yield bit_trade.job()
                                            yield native_format.job(reasoning_budget.SMALL)
                                            yield single_reasoning_edit.job()
                                            yield precision_components.job()
                                            yield repeat_reasoning_edit.job()
                                            yield from adaptive_precision.jobs()
                                            yield complete_reply_fit.job()
                                            yield separate_projections.job()
                                            yield response_change.job()
                                            yield matrix_effects.job()
                                            yield rounded_edit_inputs.job()
                                            yield from matrix_files.jobs()
                                            yield rounded_edit_pack.job()
                                            integer_edits = list(rounded_edit_eval.jobs())
                                            yield from integer_edits[:4]
                                            yield from deployed_activation_swap.jobs()
                                            yield deployed_swap_result.job()
                                            yield from runtime_training.jobs()
                                            yield from runtime_transfer.jobs()
                                            reconstructed = list(repeat_matrices.jobs())
                                            yield from reconstructed[:1]
                                            grouping_experiments = list(grouped_projections.jobs())
                                            yield from grouping_experiments[:len(grouped_projections.ARMS)]
                                            yield from reconstructed[1:4]
                                            yield deployed_choices.job()
                                            decision_trials = iter(decision_updates.jobs())
                                            yield next(decision_trials)
                                            for intervention in decision_swaps.jobs():
                                                for _ in decision_updates.TREATMENTS:
                                                    for _panel in decision_updates.e.test.PANELS:
                                                        yield next(decision_trials)
                                                yield intervention
                                                if intervention.key == "reasoning-choice-swap-consistent":
                                                    yield from decision_game.students()
                                                    yield from reversible_game.jobs()
                                                    corrections = list(rule_corrections.jobs())
                                                    signal_trials = list(new_signals.jobs())
                                                    yield from corrections[:4]
                                                    yield from signal_trials[:3]
                                                    yield from corrections[4:]
                                                    yield from signal_trials[3:-1]
                                                    yield from protected_examples.jobs()
                                                    yield binding_folds.job()
                                                    yield binding_gate.job()
                                            protection_trials = list(protection.jobs())
                                            gate_trials = list(binding_edit.jobs())
                                            replays = list(protected_replay.jobs())
                                            gate_replay = list(binding_replay.jobs())
                                            yield from gate_trials[:5]
                                            yield gate_replay[0]
                                            yield binding_wording.job()
                                            yield from gate_trials[5:9]
                                            yield gate_replay[1]
                                            conditional_trials = list(binding_switch.jobs())
                                            yield from conditional_trials[:5]
                                            yield binding_factors.job()
                                            yield from protection_trials[:5]
                                            yield from conditional_trials[5:9]
                                            yield from protection_trials[5:9]
                                            yield from replays[:2]
                                            yield decision_game.teacher()
                                            yield from gate_trials[9:]
                                            yield from conditional_trials[9:]
                                            yield from protection_trials[9:]
                                            yield from replays[2:]
                                            matched_games = list(binding_challenge.jobs())
                                            yield from (job for job in matched_games if job.command[-1] != "teacher")
                                            yield from binding_swap.jobs()
                                            budget_trials = list(game_budget.jobs())
                                            yield budget_trials[0]
                                            yield signal_trials[-1]
                                            yield from integer_edits[4:]
                                            yield from reconstructed[4:]
                                            yield from (job for job in matched_games if job.command[-1] == "teacher")
                                            yield from budget_trials[1:]
                                            yield from repeat_packed.jobs()
                                            yield from grouping_experiments[len(grouped_projections.ARMS):]
                                            yield from device_trials.jobs()
                                            yield live_reserve_policy.job()
                                            yield close_reasoning.job()
                                            yield from precision_checks[2:]
                                            available_runs = list(available_actions.jobs())
                                            yield from available_runs[:-1]
                                            yield from lexicon_trials.jobs()
                                            yield from alphabet_trials.jobs()
                                            for export_depth in local_actions.v.DEPTHS:
                                                yield Work(
                                                    f"portable-alphabet-package-{export_depth}",
                                                    local_actions.marker(export_depth),
                                                    ("flock", ".local/lexicon.lock", "python3", "-Bu", local_actions.SCRIPT.name, str(export_depth)),
                                                    (local_actions.v.marker(local_actions.v.CPU, export_depth, len(local_actions.v.ORDER)-1),),
                                                )
                                            yield next(reasoning_budget.jobs(reasoning_budget.MEDIUM))
                                            yield native_format.job(reasoning_budget.MEDIUM)
                                            yield from native_format.files()
                                            yield available_runs[-1]
                                            yield from arithmetic_trials.jobs()
                                            balance_trials = list(balance_receipts.jobs())
                                            yield from balance_trials[:-2]
                                            yield inspect_receipts.job()
                                            yield from replay_receipts.jobs()
                                            step_trials = list(step_receipts.jobs())
                                            yield from step_trials[:-1]
                                            yield language_trials[-2]
                                            yield supervised_trials[-1]
                                            yield memory_trials[-1]
                                            yield query_trials[-1]
                                            yield from order_trials[-2:]
                                            yield balance_trials[-2]
                                            yield step_trials[-1]
                                            yield balance_trials[-1]
                                            yield operand_trials.teacher_job()
                                            yield from operand_frames.jobs()
                                            yield from challenge[11:]
                                            yield from branch_controls[7:]
                                            yield request_direct
                                            close_direct, close_long = calendar_panel.jobs()
                                            yield close_direct
                                            third_direct, third_long = subset_panel.jobs()
                                            yield third_direct
                                            yield from mobile_tools[4:]
                                            yield from observation_sessions.jobs(observation_sessions.TOOLS)
                                            yield from calendar_sessions.jobs(calendar_sessions.TOOLS)
                                            yield from subset_sessions.jobs(subset_sessions.TOOLS)
                                            yield from mobile_trial.jobs(mobile_trial.LOGIC)
                                            yield from observation_sessions.jobs(observation_sessions.LOGIC)
                                            yield from calendar_sessions.jobs(calendar_sessions.LOGIC)
                                            yield from subset_sessions.jobs(subset_sessions.LOGIC)
                                            yield from schema_sessions.jobs(schema_sessions.TOOLS)
                                            yield from schema_sessions.jobs(schema_sessions.LOGIC)
                                            yield from (j for j in subset_runs if j.key.startswith("subset-cpu-"))
                                            yield request_long
                                            yield close_long
                                            yield third_long
                                            yield from later_controls
                                            yield from subject_tests[9:18]
                                            yield polarity_teacher.job()
                                            yield from independent_search[2:]
                                            yield from decision_jobs[7:14]
                                            yield from span_checks[10:20]
                                            yield from rule_checks[7:14]
                                            yield from contrast_checks[7:14]
                                            yield from polarity_checks[9:18]
                                            yield from operator_tests[7:14]
                                            yield frozen_transfer.fresh.teacher_job()
                                            for module in ffn_exchange.WRITES[1:]:
                                                yield from ffn_exchange.jobs(ffn_exchange.TASK, module)
                                            yield subject_generate.reference()
                                            field_jobs = list(subject_generate.jobs(new_states.CUTS[0]))
                                            yield from field_jobs[:14]
                                            yield from span_layout.jobs(new_states.CUTS[0])
                                            yield from repeat_month.jobs(new_states.CUTS[0])
                                            yield from subject_month.jobs(new_states.CUTS[0])
                                            yield from order_checks[6:11]
                                            yield from change_checks[6:11]
                                            yield from recast_trial.jobs(new_states.CUTS[0])
                                            yield from mean_tests[7:13]
                                            yield from (j for j in layout_checks if j.key.startswith("layout-guard-"))
                                            yield from (j for j in direction_checks if j.key.startswith("direction-guard-"))
                                            yield from (j for j in locator_checks if j.key.startswith("locator-guard-"))
                                            yield from (j for j in prefix_checks[3:] if j.key.startswith("card-prefix-guard-"))
                                            yield from (j for j in request_checks if j.key.startswith("requests-guard-"))
                                            yield from (j for j in transfer_checks if j.key.startswith("recast-guard-"))
                                            yield from (j for j in missing_checks if j.key.startswith("domain-guard-"))
                                            yield from order_checks[11:]
                                            yield from change_checks[11:]
                                            yield from timing_checks[15:]
                                            yield from evidence_tests[19:]
                                            yield from mean_tests[13:]
                                            yield from repeat_tests[14:]
                                            yield from subject_tests[18:]
                                            yield from decision_jobs[14:]
                                            yield from span_checks[20:]
                                            yield from rule_checks[14:]
                                            yield from contrast_checks[14:]
                                            yield from polarity_checks[18:]
                                            yield from operator_tests[14:]
                                            yield from field_jobs[14:]
                                            yield from command_trial.jobs(new_states.CUTS[1])
                                            yield answer_steps.job(new_states.CUTS[1])
                                            yield from answer_layout.jobs(new_states.CUTS[1])
                                            yield from direction_row.jobs(new_states.CUTS[1])
                                            yield request_probe.job(new_states.CUTS[1])
                                            yield from request_rows.jobs(new_states.CUTS[1])
                                            yield from recast_capture.jobs(new_states.CUTS[1])
                                            yield recast.fit_job(new_states.CUTS[1])
                                            yield domain_capture.job(new_states.CUTS[1])
                                            yield domain_fit.fit_job(new_states.CUTS[1])
                                            yield record_order.capture_job(new_states.CUTS[1])
                                            yield evidence_depth.job(new_states.CUTS[1])
                                            yield evidence_axes.job(new_states.CUTS[1])
                                            yield from recast.jobs(new_states.CUTS[1])
                                            yield from domain_trial.jobs(new_states.CUTS[1])
                                            yield from domain_fit.jobs(new_states.CUTS[1])
                                            yield from order_distill.jobs(new_states.CUTS[1])
                                            yield from teacher_changes.jobs(new_states.CUTS[1])
                                            yield from timed_operations.jobs(new_states.CUTS[1])
                                            yield from evidence_trial.jobs(new_states.CUTS[1])
                                            yield from evidence_means.jobs(new_states.CUTS[1])
                                            yield from month_trial.jobs(new_states.CUTS[1])
                                            yield repeat_scores.job(new_states.CUTS[1])
                                            yield repeat_fit.job(new_states.CUTS[1])
                                            yield subject_map.job(new_states.CUTS[1])
                                            yield subject_fit.job(new_states.CUTS[1])
                                            yield from subject_shift.jobs(new_states.CUTS[1])
                                            yield subject_pool.job(new_states.CUTS[1])
                                            yield subject_state.job(new_states.CUTS[1])
                                            yield subject_local.job(new_states.CUTS[1])
                                            yield subject_apply.job(new_states.CUTS[1])
                                            yield from repeat_trial.jobs(new_states.CUTS[1])
                                            yield from subject_trial.jobs(new_states.CUTS[1])
                                            yield decision_trace.job(new_states.CUTS[1])
                                            yield decision_trial.fit.job(new_states.CUTS[1])
                                            yield from decision_trial.jobs(new_states.CUTS[1])
                                            yield span_test.fit.fit.job(new_states.CUTS[1])
                                            yield span_test.fit.job(new_states.CUTS[1])
                                            yield from span_test.jobs(new_states.CUTS[1])
                                            yield inequality.fit.fit.job(new_states.CUTS[1])
                                            yield inequality.fit.job(new_states.CUTS[1])
                                            yield from inequality.jobs(new_states.CUTS[1])
                                            yield from rule_transfer.jobs(new_states.CUTS[1])
                                            yield contrast_capture.job(new_states.CUTS[1])
                                            yield contrast_trial.fit.fit.job(new_states.CUTS[1])
                                            yield contrast_trial.fit.job(new_states.CUTS[1])
                                            yield from contrast_trial.jobs(new_states.CUTS[1])
                                            yield polarity_trial.fit.fit.job(new_states.CUTS[1])
                                            yield polarity_sort.job(new_states.CUTS[1])
                                            yield polarity_trial.fit.job(new_states.CUTS[1])
                                            yield from polarity_trial.jobs(new_states.CUTS[1])
                                            yield depth_operator.fit.fit.s.job(new_states.CUTS[1])
                                            yield depth_operator.fit.fit.p.job(new_states.CUTS[1])
                                            yield depth_operator.fit.fit.job(new_states.CUTS[1])
                                            yield depth_operator.fit.job(new_states.CUTS[1])
                                            yield from depth_operator.jobs(new_states.CUTS[1])
                                            yield from span_layout.jobs(new_states.CUTS[1])
                                            yield from subject_generate.jobs(new_states.CUTS[1])
                                            yield from repeat_month.jobs(new_states.CUTS[1])
                                            yield from subject_month.jobs(new_states.CUTS[1])
                                            yield from recast_trial.jobs(new_states.CUTS[1])
                                            yield locator_capture.job(new_states.CUTS[1])
                                            yield from locator.jobs(new_states.CUTS[1])
                                            yield from card_prefix.jobs(new_states.CUTS[1])
                                            yield from (j for j in compact_checks if j.key.startswith("absorb-reword-"))
                                            yield from budget_sessions
                                            yield from delivery_tools.jobs()
                                            yield from late_repair.jobs(late_repair.TOOLS)
                                            yield from modes.jobs(modes.TOOLS)
                                            yield from local_skip.jobs(local_skip.TOOLS)
                                            for learner in relearn.fitted.CUTS:
                                                yield from relearn.jobs(relearn.TOOLS, learner)
                                            yield from selector_transfer(selector_trials, selector_trials.trial.TOOLS)
                                            yield from digit_trials.data.jobs()
                                            yield from digit_trials.jobs()
                                            yield from routes_probe.data.jobs()
                                            yield from routes_probe.trials()
                                            yield from joint_changes.external()
                                            yield from mixed_generation.exam.jobs()
                                            yield from mixed_generation.jobs()
                                            yield from selector_trials.jobs()
                                            yield from margin_trials.jobs()
                                            for learner in residual_repair.fitted.CUTS:
                                                yield from residual_repair.jobs(residual_repair.CROSS, learner)
                                            yield from twins.jobs(twins.WORDS[0])
                                            yield from twins.jobs(twins.WORDS[1])
                                            yield from ported.jobs(ported.trial.WORDS[0])
                                            yield from ported.jobs(ported.trial.WORDS[1])
                                            for learner in residual_repair.fitted.CUTS:
                                                yield from residual_repair.jobs(residual_repair.TOOLS, learner)
                                            yield from tangent.jobs(tangent.trial.TOOLS)
                                            yield from joint_changes.jobs(joint_changes.trial.TOOLS)
                                            yield from mixed_generation.transfer(mixed_generation.trial.TOOLS)
                                            yield from margin_trials.transfer(margin_trials.trial.TOOLS)
                                            yield from twins.jobs(twins.TOOLS)
                                            yield from ported.jobs(ported.trial.TOOLS)
                                            yield wording.long_job()
                                            yield routes_probe.long_job()
                                            yield from sketches.jobs(sketches.TOOLS)
                                            yield from narrow_trials.jobs(narrow_trials.TOOLS)
                                            yield from prompt_history.jobs(prompt_history.TOOLS)
                                            yield from early_masks.jobs(early_masks.CROSS)
                                            yield streamed.pilot.job()
                                            yield first_block.stop.job()
                                            yield first_block.job()
                                            yield reallocated.job()
                                            yield prompt_swap.job()
                                            yield from streamed.jobs(streamed.CROSS)
                                            yield from early_masks.jobs(early_masks.TOOLS)
                                            yield from streamed.jobs(streamed.TOOLS)
                                            yield from delivery_gap.jobs(delivery_gap.STOCK)
                                            yield from late_repair.jobs(late_repair.STOCK)
                                            yield from late_transfer.jobs()
                                            yield from contributions.jobs(contributions.REPLAY)
                                            yield from contributions.jobs(contributions.CROSS)
                                            yield from contributions.jobs(contributions.TOOLS)
                                            yield from sketches.jobs(sketches.REPLAY)
                                            yield from narrow_trials.jobs(narrow_trials.REPLAY)
                                            yield from prompt_history.jobs(prompt_history.REPLAY)
                                            for learner in residual_repair.fitted.CUTS:
                                                yield from residual_repair.jobs(residual_repair.REPLAY, learner)
                                            yield from tangent.jobs(tangent.trial.REPLAY)
                                            yield from joint_changes.jobs(joint_changes.trial.REPLAY)
                                            yield from mixed_generation.transfer(mixed_generation.trial.REPLAY)
                                            yield from margin_trials.transfer(margin_trials.trial.REPLAY)
                                            yield from twins.jobs(twins.REPLAY)
                                            yield from ported.jobs(ported.trial.REPLAY)
                                            yield from streamed.jobs(streamed.REPLAY)
                                            yield from removal_transfer.jobs(removal_transfer.KNOWN)
                                            yield from removal_transfer.jobs(removal_transfer.CHANGED)
                                            yield from removal_transfer.jobs(removal_transfer.STOCK)
                                            yield sum_teacher
                                            yield from thought_guard.jobs()
                                            yield from delivery_gap.jobs(delivery_gap.LOGIC)
                                            yield from late_repair.jobs(late_repair.LOGIC)
                                            yield from compose_trial.jobs(compose_trial.TOOLS)
                                            yield from phase_trial.jobs(phase_trial.DIRECT)
                                            yield from cutoff_trial.jobs(cutoff_trial.KNOWN)
                                            yield from factorial_trial.jobs()
                                            yield from compose_trial.jobs(compose_trial.FRESH)
                                            yield from phase_trial.jobs(phase_trial.WIND)
                                            yield action_teacher.job()
                                            yield action_trial.fit.job()
                                            yield request_trace.data.teacher_job()
                                            yield from preference_trial.jobs(preference_trial.KNOWN)
                                            yield from preference_trial.jobs(preference_trial.TOOLS)
                                            yield from selection_trial.jobs(selection_trial.TOOLS)
                                            yield from cutoff_trial.jobs(cutoff_trial.TOOLS)
                                            yield from removal_transfer.jobs(removal_transfer.TOOLS)
                                            yield from phase_trial.jobs(phase_trial.TOOLS)
                                            yield from compose_trial.jobs(compose_trial.DIRECT)
                                            yield from word_patch.jobs()
                                            yield from word_trial.jobs(word_trial.NEW)
                                            yield word_trial.fresh.reference_job()
                                            yield from action_trial.jobs(action_trial.DIRECT)
                                            yield from action_trial.jobs(action_trial.TOOLS)
                                            yield from record_roles.jobs()
                                            yield from word_trial.jobs(word_trial.FRESH)
                                            yield from record_selector.jobs(record_selector.FRESH)
                                            yield from premise_transfer.jobs(premise_transfer.CROSS)
                                            yield from record_selector.jobs(record_selector.TOOLS)
                                            yield from tail_export.jobs(tail_export.TOOLS)
                                            yield from action_trial.jobs(action_trial.WIND)
                                            yield from action_trial.jobs(action_trial.TRANSFER)
                                            yield from request_trial.jobs(request_trial.TRANSFER)
                                            yield from phase_trial.jobs(phase_trial.TRANSFER)
                                            yield from compose_trial.jobs(compose_trial.TRANSFER)
                                            yield from word_trial.jobs(word_trial.TOOLS)
                                            yield from key_trial.jobs(key_trial.DIRECT)
                                            yield from general_tests[2:]
                                            yield from selector_prefix.jobs(selector_prefix.DIRECT)
                                            yield from selector_axis.jobs(selector_axis.DIRECT)
                                            yield from drift_trial.jobs()
                                            yield from topic_trial.jobs(topic_trial.DIRECT)
                                            yield from topic_trial.jobs("sessions")
                                            yield from topic_trial.jobs(topic_trial.TRANSFER)
                                            yield from drift_transfer.jobs()
                                            yield from transplants[5:]
                                            yield from availability[3:7]
                                            yield from bindings[2:]
                                            yield from binding_external.jobs()
                                            yield from availability[7:]
                                            yield from repeats_command.jobs()
                                            yield from card_surgery.jobs()
                                            yield from deletions[4:]
                                            yield from fifth.jobs(fifth.GENERAL)
                                            yield from stop_evidence.jobs()
                                            yield from format_tools.jobs()
                                            yield from address_evidence.jobs()
                                            yield from finish_transfer.jobs()
                                            yield from format_trial.jobs(format_trial.LONG)
                                            yield from span_transfer.jobs()
                                            yield from balance_trial.jobs(balance_trial.LONG)
                                            yield from route_trial.jobs("keep7")
                                            yield from route_tools.jobs()
                                            yield from fifth_actions.jobs()
                                            yield from card_actions.jobs()
                                            yield distractors[-1]
                                            yield from card_checks[4:6]
                                            yield from swaps[4:]
                                            yield from lookup_trial.jobs(lookup_trace.SMALL, lookup_trial.service.SERVED)
                                            yield from gate_trial.jobs(three_trial.TOOLS)
                                            yield from review_jobs[7:9]
                                            yield from gate_checks[12:]
                                            yield from serving[10:]
                                            yield from three_trial.jobs(three_trial.LONG)
                                            yield from gate_trial.jobs(three_trial.LONG)
                                            yield from lookup_trial.jobs(lookup_trace.WIDE, lookup_trial.service.ALONE)
                                            yield from review_jobs[9:]
                                            yield from lookup_trial.jobs(lookup_trace.SMALL, lookup_trial.service.ALONE)
                                            yield from inherit_trial.jobs()
                                            yield from card_checks[2:4]
                                            yield from card_checks[6:]
                                            yield from broad_checks[2:]
                                            yield from operator_checks[1:]
                                            yield from response_year.jobs()
                                            yield from carry_trial.jobs()
                                            yield from splice_trial.jobs()
                                            yield from position_tests[3:]
                                    yield from path_boundary.jobs()
                                    yield from combinations_six[2:]
                                    for suite in six_swaps.EARLY:
                                        yield from six_swaps.jobs(suite)
                                    yield from memory_comparisons[1:3]
                                    yield from next_memory.jobs(dense_scale_transfer.LONG)
                                    yield from memory_repeat.jobs(dense_scale_transfer.LONG)
                                    yield from memory_comparisons[3:]
                                    yield from small_groups.jobs(dense_scale_transfer.LONG)
                                    yield from group_order.jobs(dense_scale_transfer.LONG)
                                    for suite in dense_scale_entry_trial.previous.MODES:
                                        yield from dense_scale_entry_trial.jobs(suite)
                                    yield from dense_scale_command_trace.jobs()
                                    yield dense_scale_command_fit.job()
                                    for suite in dense_scale_command_trial.MODES:
                                        yield from dense_scale_command_trial.jobs(suite)
                                    yield from entry_comparisons[1:]
                                    yield from dense_switch_repeat.jobs(dense_switch_replay.LONG)
                                    yield from dense_compare_lead.jobs()
                                    yield from dense_switch_trial.jobs(dense_switch_trial.LONG)
                                    yield from dense_switch_replay.jobs(dense_switch_replay.LONG)
                                    yield from dense_switch_pair_trial.jobs(dense_switch_replay.LONG)
                                    yield from compare_cuts[19:]
                                    yield from dense_compare_reason.jobs()
                                    yield from physical[8:]
                                    yield from single[2:8]
                                    yield from trace_paths[3:]
                                    yield from sorted_trials[14:16]
                                    yield from single[8:10]
                                    yield from channel_trials[4:12]
                                    yield from deadlines[5:9]
                                    yield from memory_tests[4:5]
                                    yield from single[10:]
                                    yield from new_comparison[7:]
                                    yield from structure_repair[3:]
                                    yield from structure_drift[2:]
                                    yield from bridges[13:]
                                    yield from sorted_trials[16:20]
                                    yield from channel_trials[12:32]
                                    yield from deadlines[9:13]
                                    yield from memory_tests[5:]
                                    yield from fresh_files[7:9]
                                    yield from sorted_trials[20:]
                                    yield from channel_trials[32:]
                                    yield from deadlines[13:]
                                    yield from fresh_files[9:]
                                    yield from dense_value_sites.jobs()
                                    yield from (v for v in stream if v.command[-1] == "reason")
                                    yield from (v for v in folds if v.command[-1] == "reason")
                                    yield from policy[6:10]
                                    yield from policy[28:30]
                                    yield from clamps[2:]
                                    yield from dense_search_check.jobs()
                                    yield from station_runs[10:14]
                                    yield from preservation[12:24]
                                    yield from ready_runs[10:14]
                                    yield ready_runs[30]
                                    yield from small_donor[6:10]
                                    yield from large_donor[6:10]
                                    yield from operands[5:7]
                                    yield operands[13]
                                    yield station_runs[44]
                                    yield from preservation[24:28]
                                    yield small_donor[26]
                                    yield from inheritance[14:26]
                                    yield from station_runs[14:22]
                                    yield from ready_runs[14:26]
                                    yield from policy[10:26]
                                    yield from policy[30:38]
                                    yield from rotation[23:29]
                                    yield from rotation[31:37]
                                    yield from rotation[39:]
                                    yield from battery_runs[8:14]
                                    yield from output_cues[8:10]
                                    yield from parcels[5:9]
                                    response_tools = list(response.jobs(verdict.TRANSFER))
                                    yield from response_tools[:2]
                                    yield from ready_runs[38:42]
                                    yield from ready_runs[50:54]
                                    yield from station_runs[22:24]
                                    yield from station_runs[32:34]
                                    yield from inheritance[26:28]
                                    cl_play = list(dense_clutter_control.jobs(dense_clutter_control.PLAY))
                                    yield cl_play[0]
                                    yield extra_contexts[13]
                                    yield parcels[16]
                                    yield battery_runs[14]
                                    yield output_cues[10]
                                    yield from ready_runs[27:30]
                                    yield from ready_runs[31:38]
                                    for donor_batch in (small_donor, large_donor):
                                        yield from donor_batch[10:26]
                                        yield from donor_batch[28 if donor_batch is large_donor else 27:30]
                                    yield from operands[7:13]
                                    yield from preservation[28:38]
                                    yield from station_runs[24:32]
                                    yield from station_runs[36:42]
                                    yield from ready_runs[42:50]
                                    yield from ready_runs[54:74]
                                    yield from policy[38:74]
                                    for donor_batch in (small_donor, large_donor):
                                        yield from donor_batch[30:74]
                                    yield from inheritance[28:30]
                                    yield from answer_response[6:]
                                    yield from paired_response[6:]
                                    yield from parcels[9:15]
                                    yield from inheritance[30:34]
                                    yield from digit_new[2:]
                                    yield from guarded.jobs(verdict.TRANSFER)
                                    yield from response_tools[2:]
                                    yield from new_23[taught.CAPTURE][1:]
                                    yield from new_23[taught.FIT][1:]
                                    for index, work in enumerate(new_23[verdict.BOUND]):
                                        if index not in (3, 0, 12):
                                            yield work
                                    yield budget_transfer[7]
                                    yield action_transfer[2]
                                    yield req_tools[1]
                                    yield moves[1]
                                    yield moves[2]
                                    yield moves[4]
                                    for i in (12, 17, 22, 27):
                                        yield action_runs[i]
                                    yield from place[9:]
                                    for j in (3, 5, 9):
                                        yield cl_test[j]
                                    for j in (6, 8, 10, 12):
                                        yield extra_contexts[j]
                                    yield from final_context[5:]
                                    yield from new_16[verdict.BOUND][3:]
                                    yield mask_transfer[1]
                                    yield mask_transfer[3]
                                    yield from rebalance_runs.jobs(16, verdict.TRANSFER)
                                    yield from req_tools[2:]
                                    for i in (3, 5, 6, 7):
                                        yield moves[i]
                                    yield from action_traces[4:]
                                    yield from action_fit[4:]
                                    yield split_fit[2]
                                    yield from split_fit[4:]
                                    yield from copy_evals[3:6]
                                    yield from other_layers[7:17]
                                    for i, item in enumerate(split_runs):
                                        if i and i % 5 != 1:
                                            yield item
                                    yield budget_transfer[2]
                                    yield action_transfer[1]
                                    yield from transfer[:2]
                                    for i in range(0, len(action_runs), 5):
                                        yield from action_runs[i+3:i+5]
                                    yield from copy_evals[6:]
                                    yield from transfer[8:12]
                                    yield dense_probe_expand.job()
                                    yield from opening_trials[5:]
                                    yield switch_trials[2]
                                    sorted_transfer = list(dense_basis_trial.jobs(verdict.TRANSFER))
                                    yield from sorted_transfer[:4]
                                    yield from dense_paired_trial.jobs(verdict.TRANSFER)
                                    card_panels = list(dense_card_panel.jobs())
                                    yield card_panels[0]
                                    verdict_reasoning = list(dense_verdict_broad.jobs())
                                    yield from verdict_reasoning[:4]
                                    yield from dense_budget_broad.jobs()
                                    yield from play_23[1:]
                                    yield from play_16
                                    yield from dense_action_broad.jobs()
                                    yield from parent_actions[14:]
                                    yield from dense_request_trial.jobs(dense_request_trial.PLAY)
                                    yield from dense_turn_trial.jobs(dense_turn_trial.PLAY)
                                    yield from new_23[taught.PLAY][1:]
                                    yield from new_16[taught.PLAY]
                                    yield from new_23[verdict.TRANSFER][1:]
                                    yield from new_16[verdict.TRANSFER]
                                    for j in (3, 4, 5, 7, 8, 9):
                                        yield cl_use[j]
                                    yield from cl_play[1:]
                                    yield from guarded.jobs(guarded.PLAY)
                                    yield from response.jobs(response.PLAY)
                                    yield from inheritance[34:]
                                    yield from small_donor[74:]
                                    yield from large_donor[74:]
                                    yield from policy[74:]
                                    yield from ready_runs[74:]
                                    yield from preservation[38:]
                                    yield from station_runs[42:44]
                                    yield from station_runs[45:]
                                    yield from dense_split_broad.jobs()
                                    yield from sorted_transfer[4:]
                                    for j, work in enumerate(budget_transfer):
                                        if j not in (0, 5, 2, 7):
                                            yield work
                                    yield from action_transfer[3:]
                                    yield from parent_actions[9:14]
                                    yield from dense_split_trial.jobs(verdict.TRANSFER)
                                    yield from gate_decisions[10:]
                                    yield from scalar[9:]
                                    yield from other_layers[17:]
                                    yield from dense_copy_trial.jobs(verdict.TRANSFER)
                                    yield from transfer[2:8]
                                    yield from transfer[12:]
                                    yield from verdict_reasoning[4:]
                                    yield from dense_axis_guard.jobs()
                                    yield from dense_axis_files.jobs()
                                    yield from axis_runs[4:]
                                    yield from alternate_year[1:]
                                    yield from numeric_actions[3:]
                                    yield from fork_widths[12:]
                                    yield from source_trials[4:]
                                    yield from card_panels[1:]
                                    yield from dense_card_panel.number_jobs()
                                    yield from dense_card_panel.axis_jobs()
                                    rule_alignments = list(dense_rule_align.jobs())
                                    yield from rule_alignments[:2]
                                    rule_windows = list(dense_rule_window.jobs())
                                    yield from rule_windows[:2]
                                    yield from rule_alignments[2:]
                                    yield from rule_controls[1:]
                                    yield from rule_openings[2:]
                                    yield from dense_opening_length.jobs()
                                    yield from confirmation[1:]
                                    yield from width_slots[6:8]
                                    yield from work_replay[2:]
                                    yield from rule_forks[5:]
                                    yield from rule_windows[2:]
                                    yield from width_slots[11:20]
                                    yield from parent_slots[7:]
                                    yield from width_slots[2:4]
                                    yield from width_slots[20:]
                                    yield from width_slots[9:11]
                                    yield from starts
                                    yield from full_actions[5:]
                                    yield from (w for w in turns[4:] if w not in rotated)
                                    yield from small_starts[2:]
                                    yield from broad[1:]
                                    yield from factors[1:]
                                    yield from prefixes[:2]
                                    yield from (w for w in rule_trials if w.key not in rule_first | {compact_rule})
                                    yield from attention_trials[3:]
                                    yield from prefixes[2:]
                                yield from shield_tools[4 + layout_index::3]
                                yield shield_reason[1 + layout_index]
                                yield dense_logic_time.job(dense_shield13_trial.a.LAYOUTS[1 + layout_index])
                                yield from finish_tools[4 + layout_index::3]
                            yield from finish_year[3:]
                            yield from finish_reason[1:3]
                            yield from shield_reason[3:6]
                            yield from cue_reason[:2]
                            threshold_long = threshold.pop("threshold-teacher-work")
                            yield from threshold.values()
                            yield from mixed_reason[1:2]
                            yield from tile_reason[1:2]
                            yield from quiet_reason[4:9]
                            yield from finish_reason[3:9]
                            yield from shield_reason[6:12]
                            yield from year_swaps[4:]
                            history_reason = tuple(dense_history_trial.jobs("reason"))
                            yield from history_reason[:2]
                            yield from tile_reason[2:]
                            yield from mixed_reason[2:]
                            yield threshold_long
                            yield from quiet_reason[9:]
                            yield from finish_reason[9:]
                            yield from shield_reason[12:]
                            yield from offset_tools[6:]
                            yield from cue_reason[2:]
                            yield from scale_reason[4:]
                            for layout in dense_scale_train.CUTS:
                                yield dense_decision_fit.job(layout)
                                yield from dense_scale_trial.followup(layout, "tools")
                            yield from signed[6:]
                            yield from history_reason[2:]
                            yield from dense_offset_trial.study.jobs("reason")
                            yield from dense_static_reason.verdicts.jobs("reason")
                            for layout in dense_scale_train.CUTS:
                                yield from dense_scale_trial.followup(layout, "reason")
                            yield from baseline[2:]
                            for layout in dense_session_switch.ORDER[1:]:
                                yield dense_session_switch.job(layout)
                            yield from dense_sensitivity_trial.study.jobs("reason")
                            yield from dense_contrast_trial.jobs("tools")
                            yield from dense_repair_year.jobs()
                            yield from dense_additive_transfer.jobs()
                            yield from reasoning[1:]
                            yield from dense_position_trial.jobs("reason")
                            yield from dense_position_trial.jobs("reason", first=True)
                            yield from dense_survivor_trial.jobs("reason")
                            yield from later_reasoning
                            yield from dense_contrast_trial.jobs("reason")
                            yield dense_reply_audit.job(dense_thought_free.WIDE)
                            yield from answer_conditions[2:]
                            yield from separate[:4]
                            yield from matched[3:]
                            yield from separate[4:]
                            yield from dense_flow.follow()
                            yield from dense_path_metrics.jobs()
                            yield from dense_count_tools.jobs("reserve")
                            yield from dense_flow.trials(("tools", "reserve"))
                            yield from dense_output_trial.jobs("reserve")
                            yield from year_trials[parent_end:]
                            yield from dense_blind.jobs(long=True)
                            yield from dense_flow.trials(("year", "direct", "resident"))
                            yield from dense_stage.later()
                            yield from dense_margin.later()
                            yield from dense_decision_files.later()
                            yield from dense_select.later()
                            yield from rule_vote_allowance.jobs()
                            protected = rule_vote_conditional.WIDE
                            for k in (*protected.ARMS, protected.reset):
                                yield rule_anchor_trial.job(k, "year")
                            yield from rule_vote_project_eval.rapid_jobs()
                            for arm in (*rule_vote_span.ARMS, rule_vote_span.reset):
                                yield rule_anchor_trial.job(arm, "year")
                            for panel in ("fresh", "locked"):
                                yield rule_anchor_trial.job(protected.ARMS[1], panel)
                                for arm in rule_vote_span.ARMS:
                                    yield rule_anchor_trial.job(arm, panel)
                            for arm in (*rule_vote_port.ARMS, rule_vote_port.reset):
                                yield rule_anchor_trial.job(arm, "year")
                            yield rule_vote_head.teacher_job()
                            yield from rule_vote_bits_trial.extra_jobs()
                            yield from rule_vote_allowance.extra_jobs()
                            yield from dense_trial.later()
                            yield from rule_vote_conditional.extra_jobs()
                            yield from rule_vote_product_trial.extra_jobs()
                            yield from rule_vote_project_eval.further_jobs()
                            # Check the registered arithmetic edits under new evidence
                            # and on unaided problems before moving to more refits.
                            for study in replication:
                                for arm in (*study.ARMS, study.reset):
                                    yield rule_anchor_trial.job(arm, "year")
                            yield from (
                                trial for trial in panel_jobs
                                if trial.marker in transfer_panels
                            )
                            yield from (
                                j for j in arithmetic if j.marker in transfer_markers
                            )
                            for role in rule_cold_room.EARLY[1:]:
                                yield rule_cold_room.job(role)
                            yield from rule_letter_roles.jobs()
                            yield calc.job()
                            yield from rule_product_alone.jobs(calc.ARMS)
                            for arm in (*calc.ARMS, calc.reset):
                                yield rule_anchor_trial.job(arm, "direct")
                            for role in refit_comparisons:
                                yield rule_transfer_work.job(role)
                            for study in (tradeoff, spaces):
                                for arm in (*study.ARMS, study.reset):
                                    yield rule_anchor_trial.job(arm, "year")
                            yield from (
                                trial for trial in panel_jobs
                                if trial.marker in priority_panels - transfer_panels
                            )
                            yield from (j for j in complete_answers if j.key.endswith("-deliberating") and j.key != "vote-finish-parent-deliberating")
                            yield from rule_slot_rules.jobs()
                    for arm in (*sites.ARMS, sites.reset):
                        yield rule_anchor_trial.job(arm, "year")
                    yield from rule_product_alone.jobs(sites.ARMS)
                    for arm in (*calc.ARMS, calc.reset):
                        yield rule_anchor_trial.job(arm, "year")
                    for role in rule_transfer_stop.EXTRA:
                        yield rule_transfer_stop.job(role, "reserve")
                    for role in rule_cold_room.LATER:
                        if role not in rule_cold_finish.ARMS:
                            yield rule_cold_room.job(role)
                    for study in gates.STUDIES:
                        yield study.job()
                        yield from rule_product_alone.jobs(study.ARMS)
                        for panel in rule_anchor_trial.live.PANELS:
                            for arm in (*study.ARMS, study.reset):
                                yield rule_anchor_trial.job(arm, panel)
                    for study in (pull, sites, slope, calc, tradeoff, paired, spaces, math_guard, rule_compact, compact_math):
                        for arm in study.ARMS:
                            if arm not in refit_comparisons:
                                yield rule_transfer_work.job(arm)
                    yield from rule_product_alone.jobs(center.ARMS)
                    for arm in (*center.ARMS, center.reset):
                        yield rule_anchor_trial.job(arm, "year")
                    yield from rule_product_alone.jobs(contrast.ARMS)
                    yield from rule_product_alone.jobs(mix.ARMS)
                    for arm in (*mix.ARMS, mix.reset):
                        for panel in rule_anchor_trial.live.PANELS:
                            yield rule_anchor_trial.job(arm, panel)
                if job.marker == rule_budget_panel.marker(mix.ARMS[-1]):
                    for recipient in port.STUDIES:
                        yield recipient.job()
                        for arm in (*recipient.ARMS, recipient.reset):
                            yield rule_anchor_trial.job(arm, "direct")
                        yield from rule_product_alone.jobs(recipient.ARMS)
                    for recipient in port.STUDIES:
                        for arm in (*recipient.ARMS, recipient.reset):
                            yield rule_anchor_trial.job(arm, "year")
            for role in (*rule_transfer_work.PROJECTION[2:], *rule_transfer_work.LOCAL):
                yield rule_transfer_work.job(role)
            yield from rule_budget_time.jobs()
            for study, reset in (
                (rule_anchor_trial.prefix, rule_anchor_trial.PREFIX_RESET),
                (rule_anchor_trial.stride, rule_anchor_trial.STRIDE_RESET),
                (rule_anchor_trial.trade, rule_anchor_trial.TRADE_RESET),
            ):
                for arm in (*study.ARMS, reset):
                    for panel in rule_anchor_trial.live.PANELS:
                        yield rule_anchor_trial.job(arm, panel)
            for role in (*budgets[1].ARMS, *aligned[0].ARMS, *aligned[1].ARMS):
                yield rule_budget_boundary.job(role)
            for arm in (
                *rule_anchor_trial.budget.ARMS,
                *placement.ARMS,
                *mix.ARMS,
                *center.ARMS,
                *contrast.ARMS,
                *port.ARMS,
                *groups.ARMS,
                *gates.ARMS,
                *pull.ARMS,
                *sites.ARMS,
                *slope.ARMS,
                *calc.ARMS,
                *tradeoff.ARMS,
                *paired.ARMS,
                *spaces.ARMS,
                *math_guard.ARMS,
                *rule_compact.ARMS,
                *compact_math.ARMS,
                *local_repair.ARMS,
                *choice.ARMS,
                *rule_anchor_trial.prefix.ARMS,
                *rule_anchor_trial.stride.ARMS,
                *rule_anchor_trial.trade.ARMS,
            ):
                yield rule_anchor_trial.job(arm, "fresh")
            for student in rule_station_time.ARMS:
                yield rule_station_time.job(student, rule_station_time.CAPS[1])
    for method in rule_anchor_trial.narrow.ARMS:
        yield rule_anchor_trial.job(method, "locked")
    yield rule_anchor_trial.job(keep.PARENT, "locked")
    for method in (
        *rule_anchor_trial.prefix.ARMS,
        *rule_anchor_trial.product.ARMS,
        *rule_anchor_trial.choice.ARMS,
        *rule_anchor_trial.budget.ARMS,
        *rule_anchor_trial.local.ARMS,
        *rule_anchor_trial.handoff.ARMS,
        *rule_anchor_trial.mix.ARMS,
        *rule_anchor_trial.center.ARMS,
        *rule_anchor_trial.contrast.ARMS,
        *rule_anchor_trial.port.ARMS,
        *rule_anchor_trial.groups.ARMS,
        *rule_anchor_trial.gates.ARMS,
        *rule_anchor_trial.pull.ARMS,
        *rule_anchor_trial.sites.ARMS,
        *rule_anchor_trial.slope.ARMS,
        *rule_anchor_trial.calc.ARMS,
        *rule_anchor_trial.tradeoff.ARMS,
        *rule_anchor_trial.paired.ARMS,
        *rule_anchor_trial.spaces.ARMS,
        *rule_anchor_trial.math_guard.ARMS,
        *rule_anchor_trial.compact.ARMS,
        *rule_anchor_trial.compact_math.ARMS,
        *rule_anchor_trial.stride.ARMS,
        *rule_anchor_trial.trade.ARMS,
    ):
        yield rule_anchor_trial.job(method, "locked")
    for method in keep.ARMS:
        for panel in ("fresh", "locked"):
            yield rule_anchor_trial.job(method, panel)
    for arm in rule_station_cue.ROLES[rule_station_cue.REMOVED]:
        yield rule_station_cue.job(arm, rule_station_cue.REMOVED)
    yield from staged
    yield from rule_recover_holdout.trials(rule_recover_holdout.STAGED)
    for method in rule_anchor_trial.card.ARMS:
        if method != keep.PARENT:
            for panel in ("fresh", "locked"):
                yield rule_anchor_trial.job(method, panel)
    for method in rule_transfer_stop.ORIGINAL:
        if method != "during":
            yield rule_transfer_stop.job(method, "reserve")
    yield rule_anchor_trial.turn.job()
    for method in rule_anchor_flip.ARMS:
        yield rule_anchor_flip.job(method)
    for method in ("plain", "after", "shuffled"):
        yield rule_transfer_work.job(method)
    for method in rule_transfer_work.NARROW:
        yield rule_transfer_work.job(method)
    yield from rule_recover_holdout.trials(rule_recover_holdout.FOLLOWUPS)
    yield from rule_anchor_trial.deployments(rule_anchor_trial.turn, rule_anchor_trial.TURN_RESET)
    for method in rule_anchor_trial.turn.ARMS:
        yield rule_anchor_trial.job(method, "locked")
    yield from rule_anchor_trial.deployments(rule_anchor_trial.rank, rule_anchor_trial.RANK_RESET)
    for method in rule_anchor_trial.rank.ARMS:
        yield rule_anchor_trial.job(method, "locked")
    yield from rule_anchor_trial.deployments(rule_anchor_trial.gain, rule_anchor_trial.GAIN_RESET)
    for method in rule_anchor_trial.gain.ARMS:
        yield rule_anchor_trial.job(method, "locked")
    yield from rule_anchor_trial.deployments(rule_anchor_trial.route, rule_anchor_trial.ROUTE_RESET)
    for method in rule_anchor_trial.route.ARMS:
        yield rule_anchor_trial.job(method, "locked")
    for method in rule_transfer_work.ARMS:
        if method not in (*rule_anchor_trial.ARMS, *rule_transfer_work.NARROW, *rule_transfer_work.PACKED):
            yield rule_transfer_work.job(method)


def calibrate(seed):
    return Work(
        f"calibrate-{seed}",
        ROOT / str(seed) / "calibration.json",
        ("./torch-run", "width_study.py", str(seed)),
    )


def screen(name):
    return Work(
        f"screen-{name}",
        ROOT / name / "screen.json",
        ("./torch-run", "width_eval.py", "screen", name),
        (LAB / name / "export.json",),
    )


def confirm(name):
    return Work(
        f"confirm-{name}",
        ROOT / name / "validated.json",
        ("./torch-run", "width_eval.py", "confirm", name),
        (ROOT / name / "screen.json",),
    )


def exports(seed, width, method):
    name = label(seed, width, method)
    yield Work(
        f"build-{name}",
        LAB / name / "width.json",
        ("./torch-run", "width_study.py", str(seed), str(width), method),
        (calibrate(seed).marker, stats_path(seed)),
    )
    yield screen(name)


def repair(seed, width, method, kind):
    name = label(seed, width, method)
    model = name + "_" + kind
    yield Work(
        f"restore-{model}",
        LAB / model / "repair.json",
        ("./torch-run", "width_eval.py", kind, name, str(seed)),
        (screen(name).marker,),
    )
    yield screen(model)


def core_plan():
    from conditional_width import ARMS as CONDITIONAL
    from conditional_width import SIZE
    from redistribute import LARGER
    from redistribute import name as protected

    # Interleave the first recovery and control comparisons with the width sweep.
    for seed in SEEDS:
        yield calibrate(seed)
        yield screen(parent(seed))
        for method in METHODS:
            yield from exports(seed, WIDTHS[0], method)
        for method in ("context", "energy"):
            for kind in ("soft", "keys"):
                yield from repair(seed, WIDTHS[0], method, kind)
    for seed in SEEDS:
        yield confirm(parent(seed))
        for arm in LARGER:
            yield confirm(protected(seed, arm))
        yield confirm(f"sum_{seed}_ordinary")
        for method in CONDITIONAL:
            yield confirm(label(seed, SIZE, method))
        for method in ("context", "energy"):
            for kind in ("", "_soft", "_keys"):
                yield confirm(label(seed, WIDTHS[0], method) + kind)
    for width in WIDTHS[1:]:
        for seed in SEEDS:
            for method in METHODS:
                yield from exports(seed, width, method)
            for method in ("context", "energy"):
                for kind in ("soft", "keys"):
                    yield from repair(seed, width, method, kind)
    for width in WIDTHS[1:]:
        for seed in SEEDS:
            for method in ("context", "energy"):
                for kind in ("", "_soft", "_keys"):
                    yield confirm(label(seed, width, method) + kind)


def replicate_lookups(tasks):
    """Move the independent matched-head comparison forward without duplicating work."""
    from dispatch_study import source, trained

    first, second = SEEDS
    other = source(second)
    lookup = {job.key: job for job in tasks}
    build = [
        f"calibrate-{second}",
        f"screen-{parent(second)}",
        f"build-{other}",
        f"conditional-check-{other}",
    ]
    controls = [f"dispatch-{other}", f"dispatch-scan-{second}"]
    for arm in ("keys", "keyrandom"):
        model = trained(second, arm)
        controls.extend([f"dispatch-fit-{model}", f"dispatch-{model}", f"mcp-{model}"])
    moves = {
        f"policy-budget-{parent(first)}": build,
        f"deploy-{trained(first, 'keys')}-BF16": controls,
    }
    for task in tasks:
        if task.key in build or task.key in controls:
            continue
        yield task
        for key in moves.get(task.key, ()):
            yield lookup[key]


def prioritize_span_references(tasks):
    """Keep the unedited parent and its comparison chain ahead of these two panels."""
    import rule_anchor_trial as trial

    anchor = trial.marker(trial.span.reset, "year")
    by_marker = {job.marker: job for job in tasks}
    if anchor not in by_marker:
        yield from tasks
        return
    moved = {}
    def visit(marker):
        if marker in moved:
            return
        job = by_marker[marker]
        for dep in job.requires:
            if dep in by_marker and by_marker[dep].key.startswith("rule-anchor-") and dep.stem.endswith(("-fresh", "-locked")):
                visit(dep)
        moved[marker] = job

    for panel in ("fresh", "locked"):
        visit(trial.marker(trial.span.PARENT, panel))
    # Keep already early prerequisite jobs at their original positions.
    reached = False
    for job in tasks:
        if not reached:
            moved.pop(job.marker, None)
        if job.marker not in moved:
            yield job
        if job.marker == anchor:
            reached = True
            yield from moved.values()


def prioritize_stopping_checks(tasks):
    """Check for unrelated losses before pursuing more variants of the route fit."""
    from depth_fit import model

    seed = SEEDS[0]
    early = model(seed, "weak")
    late = model(seed, "mapped")
    moves = {
        "suffix-weak-Q4_K_M": [f"mcp-{early}", f"mcp-{late}"],
        f"check-steps-{model(seed, 'key')}": [f"reasoning-guard-{early}"],
        "suffix-weakpermuted-native": [
            f"mcp-{model(seed, arm)}" for arm in ("weakpermuted", "weakshift")
        ],
        "suffix-base-Q3_K_M": [
            f"reasoning-guard-{model(seed, 'weakpermuted')}",
            "suffix-weakpermuted-Q4_K_M",
        ],
        "suffix-base-Q2_K": [
            f"reasoning-guard-{model(seed, 'weakshift')}",
            "suffix-weakshift-Q4_K_M",
        ],
        "reasoning-guard-iq_program_1917": [
            f"reasoning-guard-{parent(seed)}",
        ],
    }
    pending = {key for block in moves.values() for key in block}
    by_key = {t.key: t for t in tasks}
    for task in tasks:
        if task.key not in pending:
            yield task
        for key in moves.get(task.key, ()):
            yield by_key[key]


def order_followups(early_layouts, trimmed):
    """Keep same-width comparisons adjacent and check unfamiliar tasks early."""
    import action_boundary
    import action_bridge
    import action_filter
    import action_recovery
    import action_refit
    import action_replay
    import amount_response
    import answer_route
    import argument_fit
    import argument_switch
    import binding_routes
    import block_trade
    import capacity_codes
    import capacity_cross
    import capacity_lessons
    import capacity_live
    import capacity_mix
    import capacity_native
    import capacity_order
    import capacity_prefix
    import capacity_space
    import capacity_starts
    import card_order_cut
    import card_order_fit
    import card_parity
    import channel_amplitude
    import channel_consensus
    import channel_contrast
    import channel_coverage
    import channel_decision
    import channel_drift
    import channel_feedback
    import channel_geometry
    import channel_joint
    import channel_phase
    import channel_policy
    import channel_slots
    import channel_source
    import channel_transfer
    import channel_vote
    import channel_wide
    import choice_response
    import command_margin
    import command_replay
    import command_starts
    import compact_lora
    import compact_lora_trial
    import continue_command
    import contract_trial
    import criterion_trial
    import cutoff_trial
    import deletion_cost
    import digit_align
    import digit_center
    import digit_completion
    import digit_cross
    import digit_edit
    import digit_export
    import digit_geometry
    import digit_parts
    import digit_rank
    import digit_read
    import digit_review
    import digit_route
    import digit_sort
    import digit_stage
    import digit_teacher
    import digit_truncated
    import digit_unaided
    import display_trial as display
    import down_lora
    import early_reply
    import evidence_gain
    import evidence_live
    import evidence_match
    import evidence_match_live
    import evidence_scales
    import evidence_weight
    import exchange_answers
    import fresh_rank
    import function_order
    import gain_routes
    import gate_boundary
    import gate_direction
    import gate_exchange
    import gate_export
    import gate_factorial
    import gate_guidance
    import gate_phase
    import gate_prefix
    import gate_trial
    import gate_width
    import layer_allocation
    import layer_lora
    import layer_reserve
    import layer_trial
    import lift_cards
    import lift_intact
    import lift_repair
    import live_reserve as live
    import logic_state
    import lookup_cost
    import lookup_train
    import lookup_trial
    import month_depth
    import month_pack
    import month_stages
    import month_trace
    import native_actions
    import next_lookup
    import norm_transfer as gains
    import omission_map
    import order_checkpoint
    import order_control
    import order_depth
    import order_pair
    import order_play
    import order_reflect
    import order_repeat
    import order_replay
    import packed_gain
    import paired_stream
    import parcel_fit
    import position_choice
    import preserve_search
    import projection_exchange
    import projection_fit
    import projection_fold
    import projection_gain
    import projection_refit
    import rank_restore
    import reasoned_action
    import record_donor
    import record_return
    import record_transfer
    import refit_deliberation
    import refit_transfer
    import refit_work
    import register_trial
    import renamed_paths
    import request_stop
    import residual_lora
    import restore_web
    import rule_align
    import rule_align_trial
    import rule_band
    import rule_band_work
    import rule_baseline
    import rule_blend
    import rule_boundary
    import rule_bridge
    import rule_bridge_general
    import rule_bridge_trial
    import rule_brief
    import rule_card_external
    import rule_card_fresh
    import rule_card_grid
    import rule_card_interaction
    import rule_card_live
    import rule_card_path
    import rule_card_prefix
    import rule_card_probe
    import rule_card_shift
    import rule_card_trace
    import rule_center
    import rule_chain_states
    import rule_choice
    import rule_clue_fit
    import rule_compose
    import rule_compose_mute
    import rule_compose_trial
    import rule_confirm
    import rule_covary
    import rule_covary_trial
    import rule_cross
    import rule_deliberation
    import rule_depth_patch
    import rule_depth_trial
    import rule_direct
    import rule_duration
    import rule_eleven_prompt
    import rule_eleven_time
    import rule_end
    import rule_energy
    import rule_energy_trial
    import rule_factor
    import rule_fifth
    import rule_fit
    import rule_forecast
    import rule_fresh
    import rule_gaps
    import rule_gaps_transfer
    import rule_guidance
    import rule_invariant
    import rule_joint
    import rule_joint_replay
    import rule_joint_trial
    import rule_joint_year
    import rule_keys
    import rule_match
    import rule_names
    import rule_null
    import rule_opening
    import rule_people
    import rule_people_trial
    import rule_pool
    import rule_product
    import rule_protect
    import rule_quartet
    import rule_rank
    import rule_readout
    import rule_recovery
    import rule_repair
    import rule_restore_center
    import rule_restore_check
    import rule_restore_choice
    import rule_restore_fit
    import rule_restore_replay
    import rule_restore_trace
    import rule_reuse
    import rule_rewrite
    import rule_seventh
    import rule_shield
    import rule_shield_capture
    import rule_shield_inputs
    import rule_signed
    import rule_sites
    import rule_sixth
    import rule_span
    import rule_span_read
    import rule_split
    import rule_stage
    import rule_stream
    import rule_stream_guard
    import rule_stream_pack
    import rule_strength
    import rule_structure
    import rule_subset
    import rule_switch
    import rule_time_exchange
    import rule_time_gate
    import rule_time_gate_trial
    import rule_time_replay
    import rule_timed
    import rule_tool_codes
    import rule_tool_gate
    import rule_tool_general
    import rule_trace
    import rule_transplant
    import rule_width
    import rule_work
    import season_trial
    import selection_matched
    import state_bridge
    import state_completion
    import state_contrast
    import state_fit
    import state_gate
    import state_mix
    import state_native
    import state_protect
    import state_sites
    import state_tools
    import state_trace
    import state_transfer
    import stream_balance
    import stream_geometry
    import stream_pairing
    import stream_reason
    import stream_stop
    import stream_transfer
    import trade_undo
    import trajectory_cut
    import trajectory_prompt
    import transfer_exchange
    import transfer_trial
    import venue_trial
    import verb_boundary
    import verb_factor
    import verb_format
    import verb_four
    import verb_four_trial
    import verb_rows
    import verb_style
    import verb_style_copies
    import verb_style_trial
    import verb_switch
    import verdict_fit
    import verdict_language
    import verdict_map
    import web_exchange
    import web_reverse
    import width_answers
    import width_transfer
    import work_budget
    import work_cross
    import work_delta
    import work_mask
    import work_orientation
    import work_preserve
    import work_relearn
    import work_repeat
    import work_switch
    import writer_angle
    import writer_cross
    import writer_delta
    import writer_distill
    import writer_effect
    import writer_geometry
    import writer_host
    import writer_mask
    import writer_reference
    import writer_sign
    import writer_sites
    import writer_teacher
    import writer_tools
    import writer_unaided

    def reserve(roles):
        return live.trials((key, "reserve") for key in roles)

    primary = (gains.TEACHER, *gains.ORDERED)
    parents = (gains.SOURCE, *gains.b.CONTROLS)
    catalog = {
        j.key.removeprefix("display-" + display.LONG + "-"): j
        for j in display.jobs(display.LONG)
    }
    yield from reserve((early_layouts[0],))
    yield next_lookup.job()
    yield lookup_train.job()
    for key in next_lookup.FILES:
        yield from live.slim.trials(key, next_lookup.completed(key), next_lookup.SOURCE)
    teacher, *students = lookup_trial.jobs("direct")
    yield from students
    yield lookup_cost.job()
    yield teacher
    yield from logic_state.jobs()
    yield function_order.job()
    yield from down_lora.jobs()
    yield from projection_fold.jobs()
    yield from projection_fit.jobs()
    yield from action_replay.jobs()
    long_reference, *long_students = lookup_trial.jobs("deliberating")
    yield long_reference
    build_names, *name_trials = renamed_paths.jobs()
    yield build_names
    # Evaluate the exact curriculum shared with LoRA before fitting its adapters.
    fresh = next(job for job in name_trials if job.key == "trial-name-fresh")
    yield fresh
    name_trials.remove(fresh)
    yield from compact_lora.jobs()
    controls = list(position_choice.jobs())
    yield from controls[:2]
    transfer_jobs = list(transfer_trial.jobs())
    for job in transfer_jobs.copy():
        if job.key in (
            "transfer-new-direct-fold-protect",
            "transfer-new-direct-lookup-fit-all",
            "transfer-new-direct-name-fresh",
        ):
            yield job
            transfer_jobs.remove(job)
    yield from compact_lora_trial.jobs()
    yield from controls[2:]
    for job in long_students.copy():
        if job.key in (
            "continue-lookup-fit-all-deliberating",
            "continue-fold-protect-deliberating",
        ):
            yield job
            long_students.remove(job)
    yield from name_trials
    yield compact_lora.varied_job()
    yield from compact_lora_trial.jobs(varied=True)
    yield verdict_map.job()
    boundary = list(action_boundary.jobs())
    yield from boundary[:2]
    yield from criterion_trial.jobs("direct")
    yield verdict_fit.job()
    yield from compact_lora_trial.jobs(crossed=True)
    yield from criterion_trial.jobs("direct", ancestors=True)
    yield residual_lora.job()
    yield omission_map.job()
    yield from layer_trial.jobs()
    yield from layer_allocation.jobs()
    yield from register_trial.jobs()
    yield from reserve((gains.SOURCE,))
    yield from layer_lora.jobs()
    allocation_runs = list(layer_reserve.jobs())
    yield from allocation_runs[:2]
    tool_guards = list(state_tools.jobs("direct"))
    fresh = list(state_transfer.jobs())
    yield fresh[0]
    for k, fitting, evaluating, guard in zip(
        state_fit.ARMS,
        state_fit.jobs(),
        layer_reserve.jobs(layer_reserve.STATES),
        tool_guards[2:],
        strict=True,
    ):
        yield fitting
        yield evaluating
        if k == "worked":
            yield from tool_guards[:2]
        yield guard
        if k == "steps":
            yield fresh[1]
        if k == "answers":
            yield fresh[2]
    yield state_bridge.job()
    yield from state_tools.jobs("direct", state_bridge.FILES)
    projected = list(layer_reserve.jobs(state_bridge.FILES))
    yield projected[0]
    yield state_mix.job()
    yield from state_tools.jobs("direct", state_mix.FILES)
    mixes = list(layer_reserve.jobs(state_mix.FILES))
    transfer_mixes = list(state_transfer.trials(state_mix.FILES))
    yield mixes[0]
    yield transfer_mixes[0]
    yield state_contrast.job()
    yield state_sites.job()
    yield from state_tools.jobs("direct", state_sites.FILES)
    for full, extra in zip(
        layer_reserve.jobs(state_sites.FILES),
        state_transfer.trials(state_sites.FILES),
        strict=True,
    ):
        yield full
        yield extra
    yield projected[1]
    yield allocation_runs[2]
    yield state_gate.job()
    guard_arms = state_protect.INITIAL
    guard_runs = list(layer_reserve.jobs(guard_arms))
    guard_transfers = list(state_transfer.trials(guard_arms))
    for fit, tool in zip(
        state_protect.jobs(guard_arms),
        state_tools.jobs("direct", guard_arms),
        strict=True,
    ):
        yield fit
        yield tool
    independent = {j.key: j for j in gate_trial.jobs()}
    yield independent.pop("independent-direct-" + state_gate.PARENT)
    for arm, test, transfer_run in zip(
        guard_arms, guard_runs, guard_transfers, strict=True
    ):
        yield independent.pop("independent-direct-" + arm)
        yield test
        yield transfer_run
    for k in (state_tools.INTACT, state_tools.BASE):
        yield independent.pop("independent-direct-" + k)
    for fit, tool, test, transfer_run in zip(
        state_native.jobs(),
        state_tools.jobs("direct", state_native.FILES),
        layer_reserve.jobs(state_native.FILES),
        state_transfer.trials(state_native.FILES),
        strict=True,
    ):
        yield fit
        yield tool
        yield test
        yield transfer_run
    yield from gate_width.jobs()
    yield fresh[3]
    yield from state_trace.jobs()
    yield fresh[4]
    yield from state_completion.jobs()
    yield from fresh[5:]
    yield answer_route.job()
    digit_runs = zip(
        state_completion.trials(digit_edit.FILES),
        state_tools.jobs("direct", digit_edit.FILES),
        layer_reserve.jobs(digit_edit.FILES),
        state_transfer.trials(digit_edit.FILES),
        strict=True,
    )
    suffix = list(digit_completion.jobs())
    amount = list(amount_response.jobs())
    amount_hybrid = {
        work.key: work for work in amount if work.key.startswith("amount-block-")
    }
    amount = [work for work in amount if work.key not in amount_hybrid]
    for completion, tool, test, transfer_run in zip(
        state_completion.trials(answer_route.FILES),
        state_tools.jobs("direct", answer_route.FILES),
        layer_reserve.jobs(answer_route.FILES),
        state_transfer.trials(answer_route.FILES),
        strict=True,
    ):
        yield completion
        if completion.key == "state-completion-route-answer":
            yield from amount[:3]
        yield tool
        yield test
        yield transfer_run
        if completion.key == "state-completion-route-answer":
            yield digit_route.job()
            yield digit_read.job()
            yield digit_geometry.job()
            yield digit_center.job()
            yield digit_parts.job()
            yield digit_edit.job()
            main_fit = next(digit_runs)
            yield from main_fit[:3]
            yield from suffix[:3]
            yield digit_cross.job()
            yield digit_review.job()
            yield from digit_review.replication()
            yield main_fit[-1]
            yield digit_align.job()
            yield suffix[3]
            yield digit_align.job(repeat=True)
            yield digit_teacher.job()
            yield lift_intact.job()
            yield from state_tools.jobs("direct", lift_intact.FILES)
            yield digit_export.job()
            yield digit_truncated.job()
            yield from digit_completion.trials(digit_export.FILES)
            yield from digit_unaided.trials(
                ("native-steps", "block-match", "block-wide")
            )
            yield from state_tools.jobs("direct", digit_export.FILES)
            yield from amount_hybrid.values()
            yield lift_repair.job()
            yield from state_tools.jobs("direct", lift_repair.FILES)
            stage_runs = iter(digit_stage.jobs())
            yield next(stage_runs)
            yield next(stage_runs)
            yield from lift_cards.jobs(
                k
                for k in lift_cards.ARMS
                if k not in card_order_fit.FILES and k != lift_cards.st.repair.CUT
            )
            yield from stage_runs
            yield next(x for x in amount if x.key == "amount-teacher")
            yield from reversed(list(gate_factorial.jobs()))
            for kind in card_order_fit.MODELS:
                arms = card_order_fit.arms(kind)
                if kind == "intact":
                    yield card_order_fit.job(kind)
                yield from state_tools.jobs(
                    "direct", (k for k in arms if k != work_relearn.PARENT)
                )
                if kind == "intact":
                    yield gate_direction.job()
                parent = (
                    lift_cards.st.repair.LIFT
                    if kind == "intact"
                    else lift_cards.st.repair.CUT
                )
                if kind == "cut":
                    yield from lift_cards.jobs((parent,))
                else:
                    yield independent.pop("independent-direct-" + parent)
                for key in arms:
                    if key != work_relearn.PARENT:
                        yield independent.pop("independent-direct-" + key)
                if kind == "intact":
                    yield card_order_cut.job()
                    yield from state_tools.jobs("direct", card_order_cut.FILES)
                yield from lift_cards.jobs(arms)
                if kind == "intact":
                    yield gate_export.job()
                    yield from state_tools.jobs("direct", gate_export.FILES)
                    yield work_preserve.job()
                    yield from state_tools.jobs("direct", work_preserve.FILES)
                    yield work_delta.job()
                    yield from state_tools.jobs("direct", work_delta.FILES)
                    for key in work_delta.FILES:
                        yield independent.pop("independent-direct-" + key)
                    yield from layer_reserve.jobs(work_delta.FILES)
                    yield work_orientation.job()
                    yield work_repeat.prepare()
                    yield work_mask.job()
                    yield from state_tools.jobs("direct", card_order_fit.MASKS)
                    for key in card_order_fit.MASKS:
                        yield independent.pop("independent-direct-" + key)
                    yield work_switch.job()
                    yield from state_tools.jobs("direct", card_order_fit.ORIENT)
                    for key in ("return-mapped", *card_order_fit.ORIENT):
                        yield independent.pop("independent-direct-" + key)
                    yield from layer_reserve.jobs(
                        ("work-intact-scale", "work-intact-rotate")
                    )
                    yield from work_repeat.trials(
                        ("order-intact-mapped", "delta-intact-full")
                    )
                    yield from layer_reserve.jobs(("return-mapped", "work-cut-full"))
                    yield card_order_fit.job("cut")
                    yield work_relearn.job()
                    local = (work_relearn.PARENT, *card_order_fit.LOCAL)
                    yield from state_tools.jobs("direct", local)
                    for key in local:
                        yield independent.pop("independent-direct-" + key)
                    # The first panel already has its teacher reference.
                    yield from layer_reserve.jobs(local[:2])
                    yield from work_repeat.trials(("teacher",))
                    yield from order_repeat.jobs()
                    yield rank_restore.job("local")
                    restored = rank_restore.arms("local")
                    yield from state_tools.jobs("direct", restored)
                    for key in restored:
                        yield independent.pop("independent-direct-" + key)
                    yield from layer_reserve.jobs(restored)
                    for width in ("intact", "cut"):
                        yield order_reflect.job(width)
                        swaps = order_reflect.arms(width)
                        yield from state_tools.jobs("direct", swaps)
                        for key in swaps:
                            yield independent.pop("independent-direct-" + key)
                    yield from order_checkpoint.jobs()
                    yield gate_trial.reference()
                    # Re-evaluate with the teacher's longer deliberation allowance.
                    depth = iter(order_depth.jobs())
                    yield next(depth)
                    for key in card_order_fit.PRIMARY:
                        yield independent.pop("independent-deliberating-" + key)
                        yield from gate_guidance.jobs(key)
                        yield next(depth)
                    yield from gate_boundary.jobs()
                    anchors = (layer_reserve.t.INTACT, layer_reserve.t.BASE)
                    # Obtain both maps early, then interleave deployment checks and controls.
                    yield independent.pop("independent-deliberating-" + anchors[0])
                    for width in ("intact", "cut"):
                        yield action_bridge.job(width)
                    yield from gate_prefix.jobs()
                    yield independent.pop("independent-deliberating-" + anchors[1])
                    for width in ("intact", "cut"):
                        yield reasoned_action.job(width)

                    def check_commands(keys):
                        yield from state_tools.jobs("direct", keys)
                        for name in keys:
                            yield independent.pop("independent-direct-" + name)
                            yield independent.pop("independent-deliberating-" + name)

                    # Check the smaller deployment first. Compare the two
                    # one-token edits with training the full teacher command.
                    for width in ("cut", "intact"):
                        yield action_recovery.job(width)
                        recovery_candidate = action_recovery.arms(width)[0]
                        yield from check_commands([recovery_candidate])
                        yield from layer_reserve.jobs((recovery_candidate,))
                        if width == "intact":
                            yield action_filter.job("cut")
                            filtered_cut = action_filter.arms("cut")[0]
                            yield from check_commands([filtered_cut])
                            yield from layer_reserve.jobs((filtered_cut,))
                        yield from check_commands(
                            [
                                fit.arms(width)[0]
                                for fit in (action_bridge, reasoned_action)
                            ]
                        )

                    def restore_requests(kind):
                        yield action_refit.job(kind)
                        for candidate in action_refit.arms(kind)[:2]:
                            yield from check_commands([candidate])
                            yield from layer_reserve.jobs((candidate,))

                    phases = iter(gate_phase.jobs())
                    yield next(phases)
                    yield from restore_requests("cut")
                    yield gate_exchange.job(action_bridge.source("intact"))
                    yield from phases
                    yield gate_exchange.job(action_bridge.source("cut"))
                    for control in gate_exchange.CONTROLS:
                        yield gate_exchange.job(control)
                    yield paired_stream.job()
                    yield stream_geometry.job(False)
                    yield from state_tools.jobs("direct", paired_stream.FILES)
                    for key in paired_stream.FILES:
                        yield independent.pop("independent-direct-" + key)
                    stream_runs = iter(layer_reserve.jobs(paired_stream.FILES))
                    yield next(stream_runs)
                    yield paired_stream.job(folded=True)
                    yield stream_geometry.job(True)
                    folded = tuple(state_native.STREAM)
                    yield independent.pop("independent-direct-" + state_bridge.BASE)
                    yield from state_tools.jobs("direct", folded)
                    for key in folded:
                        yield independent.pop("independent-direct-" + key)
                    yield next(stream_runs)
                    yield stream_balance.job(False)
                    balanced = tuple(card_order_fit.BALANCE)
                    weighted_fold = tuple(state_native.BALANCE)
                    yield from state_tools.jobs("direct", balanced)
                    for key in balanced:
                        yield independent.pop("independent-direct-" + key)
                    yield from stream_runs
                    transfers = iter(stream_transfer.jobs())
                    yield next(transfers)
                    yield stream_balance.job(True)
                    yield from state_tools.jobs("direct", weighted_fold)
                    for key in weighted_fold:
                        yield independent.pop("independent-direct-" + key)
                    yield from transfers

                    def physical_cut(n):
                        cuts = trajectory_cut.keys(n)
                        yield trajectory_cut.job(n)
                        yield from state_tools.jobs("direct", cuts)
                        for model in cuts:
                            yield independent.pop("independent-direct-" + model)

                    def rescale(n):
                        changed = packed_gain.keys(n)
                        yield packed_gain.job(n)
                        yield from state_tools.jobs("direct", changed)
                        for key in changed:
                            yield independent.pop("independent-direct-" + key)

                    def writers(n):
                        files = writer_distill.keys(n)
                        yield writer_distill.job(n)
                        yield writer_geometry.job(n)
                        yield from state_tools.jobs("direct", files)
                        for key in files:
                            yield independent.pop("independent-direct-" + key)

                    def fit_response(n):
                        files = writer_delta.keys(n)
                        yield writer_delta.job(n)
                        yield writer_sign.job(n, False)
                        yield from state_tools.jobs("direct", files)
                        for key in files:
                            yield independent.pop("independent-direct-" + key)

                    def swap_teacher(n):
                        files = writer_teacher.keys(n)
                        yield writer_teacher.job(n)
                        yield from writer_mask.jobs(n, "direct", "independent")
                        yield writer_sign.job(n, True)
                        yield writer_effect.job(n)
                        yield from state_tools.jobs("direct", files)
                        for key in files:
                            yield independent.pop("independent-direct-" + key)

                    def trade(n, teacher):
                        files = block_trade.keys(n, teacher)
                        yield block_trade.job(n, teacher)
                        yield from state_tools.jobs("direct", files)
                        for k in files:
                            yield independent.pop("independent-direct-" + k)

                    def undo_trade(teacher):
                        files = trade_undo.keys(teacher)
                        yield trade_undo.job(teacher)
                        yield from state_tools.jobs("direct", files)
                        for k in files:
                            yield independent.pop("independent-direct-" + k)

                    def score_trade(n, teacher):
                        files = block_trade.keys(n, teacher)
                        yield from layer_reserve.jobs(files)
                        yield from work_repeat.trials(files)

                    def request_edits(n, guide):
                        edits = argument_fit.keys(n, guide)
                        yield argument_fit.job(n, guide)
                        yield from state_tools.jobs("direct", edits)
                        for k in edits:
                            yield independent.pop("independent-direct-" + k)

                    def month_edits(n, guide):
                        edits = month_pack.keys(n, guide)
                        yield month_pack.job(n, guide)
                        yield from state_tools.jobs("direct", edits)
                        for k in edits:
                            yield independent.pop("independent-direct-" + k)

                    def angle_trial(n):
                        files = tuple(
                            k
                            for name in writer_angle.LABELS
                            for k in writer_angle.keys(n, name)
                        )
                        yield from writer_angle.jobs(n)
                        yield from state_tools.jobs("direct", files)
                        for k in files:
                            yield independent.pop("independent-direct-" + k)
                        yield from layer_reserve.jobs(files)

                    yield from physical_cut(24)
                    # Measure the same fresh pairs on both baselines before any repairs.
                    yield from work_repeat.trials(anchors)
                    yield binding_routes.teacher_job()
                    physical = iter(layer_reserve.jobs(trajectory_cut.keys(24)))
                    yield next(physical)
                    yield parcel_fit.job()
                    partners = iter(stream_pairing.jobs())
                    yield next(partners)
                    yield from state_tools.jobs("direct", parcel_fit.ARMS)
                    for key in parcel_fit.ARMS:
                        yield independent.pop("independent-direct-" + key)
                    yield next(physical)
                    native_generation = iter(stream_reason.jobs("student"))
                    yield next(native_generation)
                    yield next(native_generation)
                    yield from physical
                    yield from rescale(24)
                    deadlines = iter(stream_stop.jobs("student"))
                    yield next(deadlines)
                    yield next(deadlines)
                    yield trajectory_prompt.job(24)
                    yield next(partners)
                    scales = iter(layer_reserve.jobs(packed_gain.keys(24)))
                    yield next(scales)
                    yield next(scales)
                    yield work_cross.job("student", 1)
                    yield width_transfer.job("student")
                    yield from scales
                    yield work_cross.job("student", 2)
                    yield from writers(24)
                    written = iter(layer_reserve.jobs(writer_distill.keys(24)))
                    yield next(written)
                    yield width_transfer.job("middle")
                    yield from fit_response(24)
                    response_exports = iter(layer_reserve.jobs(writer_delta.keys(24)))
                    yield next(response_exports)
                    small_answers = iter(width_answers.jobs("student"))
                    yield next(small_answers)
                    # Check the 14B result on separate autonomous questions immediately.
                    repeat_writers = (
                        packed_gain.base(24),
                        writer_delta.keys(24)[0],
                        writer_distill.keys(24)[0],
                    )
                    yield from work_repeat.trials(repeat_writers)
                    yield writer_tools.mapping(24)
                    yield writer_mask.mapping(24)
                    yield from writer_tools.jobs(24, "direct", "independent")
                    yield from swap_teacher(24)
                    yield writer_host.mapping()
                    yield from writer_host.jobs("direct", "independent")
                    yield from writer_tools.jobs(24, "direct", "first")
                    yield from writer_mask.jobs(24, "direct", "first")
                    yield from writer_host.jobs("direct", "first")
                    yield writer_cross.job(24, "14B")
                    yield from trade(24, "14B")
                    yield from trade(24, "8B")
                    yield from undo_trade("14B")
                    yield native_actions.job("dense")
                    yield native_actions.job("middle")
                    # Compare with 117 solved tool tasks under the 768-token policy.
                    long_tools = (
                        repeat_writers[0],
                        block_trade.keys(24, "14B")[0],
                        block_trade.keys(24, "8B")[0],
                        *repeat_writers[1:],
                        *writer_teacher.keys(24)[:2],
                        block_trade.keys(24, "14B")[1],
                        block_trade.keys(24, "8B")[1],
                        *trade_undo.keys("14B"),
                    )
                    yield independent.pop("independent-deliberating-" + long_tools[0])
                    yield from trade(24, "14B-matched")
                    yield card_parity.job(block_trade.w.pg.base(24))
                    yield card_parity.job(block_trade.keys(24, "14B-matched")[0])
                    yield from trade(24, "14B-pooled")
                    yield card_parity.job(block_trade.keys(24, "14B-pooled")[0])
                    yield from trade(24, "14B-contrast")
                    yield card_parity.job(block_trade.keys(24, "14B-contrast")[0])
                    yield month_trace.job(month_trace.SOURCE)
                    yield from month_edits(24, "14B-matched")
                    yield from month_depth.jobs()
                    yield month_stages.job()
                    yield from request_edits(24, "14B")
                    yield from request_edits(24, "8B")
                    for guide in ("8B", "14B"):
                        endings = request_stop.keys(guide)
                        yield request_stop.job(guide)
                        yield from state_tools.jobs("direct", endings)
                        for k in endings:
                            yield independent.pop("independent-direct-" + k)

                    def guarded(teacher, width=24):
                        models = preserve_search.keys(teacher, width)
                        yield preserve_search.job(teacher, width)
                        yield from state_tools.jobs("direct", models)
                        for name in models:
                            yield independent.pop("independent-direct-" + name)

                    yield from guarded("14B")
                    # Check for reasoning regressions before spending the rest of the
                    # run comparing argument choices on the development catalog.
                    for teacher in argument_fit.GUIDES:
                        selected = argument_fit.keys(24, teacher)[0]
                        yield from layer_reserve.jobs((selected,))
                        if teacher == "8B":
                            sites = (web_exchange.EARLY, web_exchange.LATE)
                            yield web_exchange.job()
                            yield from state_tools.jobs("direct", sites)
                            for name in sites:
                                yield independent.pop("independent-direct-" + name)
                            yield from guarded("8B")
                            yield from physical_cut(14)
                            # Verify the short-budget collapse before fitting the small cut.
                            small_base = block_trade.w.pg.base(14)
                            yield independent.pop(
                                "independent-deliberating-" + small_base
                            )
                            yield from layer_reserve.jobs((small_base,))
                            for role in ("student", "middle", "dense"):
                                yield refit_transfer.job(role)
                            for guide in web_reverse.ARMS:
                                reversed_files = web_reverse.keys(guide)
                                yield web_reverse.job(guide)
                                yield from state_tools.jobs("direct", reversed_files)
                                for name in reversed_files:
                                    yield independent.pop("independent-direct-" + name)
                            yield refit_transfer.job("teacher")
                            # Repeat each edit before comparing independent deployments.
                            for samples in (
                                evidence_scales.ARMS,
                                evidence_scales.RAISED,
                                evidence_scales.BORROW,
                            ):
                                for guide in samples:
                                    yield evidence_scales.job(guide)
                                for group in zip(
                                    *(evidence_scales.keys(g) for g in samples),
                                    strict=True,
                                ):
                                    for name in group:
                                        yield from state_tools.jobs("direct", (name,))
                                        yield independent.pop(
                                            "independent-direct-" + name
                                        )
                            for width in (14, 24):
                                repair_files = projection_refit.keys(width)
                                yield projection_refit.job(width)
                                yield from state_tools.jobs("direct", repair_files)
                                for name in repair_files:
                                    yield independent.pop("independent-direct-" + name)
                            # Both 24-block repairs completed six short searches.
                            # Check the retained reasoning and longer searches
                            # before the less selective diagnostic controls.
                            _, frozen, flowing = projection_refit.keys(24)
                            responses = {j.key: j for j in exchange_answers.jobs()}
                            for guide in command_margin.SOURCES:
                                yield command_margin.job(guide)
                                if guide == "wide":
                                    # Check the behavioral prediction on both widths
                                    # as soon as the paired layer screens are ready.
                                    yield responses.pop("exchange-answer-inputs")
                                    for k in ("teacher", exchange_answers.z.t.INTACT):
                                        yield responses.pop("exchange-answer-" + k)
                                    for n in (24, 14):
                                        yield responses.pop(
                                            "exchange-answer-"
                                            + projection_refit.pg.base(n)
                                        )
                                        for k in projection_exchange.keys(n)[:2]:
                                            yield responses.pop("exchange-answer-" + k)
                                for name in command_margin.keys(guide):
                                    yield from state_tools.jobs("direct", (name,))
                                    yield independent.pop("independent-direct-" + name)
                                if guide in ("14B", "8B"):
                                    candidate = frozen if guide == "14B" else flowing
                                    yield from layer_reserve.jobs((candidate,))
                                    yield independent.pop(
                                        "independent-deliberating-" + candidate
                                    )
                                    if guide == "8B":
                                        yield projection_exchange.job(24)
                                    yield from work_repeat.trials((candidate,))
                                    if guide == "8B":
                                        for name in projection_exchange.keys(24):
                                            yield from state_tools.jobs(
                                                "direct", (name,)
                                            )
                                            yield independent.pop(
                                                "independent-direct-" + name
                                            )
                                        yield projection_exchange.job(14)
                                        for name in projection_exchange.keys(14):
                                            yield from state_tools.jobs(
                                                "direct", (name,)
                                            )
                                            yield independent.pop(
                                                "independent-direct-" + name
                                            )
                            yield transfer_exchange.job("student")

                            def ranked_file(name, pending=responses):
                                yield deletion_cost.job(name)
                                yield from state_tools.jobs("direct", (name,))
                                yield independent.pop("independent-direct-" + name)
                                yield pending.pop("exchange-answer-" + name)

                            def ranked_tools(name):
                                yield from state_tools.jobs("deliberating", (name,))
                                yield independent.pop(
                                    "independent-deliberating-" + name
                                )

                            def crossed_controls(width, pending=responses):
                                raw, matched, repack = deletion_cost.controls(width)
                                if raw != capacity_cross.LO:
                                    yield from ranked_file(raw)
                                yield from ranked_file(matched)
                                # Rebuild the existing repack in temporary storage.
                                # Its tool and broader reasoning jobs already exist.
                                yield deletion_cost.job(repack)
                                yield pending.pop("exchange-answer-" + repack)

                            yield selection_matched.job(24)
                            energy, fixed, repeated = deletion_cost.keys(24)
                            yield from ranked_file(energy)
                            yield selection_matched.job(14)
                            # The first individual ranking recovered 14 teacher matches
                            # and lost one relative to the block cut. Isolate the fit,
                            # test two broader panels and check the next smaller width.
                            yield responses.pop("exchange-answer-" + frozen)
                            yield from layer_reserve.jobs((energy,))
                            yield from ranked_file(deletion_cost.key(14, "impact"))
                            yield from crossed_controls(24)
                            yield from work_repeat.trials((energy,))
                            yield restore_web.job()
                            for name in restore_web.FILES:
                                yield from state_tools.jobs("direct", (name,))
                                yield independent.pop("independent-direct-" + name)
                            yield from command_starts.jobs(
                                (
                                    energy,
                                    deletion_cost.key(24, "rawindividual"),
                                    *restore_web.FILES,
                                )
                            )
                            for name in restore_web.FILES:
                                yield responses.pop("exchange-answer-" + name)
                            yield continue_command.job()
                            for name in continue_command.FILES:
                                yield from state_tools.jobs("direct", (name,))
                                yield independent.pop("independent-direct-" + name)
                            continuation = continue_command.FILES[0]
                            yield from command_starts.jobs((continuation,))
                            yield responses.pop("exchange-answer-" + continuation)
                            # Refitting just the four selected projections kept 21
                            # teacher matches and completed 13 searches. Check both
                            # broader reasoning sets before lower-priority controls.
                            reverse = restore_web.FILES[-1]
                            unfitted = restore_web.RAW
                            yield from layer_reserve.jobs((reverse, unfitted))
                            yield channel_policy.job()
                            for name in channel_policy.FILES:
                                yield from state_tools.jobs("direct", (name,))
                                yield independent.pop("independent-direct-" + name)
                            yield from work_repeat.trials((reverse, unfitted))
                            yield rule_switch.prepare()
                            yield rule_sites.job()
                            yield rule_switch.trial("teacher", "train")
                            # Export the three fixed teaching conditions before
                            # asking the reference any of the evaluation questions.
                            for name in rule_switch.FILES:
                                yield rule_fit.job(name)
                            yield rule_product.job()
                            yield rule_switch.trial("teacher")
                            yield rule_split.job()
                            yield rule_switch.trial(rule_switch.INTACT)
                            yield rule_switch.trial(rule_switch.BASE)
                            yield rule_direct.job("teacher")
                            for name in (rule_switch.INTACT, rule_switch.BASE):
                                yield rule_direct.job(name)
                            rule_edits = (*rule_switch.ADAPTERS, *rule_product.FILES)
                            for name in rule_edits:
                                yield rule_direct.job(name)
                            yield rule_trace.job()
                            for name in rule_edits:
                                yield from state_tools.jobs("direct", (name,))
                                yield independent.pop("independent-direct-" + name)
                            rotations = list(rule_names.jobs())
                            # Check both partial recoveries against the same
                            # recipient, parent and equal-rank controls on
                            # reasoning and interactive games before more fits.
                            early_rules = (
                                rule_split.PARENT,
                                rule_match.COMMAND,
                                rule_split.REST,
                                rule_split.KEEP,
                                rule_match.FLIP,
                                rule_split.SVD,
                            )
                            remaining_rules = tuple(
                                k for k in rule_switch.ALL if k not in early_rules
                            )
                            game_checks = (
                                rule_subset.CONTROL,
                                rule_subset.KEEP,
                                rule_subset.PARENT,
                            )
                            later_checks = tuple(
                                k for k in remaining_rules if k not in game_checks
                            )
                            later = {
                                model: task
                                for model, task in zip(
                                    rule_names.FILES, rotations[1:], strict=True
                                )
                                if model in rule_switch.BALANCE
                                or model in rule_switch.PROTECT
                                or model in rule_switch.MATCH
                                or model in rule_switch.BLEND
                                or model in rule_switch.FACTORS
                                or model in rule_switch.REFITS
                                or model in rule_switch.CENTER
                            }
                            yield from rotations[:3]
                            for name in rule_edits:
                                yield rule_switch.trial(name)
                                if name == rule_split.PARENT:
                                    yield from (
                                        t
                                        for t in rotations[3:]
                                        if t not in later.values()
                                    )
                                    for changed in rule_switch.BALANCE:
                                        yield rule_fit.job(changed)
                                    for changed in rule_switch.BALANCE:
                                        yield rule_direct.job(changed)
                                    for changed in rule_switch.BALANCE:
                                        yield later[changed]
                                    for changed in rule_switch.BALANCE:
                                        yield from state_tools.jobs(
                                            "direct", (changed,)
                                        )
                                        yield independent.pop(
                                            "independent-direct-" + changed
                                        )
                                if name == "rule-reversed":
                                    yield rule_protect.job()
                                    for changed in rule_switch.PROTECT:
                                        yield rule_direct.job(changed)
                                    for changed in rule_switch.PROTECT:
                                        yield from state_tools.jobs(
                                            "direct", (changed,)
                                        )
                                        yield independent.pop(
                                            "independent-direct-" + changed
                                        )
                                    yield from command_starts.jobs(command_starts.RULES)
                                    for changed in rule_switch.PROTECT:
                                        yield later[changed]
                                    yield rule_switch.trial(rule_protect.SEARCH)
                                    yield rule_match.job()
                                    for changed in rule_switch.MATCH:
                                        yield rule_direct.job(changed)
                                    for changed in rule_switch.MATCH:
                                        yield from state_tools.jobs(
                                            "direct", (changed,)
                                        )
                                        yield independent.pop(
                                            "independent-direct-" + changed
                                        )
                                        yield from command_starts.jobs((changed,))
                                    for changed in rule_switch.MATCH:
                                        yield later[changed]
                                    yield rule_switch.trial(rule_match.COMMAND)
                                    yield rule_switch.trial(rule_match.FLIP)
                                if name == rule_split.SVD:
                                    yield from layer_reserve.jobs(early_rules[:1])
                                    yield rule_blend.job()
                                    yield from layer_reserve.jobs(early_rules[1:2])
                                    choices = list(rule_choice.jobs())
                                    for changed in rule_switch.BLEND:
                                        yield rule_direct.job(changed)
                                    for changed in rule_switch.BLEND:
                                        yield from state_tools.jobs(
                                            "direct", (changed,)
                                        )
                                        yield independent.pop(
                                            "independent-direct-" + changed
                                        )
                                        yield from command_starts.jobs((changed,))
                                        if changed == rule_blend.FIT:
                                            yield choices[0]
                                            yield choice_response.job()
                                            yield from layer_reserve.jobs(
                                                early_rules[2:3]
                                            )
                                        if changed == rule_blend.SWAP:
                                            yield capacity_mix.job()
                                            yield from capacity_live.jobs("direct")
                                    yield from choices[1:]
                                    replication = list(fresh_rank.jobs())
                                    for changed in rule_switch.BLEND:
                                        yield rule_switch.trial(changed)
                                        if changed == rule_blend.AVG:
                                            yield from ranked_file(capacity_cross.LO)
                                            yield capacity_cross.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.RAW
                                            )
                                            yield channel_joint.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.UNIFORM
                                            )
                                            yield capacity_lessons.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.LESSON
                                            )
                                            uniform_runs = list(
                                                capacity_live.jobs(
                                                    "repeat", capacity_mix.UNIFORM
                                                )
                                            )
                                            yield uniform_runs[0]
                                            yield capacity_codes.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.LEVELS
                                            )
                                            yield from uniform_runs[1:]
                                            yield from capacity_starts.jobs()
                                            yield from replication[:2]
                                            yield from capacity_space.jobs()
                                            yield from capacity_order.jobs(
                                                capacity_space.FILES
                                            )
                                            yield capacity_prefix.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.PREFIX
                                            )
                                            yield from capacity_starts.jobs(
                                                capacity_mix.PREFIX
                                            )
                                            yield from capacity_order.jobs(
                                                (
                                                    channel_joint.BASE,
                                                    capacity_codes.REVERSE,
                                                    *capacity_mix.PREFIX,
                                                )
                                            )
                                            yield replication[2]
                                            uniform_fresh = list(
                                                capacity_live.jobs(
                                                    "fresh", capacity_mix.UNIFORM
                                                )
                                            )
                                            yield uniform_fresh[0]
                                            yield evidence_match.job()
                                            yield evidence_weight.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.MATCH
                                            )
                                            yield from uniform_fresh[1:]
                                            yield evidence_gain.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.GAIN
                                            )
                                            yield channel_wide.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.WIDE_JOINT
                                            )
                                            yield gain_routes.job()
                                            yield from capacity_live.jobs(
                                                "direct", capacity_mix.ROUTES
                                            )
                                            yield from evidence_match_live.jobs(
                                                evidence_match_live.PREVIOUS
                                            )
                                            yield from capacity_native.jobs()
                                            yield from capacity_native.jobs(
                                                extended=True
                                            )
                                            yield channel_contrast.job(19)
                                            individual = fresh_rank.marker(
                                                capacity_cross.HI
                                            )
                                            yield next(
                                                j
                                                for j in replication
                                                if j.marker == individual
                                            )
                                            yield from capacity_live.jobs(
                                                "fresh", [channel_wide.JOINT]
                                            )
                                            yield channel_contrast.job(19, timing=True)
                                            yield from capacity_live.jobs(
                                                "fresh", [channel_wide.SIGN]
                                            )
                                            # Read out the two frozen timing controls on the
                                            # same behavioral panel before fitting more files.
                                            for task in ("direct", "fresh"):
                                                yield from capacity_live.jobs(
                                                    task,
                                                    channel_contrast.keys(
                                                        19, timing=True
                                                    ),
                                                )
                                            yield channel_contrast.job(24)
                                            yield rule_work.job()
                                            for name in rule_switch.PROCESS:
                                                yield rule_fit.job(name)
                                                yield rule_switch.trial(name)
                                                yield rule_direct.job(name)
                                                yield from state_tools.jobs(
                                                    "direct", (name,)
                                                )
                                                yield independent.pop(
                                                    "independent-direct-" + name
                                                )
                                            yield channel_contrast.job(24, timing=True)
                                            yield rule_reuse.job()
                                            for name in rule_switch.REUSE:
                                                yield from state_tools.jobs(
                                                    "direct", (name,)
                                                )
                                                yield independent.pop(
                                                    "independent-direct-" + name
                                                )
                                            for name in rule_switch.REUSE:
                                                yield rule_switch.trial(name)
                                                yield rule_direct.job(name)
                                            yield from command_starts.jobs(
                                                command_starts.CALCULATION
                                            )
                                            yield rule_null.job()
                                            for name in rule_switch.NULL:
                                                yield from state_tools.jobs(
                                                    "direct", (name,)
                                                )
                                                yield independent.pop(
                                                    "independent-direct-" + name
                                                )
                                                yield rule_switch.trial(name)
                                                yield rule_direct.job(name)
                                            transfer_trials = dict(
                                                zip(
                                                    rule_fresh.FILES,
                                                    rule_fresh.jobs(),
                                                    strict=True,
                                                )
                                            )
                                            for task in ("direct", "fresh"):
                                                if task == "fresh":
                                                    for name in (
                                                        rule_switch.BASE,
                                                        rule_work.VALID,
                                                        *rule_switch.NULL,
                                                    ):
                                                        yield transfer_trials.pop(name)
                                                    yield rule_cross.job()
                                                    yield rule_subset.job()
                                                    yield rule_baseline.job()
                                                    for name in rule_switch.rm.SUBSET:
                                                        yield from state_tools.jobs(
                                                            "direct", (name,)
                                                        )
                                                        yield independent.pop(
                                                            "independent-direct-" + name
                                                        )
                                                    for name in rule_switch.rm.SUBSET:
                                                        yield transfer_trials.pop(name)
                                                    yield channel_feedback.job()
                                                    yield from capacity_live.jobs(
                                                        "direct", capacity_mix.FEEDBACK
                                                    )
                                                    yield record_donor.job()
                                                    yield record_transfer.job()
                                                    yield from capacity_live.jobs(
                                                        "direct", capacity_mix.RECORD
                                                    )
                                                    yield from evidence_match_live.jobs(
                                                        capacity_mix.RECORD
                                                    )
                                                    yield record_return.job()
                                                    yield from capacity_live.jobs(
                                                        "direct", capacity_mix.RETURN
                                                    )
                                                    yield from evidence_match_live.jobs(
                                                        capacity_mix.RETURN
                                                    )
                                                    yield from record_return.trials()
                                                    for name in rule_switch.rm.SUBSET:
                                                        yield rule_switch.trial(name)
                                                        yield rule_direct.job(name)
                                                    yield rule_factor.job()
                                                    yield from capacity_live.jobs(
                                                        "fresh", capacity_mix.FEEDBACK
                                                    )
                                                    for name in rule_switch.FACTORS:
                                                        yield rule_direct.job(name)
                                                    for name in rule_switch.FACTORS:
                                                        yield later[name]
                                                    yield from rule_structure.early()
                                                    yield rule_invariant.job()
                                                    for name in rule_switch.INVARIANT:
                                                        yield rule_direct.job(name)
                                                        yield rule_structure.job(
                                                            name, 24
                                                        )
                                                    yield rule_cross.job(
                                                        rule_cross.FOURTEEN
                                                    )
                                                    for name in game_checks:
                                                        yield from layer_reserve.jobs(
                                                            (name,)
                                                        )
                                                        yield from work_repeat.trials(
                                                            (name,)
                                                        )
                                                    yield rule_rewrite.prepare()
                                                    yield rule_transplant.job()
                                                    for name in rule_rewrite.FILES[:-1]:
                                                        if name not in rule_switch.SIGNED | rule_switch.STRENGTH:
                                                            yield rule_rewrite.job(name, 24)
                                                    yield from rule_structure.matched()
                                                    yield rule_repair.job()
                                                    for name in rule_repair.RANKS:
                                                        yield from state_tools.jobs(
                                                            "direct", (name,)
                                                        )
                                                        yield independent.pop(
                                                            "independent-direct-" + name
                                                        )
                                                        yield rule_switch.trial(name)
                                                        yield rule_direct.job(name)
                                                    yield from command_starts.jobs(
                                                        command_starts.REPAIRS
                                                    )
                                                    yield from command_replay.jobs()
                                                    for name in rule_switch.INVARIANT:
                                                        yield later[name]
                                                    for name in (
                                                        *rule_switch.FACTORS,
                                                        *rule_switch.INVARIANT,
                                                    ):
                                                        yield from state_tools.jobs(
                                                            "direct", (name,)
                                                        )
                                                        yield independent.pop(
                                                            "independent-direct-" + name
                                                        )
                                                    yield channel_source.job()
                                                    for check in ("direct", "fresh"):
                                                        yield from capacity_live.jobs(
                                                            check,
                                                            capacity_mix.SOURCE_INPUTS,
                                                        )
                                                    yield channel_amplitude.job()
                                                    yield from capacity_live.jobs(
                                                        "direct", capacity_mix.AMPLITUDE
                                                    )
                                                    yield rule_rewrite.job(
                                                        "teacher", 768
                                                    )
                                                    yield from capacity_live.jobs(
                                                        "fresh",
                                                        (
                                                            channel_amplitude.PLAIN,
                                                            channel_amplitude.PAIRED,
                                                        ),
                                                    )
                                                    yield channel_transfer.job()
                                                    yield from capacity_live.jobs(
                                                        "direct", capacity_mix.TRANSFER
                                                    )
                                                    yield from capacity_live.jobs(
                                                        "fresh", (channel_amplitude.ROTATE,)
                                                    )
                                                    yield channel_drift.job()
                                                    yield from capacity_live.jobs(
                                                        "fresh", channel_transfer.ALIGNED
                                                    )
                                                    yield channel_phase.job()
                                                    yield from capacity_live.jobs(
                                                        "direct", capacity_mix.PHASE
                                                    )
                                                    # Compare the same two students at
                                                    # both budgets before further edits.
                                                    for name in rule_stage.FILES:
                                                        yield rule_rewrite.job(name, 768)
                                                    # Check the physical 2.69B file before the longer
                                                    # diagnostic runs that exchange entire work histories.
                                                    for n in channel_slots.SIZES:
                                                        yield channel_slots.job(n)
                                                        yield from capacity_live.jobs(
                                                            "direct",
                                                            [
                                                                channel_slots.key(n, method)
                                                                for method in channel_slots.METHODS
                                                            ],
                                                        )
                                                        if n == 24:
                                                            yield from capacity_live.jobs(
                                                                "fresh",
                                                                (channel_slots.key(n, "anchor"),),
                                                            )
                                                            yield rule_stage.job("structure")
                                                            yield rule_stage.job("rewrite")
                                                            yield rule_pool.job()
                                                    for n in channel_slots.SIZES:
                                                        yield channel_consensus.job(n)
                                                        yield from capacity_live.jobs(
                                                            "direct",
                                                            [
                                                                channel_consensus.key(n, method)
                                                                for method in channel_consensus.METHODS
                                                            ],
                                                        )
                                                    yield from capacity_live.jobs(
                                                        "fresh",
                                                        (
                                                            channel_slots.key(19, "anchor"),
                                                            channel_consensus.key(24, "agree"),
                                                        ),
                                                    )
                                                    yield channel_geometry.job()
                                                    yield from capacity_live.jobs(
                                                        "fresh",
                                                        (channel_consensus.key(19, "agree"),),
                                                    )
                                                    # Compare physical instruction gates with the clue readout test.
                                                    yield rule_signed.job()
                                                    for name in rule_switch.SIGNED:
                                                        yield rule_direct.job(name)
                                                        yield rule_structure.job(name, 24)
                                                        yield rule_rewrite.job(name, 24)
                                                    for n in channel_slots.SIZES:
                                                        yield channel_vote.job(n)
                                                        yield from capacity_live.jobs(
                                                            "direct",
                                                            [
                                                                channel_vote.key(n, method)
                                                                for method in channel_vote.METHODS
                                                            ],
                                                        )
                                                    yield rule_confirm.prepare()
                                                    yield rule_strength.job()
                                                    for name in rule_switch.STRENGTH:
                                                        yield rule_direct.job(name)
                                                        yield rule_structure.job(name, 24)
                                                        yield rule_rewrite.job(name, 24)
                                                    for name in rule_switch.SIGNED | rule_switch.STRENGTH:
                                                        yield from state_tools.jobs(
                                                            "direct", (name,)
                                                        )
                                                        yield independent.pop(
                                                            "independent-direct-" + name
                                                        )
                                                        yield later[name]
                                                    for name in rule_confirm.FILES[:-1]:
                                                        yield rule_confirm.job(name, 24)
                                                    for n in channel_slots.SIZES:
                                                        yield from capacity_starts.jobs(
                                                            [channel_vote.sources(n)[0]]
                                                            + [channel_vote.key(n, method) for method in channel_vote.METHODS]
                                                        )
                                                    yield rule_end.job()
                                                    yield rule_center.job()
                                                    for name in rule_switch.CENTER:
                                                        yield rule_direct.job(name)
                                                    yield rule_quartet.prepare()
                                                    for name in rule_quartet.FILES[:-1]:
                                                        yield rule_quartet.job(name, 24)
                                                    yield rule_timed.prepare()
                                                    yield rule_timed.job()
                                                    yield rule_confirm.job("teacher", 768)
                                                    yield rule_deliberation.job("Confirmation")
                                                    for key in verb_boundary.BASES:
                                                        yield verb_boundary.job(key)
                                                    for n in channel_slots.SIZES:
                                                        yield verb_rows.job(n)
                                                        matched = [verb_rows.key(n, "matched")]
                                                        yield from capacity_live.jobs("direct", matched)
                                                        yield from capacity_starts.jobs(matched)
                                                    yield rule_duration.job("Confirmation")
                                                    for n in channel_slots.SIZES:
                                                        yield verb_switch.job(n)
                                                    yield rule_brief.job("Confirmation")
                                                    yield early_reply.job("Confirmation")
                                                    for method in ("pooled", "reversed"):
                                                        for n in channel_slots.SIZES:
                                                            control = [verb_rows.key(n, method)]
                                                            yield from capacity_live.jobs("direct", control)
                                                            yield from capacity_starts.jobs(control)
                                                    yield rule_quartet.job("teacher", 768)
                                                    yield season_trial.job("prepare")
                                                    for method in ("pooled", "reversed"):
                                                        yield verb_switch.job(24, method)
                                                    yield season_trial.job("24-matched")
                                                    yield season_trial.job("teacher")
                                                    yield verb_factor.job(24, "prior")
                                                    yield verb_four.job()
                                                    for method in ("pooled", "reversed"):
                                                        yield season_trial.job("24-" + method)
                                                    yield verb_format.job("season", "base")
                                                    yield verb_factor.job(24, "season")
                                                    yield rule_deliberation.job("Fourth")
                                                    yield verb_style.job()
                                                    yield verb_format.job("season", "third")
                                                    yield verb_four_trial.job("protected")
                                                    yield verb_style_trial.job("paired")
                                                    yield rule_duration.job("Fourth")
                                                    yield rule_guidance.job()
                                                    yield verb_style_copies.job("paired", "season")
                                                    yield rule_align.job()
                                                    yield rule_fifth.prepare()
                                                    yield rule_forecast.job()
                                                    for method in rule_align_trial.FILES:
                                                        yield rule_align_trial.job(method)
                                                    yield rule_quartet.job(rule_quartet.r.INTACT, 768)
                                                    yield rule_align_trial.job("same", "Fourth")
                                                    yield rule_width.job("Fourth", "raw24")
                                                    for method in rule_fifth.SHORT[:2]:
                                                        yield rule_fifth.job(method, 24)
                                                    for method in rule_fifth.LONG:
                                                        yield rule_fifth.job(method, 768)
                                                    yield rule_bridge.job()
                                                    for method in rule_bridge_trial.FILES[:3]:
                                                        yield rule_bridge_trial.job(method)
                                                        if method in rule_bridge_general.FILES:
                                                            yield rule_bridge_general.job(method, "direct")
                                                    yield rule_compose.job()
                                                    for compose_method, compose_task in rule_compose_trial.TRIALS:
                                                        yield rule_compose_trial.job(compose_method, compose_task)
                                                    yield rule_compose_mute.job()
                                                    for ablation in rule_compose_mute.FIELDS:
                                                        yield rule_compose_trial.job(ablation, "tools")
                                                    for method in rule_fifth.SHORT[2:]:
                                                        yield rule_fifth.job(method, 24)
                                                    yield rule_fifth.job("teacher", 768)
                                                    yield rule_tool_gate.job()
                                                    yield rule_tool_codes.job()
                                                    yield rule_opening.job()
                                                    for gate_test in ("tools", "logic"):
                                                        for gate_pair in zip(rule_tool_gate.METHODS, rule_tool_codes.METHODS, strict=True):
                                                            for gate_method in gate_pair:
                                                                yield rule_compose_trial.job(gate_method, gate_test)
                                                    for transfer_file in rule_tool_general.PRIMARY:
                                                        yield rule_tool_general.job(transfer_file, "season")
                                                    for boundary_panel in rule_boundary.TRAIN:
                                                        yield rule_boundary.job(boundary_panel)
                                                    yield rule_boundary.job("Fifth")
                                                    yield rule_time_gate.job()
                                                    yield rule_time_replay.job()
                                                    yield rule_shield_inputs.job()
                                                    for shield_panel in rule_shield_capture.TRAIN:
                                                        yield rule_shield_capture.job(shield_panel)
                                                    yield rule_shield.job()
                                                    for shield_test in ('tools', 'Fifth', 'logic'):
                                                        for shield_method in rule_shield.METHODS:
                                                            yield rule_time_gate_trial.job(shield_method, shield_test)
                                                        if shield_test == "Fifth":
                                                            yield rule_readout.job()
                                                            yield rule_people.job()
                                                            for people_panel in ("Fifth", *rule_boundary.TRAIN):
                                                                yield rule_people_trial.job(people_panel)
                                                    yield rule_sixth.prepare()
                                                    for key_panel in rule_keys.PANELS:
                                                        yield rule_keys.job(key_panel)
                                                    yield rule_covary.job()
                                                    yield rule_covary_trial.job()
                                                    for sixth_file in rule_sixth.STATIC:
                                                        yield rule_sixth.job(sixth_file)
                                                    for sixth_file in rule_sixth.STATIC:
                                                        yield rule_recovery.job(sixth_file)
                                                    yield rule_seventh.job("inputs")
                                                    yield rule_stream_pack.job()
                                                    for stream_panel in rule_stream.PANELS:
                                                        yield rule_stream.job(stream_panel)
                                                    yield rule_stream_guard.job()
                                                    yield rule_energy.job()
                                                    yield rule_energy_trial.job()
                                                    for sixth_file in (*rule_sixth.SWAP, "teacher"):
                                                        yield rule_sixth.job(sixth_file)
                                                    yield rule_seventh.job("teacher")
                                                    yield rule_depth_trial.fit.t.job()
                                                    yield rule_depth_trial.fit.job()
                                                    yield rule_depth_trial.pair.job()
                                                    for depth_task in ("short", "tools"):
                                                        for depth_arm in rule_depth_trial.ALL:
                                                            yield rule_depth_trial.job(depth_arm, depth_task)
                                                    for transfer_file in (rule_compose.BOTH, "project"):
                                                        yield rule_tool_general.job(transfer_file, "fresh")
                                                    yield rule_gaps.job()
                                                    yield rule_depth_trial.distributed.job()
                                                    yield rule_gaps_transfer.job()
                                                    yield rule_joint.job()
                                                    yield rule_joint_trial.fit.job()
                                                    for layout in rule_depth_trial.distributed.ARMS:
                                                        yield rule_depth_trial.job(layout, "short")
                                                    for layout in rule_joint_trial.fit.ARMS:
                                                        yield rule_joint_trial.job(layout, "direct")
                                                    yield rule_joint_replay.job()
                                                    yield rule_joint_trial.isolate.job()
                                                    for isolate in rule_joint_trial.isolate.ARMS:
                                                        yield rule_joint_trial.job(isolate, "direct")
                                                    yield rule_joint_trial.parts.job()
                                                    for part in rule_joint_trial.parts.ARMS:
                                                        yield rule_joint_trial.job(part, "direct")
                                                    yield rule_joint_trial.protect.scan_job()
                                                    yield rule_joint_trial.protect.job()
                                                    for layout in rule_joint_trial.protect.ARMS:
                                                        yield rule_joint_trial.job(layout, "direct")
                                                    yield rule_chain_states.job()
                                                    for layout in rule_joint_year.SPECIAL:
                                                        yield rule_joint_year.job(layout)
                                                    for removed in rule_joint_trial.protect.DEPTHS:
                                                        yield rule_joint_trial.chain.job(removed)
                                                        for method in ("local", "chain"):
                                                            yield rule_joint_trial.job(method + str(removed), "direct")
                                                    yield rule_joint_trial.crossed.job()
                                                    for layout in rule_joint_year.REPAIRS:
                                                        yield rule_joint_year.job(layout)
                                                    for mixed in rule_joint_trial.crossed.ARMS:
                                                        yield rule_joint_trial.job(mixed, "direct")
                                                    for mixed in rule_joint_trial.crossed.ARMS:
                                                        yield rule_joint_year.job(mixed)
                                                    for depth_arm in rule_depth_trial.ALL:
                                                        yield rule_depth_trial.job(depth_arm, "fresh")
                                                    yield rule_band.job()
                                                    yield rule_joint_trial.bands.job()
                                                    for band in rule_joint_trial.bands.ARMS:
                                                        yield rule_joint_trial.job(band, "direct")
                                                    for band in rule_joint_trial.bands.ARMS:
                                                        yield rule_joint_year.job(band)
                                                    yield rule_band_work.job("repeat")
                                                    for card_model in rule_card_trace.ARMS:
                                                        yield rule_card_trace.job(card_model)
                                                        yield rule_card_probe.job(card_model)
                                                    yield rule_card_live.w.job()
                                                    for layout in rule_joint_year.REPAIRS:
                                                        if layout not in ("low4","local4","chain4"):
                                                            yield rule_joint_trial.job(layout, "fresh")
                                                        if layout == "chain2":
                                                            for evidence_panel in rule_card_live.PANELS:
                                                                for edit_key in rule_card_live.ARMS:
                                                                    yield rule_card_live.job(edit_key, evidence_panel)
                                                            for path_edit in rule_card_path.ARMS:
                                                                yield rule_card_path.job(path_edit)
                                                            yield rule_card_live.w.job(late=True)
                                                            for evidence_panel in rule_card_live.PANELS:
                                                                for edit_key in rule_card_live.LATE:
                                                                    yield rule_card_live.job(edit_key, evidence_panel)
                                                            yield rule_joint_trial.job(rule_card_live.w.BASE, "fresh")
                                                            yield rule_card_grid.job()
                                                            yield rule_card_interaction.job()
                                                            yield rule_card_shift.job()
                                                            yield rule_card_grid.job("repeat")
                                                            yield rule_card_interaction.job("repeat")
                                                            for card_regression in rule_card_fresh.ARMS:
                                                                yield rule_card_fresh.job(card_regression)
                                                                if card_regression == "late-write4":
                                                                    for evidence_panel in rule_card_live.PANELS:
                                                                        for edit_key in rule_card_live.GRID:
                                                                            yield rule_card_live.job(edit_key, evidence_panel)
                                                                    yield rule_card_live.follow.job(collect=True)
                                                                    yield rule_card_live.follow.job()
                                                                    for evidence_panel in rule_card_live.PANELS:
                                                                        for edit_key in rule_card_live.INTACT:
                                                                            yield rule_card_live.job(edit_key, evidence_panel)
                                                                    yield rule_card_prefix.job()
                                                                    yield rule_card_live.guard.job()
                                                                    yield rule_card_external.job()
                                                                    yield rule_card_fresh.job("intact-plain")
                                                                    yield rule_card_fresh.job(rule_card_fresh.RERUN)
                                                                    for evidence_panel in rule_card_live.PANELS:
                                                                        for edit_key in rule_card_live.GUARD:
                                                                            yield rule_card_live.job(edit_key,evidence_panel)
                                                                    yield rule_card_fresh.job("guard-match")
                                                                    yield rule_joint_trial.factor.job()
                                                                    yield rule_joint_trial.factor.test_job()
                                                                    for option in rule_joint_trial.factor.ARMS:
                                                                        yield rule_joint_trial.job(option,"direct")
                                                                    yield rule_span.inputs.job()
                                                                    yield rule_joint_trial.job("low4", "fresh")
                                                                    yield rule_span.scan_job()
                                                                    yield rule_joint_trial.span.job()
                                                                    yield rule_joint_trial.span.job(test=True)
                                                                    yield rule_span_read.job(make=True)
                                                                    for span_layout in rule_span.ARMS:
                                                                        yield rule_joint_trial.job(span_layout,"direct")
                                                                    yield rule_span_read.job()
                                                                    for option in rule_joint_trial.factor.ARMS:
                                                                        yield rule_joint_trial.job(option,"fresh")
                                                                    for recipient in rule_restore_trace.BASES:
                                                                        yield rule_restore_trace.job(recipient)
                                                                        yield rule_restore_fit.job(recipient)
                                                                        yield rule_restore_replay.job(recipient)
                                                                    for recipient in rule_restore_trace.BASES:
                                                                        yield rule_card_live.job(recipient+"-phase","direct")
                                                                    for option in rule_joint_trial.factor.ARMS:
                                                                        yield rule_joint_year.job(option)
                                                                    yield rule_joint_trial.cube.job()
                                                                    yield rule_joint_trial.cube.job(test=True)
                                                                    for recipient in rule_restore_trace.BASES:
                                                                        yield rule_restore_replay.parts.job(recipient)
                                                                        yield rule_restore_replay.job(recipient,rule_restore_replay.parts)
                                                                    for recipient in rule_restore_trace.BASES:
                                                                        for repair_suffix in (*rule_restore_fit.MODES[1:],"back"):
                                                                            yield rule_card_live.job(recipient+"-"+repair_suffix,"direct")
                                                                    for recipient in rule_restore_trace.BASES:
                                                                        yield rule_restore_replay.pair.job(recipient)
                                                                        yield rule_restore_replay.job(recipient,rule_restore_replay.pair)
                                                                    for component in ("both","clear"):
                                                                        for recipient in rule_card_live.parts.LIVE:
                                                                            yield rule_card_live.job(recipient+"-"+component,"direct")
                                                                    for recipient in ("span2","plus13","plus17","open2"):
                                                                        yield rule_restore_check.job(recipient)
                                                                        yield rule_restore_check.job(recipient,score=True)
                                                                        yield rule_restore_center.job(recipient)
                                                                    for recipient in rule_restore_choice.ARMS:
                                                                        yield rule_restore_choice.job(recipient,export=True)
                                                                        yield rule_restore_choice.job(recipient)
                                                                    for combination in rule_joint_trial.cube.ARMS:
                                                                        yield rule_joint_trial.job(combination,"direct")
                                                                    for component in (*rule_card_live.parts.MODES,"reset"):
                                                                        for recipient in rule_card_live.parts.LIVE:
                                                                            yield rule_card_live.job(recipient+"-"+component,"direct")
                                                                    yield rule_joint_trial.eleven.job()
                                                                    for eleven_arm in rule_joint_trial.eleven.ARMS:
                                                                        yield rule_joint_trial.job(eleven_arm,"direct")
                                                                    for span_method in rule_span.METHODS:
                                                                        yield rule_joint_year.job(span_method+"2")
                                                                    for parent_arm in rule_joint_trial.eleven.PARENTS:
                                                                        yield rule_eleven_time.job(parent_arm)
                                                                    for substep_stage in ("scan","export","test"):
                                                                        yield rule_joint_trial.steps.job(substep_stage)
                                                                    for offset_arm in rule_joint_trial.steps.ARMS:
                                                                        yield rule_joint_trial.job(offset_arm,"direct")
                                                                    for parent_arm in rule_joint_trial.eleven.PARENTS:
                                                                        yield rule_eleven_prompt.job(parent_arm)
                                                                    for combination in rule_joint_trial.cube.ARMS:
                                                                        yield rule_joint_year.job(combination)
                                                                    for eleven_arm in rule_joint_trial.eleven.ARMS:
                                                                        yield rule_joint_year.job(eleven_arm)
                                                                    for offset_arm in rule_joint_trial.steps.ARMS:
                                                                        yield rule_joint_year.job(offset_arm)
                                                                    yield from sequence_jobs()
                                                                    for repair_suffix in (*rule_restore_fit.MODES,"back"):
                                                                        for recipient in rule_restore_trace.BASES:
                                                                            yield rule_card_live.job(recipient+"-"+repair_suffix,"year")
                                                                    for component in ("both","clear"):
                                                                        for recipient in rule_card_live.parts.LIVE:
                                                                            yield rule_card_live.job(recipient+"-"+component,"year")
                                                                    for component in (*rule_card_live.parts.MODES,"reset"):
                                                                        for recipient in rule_card_live.parts.LIVE:
                                                                            yield rule_card_live.job(recipient+"-"+component,"year")
                                                                    for offset_arm in rule_joint_trial.steps.ARMS:
                                                                        yield rule_joint_trial.job(offset_arm,"fresh")
                                                                    for source_arm in rule_joint_trial.requests.ARMS:
                                                                        yield rule_joint_trial.job(source_arm,"fresh")
                                                                    for recipient in rule_restore_choice.ARMS:
                                                                        for centered_mode in rule_restore_choice.MODES:
                                                                            yield rule_card_fresh.job(recipient+"-"+centered_mode)
                                                                    for span_depth in (2,4,8):
                                                                        for span_method in rule_span.METHODS:
                                                                            yield rule_joint_trial.job(span_method+str(span_depth),"fresh")
                                                                        if span_depth != 2:
                                                                            for span_method in rule_span.METHODS:
                                                                                yield rule_joint_year.job(span_method+str(span_depth))
                                                                    for recipient in rule_card_live.parts.LIVE:
                                                                        yield rule_card_fresh.job(recipient+"-both")
                                                                    for repair_suffix in rule_restore_fit.MODES:
                                                                        for recipient in rule_restore_trace.BASES:
                                                                            yield rule_card_fresh.job(recipient+"-"+repair_suffix)
                                                                    for component in ("shared","detail"):
                                                                        for recipient in rule_card_live.parts.LIVE:
                                                                            yield rule_card_fresh.job(recipient+"-"+component)
                                                                    for combination in rule_joint_trial.cube.ARMS:
                                                                        yield rule_joint_trial.job(combination,"fresh")
                                                                    for evidence_panel in rule_card_live.PANELS:
                                                                        for edit_key in rule_card_live.FOLLOW:
                                                                            yield rule_card_live.job(edit_key,evidence_panel)
                                                                    yield rule_card_fresh.job("intact-match")
                                                                    yield rule_joint_trial.job("local4","fresh")
                                                                    yield rule_joint_trial.job("chain4","fresh")
                                                                    for follow_regression in (*rule_card_fresh.FOLLOW,"guard-plain"):
                                                                        yield rule_card_fresh.job(follow_regression)
                                                                    for intact_regression in rule_card_fresh.INTACT[2:]:
                                                                        yield rule_card_fresh.job(intact_regression)
                                                            for grid_regression in rule_card_fresh.GRID:
                                                                yield rule_card_fresh.job(grid_regression)
                                                            yield rule_band_work.job("cross010")
                                                            yield rule_band_work.job("centered12")
                                                        if layout == "chain4":
                                                            yield rule_band_work.job("loss12")
                                                    for mixed in rule_joint_trial.crossed.ARMS:
                                                        if mixed != rule_card_live.w.BASE:
                                                            yield rule_joint_trial.job(mixed, "fresh")
                                                    for band in rule_joint_trial.bands.ARMS:
                                                        yield rule_joint_trial.job(band, "fresh")
                                                    for layout in rule_band_work.ARMS[4:]:
                                                        yield rule_band_work.job(layout)
                                                    for layout in rule_joint_trial.fit.ARMS:
                                                        if layout not in rule_joint_year.REPAIRS:
                                                            yield rule_joint_trial.job(layout, "fresh")
                                                    for depth_model in rule_depth_patch.FILES:
                                                        yield rule_depth_patch.job(depth_model)
                                                    yield rule_depth_trial.mix.extra.job()
                                                    yield rule_depth_trial.mix.job()
                                                    for depth_task in rule_depth_trial.TASKS:
                                                        for depth_arm in rule_depth_trial.mix.ARMS:
                                                            yield rule_depth_trial.job(depth_arm, depth_task)
                                                    for depth_task in ("tools", "fresh"):
                                                        for depth_arm in rule_depth_trial.distributed.ARMS:
                                                            yield rule_depth_trial.job(depth_arm, depth_task)
                                                    yield rule_clue_fit.job()
                                                    for clue_task in ("Fifth","tools","logic"):
                                                        for clue_file in rule_clue_fit.METHODS:
                                                            yield rule_time_gate_trial.job(clue_file, clue_task)
                                                    for timing_task in rule_time_gate_trial.TASKS:
                                                        for timing_file in rule_time_gate.METHODS:
                                                            yield rule_time_gate_trial.job(timing_file, timing_task)
                                                        if timing_task == "Fifth":
                                                            for exchange_file in rule_time_exchange.FILES:
                                                                yield rule_time_exchange.job(exchange_file)
                                                    for long_method in (rule_compose.BOTH, "project", "quiet", "louder", "reflect"):
                                                        yield rule_compose_trial.job(long_method, "Fifth")
                                                    for transfer_panel, transfer_files in rule_tool_general.FILES.items():
                                                        for transfer_file in transfer_files:
                                                            if (transfer_panel != "season" or transfer_file not in rule_tool_general.PRIMARY) and (transfer_panel != "fresh" or transfer_file not in (rule_compose.BOTH, "project")):
                                                                yield rule_tool_general.job(transfer_file, transfer_panel)
                                                    for method in rule_bridge_trial.FILES[3:]:
                                                        yield rule_bridge_trial.job(method)
                                                    yield rule_quartet.job(rule_quartet.r.BASE, 768)
                                                    yield rule_align_trial.job("same", "Confirmation")
                                                    yield rule_confirm.job(rule_confirm.r.INTACT, 768)
                                                    yield rule_width.job("Confirmation", "raw24")
                                                    for method in rule_bridge_trial.LONG:
                                                        yield rule_bridge_trial.job(method, "Fifth")
                                                    yield verb_format.job("season", "reverse")
                                                    yield rule_brief.job("Fourth")
                                                    yield early_reply.job("Fourth")
                                                    yield verb_style_copies.job("paired", "prior")
                                                    for method in ("anchor24", "raw19", "anchor19"):
                                                        for panel in rule_width.PANELS:
                                                            yield rule_width.job(panel, method)
                                                    for panel in rule_bridge_general.PANELS:
                                                        for method in rule_bridge_general.FILES:
                                                            yield rule_bridge_general.job(method, panel)
                                                    for panel in rule_align.TEST:
                                                        for method in rule_bridge_trial.LONG:
                                                            yield rule_bridge_trial.job(method, panel)
                                                    for method in ("ridge", "shuffled"):
                                                        yield verb_style_trial.job(method)
                                                    for layout in verb_format.LAYOUTS:
                                                        yield verb_format.job("prior", layout)
                                                    yield rule_confirm.job(rule_confirm.r.BASE, 768)
                                                    for panel in rule_align.TEST:
                                                        for method in ("pooled", "opposite"):
                                                            yield rule_align_trial.job(method, panel)
                                                    for method in ("ridge", "shuffled"):
                                                        for panel in ("season", "prior"):
                                                            yield verb_style_copies.job(method, panel)
                                                    for method in ("plain", "opposite"):
                                                        yield verb_four_trial.job(method)
                                                    for method in ("pooled", "reversed"):
                                                        yield verb_switch.job(19, method)
                                                    for method in ("matched", "pooled", "reversed"):
                                                        yield season_trial.job("19-" + method)
                                                    for panel in ("prior", "season"):
                                                        yield verb_factor.job(19, panel)
                                                    yield rule_deliberation.job("Replication")
                                                    yield rule_deliberation.job("Development")
                                                    for name in rule_confirm.FILES[:-1]:
                                                        if name in (rule_confirm.r.INTACT, rule_confirm.r.BASE):
                                                            continue
                                                        yield rule_confirm.job(name, 768)
                                                    yield from capacity_live.jobs(
                                                        "fresh",
                                                        [
                                                            k for k in capacity_mix.SLOTS
                                                            if not k.endswith("-anchor")
                                                        ],
                                                    )
                                                    yield from capacity_live.jobs(
                                                        "fresh",
                                                        [
                                                            k for k in capacity_mix.CONSENSUS
                                                            if not k.endswith("-agree")
                                                        ],
                                                    )
                                                    yield from capacity_live.jobs(
                                                        "fresh", capacity_mix.VOTE
                                                    )
                                                    yield from capacity_live.jobs(
                                                        "fresh", capacity_mix.PHASE
                                                    )
                                                    for student in rule_rank.STUDENTS.values():
                                                        yield rule_rank.job(student)
                                                    yield channel_decision.job()
                                                    for check in ("direct", "fresh"):
                                                        yield from capacity_live.jobs(
                                                            check, capacity_mix.DECISION
                                                        )
                                                    for name in rule_repair.RANKS:
                                                        yield transfer_trials.pop(name)
                                                    yield from capacity_live.jobs(
                                                        "fresh",
                                                        [
                                                            k for k in capacity_mix.TRANSFER
                                                            if k not in channel_transfer.ALIGNED
                                                        ],
                                                    )
                                                    yield channel_coverage.job()
                                                    for check in ("direct", "fresh"):
                                                        yield from capacity_live.jobs(
                                                            check, capacity_mix.COVERAGE
                                                        )
                                                    for name in rule_switch.CENTER:
                                                        yield from state_tools.jobs("direct", (name,))
                                                        yield independent.pop("independent-direct-" + name)
                                                        yield later[name]
                                                    for name in rule_quartet.FILES[:-1]:
                                                        if name in (rule_quartet.r.INTACT, rule_quartet.r.BASE):
                                                            continue
                                                        yield rule_quartet.job(name, 768)
                                                    yield from capacity_live.jobs("fresh", capacity_mix.VERBS)
                                                    yield from rule_structure.repeat()
                                                    for name in rule_switch.REFITS:
                                                        yield rule_structure.job(
                                                            name, 768
                                                        )
                                                    for name in rule_rewrite.FILES[:-1]:
                                                        if name in rule_stage.FILES:
                                                            continue
                                                        yield rule_rewrite.job(
                                                            name, 768
                                                        )
                                                yield from capacity_live.jobs(
                                                    task, capacity_mix.CONTRAST
                                                )
                                                yield from capacity_live.jobs(
                                                    task,
                                                    channel_contrast.keys(
                                                        24, timing=True
                                                    ),
                                                )
                                            yield from transfer_trials.values()
                                            yield from capacity_live.jobs(
                                                "fresh",
                                                (
                                                    evidence_gain.COMMON,
                                                    *capacity_mix.RECORD,
                                                    *capacity_mix.RETURN,
                                                ),
                                            )
                                            for panel in ("repeat", "main"):
                                                yield from capacity_live.jobs(
                                                    panel,
                                                    (
                                                        *capacity_mix.RECORD,
                                                        *capacity_mix.RETURN,
                                                    ),
                                                )
                                                yield from capacity_live.jobs(
                                                    panel,
                                                    (
                                                        *capacity_mix.FEEDBACK,
                                                        *capacity_mix.SOURCE_INPUTS,
                                                        *capacity_mix.COVERAGE,
                                                        *capacity_mix.DECISION,
                                                        *capacity_mix.AMPLITUDE,
                                                        *capacity_mix.TRANSFER,
                                                        *capacity_mix.PHASE,
                                                        *capacity_mix.SLOTS,
                                                        *capacity_mix.CONSENSUS,
                                                        *capacity_mix.VOTE,
                                                    ),
                                                )
                                            # Test the complete edit history against the
                                            # deliberating teacher before more short screens.
                                            history = (
                                                evidence_gain.COMMON,
                                                evidence_gain.PARENT,
                                                capacity_prefix.FULL,
                                                channel_joint.BASE,
                                            )
                                            yield from capacity_live.jobs(
                                                "fresh", history[1:-1]
                                            )
                                            yield from capacity_live.jobs(
                                                "deliberating", history
                                            )
                                            yield from capacity_live.jobs(
                                                "repeat", capacity_mix.WIDE_JOINT
                                            )
                                            for group in (
                                                capacity_mix.MATCH,
                                                capacity_mix.GAIN,
                                                capacity_mix.ROUTES,
                                                capacity_mix.PREFIX,
                                            ):
                                                yield from capacity_live.jobs(
                                                    "fresh",
                                                    [
                                                        k
                                                        for k in group
                                                        if k not in history
                                                    ],
                                                )
                                            yield from capacity_live.jobs(
                                                "fresh", capacity_mix.LESSON
                                            )
                                            yield from capacity_live.jobs(
                                                "fresh", capacity_mix.LEVELS
                                            )
                                    yield from capacity_live.jobs("repeat")
                                    yield from capacity_live.jobs(
                                        "repeat", capacity_mix.LESSON
                                    )
                                    yield from capacity_live.jobs(
                                        "repeat", capacity_mix.LEVELS
                                    )
                                    yield from capacity_live.jobs(
                                        "repeat", capacity_mix.PREFIX
                                    )
                                    yield from capacity_live.jobs(
                                        "repeat", capacity_mix.MATCH
                                    )
                                    yield from capacity_live.jobs(
                                        "repeat", capacity_mix.GAIN
                                    )
                                    yield from capacity_live.jobs(
                                        "repeat", capacity_mix.ROUTES
                                    )
                                    yield from layer_reserve.jobs(early_rules[3:])
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.UNIFORM
                                    )
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.LESSON
                                    )
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.LEVELS
                                    )
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.PREFIX
                                    )
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.MATCH
                                    )
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.GAIN
                                    )
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.ROUTES
                                    )
                                    yield from capacity_live.jobs(
                                        "main", capacity_mix.WIDE_JOINT
                                    )
                                    for task in ("repeat", "main"):
                                        yield from capacity_live.jobs(
                                            task, capacity_mix.CONTRAST
                                        )
                                        yield from capacity_live.jobs(
                                            task, capacity_mix.TIMING
                                        )
                                    yield from capacity_live.jobs("main")
                                    for panel in ("repeat", "main"):
                                        yield from capacity_live.jobs(
                                            panel, capacity_mix.RAW
                                        )
                                    for changed in rule_switch.BLEND:
                                        yield later[changed]
                            for name in rule_switch.BALANCE:
                                yield rule_switch.trial(name)
                            for name in (rule_protect.NEUTRAL, rule_protect.ENERGY):
                                yield rule_switch.trial(name)
                            yield rule_switch.trial(rule_match.MIRROR)
                            yield from work_repeat.trials(early_rules)
                            for name in early_rules:
                                yield from ranked_tools(name)
                            for name in channel_policy.FILES:
                                yield responses.pop("exchange-answer-" + name)
                            yield from command_starts.jobs(continue_command.FILES[1:])
                            for name in continue_command.FILES[1:]:
                                yield responses.pop("exchange-answer-" + name)
                            # The same channel identities kept 15 searches without
                            # the refit and zero with it under the short limit.
                            yield from ranked_tools(energy)
                            yield from ranked_tools(unfitted)
                            yield from ranked_tools(reverse)
                            yield transfer_exchange.job("middle")
                            # Score frozen, unused instances before further searches.
                            # Run the primary contrast first and interleave secondary
                            # controls with the two other channel rankings.
                            yield from replication[3:5]
                            for group in (capacity_mix.FILES, capacity_mix.RAW):
                                yield from capacity_live.jobs("fresh", group)
                            yield from capacity_live.jobs(
                                "deliberating",
                                [k for k in capacity_mix.ALL if k not in history],
                            )
                            for name in (*rule_switch.FACTORS, *rule_switch.REFITS, *rule_switch.CENTER):
                                yield rule_switch.trial(name)
                            yield from layer_reserve.jobs(rule_switch.PHYSICAL)
                            yield from work_repeat.trials(rule_switch.PHYSICAL)
                            for name in rule_switch.PHYSICAL:
                                yield from ranked_tools(name)
                            yield from layer_reserve.jobs(later_checks)
                            yield from work_repeat.trials(later_checks)
                            for name in remaining_rules:
                                yield from ranked_tools(name)
                            for name in channel_policy.FILES:
                                yield from ranked_tools(name)
                            yield from layer_reserve.jobs(channel_policy.FILES)
                            yield from work_repeat.trials(channel_policy.FILES)
                            for name in (
                                *restore_web.FILES[:-1],
                                *continue_command.FILES,
                            ):
                                yield from ranked_tools(name)
                            yield from ranked_file(fixed)
                            yield from ranked_file(repeated)
                            yield from (
                                j for j in replication[5:] if j.marker != individual
                            )
                            yield from layer_reserve.jobs(restore_web.FILES[:-1])
                            yield from work_repeat.trials(restore_web.FILES[:-1])
                            yield from layer_reserve.jobs(continue_command.FILES)
                            yield from work_repeat.trials(continue_command.FILES)
                            for n in (24, 14):
                                yield projection_gain.job(n)
                                name = projection_gain.key(n)
                                yield from state_tools.jobs("direct", (name,))
                                yield independent.pop("independent-direct-" + name)
                            yield transfer_exchange.job("dense")
                            yield from crossed_controls(14)
                            for name in deletion_cost.keys(14)[1:]:
                                yield from ranked_file(name)
                            yield from responses.values()
                            yield from cutoff_trial.jobs("direct")
                            for role in transfer_exchange.tr.LABELS:
                                yield transfer_exchange.job(role, "generation")
                            for n in (24, 14):
                                remaining = [
                                    k
                                    for k in deletion_cost.candidates(n)
                                    if k
                                    not in (
                                        energy,
                                        unfitted,
                                        deletion_cost.key(n, "recode"),
                                    )
                                ]
                                yield from layer_reserve.jobs(remaining)
                                yield from work_repeat.trials(remaining)
                                for name in remaining:
                                    yield from ranked_tools(name)
                            for n in (24, 14):
                                yield from layer_reserve.jobs(
                                    (
                                        *projection_exchange.keys(n),
                                        projection_gain.key(n),
                                    )
                                )
                            for n in (24, 14):
                                yield from work_repeat.trials(
                                    (
                                        *projection_exchange.keys(n),
                                        projection_gain.key(n),
                                    )
                                )
                                for name in (
                                    *projection_exchange.keys(n),
                                    projection_gain.key(n),
                                ):
                                    yield independent.pop(
                                        "independent-deliberating-" + name
                                    )
                            yield from refit_work.jobs()
                            yield from evidence_live.jobs("direct")
                            # Put the matched long reasoning test ahead of the
                            # many single-layer controls on the same student.
                            yield from layer_reserve.jobs(projection_refit.keys(24)[:1])
                            yield from layer_reserve.jobs(projection_refit.keys(14))
                            for name in (
                                *projection_refit.keys(24)[:1],
                                *projection_refit.keys(14),
                            ):
                                yield independent.pop(
                                    "independent-deliberating-" + name
                                )
                            yield from refit_deliberation.jobs()
                            for guide in command_margin.SOURCES:
                                yield from layer_reserve.jobs(
                                    command_margin.keys(guide)
                                )
                            for guide in evidence_scales.RUNS:
                                yield from layer_reserve.jobs(
                                    evidence_scales.keys(guide)
                                )
                            yield from cutoff_trial.jobs("deliberating")
                            yield from evidence_live.jobs("deliberating")
                            for g in preserve_search.ARMS:
                                yield from layer_reserve.jobs(preserve_search.keys(g))
                            yield from layer_reserve.jobs(sites)
                            for guide in argument_fit.GUIDES:
                                yield from request_edits(14, guide)
                                yield from guarded(guide, 14)
                        yield independent.pop("independent-deliberating-" + selected)
                    for g in preserve_search.ARMS:
                        for name in preserve_search.keys(g):
                            yield independent.pop("independent-deliberating-" + name)
                    for g in web_reverse.ARMS:
                        yield from layer_reserve.jobs(web_reverse.keys(g))
                        for name in web_reverse.keys(g):
                            yield independent.pop("independent-deliberating-" + name)
                    for g in preserve_search.ARMS:
                        yield from layer_reserve.jobs(preserve_search.keys(g, 14))
                        for name in preserve_search.keys(g, 14):
                            yield independent.pop("independent-deliberating-" + name)
                    early_tools = {
                        block_trade.keys(24, guide)[0]: guide.split("-")[0]
                        for guide in block_trade.actions.GUIDES
                    }
                    for model, guide in early_tools.items():
                        if guide == "14B":
                            yield independent.pop("independent-deliberating-" + model)
                    month_long = month_pack.keys(24, "14B-matched")
                    for model in month_long:
                        yield independent.pop("independent-deliberating-" + model)
                    for teacher in argument_fit.GUIDES:
                        control = argument_fit.keys(24, teacher)[1]
                        yield independent.pop("independent-deliberating-" + control)
                        yield from layer_reserve.jobs((control,))
                    yield argument_switch.reference()
                    for mode in gate_trial.t.MODE:
                        yield from argument_switch.jobs(24, mode)
                    for guide in request_stop.ARMS:
                        endings = request_stop.keys(guide)
                        yield from layer_reserve.jobs(endings)
                        for k in endings:
                            yield independent.pop("independent-deliberating-" + k)
                    for model in long_tools[1:3]:
                        yield independent.pop("independent-deliberating-" + model)
                    for guide in ("14B-pooled", "14B-contrast"):
                        yield month_trace.job(block_trade.keys(24, guide)[0])
                    yield from score_trade(24, "14B")
                    yield from undo_trade("8B")
                    yield native_actions.job("student")
                    yield from trade(24, "8B-matched")
                    yield from trade(24, "8B-pooled")
                    yield from trade(24, "8B-contrast")
                    for guide in block_trade.actions.GUIDES:
                        if guide.startswith("8B-"):
                            yield card_parity.job(block_trade.keys(24, guide)[0])
                    for model, guide in early_tools.items():
                        if guide == "8B":
                            yield independent.pop("independent-deliberating-" + model)
                    for guide in block_trade.actions.GUIDES:
                        if guide.startswith("8B-"):
                            yield month_trace.job(block_trade.keys(24, guide)[0])
                    yield from month_edits(24, "8B-matched")
                    yield from layer_reserve.jobs(trade_undo.keys("14B"))
                    yield from response_exports
                    repeat_controls = tuple(writer_delta.keys(24)[1:])
                    yield from work_repeat.trials(repeat_controls)
                    yield writer_sites.job(24)
                    yield from writer_tools.jobs(24, "deliberating", "independent")
                    yield independent.pop(
                        "independent-deliberating-" + writer_mask.SOURCE
                    )
                    yield from writer_mask.jobs(24, "deliberating", "independent")
                    yield from writer_host.jobs("deliberating", "independent")
                    for model in long_tools[3:]:
                        yield independent.pop("independent-deliberating-" + model)
                    # Measure stopping effects on each checkpoint before its repairs.
                    middle_generation = iter(stream_reason.jobs("middle"))
                    yield next(middle_generation)
                    yield next(middle_generation)
                    middle_deadlines = iter(stream_stop.jobs("middle"))
                    yield next(middle_deadlines)
                    yield next(middle_deadlines)
                    middle_answers = iter(width_answers.jobs("middle"))
                    yield next(middle_answers)
                    yield work_cross.job("middle", 1)
                    yield from layer_reserve.jobs(writer_teacher.keys(24))
                    cross_eight = writer_teacher.keys(24)[1]
                    yield from work_repeat.trials((cross_eight,))
                    yield writer_cross.job(24, "8B")
                    yield from writer_unaided.jobs()
                    yield from score_trade(24, "8B")
                    for guide in block_trade.actions.GUIDES:
                        yield from score_trade(24, guide)
                    for guide in month_pack.GUIDES:
                        yield from layer_reserve.jobs(month_pack.keys(24, guide))
                    yield from layer_reserve.jobs(trade_undo.keys("8B"))
                    yield from angle_trial(24)
                    yield from written
                    yield next(middle_answers)
                    yield next(small_answers)
                    # Compare the same deployed files directly with their training teacher.
                    repeat_other = tuple(writer_distill.keys(24)[1:])
                    yield from work_repeat.trials(repeat_other)
                    repeat_writers += (*repeat_controls, *repeat_other, cross_eight)
                    yield writer_reference.job("dense", "repeat")
                    yield width_transfer.job("dense")
                    yield from trade(14, "14B")
                    for teacher in argument_fit.GUIDES:
                        yield from layer_reserve.jobs(argument_fit.keys(14, teacher))
                    for guide in block_trade.actions.GUIDES:
                        yield from trade(14, guide)
                    for guide in block_trade.actions.GUIDES:
                        yield month_trace.job(block_trade.keys(14, guide)[0])
                    for guide in month_pack.GUIDES:
                        yield from month_edits(14, guide)
                        yield from layer_reserve.jobs(month_pack.keys(14, guide))
                    for key in card_parity.files(14):
                        yield card_parity.job(key)
                    yield work_cross.job("middle", 2)
                    yield from rescale(14)
                    yield writer_reference.job("student", "repeat")
                    yield from writers(14)
                    yield from fit_response(14)
                    yield writer_tools.mapping(14)
                    yield writer_mask.mapping(14)
                    yield from writer_tools.jobs(14, "direct", "independent")
                    yield from writer_tools.jobs(14, "direct", "first")
                    yield from writer_mask.jobs(14, "direct", "first")
                    yield from swap_teacher(14)
                    yield writer_sites.job(14)
                    yield from trade(14, "8B")
                    yield from writer_tools.jobs(14, "deliberating", "independent")
                    yield from writer_mask.jobs(14, "deliberating", "independent")
                    yield from native_generation
                    yield from deadlines
                    yield from work_repeat.trials(paired_stream.FILES)
                    yield writer_reference.job("dense", "main")
                    yield from partners
                    dense_generation = iter(stream_reason.jobs("dense"))
                    yield next(dense_generation)
                    yield next(dense_generation)
                    yield work_cross.job("dense", 1)
                    yield from layer_reserve.jobs(parcel_fit.ARMS)
                    yield work_cross.job("dense", 2)
                    yield from middle_generation
                    yield from middle_deadlines
                    yield from small_answers
                    yield from middle_answers
                    yield from work_repeat.trials(parcel_fit.ARMS)
                    for key in parcel_fit.ARMS:
                        yield independent.pop("independent-deliberating-" + key)
                    yield from layer_reserve.jobs(folded)
                    yield from layer_reserve.jobs(
                        k
                        for k in trajectory_cut.keys(14)
                        if k != block_trade.w.pg.base(14)
                    )
                    for teacher in block_trade.GUIDES:
                        yield from score_trade(14, teacher)
                    yield from layer_reserve.jobs(packed_gain.keys(14))
                    yield from layer_reserve.jobs(writer_distill.keys(14))
                    yield from layer_reserve.jobs(writer_delta.keys(14))
                    yield from layer_reserve.jobs(writer_teacher.keys(14))
                    yield from angle_trial(14)
                    yield trajectory_prompt.job(14)
                    yield writer_reference.job("student", "main")
                    yield from dense_generation
                    yield from stream_stop.jobs("dense")
                    yield from width_answers.jobs("dense")
                    yield from layer_reserve.jobs((*balanced, *weighted_fold))
                    yield from work_repeat.trials(
                        key
                        for key in trajectory_cut.FILES
                        if key not in repeat_writers
                        and key not in projection_refit.keys(24)[1:]
                        and trajectory_cut.role(key)[1] not in trajectory_cut.EXCHANGE
                        and trajectory_cut.role(key)[1] not in trajectory_cut.UNSWAPPED
                        and trajectory_cut.role(key)[1] not in trajectory_cut.INDIVIDUAL
                        and key not in restore_web.FILES
                        and key not in continue_command.FILES
                        and key not in rule_switch.PHYSICAL
                        and trajectory_cut.role(key)[1] not in trajectory_cut.TRADE
                    )
                    yield writer_cross.job(14, "14B")
                    yield writer_cross.job(14, "8B")
                    for model in trajectory_cut.FILES:
                        if (
                            model not in long_tools
                            and model != block_trade.w.pg.base(14)
                            and model not in early_tools
                            and model not in month_long
                            and trajectory_cut.role(model)[1]
                            not in (
                                trajectory_cut.FINISH
                                | trajectory_cut.PROTECT
                                | trajectory_cut.REVERSE
                                | trajectory_cut.REFIT
                                | trajectory_cut.EXCHANGE
                                | trajectory_cut.UNSWAPPED
                                | trajectory_cut.INDIVIDUAL
                                | trajectory_cut.RESTORE_WEB
                                | trajectory_cut.CONTINUE_WEB
                                | trajectory_cut.GATED_RULE
                                | trajectory_cut.FACTOR_RULE
                                | trajectory_cut.INVARIANT_RULE
                                | trajectory_cut.SIGNED_RULE
                                | trajectory_cut.STRENGTH_RULE
                                | trajectory_cut.CENTER_RULE
                            )
                            and not (
                                trajectory_cut.role(model)[0] == 24
                                and trajectory_cut.role(model)[1]
                                in trajectory_cut.REQUEST
                            )
                        ):
                            yield independent.pop("independent-deliberating-" + model)
                    for mode in gate_trial.t.MODE:
                        yield from argument_switch.jobs(14, mode)
                    yield action_filter.job("intact")
                    filtered_intact = action_filter.arms("intact")[0]
                    yield from check_commands([filtered_intact])
                    yield from layer_reserve.jobs((filtered_intact,))
                    yield from restore_requests("intact")
                    yield from work_repeat.trials(
                        (
                            state_bridge.BASE,
                            *folded,
                            *balanced,
                            *weighted_fold,
                        )
                    )
                    for key in (
                        *paired_stream.FILES,
                        state_bridge.BASE,
                        *folded,
                        *balanced,
                        *weighted_fold,
                    ):
                        yield independent.pop("independent-deliberating-" + key)
                    for arm in range(1, 4):
                        for width in ("cut", "intact"):
                            yield from check_commands(
                                [action_recovery.arms(width)[arm]]
                            )
                            yield from check_commands([action_filter.arms(width)[arm]])
                            if arm == 2:
                                yield from check_commands(
                                    [action_refit.arms(width)[arm]]
                                )
                            if arm < 3:
                                yield from check_commands(
                                    [
                                        fit.arms(width)[arm]
                                        for fit in (action_bridge, reasoned_action)
                                    ]
                                )
                    # Compare a single resident adapter with both standalone controls.
                    for width in ("intact", "cut"):
                        if width == "cut":
                            yield from work_repeat.trials((work_relearn.PARENT,))
                        yield from contract_trial.jobs(width)
                    for width in ("cut", "intact"):
                        yield order_pair.job(width)
                        allocations = order_pair.arms(width)
                        yield from state_tools.jobs("direct", allocations)
                        for key in allocations:
                            yield independent.pop("independent-direct-" + key)
                    # Check the pairing and its cost to reasoning before the ablations.
                    swap_tests = [
                        k
                        for k in card_order_fit.REFLECT
                        if k.endswith(("-pad", "-full"))
                    ]
                    yield from layer_reserve.jobs(swap_tests)
                    yield from layer_reserve.jobs(
                        (*card_order_fit.ACTION, *card_order_fit.REASONED)
                    )
                    yield from layer_reserve.jobs(
                        k
                        for k in (*card_order_fit.RECOVERY, *card_order_fit.FILTERED)
                        if not k.endswith(("-work", "-read"))
                    )
                    yield from layer_reserve.jobs(
                        k for k in card_order_fit.REFIT if k.endswith("-reverse")
                    )
                    yield order_replay.job("teacher")
                    for key in order_replay.FILES:
                        if key != "teacher":
                            yield order_replay.job(key)
                    yield from layer_reserve.jobs(card_order_fit.PAIRS)
                    for width in ("intact", "cut"):
                        yield order_control.job(width)
                        controls = order_control.arms(width)
                        yield from state_tools.jobs("direct", controls)
                        for key in controls:
                            yield independent.pop("independent-direct-" + key)
                    yield from layer_reserve.jobs(card_order_fit.CONTROLS)
                    yield from layer_reserve.jobs(local[2:])
                    yield from work_repeat.trials((local[1], *restored))
                    yield from work_budget.jobs()
                    for name in ("copy", "wide"):
                        yield rank_restore.job(name)
                        restored = rank_restore.arms(name)
                        yield from state_tools.jobs("direct", restored)
                        for key in restored:
                            yield independent.pop("independent-direct-" + key)
                        yield from layer_reserve.jobs(restored)
                    yield from layer_reserve.jobs(
                        k for k in card_order_fit.REFLECT if k not in swap_tests
                    )
                    yield from state_transfer.trials(state_transfer.WORK[:2])
                    for key in gate_export.FILES:
                        yield independent.pop("independent-direct-" + key)
                    for key in work_preserve.FILES:
                        yield independent.pop("independent-direct-" + key)
                if kind == "cut":
                    for key in card_order_cut.FILES:
                        if key != "return-mapped":
                            yield independent.pop("independent-direct-" + key)
                    yield from lift_cards.jobs(card_order_cut.FILES)
                yield from layer_reserve.jobs(
                    k
                    for k in arms
                    if k == card_order_fit.PRIMARY[0] or k.endswith("-random")
                )
                if kind == "intact":
                    yield from layer_reserve.jobs((parent,))
                    protected_runs = iter(layer_reserve.jobs(work_preserve.FILES))
                    yield next(protected_runs)
                    yield from layer_reserve.jobs(("work-cut-scale", "work-cut-rotate"))
                    yield from work_repeat.trials(
                        k
                        for k in work_repeat.FILES
                        if k
                        not in (
                            "order-intact-mapped",
                            "delta-intact-full",
                            "teacher",
                            *anchors,
                            *local[:2],
                            *rank_restore.arms("local"),
                            *trajectory_cut.FILES,
                            *channel_policy.FILES,
                            *rule_switch.ALL,
                            *parcel_fit.ARMS,
                            *paired_stream.FILES,
                            *balanced,
                            *weighted_fold,
                            state_bridge.BASE,
                            *folded,
                        )
                    )
                    yield from state_transfer.trials(state_transfer.WORK[2:])
                    yield from protected_runs
            yield from lift_cards.jobs(work_preserve.FILES)
            yield from lift_cards.jobs(work_delta.FILES)
            yield from layer_reserve.jobs(gate_export.FILES)
            yield from state_transfer.trials(gate_export.FILES)
            yield from layer_reserve.jobs(
                k for k in card_order_cut.FILES if k != "return-mapped"
            )
            yield from layer_reserve.jobs(lift_intact.PRIMARY[1:])
            yield digit_cross.job(repeat=True)
            yield from layer_reserve.jobs(lift_repair.PRIMARY)
            yield digit_sort.job()
            yield digit_rank.job()
            yield from state_transfer.trials(lift_intact.PRIMARY)
            yield from state_completion.trials(digit_export.FILES)
            yield from layer_reserve.jobs(digit_export.FILES)
            yield from digit_unaided.trials(
                ("state-steps", "block-shuffle", "block-repack")
            )
            yield from state_transfer.trials(digit_export.FILES)
            yield from digit_unaided.trials(
                (lift_intact.RECIPIENT, *lift_intact.PRIMARY)
            )
            yield from layer_reserve.jobs(("lift-shuffle", "lift-random"))
            yield from layer_reserve.jobs(("repair-open", "repair-flip"))
            yield from layer_reserve.jobs(
                k for k in card_order_fit.FITS if k.endswith("-tail")
            )
    for runs, control in zip(digit_runs, suffix[4:], strict=True):
        yield from runs
        yield control
    for k in (*state_fit.NATIVE, *gate_width.SMALL):
        if k == state_bridge.BASE:
            continue
        yield independent.pop("independent-direct-" + k)
    yield from (x for x in amount[3:] if x.key != "amount-teacher")
    repeats = state_protect.REPEAT
    for arm, fit, tool, test, transfer_run in zip(
        repeats,
        state_protect.jobs(repeats),
        state_tools.jobs("direct", repeats),
        layer_reserve.jobs(repeats),
        state_transfer.trials(repeats),
        strict=True,
    ):
        yield fit
        yield tool
        yield independent.pop("independent-direct-" + arm)
        yield test
        yield transfer_run
    yield from independent.values()
    for combined, alternate in zip(mixes[1:], transfer_mixes[1:], strict=True):
        yield combined
        yield alternate
    yield from projected[2:]
    yield from state_tools.jobs("deliberating")
    yield from state_tools.jobs("deliberating", state_bridge.FILES)
    yield from state_tools.jobs("deliberating", state_mix.FILES)
    yield from state_tools.jobs("deliberating", state_sites.FILES)
    yield from state_tools.jobs("deliberating", state_protect.FILES)
    yield from state_tools.jobs("deliberating", state_native.FILES)
    yield from state_tools.jobs("deliberating", answer_route.FILES)
    yield catalog.pop("teacher")
    yield from layer_reserve.jobs(layer_reserve.ADAPTERS)
    yield from venue_trial.jobs()
    yield from verdict_language.jobs()
    yield from transfer_jobs
    yield from criterion_trial.jobs("deliberating")
    yield from allocation_runs[3:]
    yield from boundary[2:]
    yield from compact_lora_trial.jobs("deliberating")
    yield from compact_lora_trial.jobs("deliberating", varied=True)
    yield from compact_lora_trial.jobs("deliberating", crossed=True)
    yield from order_play.jobs()
    # Run the direct ancestors and the two narrow game players before the
    # remaining variants. Each produces a prerequisite for a paired comparison.
    first = (
        gains.PARENTS[next_lookup.f.SOURCE],
        next_lookup.f.SOURCE,
        next_lookup.SOURCE,
        "rank-power-blocks",
        next_lookup.DONOR,
        *next_lookup.FILES,
    )
    yield from reserve(first)
    yield from long_students
    yield from reserve(
        k
        for k in (*parents, *primary, *live.FOCUS, *live.slim.FILES, *live.ranked.FILES)
        if k not in first and k != gains.SOURCE
    )
    yield from gains.jobs(mixed=True)
    for control in display.CONTROLS:
        yield from display.jobs(control)
    for key in primary:
        yield catalog.pop(key)
    for job in trimmed:
        if job.key.endswith("-deliberating") and job.key.startswith(parents):
            yield job
    yield from gains.deliberating()
    yield from reserve(
        k
        for k in (*early_layouts[1:], *live.COMMANDS, *gains.FILES)
        if k not in primary
    )
    yield from catalog.values()


def evidence_order():
    """Run tests of ranked deployments together after the direct comparisons."""
    import channel_deploy
    import distractor_card
    import paired_evidence
    import record_swap

    later = []

    def partition(jobs):
        initial = []
        for trial in jobs:
            if trial.marker.parent.name in channel_deploy.EVIDENCE:
                later.append(trial)
            else:
                initial.append(trial)
        return initial

    return (
        partition(distractor_card.jobs()),
        partition(record_swap.jobs()),
        partition(paired_evidence.jobs("direct")),
        later,
    )


def plan():
    import bit_calibrate
    import bit_deploy
    import bit_export
    import bit_map
    import bit_patch
    import block_cpu
    import block_pair
    import block_response
    import block_trial
    import card_focus
    import card_practice
    import channel_deploy
    import channel_order
    import channel_rank
    import channel_replay
    import code_deploy
    import code_fit
    import command_row
    import contrast_width
    import deadline_extension
    import display_trial
    import drift_fit
    import entry_rule
    import evidence_choice
    import ffn_order
    import ffn_response
    import held_rules
    import held_sources
    import interchange_export
    import interchange_fit
    import live_reserve
    import logic_deploy
    import logic_map
    import logic_teacher
    import long_routes
    import matched_positions
    import moving_revision
    import norm_transfer
    import order_deploy
    import order_effect
    import order_storage
    import order_transfer
    import pair_labels
    import pair_review
    import paired_evidence
    import paired_files
    import prefix_deploy
    import prefix_effect
    import prefix_fit
    import prefix_interactions
    import quick_reasoning
    import residual_deploy
    import residual_probe
    import route_revision
    import second_width
    import selective_deploy
    import selective_edit
    import selective_fit
    import source_map
    import source_trial
    import threshold_shift
    import trace_deploy
    import trace_width
    import trained_deploy
    import work_literal
    import work_path
    from argument_study import edits as argument_edits
    from argument_study import initial as lookup_base
    from argument_study import job as argument_job
    from argument_study import scan as argument_scan
    from binding import edits as head_edits
    from binding import jobs as binding_jobs
    from binding_joint import jobs as joint_jobs
    from binding_margin import job as margin_job
    from binding_portable import SMALL_FORMATS
    from binding_portable import jobs as portable_jobs
    from capped_answers import job as capped_job
    from closing_edit import jobs as closing_jobs
    from closing_positions import job as position_probe
    from compact_map import job as compact_map_job
    from compact_mentor import long_jobs as compact_long_jobs
    from compact_transfer import PATH_EDITS, VOCABULARY
    from compact_transfer import jobs as compact_jobs
    from compact_transfer import model as compact_model
    from condition_map import jobs as condition_maps
    from condition_study import budgets as condition_budgets
    from condition_study import edited as condition_model
    from condition_study import edits as condition_edits
    from condition_study import source as reader
    from condition_study import teacher_job as condition_teacher
    from conditional_swap import jobs as swap_jobs
    from conditional_width import jobs as conditional_jobs
    from context_fit import jobs as context_jobs
    from depth_exchange import job as depth_visits
    from depth_fit import candidates as depth_models
    from depth_fit import jobs as depth_edits
    from dispatch_cues import job as cues_job
    from dispatch_portable import jobs as deploy_lookups
    from dispatch_study import edits as evidence_edits
    from dispatch_study import job as evidence_job
    from dispatch_study import probe_job, source
    from dispatch_study import trained as lookup_edit
    from eligibility import job as audit_job
    from eligibility import students as audit_students
    from eligibility_path import job as path_job
    from evidence_policy import jobs as policy_jobs
    from extended_study import extended_plan
    from history_study import job as history_job
    from history_study import students as history_students
    from interchange import job as contrast_job
    from matched_width import jobs as matched_width_jobs
    from measurement_order import jobs as presentations
    from operand_controls import jobs as operand_controls
    from operand_controls import student_jobs as decision_checks
    from operand_order import jobs as order_jobs
    from operands import jobs as operand_jobs
    from parent_deploy import jobs as fullwidth_jobs
    from policy_budget import jobs as budget_jobs
    from policy_cross import job as cross_job
    from policy_cross import transfer_models as cross_transfer
    from policy_intervention import jobs as policy_scan
    from policy_public import attention as attention_models
    from policy_public import job as public_test
    from portable_reasoning import jobs as portable_reasoning
    from precision_serial import jobs as precision_serial_jobs
    from precision_trial import jobs as precision_jobs
    from reasoning_guard import ANCESTORS
    from reasoning_guard import job as reasoning_job
    from reasoning_guard import models as guard_models
    from redistribute import LARGER
    from redistribute import jobs as protection_tasks
    from relay_depth import jobs as relay_depths
    from relay_study import ARMS as RELAYS
    from relay_study import edited as relay
    from relay_study import mapping_jobs as relay_maps
    from relay_study import training_jobs as relay_training
    from reserved_replay import variants as reserved_variants
    from rolling_study import next_panel
    from route_commands import jobs as prompt_checks
    from route_interactive import jobs as interactive_checks
    from route_memory import ARMS as MEMORY
    from route_memory import jobs as memory_jobs
    from route_projection import jobs as projection_jobs
    from route_protect import jobs as protect_routes
    from route_restore import jobs as restore_routes
    from route_rollback import job as rollback_job
    from route_suffix import ARMS as SUFFIX_ARMS
    from route_suffix import FMT as SUFFIX_FORMAT
    from route_suffix import job as suffix_job
    from stop_map import job as boundary_scan
    from stop_study import job as boundary_test
    from subtraction import jobs as sub_tasks
    from subtraction_check import job as recheck
    from subtraction_swap import job as swap
    from switch_study import ARMS as BUTTONS
    from switch_study import edited as buttons
    from switch_study import jobs as button_jobs
    from thinking_tools import job as deliberation_job
    from thinking_tools import students as deliberation_models
    from tool_names import NAMES as commands
    from tool_names import job as compare_commands
    from tool_slots import job as compare_slots

    # Put early teacher comparisons near the candidates they test. After round
    # one, alternate rolling panels with fixed studies, then continue on new data.
    wave = list(next_panel())
    index = int(wave[0].key.split("-")[1])
    fixed = []
    for job in core_plan():
        fixed.append(job)
        for seed in SEEDS:
            if job.key == f"screen-narrow_{seed}_5120_energy":
                fixed.extend(sub_tasks(seed))
                fixed.append(swap(seed))
                fixed.extend(protection_tasks(seed, LARGER))
                fixed.extend(protection_tasks(seed))
                fixed.append(recheck(seed))
                fixed.extend(conditional_jobs(seed))
                mixes = iter(swap_jobs(seed))
                fixed.append(next(mixes))
                fixed.append(next(mixes))
                # Start mapping as soon as the within-label control is evaluated.
                scan = iter(policy_scan(seed))
                for comparison in policy_jobs(seed):
                    fixed.append(comparison)
                    if comparison.key == f"eval-policy_{seed}_shuffled":
                        fixed.append(next(scan))
                        fixed.extend(mixes)
                        for study in operand_jobs(seed):
                            fixed.append(study)
                            if study.key == f"eval-operand_{seed}_soft":
                                fixed.extend(order_jobs(seed))
                        fixed.extend(binding_jobs(seed))
                        fixed.extend(
                            head_edits(
                                seed,
                                (
                                    "focus",
                                    "trim",
                                    "calibrate",
                                    "repair",
                                    "guard",
                                    "half",
                                ),
                            )
                        )
                    if comparison.key == f"mcp-policy_{seed}_hard":
                        fixed.extend(joint_jobs(seed))
                        fixed.extend(head_edits(seed, ("placebo", "light")))
                        if seed == SEEDS[0]:
                            fixed.extend(portable_jobs(seed, ("BF16",)))
                        fixed.append(margin_job(seed))
                        fixed.extend(head_edits(seed, ("paired",)))
                        fixed.extend(
                            public_test(name) for name in attention_models(seed)
                        )
                        if seed == SEEDS[0]:
                            fixed.extend(portable_jobs(seed, ("Q4_K_M",)))
                            fixed.append(compare_commands(commands[1]))
                            fixed.extend(portable_jobs(seed, ("Q6_K",)))
                        fixed.append(evidence_job(source(seed)))
                        fixed.append(probe_job(seed))
                        fixed.extend(evidence_edits(seed, ("soft", "keys", "gain")))
                        if seed == SEEDS[0]:
                            fixed.append(compare_commands("teacher"))
                            fixed.append(evidence_job("teacher"))
                            fixed.append(cues_job())
                        fixed.extend(evidence_edits(seed, ("keyrandom",)))
                        fixed.append(argument_job(lookup_base(seed)))
                        fixed.append(argument_job(source(seed)))
                        budgets = [
                            j
                            for j in budget_jobs(seed)
                            if j.key != "policy-budget-teacher"
                        ]
                        fixed.extend(budgets[:1])
                        fixed.append(boundary_test(lookup_base(seed)))
                        fixed.append(boundary_scan(seed))
                        fixed.extend(argument_edits(seed, ("stop",)))
                        fixed.extend(condition_maps(seed))
                        fixed.extend(
                            condition_edits(seed, ("gain", "control", "small"))
                        )
                        fixed.extend(condition_edits(seed, ("graft",)))
                        fixed.append(boundary_test(reader(seed)))
                        fixed.append(boundary_test(condition_model(seed, "graft")))
                        fixed.append(compare_slots(condition_model(seed, "graft")))
                        fixed.append(compare_slots(reader(seed)))
                        fixed.append(compare_slots(lookup_edit(seed, "keys")))
                        if seed == SEEDS[0]:
                            fixed.extend(deploy_lookups(("BF16",)))
                        fixed.extend(condition_edits(seed, ("placebo",)))
                        fixed.append(compare_slots(condition_model(seed, "placebo")))
                        if seed == SEEDS[0]:
                            fixed.append(compare_slots("teacher"))
                        fixed.extend(compact_jobs(seed, ("joint",)))
                        if seed == SEEDS[0]:
                            fixed.extend(
                                deploy_lookups(
                                    ("BF16",), names=(compact_model(seed, "joint"),)
                                )
                            )
                        fixed.append(next(exports(seed, 3072, "conditional")))
                        fixed.extend(compact_jobs(seed, ("thin",)))
                        fixed.append(compact_map_job(seed))
                        if seed == SEEDS[0]:
                            fixed.append(deliberation_job("teacher"))
                            fixed.append(condition_teacher())
                            fixed.append(reasoning_job("teacher"))
                            fixed.append(argument_job("teacher"))
                        first_checks = [
                            compact_model(seed, k)
                            for k in ("joint", "mentor", "thin", "thinmentor")
                        ]
                        fixed.extend(compact_jobs(seed, ("mentor",)))
                        if seed == SEEDS[0]:
                            fixed.extend(
                                deploy_lookups(
                                    ("Q4_K_M",), names=(compact_model(seed, "joint"),)
                                )
                            )
                            portable = list(portable_reasoning())
                            fixed.extend(
                                j
                                for j in portable
                                if not j.key.endswith("-deliberating")
                            )
                        controls = list(
                            compact_jobs(
                                seed, ("direct", "randomheads", "oracle", "vocabmentor")
                            )
                        )
                        early = ("assemble-", "reload-")
                        fixed.extend(j for j in controls if j.key.startswith(early))
                        fixed.extend(relay_maps(seed))
                        fixed.extend(relay_training(seed, keys=True))
                        fixed.extend(relay_depths(seed))
                        fixed.append(reasoning_job(first_checks[0]))
                        fixed.append(depth_visits(seed))
                        depth_runs = list(depth_edits(seed))
                        memory_suffixes = tuple("_" + arm for arm in MEMORY)
                        memory_runs = [
                            j for j in depth_runs if j.key.endswith(memory_suffixes)
                        ]
                        depth_runs = [
                            j for j in depth_runs if not j.key.endswith(memory_suffixes)
                        ]
                        later_depth = (
                            "_shared",
                            "_weak",
                            "_key",
                            "_linked",
                            "_rotated",
                            "_endpoint",
                            "_weakquick",
                            "_weakshift",
                            "_weakpermuted",
                        )
                        fixed.extend(
                            j for j in depth_runs if not j.key.endswith(later_depth)
                        )
                        fixed.append(path_job(seed))
                        relay_runs = list(relay_training(seed, keys=False))
                        fixed.extend(j for j in relay_runs if j.key == "relay-teacher")
                        if seed == SEEDS[0]:
                            fixed.append(rollback_job())
                        blocks = list(compact_jobs(seed, PATH_EDITS))
                        fixed.extend(j for j in blocks if j.key.startswith(early))
                        if seed == SEEDS[0]:
                            fixed.extend(suffix_job(arm) for arm in SUFFIX_ARMS)
                            fixed.append(suffix_job("weak", SUFFIX_FORMAT))
                            fixed.extend(protect_routes())
                            fixed.append(suffix_job("base", SUFFIX_FORMAT))
                            fixed.extend(restore_routes())
                            fixed.extend(
                                j
                                for j in prompt_checks()
                                if not j.key.endswith("-teacher")
                            )
                            fixed.extend(interactive_checks())
                            fixed.extend(precision_jobs())
                            fixed.append(reasoning_job("student"))
                            finish = list(closing_jobs())
                            guards = [
                                j
                                for j in finish
                                if j.key.startswith("reasoning-guard-")
                            ]
                            fixed.extend(j for j in finish if j not in guards)
                            fixed.append(position_probe())
                            parents = list(fullwidth_jobs())
                            fixed.extend(
                                j
                                for j in parents
                                if not j.key.startswith("parent-long-")
                            )
                            fixed.extend(precision_serial_jobs())
                            fixed.extend(context_jobs())
                            fixed.append(reasoning_job("core"))
                            fixed.extend(
                                contrast_job(role) for role in ("small", "dense")
                            )
                            fixed.extend(
                                interchange_fit.job(arm) for arm in interchange_fit.ARMS
                            )
                            fixed.append(trace_width.job())
                            trace_jobs = list(trace_deploy.jobs())
                            edge_jobs = list(interchange_export.jobs())
                            early_q4 = {
                                f"interchange-gguf-{arm}"
                                for arm in (
                                    "base",
                                    "mass",
                                    "masspair",
                                    "self",
                                    "massshift",
                                    "choices",
                                )
                            }
                            first_tools = (
                                "mass",
                                "masspair",
                                "self",
                                "massshift",
                                "choices",
                            )
                            fixed.extend(
                                public_test(interchange_fit.name(arm))
                                for arm in first_tools
                            )
                            fixed.extend(j for j in edge_jobs if j.key in early_q4)
                            fixed.append(trace_width.followup())
                            fixed.extend(
                                j
                                for j in trace_jobs
                                if not j.key.startswith("trace-long-")
                            )
                            fixed.extend(
                                public_test(interchange_fit.name(arm))
                                for arm in interchange_fit.ARMS
                                if arm not in first_tools
                            )
                            fixed.append(channel_order.job())
                            fixed.extend(
                                contrast_job(role)
                                for role in ("student", "middle", "teacher")
                            )
                            fixed.extend(
                                entry_rule.job(role) for role in entry_rule.ROLES
                            )
                            fixed.extend(
                                order_transfer.job(role)
                                for role in order_transfer.SOURCES
                            )
                            fixed.extend(
                                interchange_fit.job(k) for k in ("paired14", "single14")
                            )
                            fixed.extend(order_deploy.jobs())
                            fixed.extend(order_storage.jobs())
                            threshold_jobs = list(threshold_shift.jobs())
                            fixed.extend(
                                j
                                for j in threshold_jobs
                                if j.key != "threshold-replay-teacher"
                            )
                            fixed.extend(
                                interchange_fit.job(k)
                                for k in ("paired_self", "true_labels")
                            )
                            fixed.extend(interchange_export.jobs(pair_labels.ARMS))
                            fixed.extend(j for j in edge_jobs if j.key not in early_q4)
                            fixed.append(reasoning_job("wide"))
                            fixed.extend(matched_width_jobs())
                            fixed.append(drift_fit.job())
                            # Measure deployment damage under the same long budget as the parent.
                            baseline_long = "trace-long-" + drift_fit.BASE
                            fixed.extend(
                                j for j in trace_jobs if j.key == baseline_long
                            )
                            fixed.append(bit_calibrate.job())
                            for trial in live_reserve.jobs():
                                fixed.append(trial)
                                if trial.key == "live-core-reserve":
                                    fixed.append(bit_export.job())
                                    fixed.append(bit_map.job())
                                    fixed.append(work_path.job())
                                    fixed.append(bit_patch.job())
                                    fixed.append(logic_map.job())
                            fixed.append(prefix_effect.job())
                            fixed.append(work_literal.job())
                            fixed.append(prefix_fit.job())
                            fixed.extend(prefix_deploy.jobs(("paired",)))
                            fixed.append(logic_teacher.job())
                            logic = list(logic_deploy.jobs(coalesce=True))
                            # Fit the two students on the same teacher decisions before
                            # the longer deployment runs. Keep the repeat control matched.
                            immediate = {
                                f"logic-fit-{role}-{fit}"
                                for role in ("small", "parent")
                                for fit in ("paired", "salvage", "repeat")
                            }
                            fixed.extend(j for j in logic if j.key in immediate)
                            logic = [j for j in logic if j.key not in immediate]
                            fixed.append(ffn_order.job())
                            fixed.append(prefix_interactions.job())
                            repairs = list(residual_deploy.jobs())
                            fixed.extend(
                                j for j in repairs if not j.key.startswith("live-")
                            )
                            fixed.append(ffn_response.job())
                            fixed.append(residual_probe.job())
                            fixed.append(contrast_width.job())
                            early_logic = {
                                j.key
                                for j in logic
                                if "-paired" in j.key
                                or "-salvage" in j.key
                                or "-repeat" in j.key
                                or "-original-" in j.key
                                or j.key == "logic-inputs"
                            }
                            # Get an early independent readout of the teacher fit.
                            # Keep the substantially longer deadline tests paired.
                            preview = {
                                j.key
                                for j in logic
                                if j.key == "logic-inputs"
                                or j.key.endswith("-original-direct")
                                or (
                                    "-paired" in j.key
                                    and not j.key.endswith(("-reserve", "-regression"))
                                )
                            }
                            fixed.extend(j for j in logic if j.key in preview)
                            logic = [j for j in logic if j.key not in preview]
                            storage = list(bit_deploy.jobs())
                            fixed.extend(
                                j
                                for j in storage
                                if j.key.startswith("precision-direct-")
                            )
                            fixed.extend(
                                selective_fit.job(k) for k in selective_fit.SOURCES
                            )
                            fixed.extend(
                                selective_edit.job(k) for k in selective_fit.SOURCES
                            )
                            selective = list(selective_deploy.jobs())
                            fixed.extend(
                                j for j in selective if j.key.endswith("-direct")
                            )
                            revisions = list(route_revision.jobs())
                            fixed.extend(
                                j
                                for j in revisions
                                if j.key == "revision-inputs"
                                or j.key.endswith("-direct")
                            )
                            prefix_controls = list(
                                prefix_deploy.jobs(
                                    k for k in prefix_fit.ARMS if k != "paired"
                                )
                            )
                            fixed.extend(
                                j
                                for j in prefix_controls
                                if not j.key.startswith("live-")
                            )
                            policies = list(live_reserve.precision_jobs())
                            ordering = {
                                f"live-{arm}-{mode}"
                                for arm in (
                                    "wide",
                                    "aligned",
                                    *bit_deploy.SORTED,
                                    *bit_deploy.SELECTED,
                                )
                                for mode in live_reserve.MODES
                            }
                            reserve_first = {
                                "live-repair-pad-reserve",
                                "live-repair-ranked-reserve",
                            }
                            trained = list(trained_deploy.jobs())
                            fixed.extend(
                                j for j in trained if j.key.endswith("-revision-direct")
                            )
                            fixed.extend(
                                j
                                for j in trained
                                if j.key.endswith("-direct")
                                and not j.key.endswith("-revision-direct")
                            )
                            fixed.extend(moving_revision.jobs())
                            extended = list(moving_revision.long_jobs())
                            fixed.extend(
                                j for j in extended if j.key == "moving-long-inputs"
                            )
                            fixed.extend(
                                j for j in revisions if j.key == "revision-teacher"
                            )
                            positions = list(matched_positions.jobs())
                            fixed.extend(
                                j for j in positions if not j.key.endswith("-teacher")
                            )
                            fixed.extend(j for j in repairs if j.key in reserve_first)
                            fixed.append(code_fit.job())
                            fixed.extend(source_map.jobs())
                            fixed.extend(source_trial.jobs())
                            corrections = list(code_deploy.jobs())
                            fixed.extend(
                                j for j in corrections if j.key.endswith("-matched")
                            )
                            fixed.extend(
                                j for j in corrections if j.key.endswith("-direct")
                            )
                            tools = list(evidence_choice.jobs())
                            fixed.extend(
                                j
                                for j in tools
                                if j.key == "choice-snapshot"
                                or j.key.endswith("-direct")
                            )
                            # Check transfer to interactive tasks at the trained width.
                            early_live = {
                                "live-selective-core-full-reserve",
                                "live-selective-core-selective-reserve",
                            }
                            fixed.extend(j for j in selective if j.key in early_live)
                            records = [*held_sources.jobs(), *held_rules.jobs()]
                            fixed.extend(
                                j
                                for j in records
                                if j.key.endswith(("-inputs", "-build", "-direct"))
                            )
                            fixed.extend(j for j in tools if j.key == "choice-teacher")
                            fixed.extend(
                                j for j in records if j.key.endswith("-teacher")
                            )
                            trimmed = list(block_trial.jobs())
                            fixed.extend(
                                j
                                for j in trimmed
                                if not j.key.endswith("-deliberating")
                            )
                            fixed.append(block_pair.job())
                            fixed.append(paired_files.job())
                            fixed.append(block_cpu.job())
                            fixed.append(block_cpu.gpu_job())
                            fixed.append(block_response.job())
                            fixed.extend(command_row.jobs())
                            fixed.extend(order_effect.jobs())
                            fixed.extend(command_row.jobs(command_row.EOS))
                            fixed.extend(command_row.jobs(command_row.BARE))
                            fixed.extend(norm_transfer.jobs())
                            distractors, swaps, direct_pairs, later_evidence = (
                                evidence_order()
                            )
                            fixed.append(distractors[0])
                            fixed.extend(swaps)
                            fixed.extend(display_trial.jobs(display_trial.DECIMAL))
                            fixed.extend(norm_transfer.jobs(orders=True))
                            fixed.extend(distractors[1:])
                            fixed.extend(norm_transfer.jobs(replay=True))
                            fixed.append(card_focus.job())
                            fixed.extend(card_focus.trials())
                            fixed.append(card_practice.job())
                            fixed.extend(card_focus.trials(trained=True))
                            fixed.append(direct_pairs[0])
                            fixed.extend(quick_reasoning.jobs())
                            fixed.extend(direct_pairs[1:])
                            fixed.extend(second_width.jobs())
                            fixed.append(channel_rank.job())
                            fixed.append(channel_replay.job())
                            fixed.extend(channel_deploy.jobs())
                            fixed.extend(later_evidence)
                            # Recover the 768-token reasoning comparisons before
                            # spending more updates on short catalog responses.
                            early_live_orders = {
                                "live-distilled-energy-reserve",
                                "live-distilled-plain-reserve",
                            }
                            fixed.extend(
                                j for j in trained if j.key in early_live_orders
                            )
                            early_layouts = ("layout-q3-other", "layout-selected")
                            fixed.extend(order_followups(early_layouts, trimmed))
                            fixed.extend(paired_evidence.jobs("deliberating"))
                            fixed.extend(
                                j for j in records if j.key.endswith("-deliberating")
                            )
                            fixed.extend(
                                j for j in tools if j.key.endswith("-deliberating")
                            )
                            fixed.extend(
                                j
                                for j in trained
                                if j.key.startswith("live-")
                                and j.key not in early_live_orders
                            )
                            # A separate CPU worker converts verified models in parallel.
                            # Keep the ordinary serial path as an idempotent fallback.
                            fixed.extend(
                                j for j in selective if j.key.endswith("-export")
                            )
                            fixed.extend(
                                live_reserve.trials(
                                    (r, "reserve") for r in live_reserve.NARROW
                                )
                            )
                            fixed.extend(j for j in trained if j.key == "trained-build")
                            fixed.extend(
                                j for j in positions if j.key.endswith("-teacher")
                            )
                            fixed.extend(
                                j for j in extended if j.key != "moving-long-inputs"
                            )
                            fixed.extend(
                                j for j in corrections if j.key.startswith("live-")
                            )
                            fixed.extend(
                                live_reserve.trials(
                                    (k, "reserve")
                                    for k in (
                                        *source_map.KEYS,
                                        *source_trial.layout.KEYS,
                                    )
                                    if k not in early_layouts
                                )
                            )
                            fixed.extend(
                                j
                                for j in trimmed
                                if j.key.endswith("-deliberating")
                                and not j.key.startswith(
                                    (norm_transfer.SOURCE, *norm_transfer.b.CONTROLS)
                                )
                            )
                            fixed.extend(
                                live_reserve.trials(
                                    (k, "reserve")
                                    for k in block_trial.b.ALL
                                    if k
                                    not in (
                                        norm_transfer.SOURCE,
                                        *block_trial.b.CONTROLS,
                                    )
                                )
                            )
                            fixed.extend(source_trial.long_jobs())
                            route_deadlines = list(long_routes.jobs())
                            route_priority = {
                                "route-long-inputs",
                                "route-long-source",
                                *("route-long-" + k for k in contrast_width.STUDIES),
                            }
                            fixed.extend(
                                j for j in route_deadlines if j.key in route_priority
                            )
                            fixed.extend(
                                j
                                for j in selective
                                if j.key.startswith("live-") and j.key not in early_live
                            )
                            fixed.extend(
                                j for j in revisions if j.key.endswith("-deliberating")
                            )
                            fixed.extend(
                                j for j in trained if j.key.endswith("-deliberating")
                            )
                            fixed.extend(
                                j
                                for j in repairs
                                if j.key.startswith("live-")
                                and j.key not in reserve_first
                            )
                            fixed.extend(
                                j
                                for j in logic
                                if j.key in early_logic
                                and not j.key.startswith("live-")
                            )
                            fixed.extend(j for j in policies if j.key in ordering)
                            fixed.extend(
                                j
                                for j in logic
                                if j.key in early_logic and j.key.startswith("live-")
                            )
                            fixed.extend(
                                j for j in prefix_controls if j.key.startswith("live-")
                            )
                            fixed.extend(
                                j
                                for j in threshold_jobs
                                if j.key == "threshold-replay-teacher"
                            )
                            fixed.extend(
                                j
                                for j in storage
                                if j.key.startswith("precision-long-")
                            )
                            fixed.extend(pair_review.jobs())
                            fixed.extend(
                                j
                                for j in trace_jobs
                                if j.key.startswith("trace-long-")
                                and j.key != baseline_long
                            )
                            fixed.extend(
                                j
                                for j in route_deadlines
                                if j.key not in route_priority
                            )
                            fixed.extend(j for j in policies if j.key not in ordering)
                            fixed.extend(j for j in logic if j.key not in early_logic)
                            fixed.extend(deadline_extension.jobs())
                            budget_files = {
                                f"reason-gguf-{n}-Q4_K_M-deliberating"
                                for n in reserved_variants()
                            }
                            fixed.extend(j for j in portable if j.key in budget_files)
                            fixed.extend(
                                j for j in parents if j.key.startswith("parent-long-")
                            )
                            fixed.append(guards[0])
                            fixed.extend(
                                reasoning_job(interchange_fit.name(arm))
                                for arm in pair_labels.ARMS
                            )
                            fixed.extend(
                                reasoning_job(interchange_fit.name(arm))
                                for arm in interchange_fit.ARMS
                            )
                            for fmt in SMALL_FORMATS:
                                fixed.extend(
                                    suffix_job(a, fmt) for a in ("weak", "base")
                                )
                        fixed.extend(
                            j for j in depth_runs if j.key.endswith(later_depth)
                        )
                        if seed == SEEDS[0]:
                            fixed.extend(
                                suffix_job(arm, SUFFIX_FORMAT)
                                for arm in SUFFIX_ARMS
                                if arm not in ("weak", "base")
                            )
                        fixed.extend(projection_jobs(seed))
                        if seed == SEEDS[0]:
                            fixed.extend(
                                reasoning_job(n)
                                for n in ANCESTORS
                                if n not in ("student", "core", "wide")
                            )
                            fixed.extend(guards[1:])
                            fixed.extend(
                                reasoning_job(n)
                                for n in guard_models(seed)
                                if n.startswith("closing_context_")
                            )
                        fixed.extend(
                            j
                            for j in relay_runs
                            if j.key.endswith(("_cross", "_plain"))
                        )
                        if seed == SEEDS[0]:
                            fixed.append(capped_job())
                        fixed.extend(memory_runs)
                        fixed.extend(memory_jobs(seed))
                        if seed == SEEDS[0]:
                            fixed.extend(
                                j for j in prompt_checks() if j.key.endswith("-teacher")
                            )
                            fixed.append(suffix_job("teacher"))
                        fixed.append(argument_scan(seed))
                        fixed.extend(j for j in blocks if not j.key.startswith(early))
                        fixed.extend(
                            compact_jobs(
                                seed, tuple(k for k in VOCABULARY if k != "vocabmentor")
                            )
                        )
                        fixed.extend(button_jobs(seed))
                        fixed.extend(
                            j
                            for j in relay_runs
                            if not j.key.endswith(("teacher", "_cross", "_plain"))
                        )
                        fixed.extend(public_test(relay(seed, arm)) for arm in RELAYS)
                        fixed.extend(public_test(n) for n in depth_models(seed))
                        if seed == SEEDS[0]:
                            fixed.extend(presentations())
                            fixed.extend(
                                j
                                for j in portable
                                if j.key.endswith("-deliberating")
                                and j.key not in budget_files
                            )
                        fixed.append(reasoning_job(first_checks[1]))
                        fixed.extend(public_test(buttons(seed, arm)) for arm in BUTTONS)
                        button_checks = [
                            buttons(seed, arm) for arm in ("long", "random")
                        ]
                        fixed.extend(reasoning_job(n) for n in button_checks)
                        fixed.extend(
                            argument_edits(seed, ("teacher", "constant", "rotated"))
                        )
                        fixed.extend(
                            argument_edits(seed, ("both", "bothmean", "bothrotated"))
                        )
                        fixed.extend(
                            compact_jobs(seed, ("protect", "sitecontrol", "nearzero"))
                        )
                        fixed.extend(j for j in controls if not j.key.startswith(early))
                        fixed.extend(compact_jobs(seed, ("thinmentor",)))
                        if seed == SEEDS[0]:
                            fixed.extend(
                                deploy_lookups(
                                    ("BF16", "Q4_K_M"),
                                    names=(
                                        compact_model(seed, "mentor"),
                                        compact_model(seed, "path"),
                                    ),
                                )
                            )
                            fixed.extend(
                                deploy_lookups(
                                    ("BF16", "Q4_K_M"),
                                    names=(compact_model(seed, "thin"),),
                                )
                            )
                            fixed.extend(
                                deploy_lookups(
                                    ("Q6_K",),
                                    names=(
                                        compact_model(seed, "joint"),
                                        compact_model(seed, "thin"),
                                    ),
                                )
                            )
                        fixed.extend(audit_job(n) for n in audit_students(seed))
                        if seed == SEEDS[0]:
                            fixed.append(history_job("teacher"))
                            fixed.append(audit_job("teacher"))
                        fixed.extend(reasoning_job(n) for n in first_checks[2:])
                        fixed.extend(history_job(n) for n in history_students(seed))
                        fixed.extend(
                            condition_edits(
                                seed, ("mentor", "random", "direct", "oracle")
                            )
                        )
                        fixed.extend(
                            condition_edits(
                                seed,
                                (
                                    "combined",
                                    "combinedrandom",
                                    "smallcontrol",
                                ),
                            )
                        )
                        fixed.extend(compact_jobs(seed, ("reader", "random")))
                        fixed.extend(
                            compact_jobs(
                                seed,
                                (
                                    "thindirect",
                                    "thinrandomheads",
                                    "thinoracle",
                                ),
                            )
                        )
                        fixed.extend(cross_job(n) for n in cross_transfer(seed))
                        fixed.extend(argument_edits(seed, ("stopearly", "stoprandom")))
                        fixed.extend(budgets[1:2])
                        if seed == SEEDS[0]:
                            fixed.extend(deploy_lookups(("Q6_K",)))
                            fixed.append(compare_commands(commands[2]))
                        fixed.extend(budgets[2:])
                        fixed.append(next(exports(seed, 3072, "permuted")))
                        fixed.extend(
                            compact_jobs(seed, ("null", "thinreader", "thinrandom"))
                        )
                        fixed.extend(
                            deliberation_job(n) for n in deliberation_models(seed)
                        )
                        fixed.extend(condition_budgets(seed))
                        fixed.extend(compact_long_jobs(seed))
                        for arm in ("gain", "placebo", "combined", "combinedrandom"):
                            fixed.append(boundary_test(condition_model(seed, arm)))
                        fixed.extend(
                            reasoning_job(n)
                            for n in guard_models(seed)
                            if n not in first_checks + button_checks
                            and not n.startswith(("closing_", "interchange_"))
                        )
                        fixed.extend(
                            evidence_edits(seed, ("keyweak", "explicit", "repeat"))
                        )
                        if seed == SEEDS[0]:
                            fixed.extend(deploy_lookups(("Q4_K_M",)))
                        fixed.extend(evidence_edits(seed, ("records", "query")))
                        fixed.extend(argument_edits(seed, ("random", "weak")))
                        fixed.append(margin_job(seed, varied=True))
                        fixed.extend(
                            head_edits(seed, ("varied", "constant", "relabel"))
                        )

                        fixed.extend(decision_checks(seed, early=True))
                        fixed.extend(
                            evidence_edits(seed, ("shuffled", "random", "weak"))
                        )
                        fixed.extend(
                            head_edits(seed, ("shift", "reverse", "energy", "sample"))
                        )
                        fixed.extend(
                            head_edits(
                                seed, ("varfixed", "varshuffle", "plain", "unlocked")
                            )
                        )
                    if (
                        comparison.key == f"eval-policy_{seed}_hard"
                        and seed == SEEDS[0]
                    ):
                        fixed.append(next(operand_controls(seed)))
                fixed.extend(scan)
                if seed == SEEDS[0]:
                    fixed.append(cross_job("teacher"))
                    fixed.append(next(budget_jobs(seed)))
            if job.key == f"screen-narrow_{seed}_5120_energy_keys":
                fixed.extend(decision_checks(seed, early=False))
    fixed.extend(extended_plan())
    fixed = list(prioritize_stopping_checks(list(replicate_lookups(fixed))))
    fixed = list(prioritize_span_references(fixed))
    if index < 2:
        target = f"screen-narrow_{SEEDS[index]}_5120_energy_keys"
        offset = next(i + 1 for i, job in enumerate(fixed) if job.key == target)
    else:
        offset = min(len(fixed), 50 + 35 * (index - 2))
    yield from fixed[:offset]
    yield from wave
    yield from fixed[offset:]


def choose(tasks, failures, now):
    waiting = blocked = complete = 0
    selected = None
    for job in tasks:
        if ready(job.marker):
            complete += 1
            continue
        fail = failures.get(job.key, {})
        if (
            fail.get("retry_at", 0) > now
            or fail.get("tries", 0) >= 2
            or not all(ready(p) for p in job.requires)
        ):
            blocked += 1
            continue
        if selected is None:
            selected = job
        waiting += 1
    return selected, {"complete": complete, "eligible": waiting, "waiting": blocked}


def step():
    from identical_trials import distinct
    from reasoning_launch import prepare_command

    now = time.time()
    failures = json.loads(FAILURES.read_text()) if FAILURES.exists() else {}
    jobs = list(plan())
    if len({job.key for job in jobs}) != len(jobs):
        raise RuntimeError("Duplicate job")
    # Omit only identical long evaluations with no remaining outside consumers.
    # A failed equivalence check leaves both real evaluations scheduled.
    requested = len(jobs)
    try:
        jobs = distinct(jobs)
    except (OSError, ValueError, KeyError) as exc:
        print("Cannot verify equivalent files", exc, flush=True)
    job, counts = choose(jobs, failures, now)
    free = shutil.disk_usage(".").free
    pause = PAUSE.exists()
    state = {
        **counts,
        "identical_omitted": requested - len(jobs),
        "time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "free_gib": free // 2**30,
        "failed": [k for k, v in failures.items() if v["tries"] >= 2],
        "current": None,
    }
    if pause or free < MIN_FREE or job is None:
        state["status"] = (
            "paused"
            if pause
            else "low storage"
            if free < MIN_FREE
            else "waiting for prerequisites"
            if counts["waiting"]
            else "complete"
        )
        write(STATE, state)
        print(state, flush=True)
        return 60
    state.update(current=job.key, status="running or queued")
    write(STATE, state)
    print(state, flush=True)
    log = ROOT / "logs" / (job.key + ".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    with log.open("a") as out:
        print(state["time"], job.key, file=out, flush=True)
        result = subprocess.run(
            prepare_command(job.command), stdout=out, stderr=subprocess.STDOUT, check=False
        )
    # Preserve operator updates to unrelated retries while a long job is running.
    failures = json.loads(FAILURES.read_text()) if FAILURES.exists() else {}
    if result.returncode != 0 or not ready(job.marker):
        failures[job.key] = {
            "tries": failures.get(job.key, {}).get("tries", 0) + 1,
            "exit": result.returncode,
            "retry_at": time.time() + 600,
        }
        print("Review", job.key, failures[job.key], flush=True)
    else:
        failures.pop(job.key, None)
        print("Verified", job.key, round(time.time() - now, 1), "s", flush=True)
    write(FAILURES, failures)
    return 0


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        delay = step()
        if delay:
            time.sleep(delay)
