"""Refresh only finished interaction comparisons during the ten-minute queue check."""

import time
from pathlib import Path

import dense_scale_carry_report as carry
import dense_scale_context_broad as broad
import dense_scale_context_losses as losses
import dense_scale_context_report as context
import dense_scale_context_subjects as subjects
import dense_scale_factor_fresh_report as fresh
import dense_scale_inherit_report as inherit_report
import dense_scale_lookup_report as lookup
import dense_scale_operator_report as operator_report
import dense_scale_response_positions_report as positions
import dense_scale_response_report as response
import dense_scale_response_year_report as year
import dense_scale_serving_report as serving
import dense_scale_shelter_report as shelter
import dense_scale_source_card_report as source_card
import dense_scale_source_mechanism_report as card_map
import dense_scale_source_report as source_effects
import dense_scale_splice_report as splice
import dense_scale_verdict_fresh_report as review_fresh
import dense_scale_verdict_report as verdict
import dense_scale_verdict_tools_report as proposal_tools
import dense_scale_work_suffix_report as suffix
import dense_scale_work_swap_report as work_swap
import dense_switch_exchange_report as exchange
import dense_three_report as three
import numerical_refresh


def milestones():
    trial = context.trial
    yield trial.d.HELD
    for name in trial.MODES:
        yield trial.stage(name).marker(trial.c.RESET)
    yield fresh.f.study().student().marker(fresh.f.c.RESET, fresh.f.t.LONG)
    for label in broad.ORDER:
        yield broad.marker(label)
    yield response.d.HELD
    for name in response.trial.MODES:
        yield response.trial.stage(name).marker(response.c.RESET)
    yield year.y.marker(year.y.c.RESET)
    yield carry.d.READY
    yield carry.evaluation.READY
    yield splice.evaluation.READY
    yield work_swap.w.marker(work_swap.w.READ, work_swap.w.c.RESET)
    yield operator_report.capture.READY
    yield suffix.s.marker(suffix.s.c.RESET)
    yield from verdict.milestones()
    yield review_fresh.teacher_marker()
    yield review_fresh.marker()
    yield from proposal_tools.milestones()
    yield from shelter.milestones()
    yield from source_effects.milestones()
    yield from serving.milestones()
    yield source_card.card.READY
    yield from card_map.milestones()
    yield from lookup.milestones()
    yield from three.milestones()
    yield from inherit_report.milestones()
    control = operator_report.trial
    for m in control.ORDER:
        yield control.writer.marker(control.w.WRITE, m)
    for name in control.PANELS:
        yield control.panel(name).stage().marker(control.c.RESET)
    for name in splice.trial.MODES:
        yield splice.trial.stage(name).marker(splice.c.RESET)
    for name in carry.trial.MODES:
        yield carry.trial.stage(name).marker(carry.c.RESET)
    for key in positions.pos.EDITS:
        yield positions.pos.marker(key, positions.pos.LATE)


def snapshot():
    # A pending result may be written before a refresh and renamed into
    # place only after validation. On this Linux host rename advances ctime.
    times = {}
    for path in milestones():
        if path.is_file():
            stat = path.stat()
            times[path] = max(stat.st_mtime_ns, stat.st_ctime_ns)
    return times


def render(previous, lines):
    start = [s for s in previous.splitlines() if s.startswith(fresh.TITLE)]
    end = [s for s in previous.splitlines() if s.startswith(exchange.START)]
    if len(start) != 1 or len(end) != 1:
        raise ValueError("Ambiguous interaction report")
    return numerical_refresh.replace(previous, lines, start[0], end[0])


def checked_section(module):
    from importlib import import_module

    from route_revision import report_identifiers

    with report_identifiers():
        return import_module(module).report()


def section_rows(sections):
    # The deployment studies independently replay large chains of checks.
    # Use fresh interpreter processes with independent configuration guards.
    if (
        len(sections) > 1
        and sections[0]
        in (
            three.frozen_transfer,
            three.ffn_exchange,
            three.independent_transfer,
            three.coupled,
            three.stopping,
            three.key_repair,
            three.receipts,
            three.receipt_decisions,
            three.unit_transfer,
            three.mobile,
            three.observation,
            three.calendar_link,
            three.subset_results,
            three.schema_results,
        )
        and all(hasattr(s, "__name__") for s in sections)
    ):
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        with ProcessPoolExecutor(
            max_workers=4, mp_context=get_context("spawn")
        ) as pool:
            outputs = pool.map(checked_section, [s.__name__ for s in sections])
            return [line for rows in outputs for line in rows]
    return [line for section in sections for line in section.report()]


def recent(previous, changed):
    """Rebuild the smallest closed suffix containing the newer results."""
    suffix = (
        three.coverage,
        three.inventory,
        three.depth,
        three.transfer,
        three.nuisance,
        three.finish,
        three.finish_tools,
        three.route,
        three.route_fit,
        three.format_answers,
        three.balance,
        three.digit,
        three.card,
        three.fifth,
        three.repetition,
        three.address,
        three.compare,
        three.compare_repeat,
        three.span,
        three.binding,
        three.presence,
        three.groups,
        three.refold,
        three.drift_gate,
        three.drift,
        three.drift_transfer,
        three.translate,
        three.topic,
        three.identifier,
        three.key_transfer,
        three.key_lock,
        three.wind_alias,
        three.prefixes,
        three.short_reference,
        three.selector_axis,
        three.logic_profile,
        three.logic_signals,
        three.offsets,
        three.threshold,
        three.donor,
        three.roles,
        three.selector,
        three.wording_transfer,
        three.continuation,
        three.action_transfer,
        three.request_transfer,
        three.name_study,
        three.preference_study,
        three.selection_study,
        three.weather_study,
        three.phase_study,
        three.factorial_study,
        three.after_study,
        three.terminal_study,
        three.compose_study,
        three.cutoff_study,
        three.stock_study,
        three.budget_study,
        three.gate_study,
        three.thought_guard,
        three.transport_study,
        three.sum_study,
        three.delivery_gap,
        three.late_repair,
        three.fresh_late,
        three.late_transfer,
        three.mode_order,
        three.crossed_order,
        three.mode_swap,
        three.components,
        three.local_skip,
        three.crossed_reason,
        three.sketch,
        three.group_screen,
        three.narrow_width,
        three.early_width,
        three.mask_width,
        three.stream_width,
        three.stop_test,
        three.prompt_history,
        three.relearn,
        three.wording_check,
        three.plane_study,
        three.twin_study,
        three.derivatives,
        three.connections,
        three.transfers_between_cuts,
        three.wording_factors,
        three.learned_wording,
        three.mixed_language,
        three.weak_comparison,
        three.detour_errors,
        three.matched_slopes,
        three.record_selection,
        three.numerical_shift,
        three.deeper_cuts,
        three.block_tests,
        three.paid_repair,
        three.new_readers,
        three.alphabet,
        three.command,
        three.command_fit,
        three.answer_steps,
        three.answer_layout,
        three.rule_direction,
        three.locations,
        three.card_prefix,
        three.initial_requests,
        three.recast,
        three.domains,
        three.record_order,
        three.operation_time,
        three.teacher_changes,
        three.evidence_axes,
        three.evidence_reader,
        three.evidence_means,
        three.month,
        three.repeat_vectors,
        three.subject,
        three.generated_fields,
        three.verdict,
        three.verdict_writes,
        three.numeric,
        three.numeric_pairs,
        three.local_rule,
        three.inequality_transfer,
        three.contrast,
        three.contrast_reason,
        three.polarity_transfer,
        three.operator_depth,
        three.frozen_transfer,
        three.ffn_exchange,
        three.independent_transfer,
        three.coupled,
        three.stopping,
        three.key_repair,
        three.receipts,
        three.receipt_decisions,
        three.unit_transfer,
        three.mobile,
        three.observation,
        three.calendar_link,
        three.subset_results,
        three.schema_results,
        three.independent_skills,
        three.branch_swaps,
        three.action_policy,
        three.tile_control,
        three.operand_control,
        three.action_prefix,
        three.action_port,
        three.action_repeat,
        three.receipt_language,
        three.receipt_balance,
        three.action_exits,
        three.exit_mentor,
        three.response_sort,
        three.response_support,
        three.four_operands,
        three.device_motion,
        three.lexicon_cuts,
        three.reasoning_budgets,
    )
    markers = [set(section.milestones()) for section in suffix]
    if not changed or not changed <= set().union(*markers):
        return None
    # First publication of a study needs an earlier heading to insert after.
    # On later checks skip expensive verification of unaffected studies.
    lines = previous.splitlines()
    end = [s for s in lines if s.startswith(inherit_report.TITLE)]
    if len(end) != 1:
        return None
    first = next(i for i, marks in enumerate(markers) if marks & changed)
    for index in range(first, -1, -1):
        start = [s for s in lines if s.startswith(suffix[index].TITLE)]
        if len(start) > 1:
            return None
        if start:
            rows = section_rows(suffix[index:])
            return numerical_refresh.replace(previous, rows, start[0], end[0])
    return None


def catch_up(text, captures, retries=3):
    """Incorporate newly finished runs without rescoring an unchanged prefix."""
    for attempt in range(retries + 1):
        current = snapshot()
        if captures == current:
            return text, current
        # A modified or removed marker invalidates the in-process cached reads.
        if attempt == retries or not captures.items() <= current.items():
            break
        text = recent(text, current.keys() - captures.keys())
        if text is None:
            break
        captures = current
    return None


def pending_boundary(verified, current, start):
    """Keep later arrivals eligible next time. Reject changes to verified inputs."""
    if verified == current:
        return None
    if not verified.items() <= current.items():
        raise ValueError("Interaction inputs changed during verification")
    return min(start, min(current[p] for p in current.keys() - verified.keys()) - 1)


def update(root):
    import inquiry_report
    from route_revision import report_identifiers

    path = root / "reports/cognition.md"
    if not path.is_file():
        return
    initial = inquiry_report.versions(root)
    with report_identifiers():
        started = time.time_ns()
        captures = snapshot()
        changed = {p for p, v in captures.items() if v > initial[path]}
        if not changed:
            return
        text = path.read_text()
        after = recent(text, changed)
        if after is None:
            after = render(
                text,
                (
                    fresh.report()
                    + losses.report()
                    + subjects.report()
                    + context.report()
                    + broad.report()
                    + response.report()
                    + positions.report()
                    + year.report()
                    + carry.report()
                    + splice.report()
                    + work_swap.report()
                    + operator_report.report()
                    + suffix.report()
                    + verdict.report()
                    + review_fresh.report()
                    + proposal_tools.report()
                    + shelter.report()
                    + source_effects.report()
                    + serving.report()
                    + source_card.report()
                    + card_map.report()
                    + lookup.report()
                    + three.report()
                    + inherit_report.report()
                ),
            )
        # Long verifications can span several training jobs. Record the time
        # covered rather than chasing new markers until the timer runs out.
        boundary = pending_boundary(captures, snapshot(), started)
    if text != after:
        inquiry_report.save_refresh(
            root, initial, {"cognition": after}, verified_through=boundary or started
        )
        print("Updated verified interaction results", len(captures), flush=True)


if __name__ == "__main__":
    update(Path.cwd())
