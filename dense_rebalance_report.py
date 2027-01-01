"""Aggregate the layer trades, fresh prompt checks and physical file measurements."""

from statistics import fmean

import dense_blend_draw_report as blend_draw
import dense_blend_origin_report as origin
import dense_branch_report as branch_parts
import dense_channel_report as channels
import dense_citation_capture as citation
import dense_clutter_report as clutter
import dense_common_gain_report as common_gain
import dense_compare_cuts_report as other_comparisons
import dense_compare_lead_report as comparison_lead
import dense_compare_report as comparison
import dense_context_report as context_cross
import dense_count_cross_report as count_cross
import dense_count_selectivity_report as count_selectivity
import dense_crossing_report as crossing
import dense_curve_pack_report as curve_physical
import dense_curve_refit as curve_refit
import dense_curve_report as curve
import dense_curve_transfer as curve_transfer
import dense_cutoff_clamp_report as fixed_branch
import dense_cutoff_direction as direction
import dense_cutoff_report as cutoff
import dense_date_policy as policy_date
import dense_digit_head_report as source_digits
import dense_digit_report as digits
import dense_evidence_capture as evidence_states
import dense_evidence_interaction as effect_date
import dense_finish_context_report as endpoint
import dense_game_signed as signed_game
import dense_inherit_report as inherit
import dense_input_report as input_edit
import dense_joint_budget_results as budget_results
import dense_joint_compact_report as joint_compact
import dense_joint_memory_report as memory_exchange
import dense_joint_prefix_report as prefix_exchange
import dense_joint_report as joint_bridge
import dense_joint_sorted_report as joint_sorted
import dense_memory_layout as memory_layout
import dense_memory_margin as memory_margin
import dense_memory_pair as memory_pair
import dense_native_source as native_source
import dense_opening_play_report as opening_play
import dense_operand_report as operands
import dense_pair_report as pair_scan
import dense_polar_report as polar
import dense_preserve_report as preserve
import dense_radial_audit as radial_audit
import dense_ready_report as ready
import dense_rebalance_margin as margins
import dense_rebalance_scale as scale
import dense_rebalance_transfer as compare
import dense_rebalance_trial as deploy
import dense_recall_report as distilled_lookup
import dense_region_report as regions
import dense_response_report as response
import dense_role_readout as role_readout
import dense_rotation_report as rotation
import dense_route_attention_report as route_attention
import dense_route_autonomy_report as route_autonomy
import dense_route_boundary_report as route_boundary
import dense_route_duplicate_report as route_duplicate
import dense_route_exchange_report as route_exchange
import dense_route_graph as route_graph
import dense_route_identity_report as route_identity
import dense_route_path_report as route_path
import dense_route_precision_report as route_precision
import dense_route_repeat_audit as repeat_audit
import dense_route_runtime_report as route_runtime
import dense_route_start_report as route_start
import dense_scale_after_impact as after_impact
import dense_scale_after_report as after_report
import dense_scale_band_trial as scale_band
import dense_scale_bridge_report as scale_bridge
import dense_scale_carry_report as carry_results
import dense_scale_command_report as command_report
import dense_scale_context_broad as context_broad
import dense_scale_context_losses as context_losses
import dense_scale_context_report as context_results
import dense_scale_context_subjects as context_subjects
import dense_scale_curve as scale_curve
import dense_scale_cut_report as scale_cut
import dense_scale_entry_report as entry_report
import dense_scale_exchange_report as exchange_report
import dense_scale_factor_file_report as factor_file_report
import dense_scale_factor_fresh_report as factor_fresh_report
import dense_scale_factor_null_report as factor_null_report
import dense_scale_factor_patch_report as factor_patch_report
import dense_scale_factor_report as factor_report
import dense_scale_factor_specificity_report as factor_specificity_report
import dense_scale_factorial_report as factorial_report
import dense_scale_feedback_report as feedback_report
import dense_scale_inherit_report as inherit_report
import dense_scale_location_report as scale_position
import dense_scale_lookup_report as lookup
import dense_scale_memory_report as memory_report
import dense_scale_minimax_report as minimax_report
import dense_scale_offset_held as offset_held
import dense_scale_offset_report as offset_report
import dense_scale_operator_report as operator_results
import dense_scale_path_balance_report as path_balance_report
import dense_scale_path_boundary as path_boundary
import dense_scale_path_controls as path_controls
import dense_scale_path_report as path_report
import dense_scale_play_report as play_report
import dense_scale_reader as scale_reader
import dense_scale_reader_sites as scale_reader_sites
import dense_scale_recipient_trial as scale_recipient
import dense_scale_response_positions_report as response_positions
import dense_scale_response_report as response_results
import dense_scale_response_year_report as year_results_aim
import dense_scale_selection as selection
import dense_scale_serving_report as serving
import dense_scale_shelter_report as shelter
import dense_scale_sixteen_report as sixteen_report
import dense_scale_source_card_report as source_card
import dense_scale_source_mechanism_report as card_map
import dense_scale_source_report as source_effects
import dense_scale_splice_report as splice_results
import dense_scale_start_report as work_start
import dense_scale_stop as scale_stop
import dense_scale_teacher_retention as teacher_retention
import dense_scale_transfer_report as scale_transfer
import dense_scale_verdict_fresh_report as review_fresh
import dense_scale_verdict_report as verdict
import dense_scale_verdict_tools_report as proposal_tools
import dense_scale_work_suffix_report as suffix
import dense_scale_work_swap_report as work_swap
import dense_search_check as policy_check
import dense_search_report as search_policy
import dense_selector_report as selector
import dense_station_report as station
import dense_stream_blend_report as blend
import dense_stream_entry as initial_attention
import dense_stream_fold_trial as stream_folds
import dense_stream_path_report as path_audit
import dense_stream_projection as projection_audit
import dense_stream_readout as final_read
import dense_stream_reconstruct as reconstruction
import dense_stream_stages as search_stages
import dense_stream_table as final_table
import dense_stream_transfer as frozen_transfer
import dense_stream_trial as stream_trial
import dense_sufficiency_fit as sufficiency
import dense_switch_boundary_report as boundary_errors
import dense_switch_drift as form_changes
import dense_switch_exchange_report as premise_exchange
import dense_switch_origin as original_change
import dense_switch_pair_report as pair_deployment
import dense_switch_product_report as product_reader
import dense_switch_quiet_report as quiet_product
import dense_switch_reason as guarded_reason
import dense_switch_reason_controls as guarded_controls
import dense_switch_repeat_report as repeat_reader
import dense_switch_report as answer_forms
import dense_switch_steps_report as step_guards
import dense_three_report as three
import dense_value_binding as value_binding
import dense_value_draw_report as value_draw
import dense_value_lesson as value_lesson
import dense_value_modes as value_modes
import dense_value_order as value_order
import dense_value_product as value_product
import dense_value_ranks as value_ranks
import dense_value_scope as value_scope
import dense_value_sites as value_sites
import dense_value_sixteen as value_sixteen
import dense_value_tools as value_tools
import dense_value_trial as value_trial
import dense_write_trial as rescaled
from followups import row

exports, t = deploy.exports, deploy.t
study, plan = exports.study, exports.plan
START = "**Which layers should keep more of the file?**"


def averages(seq):
    size = len(seq) // 6
    if len(seq) not in (48, 96):
        raise ValueError("Unrecognized split")
    parts = [seq[i * size : (i + 1) * size] for i in range(3)] + [seq[size * 3 :], seq]
    return [f"{fmean(v for _, v in s):.5f}" for s in parts]


def diagnostics():
    choices, stability, rows, cross = [], [], [], []
    for b in plan.BUDGETS:
        if not study.marker(b, study.FIT).is_file():
            continue
        data = study.checked(b, study.FIT)
        fit = data["plan"]
        observations = data["observations"]
        losses = study.summarize(observations)
        wide = observations[0]
        cross.extend(compare.comparisons(b, observations[1 : 1 + 2 * plan.N]))
        if len(wide) != 48 or len(losses) != 68:
            raise ValueError("Wrong training shape")
        choices.append(
            row(
                b,
                fit["correct"],
                f"{fit['error']:.5f}",
                f"{fit['null_error']:.5f}",
                f"{losses[-2]['kl']:.5f}",
                f"{losses[fit['winner']]['kl']:.5f}",
                sum(i == 32 for i in fit["stable"]),
                f"{data['seconds']:.1f}",
            )
        )
        for i in range(26):
            stability.append(
                row(
                    b,
                    i,
                    f"{fit['benefit'][i]:.5f}",
                    fit["stable"][i],
                    *(fit["widths"][rule][i] for rule in plan.ARMS),
                )
            )
        if not study.marker(b, study.CHECK).is_file():
            continue
        doc = study.checked(b, study.CHECK)
        seq = doc["observations"]
        for j, arm in enumerate(plan.ARMS, 1):
            vals = seq[j]
            matches = [x[0] == y[0] for x, y in zip(seq[0], vals, strict=True)]
            rows.append(
                row(b, arm, *averages(vals), sum(matches[:48]), sum(matches[48:]))
            )
    if not choices:
        return []
    out = [
        START
        + " [Move groups between layers](ACTIVATIONS.md#can-the-whole-model-tell-us-which-layers-should-keep-more-channels) while holding model size fixed. One budget unit is 256 feed-forward channels per layer on average. Measure full-vocabulary KL divergence from Wide Dual in nats at each next prediction. Smaller is closer. Each training panel has 24 reasoning prefixes and 24 tool histories. The candidate and its opposite use the same input histories.",
        "",
        "Omit each pair of allocations in turn. Predict which of the two will be closer. Correct counts strict wins. Error is the mean absolute error when predicting half the divergence difference. Null always predicts zero. Even and Best are training divergences. Stable counts layers that kept their assigned width under all 32 omissions. Times include the complete sweep.",
        "",
        "| Budget | Correct /32 | Error | Null | Even | Best | Stable /26 | Seconds |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        *choices,
        "",
        "Can a [different skill](ACTIVATIONS.md#does-a-ranking-learned-on-one-skill-predict-damage-to-another) predict the preferred assignment? Peak and Mean use the earlier local error estimates. Reasoning, Tools and Combined each fit on the other 31 pairs. Excess is mean added KL compared with always picking the better assignment for the measured skill.",
        "",
        "| Budget | Scored | Predicted by | Correct /32 | Excess |",
        "|---:|---|---|---:|---:|",
        *cross,
        "",
        "Guided widens the layers with the greatest estimated benefit in each adapter class. Reverse swaps the wide and narrow assignments. Best uses the strongest individual training result. Random uses the first seeded draw. Even and Peak use the previous designs. Benefit is the fitted effect. Stable counts how often the layer kept its width when a pair was omitted. Final columns show retained groups.",
        "",
        "| Budget | Layer | Benefit | Stable /32 | Guided | Reverse | Best | Random | Even | Peak |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stability,
        "",
    ]
    if rows:
        out.extend(
            [
                "On the other 96 histories, KL measures divergence at three stages of a calculation and on tool histories. The last two columns count matching the uncut model's highest scoring token. These are internal interventions. The uncut model can be wrong.",
                "",
                "| Budget | Rule | Entry KL | Midpoint KL | End KL | Tool KL | Total KL | Reasoning /48 | Tools /48 |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
                *rows,
                "",
            ]
        )
    return out


def physical(b):
    import dense_budget_report as baseline

    trial, play = deploy.stages(b)
    p = trial.pack
    if not p.DONE.is_file():
        return []
    files = p.checked()
    rows = []
    for k in p.KEYS:
        d = files[k]
        rows.append(
            row(k, d["parameters"], d["bytes"], min(d["widths"]), max(d["widths"]))
        )
    report = deploy.parent.isolated(baseline)
    report.trial, report.r, report.pack = trial, play, p
    out = [
        f"**Exported files at {b} groups per layer on average.** Retain stored weight codes and the corresponding columns of the rank-four adapter. Include the complete adapter in the deployment cost.",
        "",
        "| File | Parameters | Bytes | Narrowest layer | Widest layer |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    for panel in t.PANELS:
        if any(trial.marker(k, panel).is_file() for k in p.KEYS):
            out.extend(report.measures(panel))
    out.extend(report.unrelated())
    return out


def report():
    return [
        *diagnostics(),
        *scale.report(),
        *(line for b in plan.BUDGETS for line in physical(b)),
        *margins.report(),
        *endpoint.report(),
        *clutter.report(),
        *digits.report(),
        *response.report(),
        *pair_scan.report(),
        *inherit.report(),
        *regions.report(),
        *selector.report(),
        *station.report(),
        *preserve.report(),
        *ready.report(),
        *polar.report(),
        *crossing.report(),
        *citation.report(),
        *evidence_states.report(),
        *search_policy.report(),
        *policy_check.report(),
        *operands.report(),
        *role_readout.report(),
        *rotation.report(),
        *source_digits.report(),
        *native_source.report(),
        *cutoff.report(),
        *direction.report(),
        *fixed_branch.report(),
        *branch_parts.report(),
        *curve.report(),
        *curve_physical.report(),
        *curve_transfer.report(),
        *sufficiency.report(),
        *signed_game.report(),
        *memory_pair.report(),
        *memory_margin.report(),
        *curve_refit.report(),
        *memory_layout.report(),
        *value_lesson.report(),
        *(line.rstrip() for line in value_trial.report()),
        *value_modes.report(),
        *(line.rstrip() for line in value_order.report()),
        *value_scope.report(),
        *value_product.report(),
        *value_binding.report(),
        *value_ranks.report(),
        *value_sixteen.report(),
        *value_tools.report(),
        *value_draw.report(),
        *value_sites.report(),
        *radial_audit.report(),
        *stream_trial.p.plan.report(),
        *stream_trial.p.report(),
        *stream_trial.report(),
        *reconstruction.report(),
        *stream_folds.fold.report(),
        *stream_folds.report(),
        *search_stages.report(),
        *projection_audit.report(),
        *frozen_transfer.report(),
        *path_audit.report(),
        *initial_attention.report(),
        *final_table.report(),
        *final_read.report(),
        *effect_date.report(),
        *policy_date.report(),
        *blend.report(),
        *blend_draw.report(),
        *origin.report(),
        *common_gain.report(),
        *context_cross.report(),
        *rescaled.report(),
        *count_cross.report(),
        *count_selectivity.report(),
        *joint_bridge.report(),
        *joint_sorted.report(),
        *channels.report(),
        *memory_exchange.report(),
        *prefix_exchange.report(),
        *opening_play.report(),
        *input_edit.report(),
        *route_boundary.report(),
        *route_start.report(),
        *route_path.report(),
        *joint_compact.report(),
        *route_precision.report(),
        *route_runtime.report(),
        *route_graph.report(),
        *route_autonomy.report(),
        *budget_results.report(),
        *route_duplicate.report(),
        *route_identity.report(),
        *repeat_audit.report(),
        *route_exchange.report(),
        *route_attention.report(),
        *distilled_lookup.report(),
        *comparison.report(),
        *comparison_lead.failures(),
        *other_comparisons.report(),
        *comparison_lead.report(),
        *answer_forms.report(),
        *form_changes.report(),
        *original_change.report(),
        *product_reader.report(),
        *pair_deployment.report(),
        *repeat_reader.report(),
        *boundary_errors.report(),
        *quiet_product.report(),
        *step_guards.report(),
        *guarded_reason.report(),
        *guarded_controls.report(),
        *scale_cut.report(),
        *scale_position.report(),
        *scale_bridge.report(),
        *scale_curve.report(),
        *scale_band.report(),
        *scale_reader.report(),
        *scale_reader_sites.report(),
        *scale_recipient.report(),
        *scale_transfer.report(),
        *scale_stop.report(),
        *after_impact.report(),
        *after_report.report(),
        *offset_report.report(),
        *offset_held.report(),
        *command_report.report(),
        *teacher_retention.report(),
        *selection.report(),
        *work_start.report(),
        *entry_report.report(),
        *path_report.report(),
        *path_balance_report.report(),
        *path_boundary.report(),
        *path_controls.report(),
        *sixteen_report.report(),
        *memory_report.report(),
        *play_report.report(),
        *exchange_report.report(),
        *feedback_report.report(),
        *factorial_report.report(),
        *minimax_report.report(),
        *factor_report.report(),
        *factor_patch_report.report(),
        *factor_file_report.report(),
        *factor_specificity_report.report(),
        *factor_null_report.report(),
        *factor_fresh_report.report(),
        *context_losses.report(),
        *context_subjects.report(),
        *context_results.report(),
        *context_broad.report(),
        *response_results.report(),
        *response_positions.report(),
        *year_results_aim.report(),
        *carry_results.report(),
        *splice_results.report(),
        *work_swap.report(),
        *operator_results.report(),
        *suffix.report(),
        *verdict.report(),
        *review_fresh.report(),
        *proposal_tools.report(),
        *shelter.report(),
        *source_effects.report(),
        *serving.report(),
        *source_card.report(),
        *card_map.report(),
        *lookup.report(),
        *three.report(),
        *inherit_report.report(),
        *premise_exchange.report(),
    ]
