"""Summaries of code correction, paired tool trajectories and independent reasoning."""

from collections import Counter

import dense_additive_report as additive
import dense_additive_transfer as replicate
import dense_alias_report as alias
import dense_alias_retry as retry
import dense_atoms_report as atoms
import dense_boundary_report as boundary
import dense_bridge_report as bridge
import dense_component_report as component
import dense_contrast_report as contrast
import dense_count_report as count
import dense_cross_order as order_check
import dense_cross_report as cross
import dense_cross_tools as cross_tools
import dense_deduction_report as deduction
import dense_document_parts as documents
import dense_family_report as family
import dense_five_report as five
import dense_flow_fit as flow_fit
import dense_flow_transfer as transfer
import dense_holdout as holdout
import dense_interior_report as interior
import dense_interior_tools as interior_tools
import dense_isolated_report as isolated
import dense_live_report as active_guards
import dense_map_report as mapping
import dense_output_effect as effect
import dense_output_report as output
import dense_path_exchange as exchange
import dense_path_metrics as paths
import dense_polarity_report as polarity
import dense_position_report as positions
import dense_predict_report as predict
import dense_preference_report as preference
import dense_recover_report as recover
import dense_repair_year as repair_year
import dense_reply_report as reply_audit
import dense_resident_report as resident
import dense_retention as retention
import dense_retry_report as extended
import dense_rollback as rollback
import dense_route_audit as route_audit
import dense_route_report as routing
import dense_scale_report as scale_transfer
import dense_sensitivity_report as sensitivity
import dense_session_report as sessions
import dense_shared_report as shared
import dense_signal as signal
import dense_stage_report as stage
import dense_super_report as super_report
import dense_super_tools as super_tools
import dense_survivor_report as survivors
import dense_thought_free_report as thought_free
import dense_thought_report as thought
import dense_thought_transfer_report as thought_transfer
import dense_trial as t
import dense_truth_order as rank_check
import dense_verdict_report as verdict
import dense_whole_report as whole
import rule_anchor_report as a
import rule_transfer_work as work
from followups import row
from width_study import read

d = t.d
PANEL = ("All searches", "All readings")
TOOLS = ("facts", "web")
FAIL = ("first", "later", "extra", "answer", "invalid")
EARLIER = (
    d.bits.PARENT,
    *d.bits.ARMS,
    *t.edits.earlier.r.ARMS,
    *t.edits.earlier.ARMS,
    t.edits.earlier.reset,
)


def failure(expected, actual):
    """Walk the expected lookup sequence before examining the final answer."""
    for i, call in enumerate(expected):
        if i >= len(actual) or tuple(actual[i][:2]) != call:
            return "first" if i == 0 else "later"
    if len(actual) <= len(expected):
        return "invalid"
    end = actual[len(expected)][0]
    return "extra" if end in TOOLS else "answer" if end == "answer" else "invalid"


def diagnostic(data, correct):
    g = t.search.c.g
    counts = {}
    for key, name, bench in (
        ("first", "Search A", g.t.task),
        ("second", "Search B", g),
    ):
        for q, r in zip(bench.panel(), data[key]["rows"], strict=True):
            if q["uid"] != r["uid"]:
                raise ValueError("Changed tool history")
            if q["need"] == "read":
                continue
            case = (name, (q["name"], q["condition"], q["above"]))
            expected = [(kind, g.e.keys(q)[kind]) for kind in g.e.NEEDS[q["need"]]]
            if case in counts:
                raise ValueError("Repeated search")
            stage = failure(expected, r["actions"])
            if case in correct:
                if stage != "answer":
                    raise ValueError("Unverified success")
                stage = "right"
            counts[case] = stage
    if len(counts) != 192 or sum(s == "right" for s in counts.values()) != len(correct):
        raise ValueError("Incomplete accounting")
    return counts


def teacher():
    convert, short, _ = a.headings("direct")
    long = convert(work.work.target(work.work.MODE))
    return [
        {
            key: s[label][1]
            for key, label in zip(("search", "reading"), PANEL, strict=True)
        }
        for s in (short, long)
    ]


def searches(earlier, mode="direct"):
    if earlier and mode != "direct":
        raise ValueError("Unknown earlier condition")
    if not earlier and not t.marker(d.ORIGINAL, mode).is_file():
        return []
    lineup = (
        EARLIER
        if earlier
        else (*t.ORDER, *mapping.s.ORDER, *verdict.f.ORDER, *d.ROW_EDITS, *d.FLOW_ORDER)
    )
    path = a.trial.marker if earlier else t.marker
    refs = teacher()
    output = {}
    profiles = {}
    rows = []
    changes = []
    for k in lineup:
        if not path(k, mode).is_file():
            continue
        if earlier:
            scores = t.joint.categories("direct", a.trial.checked(k, "direct")[0])
            current = {
                key: scores[label][1]
                for key, label in zip(("search", "reading"), PANEL, strict=True)
            }
        else:
            current = t.checked(k, mode)
        data = read(path(k, mode))["data"]
        solved = current["search"]
        lookup = diagnostic(data, solved)
        output[k] = current
        profiles[k] = lookup
        ref = output[lineup[0]]
        other = output.get(lineup[1], ref) if k not in lineup[:2] else ref
        lost = other["search"] - solved
        if set(lookup) != set(profiles[lineup[0]]):
            raise ValueError("Mismatched cases")
        counts = Counter(lookup[z] for z in lost)
        broken = Counter(lookup.values())
        rows.append(
            row(
                k,
                len(solved),
                len(solved - ref["search"]),
                len(ref["search"] - solved),
                *(len(b["search"] - solved) for b in refs),
                len(current["reading"]),
                len(ref["reading"] - current["reading"]),
                *(len(b["reading"] - current["reading"]) for b in refs),
                f"{sum(data[j]['seconds'] for j in ('first', 'second')):.1f}",
                f"{sum(data['buffers'].values()):,.2f}",
            )
        )
        changes.append(
            row(
                k,
                len(solved - other["search"]),
                len(lost),
                *(counts[s] for s in FAIL),
                *(broken[s] for s in FAIL),
            )
        )
    if not rows:
        return []
    note = ""
    if mode == "tools":
        note = " The same trained adapter is active on all search and reading steps. It adds 737,280 parameters and 1,476,960 bytes to every file."
    if set(d.SUBSETS).intersection(output):
        note += " The map rows use the [eight-layer selections](reports/cognition.md#which-corrections-helped-at-both-ends-of-the-layer-sweep). The reset repeats uniform compression."
    if set(d.DECISIONS).intersection(output):
        note += " The decision rows use the [competing measurement test](reports/cognition.md#can-the-model-distinguish-the-requested-reading-from-a-distractor)."
    if set(d.STAGE).intersection(output):
        note += " The stage rows use the [single-row intervention](reports/cognition.md#can-one-tied-row-change-verdicts-while-preserving-lookups)."
    if set(d.MARGIN).intersection(output):
        note += " The margin rows [protect correct decisions in the fit](reports/cognition.md#can-a-margin-constraint-protect-each-correct-decision)."
    if set(d.FLOW).intersection(output):
        note += " The flow rows [fit the compressed inputs](ACTIVATIONS.md#can-the-compressed-layer-recover-the-output-the-parent-would-have-produced)."
    return [
        "### Which tool decisions changed after correcting the smaller model?"
        if earlier
        else (
            "### What happens with the trained tool adapter?"
            if mode == "tools"
            else "### Does the same correction preserve the organized student’s searches?"
        ),
        "",
        f"Each file has up to 24 tokens per action and must make precisely the required requests and cite its answer. Reading provides the evidence at the start.{note} Gains and losses compare with the first row. Missed counts cases solved by the 120B teacher alone in that comparison. The teacher solved {len(refs[0]['search'])} searches and {len(refs[0]['reading'])} readings at 24 tokens, then {len(refs[1]['search'])} and {len(refs[1]['reading'])} at 768. MiB totals reported server buffers. Seconds cover batch generation.",
        "",
        "| File | Search /192 | Gained | Lost | Missed 24 | Missed 768 | Read /48 | Lost read | Missed read 24 | Missed read 768 | Seconds | MiB |",
        "|---|" + "---:|" * 11,
        *rows,
        "",
        "The second row compares the initial compression against the source. All later rows compare with the second row. The first five causes divide the lost searches. The last five divide all failed searches. First and Later include wrong or missing requests. Extra means a further request after retrieving the required records. Answer covers a wrong verdict or citation after the correct calls. Invalid means no valid final action after the right requests.",
        "",
        "| File | Gained | Lost | First | Later | Extra | Answer | Invalid | All first | All later | All extra | All answer | All invalid |",
        "|---|" + "---:|" * 12,
        *changes,
        "",
    ]


def deployment():
    if not t.edits.DONE.is_file():
        return []
    records = t.edits.records()
    rows = []
    for k in t.ORDER[:-1]:
        info = (
            d.source()
            if k == d.ORIGINAL
            else d.packed()
            if k == d.PACKED
            else records["files"][k]
        )
        edits = t.edits.selection(k) if k in d.ARMS else {}
        n = sum(records["matrices"][key]["counts"][1] for key in edits)
        rows.append(
            row(
                k,
                f"{info['parameters']:,}",
                f"{info['bytes']:,}",
                f"{1 - info['bytes'] / d.SIZE:.2%}",
                len(edits),
                f"{n:,}",
            )
        )
    return [
        "### Can the correction transfer to a stronger reasoning student?",
        "",
        "The [organized student](ACTIVATIONS.md#can-code-correction-protect-the-stronger-student) retains its original attention, feed-forward output matrices and channel order. Uniform converts the other feed-forward matrices and the vocabulary to three-bit codes. Restored applies the measured correction. Matched moves the same distance at other coordinates. The table counts changes after compression. Parameter counts include padded storage. No file needs a separate adapter.",
        "",
        "| File | Stored parameters | Bytes | Saved | Matrices edited | Codes changed |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def held():
    if not signal.DONE.is_file():
        return []
    data = signal.checked()
    rows = []
    for label, items in (("Layers", data["layers"]), ("Vocabulary", data["table"])):
        for k, values in items.items():
            err = values if label == "Layers" else values["error"]
            same = "—" if label == "Layers" else sum(values["agree"])
            rows.append(row(label, k, *(f"{v:.6f}" for v in err), same))
    return [
        "### How much error remained on other calculations and requests?",
        "",
        "Each value measures squared error relative to the original signal on 256 held states. The four changes compare different premises or supplied records at the same stage. Layers averages the ratios over 26 feed-forward outputs with the input held fixed. Vocabulary evaluates all decoded scores on the original final states. Same counts unchanged top tokens under floating point projection, including mistakes.",
        "",
        "| Target | File | Start | Middle | End | Tools | Change start | Change middle | Change end | Change tools | Same /256 |",
        "|---|---|" + "---:|" * 9,
        *rows,
        "",
    ]


def reasoning(mode):
    if mode not in ("ordinary", "reserve", "resident"):
        raise ValueError("Invalid test")
    order = (
        *t.PANELS[mode],
        *mapping.s.ORDER,
        *verdict.f.ORDER,
        *d.ROW_EDITS,
        *d.FLOW_ORDER,
    )
    done = [k for k in order if t.marker(k, mode).is_file()]
    if not done:
        return []
    teacher_doc = read(t.TEACHER)
    parent = t.L.path(d.prior.t.INTACT, "reserve")
    goals = t.groups(teacher_doc, t.L.spec("teacher", "ordinary"))
    prior = t.groups(read(parent), t.L.spec(d.prior.t.INTACT, "reserve"))
    label = {
        "reserve": "### Can the organized student retain its unaided reasoning after compression?",
        "ordinary": "### How does removing the answer deadline change reasoning?",
        "resident": "### Does keeping the tool adapter active change reasoning?",
    }[mode]
    rows = []
    detail = []
    groups = (
        "unaided",
        "balance",
        "order",
        "grid",
        "logic",
        "riddle",
        "rule",
        "evidence",
        "games",
    )
    scores = {k: t.checked(k, mode) for k in done}
    for k, entry in [("120B", goals), ("Prior reserve", prior), *scores.items()]:
        doc = (
            teacher_doc
            if k == "120B"
            else read(parent if k == "Prior reserve" else t.marker(k, mode))
        )
        elapsed = sum(seconds for seconds, _ in doc["calls"])
        rows.append(
            row(
                k,
                *(len(entry[a]) for a in groups),
                sum(not x["done"] for x in doc["rows"]),
                f"{elapsed:.1f}",
                f"{sum(doc['buffers'].values()):,.2f}" if doc["buffers"] else "—",
            )
        )
        if k not in scores:
            continue
        for col in groups:
            cur = entry[col]
            src = scores[d.ORIGINAL][col]
            detail.append(
                row(
                    k,
                    col,
                    len(cur - src),
                    len(src - cur),
                    len(goals[col] - cur),
                    len((goals[col] & src) - cur),
                )
            )
    policy = (
        "Students generate without a forced conclusion."
        if mode == "ordinary"
        else "Students may use 741 tokens before a three-token transition and a 24-token answer allowance."
    )
    note = (
        " The 1,476,960-byte tool adapter remains active for every student response in this condition."
        if mode == "resident"
        else ""
    )
    return [
        label,
        "",
        f"This development panel uses different problems from the earlier 1.38 GB screen. Every model receives up to 768 tokens per response. The teacher ends its own work. {policy}{note} Prior reserve is the archived baseline from the same organized file. Unaided counts the six reasoning families and excludes supplied evidence. Games require two legal tests and a correct final mapping. Seconds cover generation and MiB totals reported buffers.",
        "",
        "| File | Unaided /96 | Arithmetic | Order | Grid | Logic | Riddles | Rule | Evidence /16 | Games /24 | Unfinished /224 | Seconds | MiB |",
        "|---|" + "---:|" * 12,
        *rows,
        "",
        "Changes compare with the newly loaded organized model under this same response policy. Shared losses are earlier successes shared by the teacher and that model.",
        "",
        "| File | Domain | Gained | Lost | Teacher successes missed | Shared losses |",
        "|---|---|---:|---:|---:|---:|",
        *detail,
        "",
        *retention.report(
            scores,
            goals,
            (
                (d.ORIGINAL, d.PACKED),
                (d.PACKED, d.ARMS[0]),
                (d.PACKED, d.ARMS[1]),
                (d.ARMS[1], d.ARMS[0]),
                (d.ORIGINAL, d.ARMS[0]),
                *((base, d.FLOW[0]) for base in (d.PACKED, d.ARMS[0], *d.FLOW[1:])),
            ),
        ),
        *(verdict.game_and_format(scores) if mode == "reserve" else []),
    ]


def report():
    if not t.edits.DONE.is_file():
        return []
    return [
        *searches(True),
        *deployment(),
        *held(),
        *mapping.report(),
        *verdict.report(),
        *searches(False),
        *searches(False, "tools"),
        *verdict.broken(),
        *verdict.calibration(),
        *stage.report(),
        *verdict.blind(),
        *mapping.year(),
        *(line for m in ("reserve", "ordinary", "resident") for line in reasoning(m)),
        *holdout.report(),
        *holdout.spacing(),
        *paths.report(),
        *exchange.report(),
        *flow_fit.report(),
        *transfer.report(),
        *deduction.report(),
        *output.report(teacher),
        *effect.report(),
        *atoms.report(),
        *count.report(teacher),
        *alias.report(),
        *alias.narrow(),
        *retry.report(),
        *extended.report(),
        *whole.report(),
        *five.calibration(),
        *rank_check.report(),
        *five.report(),
        *bridge.report(),
        *whole.options(),
        *cross.report(),
        *order_check.report(),
        *preference.report(),
        *cross_tools.report(teacher, diagnostic),
        *super_report.report(),
        *super_tools.report(teacher, diagnostic),
        *interior.report(),
        *interior_tools.report(teacher, diagnostic),
        *interior.direct(),
        *component.report(),
        *active_guards.report(teacher),
        *predict.report(teacher),
        *thought.report(),
        *thought_transfer.report(teacher, diagnostic),
        *thought_free.report(),
        *reply_audit.report(),
        *resident.report(teacher, diagnostic),
        *boundary.report(),
        *family.report(),
        *documents.report(),
        *additive.report(),
        *polarity.report(),
        *replicate.report(),
        *recover.report(teacher),
        *recover.intervention(),
        *positions.report(teacher),
        *survivors.report(teacher),
        *routing.report(teacher),
        *route_audit.report(teacher),
        *contrast.report(teacher),
        *shared.report(teacher),
        *repair_year.report(),
        *rollback.report(),
        *isolated.report(teacher),
        *sessions.report(teacher),
        *sensitivity.report(teacher),
        *scale_transfer.report(teacher),
    ]
