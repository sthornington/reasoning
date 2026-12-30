"""Score independently loaded full and narrowed students against a frozen teacher."""

import math
import sys

import rule_anchor as anchor
import rule_anchor_gain as gain
import rule_anchor_narrow as narrow
import rule_anchor_route as route
import rule_anchor_turn as turn
import rule_balance_path as calc
import rule_budget_files as budget
import rule_card_contrast as contrast
import rule_card_port as port
import rule_card_pull as pull
import rule_card_sites as sites
import rule_choice_files as choice
import rule_compact as compact
import rule_compact_math as compact_math
import rule_group_files as groups
import rule_group_gate as gates
import rule_group_slope as slope
import rule_handoff_files as handoff
import rule_keep_turns as keep
import rule_local_repair as local
import rule_margin_trade as tradeoff
import rule_math_guard as math_guard
import rule_narrow_card as card
import rule_pair_distill as paired
import rule_pair_spaces as spaces
import rule_prefix_edit as prefix
import rule_product_files as product
import rule_product_trade as trade
import rule_rank_sort as rank
import rule_recover_holdout as holdout
import rule_recover_trial as prior
import rule_stride as stride
import rule_tool_center as center
import rule_vote_bits as bits
import rule_vote_conditional as conditional
import rule_vote_edit as vote
import rule_vote_port as port138
import rule_vote_product_write as pairs
import rule_vote_project as project
import rule_vote_rank as attention
import rule_vote_recode as inside
import rule_vote_round as rounding
import rule_vote_span as span
import rule_width_files as mix
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, live, c, year = prior.t, prior.live, prior.c, prior.year
RESET = "restored"
RANK_RESET = "rank-restored"
GAIN_RESET = "gain-restored"
ROUTE_RESET = "route-restored"
NARROW_RESET = "narrow-restored"
CARD_RESET = "card-restored"
KEEP_RESET = "turns-restored"
PREFIX_RESET = "prefix-restored"
PRODUCT_RESET = "product-restored"
TRADE_RESET = "trade-restored"
CHOICE_RESET = "choice-restored"
STRIDE_RESET = "stride-restored"
LAST_STUDIES = (*project.STUDIES, *pairs.STUDIES, *conditional.STUDIES, bits, rounding, inside)
NARROW_RESETS = (
    NARROW_RESET,
    CARD_RESET,
    KEEP_RESET,
    PREFIX_RESET,
    PRODUCT_RESET,
    TRADE_RESET,
    CHOICE_RESET,
    *(s.reset for s in budget.STUDIES),
    local.reset,
    handoff.reset,
    mix.reset,
    center.reset,
    contrast.reset,
    *(s.reset for s in port.STUDIES),
    *(s.reset for s in groups.STUDIES),
    *(s.reset for s in gates.STUDIES),
    pull.reset,
    sites.reset,
    slope.reset,
    calc.reset,
    tradeoff.reset,
    paired.reset,
    spaces.reset,
    math_guard.reset,
    compact.reset,
    compact_math.reset,
    vote.reset,
    attention.reset,
    span.reset,
    port138.reset,
    *(s.reset for s in LAST_STUDIES),
    STRIDE_RESET,
)
PACKED_STUDIES = (
    product,
    trade,
    choice,
    *budget.STUDIES,
    local,
    handoff,
    mix,
    center,
    contrast,
    *port.STUDIES,
    *groups.STUDIES,
    *gates.STUDIES,
    pull,
    sites,
    slope,
    calc,
    tradeoff,
    paired,
    spaces,
    math_guard,
    compact,
    compact_math,
    vote,
    attention,
    span,
    port138,
    *LAST_STUDIES,
)
PACKED_RESETS = (vote.reset, attention.reset, span.reset, port138.reset, *(s.reset for s in LAST_STUDIES))
WIDTH_STUDIES = (narrow, card, keep, prefix, *PACKED_STUDIES, stride)
TURN_RESET = "turn-restored"
ARMS = anchor.ARMS
PANELS = (*prior.PANELS, "locked")


def family(arm):
    if arm in (*ARMS, RESET):
        return anchor, RESET
    if arm in (*rank.ARMS, RANK_RESET):
        return rank, RANK_RESET
    if arm in (*gain.ARMS, GAIN_RESET):
        return gain, GAIN_RESET
    if arm in (*route.ARMS, ROUTE_RESET):
        return route, ROUTE_RESET
    if arm in (*narrow.ARMS, NARROW_RESET):
        return narrow, NARROW_RESET
    if arm in (*card.ARMS, CARD_RESET):
        return card, CARD_RESET
    if arm in (*keep.ARMS, KEEP_RESET):
        return keep, KEEP_RESET
    if arm in (*prefix.ARMS, PREFIX_RESET):
        return prefix, PREFIX_RESET
    if arm in (*product.ARMS, PRODUCT_RESET):
        return product, PRODUCT_RESET
    if arm in (*trade.ARMS, TRADE_RESET):
        return trade, TRADE_RESET
    if arm in (*choice.ARMS, CHOICE_RESET):
        return choice, CHOICE_RESET
    for study in (
        *budget.STUDIES,
        local,
        handoff,
        mix,
        center,
        contrast,
        *port.STUDIES,
        *groups.STUDIES,
        *gates.STUDIES,
        pull,
        sites,
        slope,
        calc,
        tradeoff,
        paired,
        spaces,
        math_guard,
        compact,
        compact_math,
        vote,
        attention,
        span,
        port138,
        *LAST_STUDIES,
    ):
        if arm in (*study.ARMS, study.reset):
            return study, study.reset
    if arm in (*stride.ARMS, STRIDE_RESET):
        return stride, STRIDE_RESET
    if arm in (*turn.ARMS, TURN_RESET):
        return turn, TURN_RESET
    raise ValueError("Unknown edit")


def marker(arm, panel):
    experiment, reset = family(arm)
    if (
        panel not in PANELS
        or (panel == "locked" and arm == reset)
        or (arm in NARROW_RESETS and panel not in live.PANELS)
    ):
        raise ValueError("Unregistered trial")
    return experiment.ROOT / (arm + "-" + panel + ".json")


def reference(panel):
    if panel == "fresh":
        return c.fresh.marker(t.j.wide.MODEL)
    if panel == "locked":
        return holdout.marker(holdout.INTACT)
    return live.original(panel, "intact")


def job(arm, panel):
    from campaign import Work

    experiment, reset = family(arm)
    deps = [experiment.DONE, reference(panel)]
    if experiment == attention:
        deps.append(attention.PASS)
    if experiment == rank:
        deps.append(marker("plain", panel))
    if experiment in (gain, route):
        deps.extend(marker(key, panel) for key in ("plain", "after"))
    if experiment == turn:
        deps.append(marker(turn.PARENT, panel))
    if experiment in WIDTH_STUDIES:
        deps.append(marker(experiment.PARENT, panel))
        if arm not in ("bare", NARROW_RESET):
            deps.append(marker("bare", panel))
    if panel in live.PANELS:
        if arm == reset:
            deps.extend(marker(key, panel) for key in experiment.ARMS)
    elif panel == "fresh":
        deps.extend(marker(reset, task) for task in live.PANELS)
        if experiment in WIDTH_STUDIES:
            deps.append(marker(RESET, panel))
        elif arm != reset:
            deps.append(marker(reset, panel))
    else:
        deps.extend(
            [marker(arm, "fresh"), holdout.marker(holdout.TEACHER), holdout.INPUTS]
        )
    return Work(
        f"rule-anchor-{arm}-{panel}",
        marker(arm, panel),
        (*t.job("repeat", "direct").command[:-3], "rule_anchor_trial.py", arm, panel),
        tuple(deps),
    )


def deployments(study, reset):
    for arm in (*study.ARMS, reset):
        for panel in live.PANELS:
            yield job(arm, panel)
    for arm in (reset, *study.ARMS):
        if arm in NARROW_RESETS:
            continue
        yield job(arm, "fresh")


def jobs():
    yield anchor.job()
    yield from deployments(anchor, RESET)


def config(arm, panel):
    marker(arm, panel)
    experiment, reset = family(arm)
    records = (
        experiment.records() if experiment in PACKED_STUDIES else experiment.checked()
    )
    prev = read(reference(panel))
    if panel == "locked":
        holdout.checked(holdout.INTACT)
        cfg = prev["plan"]
    elif panel == "fresh":
        c.fresh.checked(t.j.wide.MODEL)
        cfg = prev["plan"]
    else:
        files = read(t.isolate.DONE)["files"]
        if panel == "direct":
            t.checked("repeat", panel, files)
        else:
            year.checked("repeat", files)
        cfg = prev["config"]
    if cfg["model"] != anchor.config()["model"]:
        raise ValueError("Wrong reference")
    cfg = {
        **cfg,
        "role": "anchor-" + arm,
        "control_record": digest(prev),
        "runtime": c.m.runtime.checked(),
    }
    if arm in PACKED_RESETS:
        restored = config(experiment.PARENT, panel)
        return {**restored, "role": cfg["role"]}
    if experiment in WIDTH_STUDIES:
        cfg["model"] = narrow.cut.checked(narrow.BASE)["sha256"]
        if "widths" in cfg:
            cfg["widths"] = [narrow.cut.WIDTH] * len(narrow.LAYERS)
        if arm not in ("bare", reset):
            cfg["adapter"] = records["files"][arm]["sha256"]
            if experiment in PACKED_STUDIES:
                rec = records["files"][arm]
                cfg["model"] = rec["model"]
                if "widths" in cfg:
                    cfg["widths"] = rec["widths"]
        elif panel in live.PANELS:
            cfg["adapter"] = None
    elif arm != reset:
        cfg["adapter"] = records[arm]["sha256"]
    elif panel in live.PANELS:
        cfg.update(adapter=None, method="intact-restored")
    return cfg


def checked(arm, panel, path=None):
    cfg = config(arm, panel)
    doc = read(path or marker(arm, panel))
    if panel in live.PANELS:
        data = doc["data"]
        if doc["config"] != cfg or digest(data) != doc["digest"]:
            raise ValueError("Changed catalog")
        if arm in PACKED_RESETS:
            experiment, _ = family(arm)
            checked(experiment.PARENT, panel)
            old = read(marker(experiment.PARENT, panel))["data"]
            if any(old[k]["rows"] != data[k]["rows"] for k in ("first", "second")):
                raise ValueError("The original paired file did not replay")
            result = live.results(panel, data, cfg)
        elif arm in ("bare", *NARROW_RESETS):
            if arm in NARROW_RESETS:
                checked("bare", panel)
                old = read(marker("bare", panel))["data"]
                if any(old[k]["rows"] != data[k]["rows"] for k in ("first", "second")):
                    raise ValueError("The narrow base did not replay")
            result = c.score(data, cfg) if panel == "direct" else year.values(data)
        else:
            result = live.results(panel, data, cfg)
        elapsed = sum(data[key]["seconds"] for key in ("first", "second"))
    else:
        data = doc
        tasks = (holdout if panel == "locked" else c.fresh).panel()
        result = c.repeat.summary(data, cfg, tasks=tasks)
        t.b.categories("fresh", result)
        if len(data["games"]) != len(tasks[1]) or len(
            {g["uid"] for g in data["games"]}
        ) != len(tasks[1]):
            raise ValueError("Incomplete games")
        elapsed = result["seconds"]
    buffers = data["buffers"]
    if not all(0 < x < math.inf for x in (elapsed, *buffers.values())):
        raise ValueError("Missing runtime costs")
    return result, (elapsed, buffers)


def run(arm, panel):
    cfg = config(arm, panel)
    dest = marker(arm, panel)
    tmp = dest.with_suffix(".pending.json")
    experiment, reset = family(arm)
    model = (
        narrow.MODEL
        if experiment in WIDTH_STUDIES
        else anchor.m.layer_trial.file_info(anchor.MODEL)[0]
    )
    if experiment in PACKED_STUDIES and arm != reset:
        model = experiment.model(arm)
    edit = None if arm in (reset, "bare") else experiment.path(arm)
    if arm in PACKED_RESETS:
        parent_study,_=family(experiment.PARENT)
        model = parent_study.model(experiment.PARENT)
        edit = parent_study.path(experiment.PARENT)
    if checksum(model) != cfg["model"]:
        raise ValueError("Changed base")
    if panel in live.PANELS:
        data = live.collect(
            cfg["role"], panel, model, cfg, edit, dest.with_suffix(".log")
        )
        write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    else:
        for key in live.PANELS:
            checked(reset, key)
        inputs = holdout if panel == "locked" else c.fresh
        tokens = inputs.validate(read(inputs.INPUTS))
        c.live.run_plan(
            tmp,
            cfg,
            model_path=model,
            adapter=edit,
            executable=c.m.runtime.SERVER,
            panel_inputs=(*inputs.panel(), tokens),
        )
    if checksum(model) != cfg["model"] or cfg != config(arm, panel):
        raise ValueError("Changed study")
    scores, _ = checked(arm, panel, tmp)
    tmp.replace(dest)
    if panel == "year":
        groups = year.other.categories(scores)
    else:
        groups = t.b.categories("direct" if panel == "direct" else "fresh", scores)
    print("Verified", arm, panel, {k: len(v[1]) for k, v in groups.items()})


if __name__ == "__main__":
    run(*sys.argv[1:])
