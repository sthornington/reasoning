"""Apply the same 768-token reasoning and game policy to variable widths."""

import argparse

import answer_adapters as route
import card_order_fit as order
import channel_policy as cp
import layer_lora as lora
import layer_trial as t
import lift_intact as lift
import lift_repair as repair
import live_reserve as live
import rule_models as rm
import state_bridge as bridge
import state_fit as state
import state_mix as mix
import state_native as native
import state_protect as protect
import state_sites as sites
import trajectory_cut as trajectory
from width_study import read

MODE = "reserve"
ARMS = (
    "move-high",
    "move-random",
    "move-low",
    "donors",
    "add-high",
    "add-random",
    "add-low",
)
ADAPTERS = {
    "lora-full": "LoRA, all",
    "lora-scrambled": "LoRA, shuffled outputs",
    "lora-high": "LoRA, high",
    "lora-random": "LoRA, random",
    "lora-low": "LoRA, low",
}
STATES = {"state-" + k: v for k, v in state.ARMS.items()}
EDITS = {
    **cp.FILES,
    **rm.ADAPTERS,
    **ADAPTERS,
    **STATES,
    **mix.FILES,
    **sites.FILES,
    **protect.FILES,
    **native.DEPLOYED,
    **route.FILES,
    **lift.FILES,
    **repair.FILES,
    **order.FILES,
}
FILES = {
    "teacher": "120B teacher",
    t.INTACT: "Intact",
    t.BASE: "Cut",
    **{k: t.FILES[k] for k in ARMS},
    **EDITS,
    **bridge.FILES,
    **trajectory.FILES,
}


def marker(k):
    if k in rm.ADAPTERS:
        return trajectory.ROOT / "rule-switch" / "reserve" / (k + ".json")
    if k not in FILES:
        raise ValueError("Unknown allocation")
    if k in cp.FILES:
        return cp.ROOT / k / "reserve.json"
    if k in trajectory.FILES:
        return trajectory.ROOT / k / "reserve.json"
    if k in order.FILES:
        return order.ROOT / k / "reserve.json"
    if k in repair.FILES:
        return repair.ROOT / k / "reserve.json"
    if k in bridge.FILES:
        return bridge.ROOT / k / "reserve.json"
    if k in lift.FILES:
        return lift.ROOT / k / "reserve.json"
    if k in route.FILES:
        return route.ROOT / k / "reserve.json"
    if k in native.DEPLOYED:
        return native.ROOT / k / "reserve.json"
    if k in protect.FILES:
        return protect.ROOT / k / "reserve.json"
    if k in sites.FILES:
        return sites.ROOT / k / "reserve.json"
    if k in mix.FILES:
        return mix.ROOT / k / "reserve.json"
    if k in STATES:
        return state.marker(k.removeprefix("state-")).with_name("reserve.json")
    if k in EDITS:
        return lora.ROOT / k.removeprefix("lora-") / "reserve.json"
    if k not in ARMS:
        return live.path(k, "ordinary" if k == "teacher" else MODE)
    return t.a.ROOT / k / "reserve.json"


def adapter_info(k):
    if k in rm.ADAPTERS:
        import rule_fit

        return rule_fit.path(k), rule_fit.checked(k)
    if k in cp.FILES:
        return cp.path(k), cp.checked(k)
    if k not in EDITS:
        raise ValueError("Unknown adapter")
    if k in order.FILES:
        return order.path(k), order.info(k)
    if k in repair.FILES:
        return repair.path(k), repair.checked()["edits"][k]
    if k in lift.FILES:
        return lift.path(k), lift.checked()[k]
    if k in route.FILES:
        return route.path(k), route.info(k)
    if k in native.DEPLOYED:
        return native.path(k), native.checked(k)
    if k in protect.FILES:
        return protect.path(k), protect.checked(k)["edits"][k]
    if k in sites.FILES:
        return sites.path(k), sites.checked()["edits"][k]
    if k in mix.FILES:
        return mix.path(k), mix.checked()["edits"][k]
    if k in STATES:
        name = k.removeprefix("state-")
        return state.path(name), state.checked(name)
    name = k.removeprefix("lora-")
    if name == "scrambled":
        return lora.r.path(name), lora.r.checked()[name]
    return lora.path(name), lora.checked()[name]


def adapter_base(k):
    if k in cp.FILES or k in rm.ADAPTERS:
        return trajectory.path(cp.BASE)
    if k not in EDITS:
        raise ValueError("Unknown adapter")
    if k in order.FILES:
        return order.model(k)
    if k in route.FILES:
        return route.base(k)
    if k in lift.FILES or k in repair.FILES:
        return lift.MODEL
    return bridge.path(bridge.BASE) if k in native.DEPLOYED else lora.b.path(t.BASE)


def spec(k):
    if k in rm.ADAPTERS:
        return {**spec(cp.BASE), "role": k, "adapter": adapter_info(k)[1]["sha256"]}
    if k in cp.FILES:
        return {**spec(cp.BASE), "role": k, "adapter": cp.checked(k)["sha256"]}
    if k in trajectory.FILES:
        return {
            **live.spec(t.BASE, MODE),
            "role": k,
            "model": trajectory.checked(k)["sha256"],
        }
    if k in order.FILES:
        return {
            **live.spec(order.MODELS[order.family(k)], MODE),
            "role": k,
            "adapter": order.info(k)["sha256"],
        }
    if k in repair.FILES:
        return {
            **live.spec(t.INTACT, MODE),
            "role": k,
            "adapter": repair.checked()["edits"][k]["sha256"],
        }
    if k in lift.FILES:
        return {
            **live.spec(t.INTACT, MODE),
            "role": k,
            "adapter": lift.checked()[k]["sha256"],
        }
    if k in route.hybrid.FILES:
        return {**live.spec(t.BASE, MODE), "role": k, **route.deployment(k)}
    if k in bridge.FILES:
        return {
            **live.spec(t.BASE, MODE),
            "role": k,
            "model": bridge.fold.checked(bridge.BASE)["sha256"],
            **(
                {"adapter": bridge.checked()["edits"][k]["sha256"]}
                if k in bridge.EDITS
                else {}
            ),
        }
    if k in EDITS:
        return {
            **live.spec(t.BASE, MODE),
            "role": k,
            **(
                {"model": bridge.fold.checked(bridge.BASE)["sha256"]}
                if k in native.DEPLOYED or k in route.FILES
                else {}
            ),
            "adapter": adapter_info(k)[1]["sha256"],
        }
    if k not in ARMS:
        return live.spec(k, "ordinary" if k == "teacher" else MODE)
    return {
        **live.spec(t.BASE, MODE),
        "role": "allocate-" + k,
        "model": t.a.checked(k)["sha256"],
        "runtime": t.runtime.checked(),
    }


def checked(k):
    data = read(marker(k))
    _, pairs, groups = live.check(data, spec(k))
    won = {key for key, value in pairs.items() if value}
    games = {g["uid"] for g in data["games"] if g["correct"]}
    return (
        won,
        games,
        groups,
        sum(call[0] for call in data["calls"]),
        sum(data["buffers"].values()),
    )


def jobs(arms=ARMS):
    from campaign import Work

    for k in arms:
        if (
            k not in ARMS
            and k not in EDITS
            and k not in bridge.FILES
            and k not in trajectory.FILES
        ):
            raise ValueError("Not an intervention")
        if k in rm.ADAPTERS:
            import rule_fit

            required = (rule_fit.marker(k),)
        elif k in cp.FILES:
            required = (cp.DONE,)
        elif k in trajectory.FILES:
            required = (trajectory.receipt(k),)
        elif k in bridge.FILES:
            required = (
                (bridge.DONE,)
                if k == bridge.BASE
                else (bridge.DONE, marker(bridge.BASE))
            )
        elif k in route.FILES:
            required = (route.source(k).DONE, marker(route.PARENT))
        elif k in lift.FILES:
            required = (lift.DONE, marker("guard-strong"))
        elif k in repair.FILES:
            required = (repair.DONE, marker(repair.LIFT))
        elif k in order.FILES:
            required = (order.receipt(k), marker("guard-strong"))
        elif k in native.DEPLOYED:
            required = (native.marker(k), marker(bridge.BASE))
        elif k in protect.FILES:
            required = (protect.marker(k),)
        elif k in sites.FILES:
            required = (sites.DONE,)
        elif k in mix.FILES:
            required = (mix.DONE,)
        elif k in STATES:
            required = (state.marker(k.removeprefix("state-")),)
        elif k in EDITS:
            required = (lora.DONE, lora.r.DONE, lora.marker("cut"))
        else:
            required = (t.marker(k),)
        yield Work(
            "layer-reserve-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                "python3",
                "-u",
                "memory_watch.py",
                "layer_reserve.py",
                k,
            ),
            (
                *required,
                marker(t.BASE),
                marker(t.INTACT),
                marker("teacher"),
                live.INPUTS,
            ),
        )


def completion(data):
    # All individual questions precede the games in the call trace.
    rows = data["rows"]
    calls = [v for _, batch in data["calls"] for v in batch][: len(rows)]
    if (
        not rows
        or len(calls) != len(rows)
        or any(x["length"] != n for x, (n, _) in zip(rows, calls, strict=True))
    ):
        raise ValueError("Inconsistent question timings")
    distribution = [
        sum(state == value for n, state in calls)
        for value in ("closed", "limit", "early")
    ]
    if data["plan"]["role"] == "teacher":
        distribution = ["–"] * 3
    elif sum(distribution) != len(rows):
        raise ValueError("Missing student stopping state")
    return [
        sum(x["correct"] for x in rows),
        f"{sum(n for n, _ in calls) / len(rows):.1f}",
        *distribution,
        sum(not x["done"] for x in rows),
    ]


def transitions(teacher, intact, cut, edited):
    # Partition the teacher's wins that the baseline missed by whether
    # the intact student could already solve them before the cut.
    missing = teacher - cut
    common = missing & intact
    beyond = missing - intact
    return [
        f"{len(common & edited)}/{len(common)}",
        f"{len(beyond & edited)}/{len(beyond)}",
        len((teacher & cut) - edited),
        len(edited - teacher - cut),
    ]


def report():
    from followups import row
    from reasoning_guard_report import TITLES

    if not marker(t.BASE).exists():
        return []
    stats = {k: checked(k) for k in FILES if marker(k).exists()}
    teacher, cut = stats["teacher"], stats[t.BASE]
    groups = teacher[2]
    lines = [
        "## Which layer allocations retain reasoning with time to deliberate?",
        "",
        "Use the [same 768-token policy](ACTIVATIONS.md#can-selective-restoration-work-at-the-original-cuts-parameter-count) for all students. The teacher ends its own reasoning. The students reserve space for an answer. Each pair requires both solutions. Base losses use the 1.71B unadapted reference for its own family and the 2.69B cut elsewhere. The runs cover the same 112 pairs and 24 interactive games. The runtime changes with the variable widths. [LoRA runs](ACTIVATIONS.md#can-a-four-layer-lora-substitute-for-a-full-restoration) use the stock cut and include the adapter in GPU buffers. Worked steps and Answers only train new adapters on [paired exercises and checked teacher decisions](ACTIVATIONS.md#can-short-calculations-repair-deliberation). Batched seconds exclude model startup.",
        "",
        "| File | Pairs /112 | Teacher pairs lost | Base pairs lost | Games /24 | Teacher games lost | Base games lost | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, (pairs, games, _, secs, mem) in stats.items():
        reference = (
            stats[bridge.BASE] if k in native.NARROW or k in route.FILES else cut
        )
        lines.append(
            row(
                FILES[k],
                len(pairs),
                len(teacher[0] - pairs),
                len(reference[0] - pairs),
                len(games),
                len(teacher[1] - games),
                len(reference[1] - games),
                f"{mem:,.2f}" if mem else "–",
                f"{secs:.1f}",
            )
        )
    lines.extend(
        [
            "",
            "| File | " + " | ".join(TITLES[key] + " /16" for key in groups) + " |",
            "|---|" + "---:|" * len(groups),
        ]
    )
    for k, (pairs, _, _, _, _) in stats.items():
        lines.append(row(FILES[k], *(len(pairs & set(ids)) for ids in groups.values())))
    lines.extend(
        [
            "",
            "### Which teacher successes did each edit recover?",
            "",
            "Using the 2.69B cut as a common reference here, Restored counts pairs that the cut missed but the teacher and intact student solved. Beyond intact counts teacher wins both students missed. Lost counts pairs that both the teacher and the cut solved but the edit missed. Other gains count pairs the teacher and the cut both missed. All results are on the same development set.",
            "",
            "| File | Restored | Beyond intact | Lost | Other gains |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for k, (pairs, _, _, _, _) in stats.items():
        if k != "teacher":
            counts = transitions(teacher[0], stats[t.INTACT][0], cut[0], pairs)
            lines.append(row(FILES[k], *counts))
    lines.extend(
        [
            "",
            "### Did the student finish thinking before the deadline?",
            "",
            "The 224 individual replies exclude game turns. Tokens include the controller's inserted answer boundary. Closed means the student emitted its own closing marker. Limit means it had used 741 tokens without closing. Early means it had already emitted an end token instead. In the latter two cases the controller supplied a closing marker and answer prefix, leaving up to 24 tokens for the final response. Unfinished counts missing or incomplete final replies across all paths. The teacher uses a separate native stopping policy.",
            "",
            "| File | Correct /224 | Mean tokens | Closed | Limit | Early | Unfinished |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for k in stats:
        lines.append(row(FILES[k], *completion(read(marker(k)))))
    import lift_report
    import rank_restore
    import work_budget
    import work_relearn
    import work_repeat

    return [
        *lines,
        "",
        *lift_report.reasoning(stats),
        *work_relearn.shared_losses(stats),
        *work_relearn.coverage(stats),
        *rank_restore.report(stats),
        *work_relearn.ending_report(stats),
        *work_repeat.report(),
        *work_budget.report(),
    ]


def run(k):
    file = marker(k)
    file.parent.mkdir(exist_ok=True, parents=True)
    if k in trajectory.FILES:
        live.run_plan(file, spec(k), model_path=trajectory.path(k))
    elif k in bridge.FILES:
        live.run_plan(
            file,
            spec(k),
            model_path=bridge.path(bridge.BASE),
            adapter=bridge.path(k) if k in bridge.EDITS else None,
        )
    elif k in EDITS:
        live.run_plan(
            file,
            spec(k),
            model_path=adapter_base(k),
            adapter=adapter_info(k)[0],
            executable=route.executable(k),
        )
    elif k in ARMS:
        live.run_plan(
            file, spec(k), model_path=t.a.path(k), executable=t.runtime.SERVER
        )
    else:
        raise ValueError("Not an intervention")
    checked(k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "key", choices=(*ARMS, *EDITS, *bridge.FILES, *trajectory.FILES)
    )
    run(parser.parse_args().key)
