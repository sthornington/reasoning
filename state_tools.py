"""Check whether learning a calculation preserves autonomous tool decisions."""

import argparse

import answer_adapters as route
import card_order_fit as order
import channel_policy as cp
import criterion_trial as trial
import lift_intact as lift
import lift_repair as repair
import rule_models as rm
import state_bridge as bridge
import state_fit as fit
import state_mix as mix
import state_native as native
import state_protect as protect
import state_sites as sites
import trajectory_cut as trajectory
import transfer_trial as task
from inquiry import write
from skills_probe import digest
from width_study import read

BASE = fit.n.SOURCE
INTACT = fit.n.b.SOURCE
MODE = task.e.pr.MODES
FILES = {BASE: "Cut", INTACT: "Intact", **fit.ARMS}
EXPORTS = {**dict.fromkeys(mix.FILES, mix), **dict.fromkeys(sites.FILES, sites)}
ALL = {
    **cp.FILES,
    **rm.ADAPTERS,
    **trajectory.FILES,
    **FILES,
    **bridge.FILES,
    **mix.FILES,
    **sites.FILES,
    **protect.FILES,
    **native.DEPLOYED,
    **route.FILES,
    **lift.FILES,
    **repair.FILES,
    **order.FILES,
}


def marker(k, mode):
    if k not in ALL or mode not in MODE:
        raise ValueError("Unexpected run")
    return fit.ROOT / "catalog" / k / (mode + ".json")


def spec(k, mode):
    marker(k, mode)
    if k in rm.ADAPTERS:
        import rule_fit

        return {**task.config(cp.BASE, mode), "adapter": rule_fit.checked(k)["sha256"]}
    if k in cp.FILES:
        return {**task.config(cp.BASE, mode), "adapter": cp.checked(k)["sha256"]}
    if k in order.FILES:
        return {
            **task.config(order.MODELS[order.family(k)], mode),
            "adapter": order.info(k)["sha256"],
        }
    if k in repair.FILES:
        return {
            **task.config(INTACT, mode),
            "adapter": repair.checked()["edits"][k]["sha256"],
        }
    if k in lift.FILES:
        return {**task.config(INTACT, mode), "adapter": lift.checked()[k]["sha256"]}
    if k in route.hybrid.FILES:
        return {**task.config(bridge.BASE, mode), **route.deployment(k)}
    if k in route.FILES:
        return {
            **task.config(bridge.BASE, mode),
            "adapter": route.info(k)["sha256"],
        }
    if k in native.DEPLOYED:
        return {
            **task.config(bridge.BASE, mode),
            "adapter": native.checked(k)["sha256"],
        }
    if k in protect.FILES:
        return {
            **task.config(BASE, mode),
            "adapter": protect.checked(k)["edits"][k]["sha256"],
        }
    if k in EXPORTS:
        return {
            **task.config(BASE, mode),
            "adapter": EXPORTS[k].checked()["edits"][k]["sha256"],
        }
    if k in bridge.EDITS:
        return {
            **task.config(bridge.BASE, mode),
            "adapter": bridge.checked()["edits"][k]["sha256"],
        }
    if k not in fit.ARMS:
        return task.config(k, mode)
    return {**task.config(BASE, mode), "adapter": fit.checked(k)["sha256"]}


def checked(k, mode, *, keep_reading=False):
    if k == "teacher":
        return task.checked(k, mode, keep_reading=keep_reading), None
    doc = read(marker(k, mode))
    cfg = spec(k, mode)
    data = doc["data"]
    if doc["spec"] != cfg or doc["digest"] != digest(data):
        raise ValueError("Changed catalog replay")
    cost = data["cost"]
    if (
        set(cost["buffers"])
        != {"model", "KV", "compute"} | ({"adapter"} if "adapter" in cfg else set())
        or not 0 < cost["seconds"] < 1e5
        or any(not 0 < x < 1e5 for x in cost["buffers"].values())
    ):
        raise ValueError("Unexpected resources")
    scores = task.score(
        data["rows"], mode, read(task.x.h.SNAPSHOT), keep_reading=keep_reading
    )
    return scores, cost


def adapter_files(k):
    if k in rm.ADAPTERS:
        import rule_fit

        return trajectory.path(cp.BASE), rule_fit.path(k)
    if k in cp.FILES:
        return trajectory.path(cp.BASE), cp.path(k)
    if k in order.FILES:
        return order.model(k), order.path(k)
    if k in repair.FILES:
        return lift.MODEL, repair.path(k)
    if k in lift.FILES:
        return lift.MODEL, lift.path(k)
    if k in route.FILES:
        return route.base(k), route.path(k)
    if k in native.DEPLOYED:
        return bridge.path(bridge.BASE), native.path(k)
    if k in bridge.EDITS:
        return bridge.path(bridge.BASE), bridge.path(k)
    if k in protect.FILES:
        return fit.n.b.path(BASE), protect.path(k)
    if k in EXPORTS:
        return fit.n.b.path(BASE), EXPORTS[k].path(k)
    return fit.n.b.path(BASE), fit.path(k)


def run(k, mode):
    cfg = spec(k, mode)
    if "adapter" in cfg:
        rows, cost = trial.adapter(
            k,
            mode,
            config=spec,
            path=marker,
            evaluator=task.evaluate,
            files=adapter_files(k),
            executable=route.executable(k),
        )
    else:
        rows, cost = task.e.run_student(
            k, mode, marker(k, mode).parent, evaluate_panel=task.evaluate
        )
    data = {"rows": rows, "cost": cost}
    expected = task.score(rows, mode, read(task.x.h.SNAPSHOT))
    if spec(k, mode) != cfg:
        raise ValueError("Changed trial")
    write(marker(k, mode), {"spec": cfg, "data": data, "digest": digest(data)})
    if checked(k, mode) != (expected, cost):
        raise ValueError("Changed scoring")
    print(
        k,
        mode,
        len(expected["tools"]),
        len(expected["pairs"]),
        expected["read"],
        flush=True,
    )


def jobs(mode, arms=FILES):
    from campaign import Work

    for k in arms:
        requires = [task.marker("teacher", mode), fit.n.b.DONE, task.x.h.SNAPSHOT]
        if k in rm.ADAPTERS:
            import rule_fit

            requires.append(rule_fit.marker(k))
        if k in cp.FILES:
            requires.append(cp.DONE)
        if k in trajectory.FILES:
            requires.append(trajectory.receipt(k))
        if k in order.FILES:
            requires.append(order.receipt(k))
        if k in repair.FILES:
            requires.extend((repair.DONE, marker(repair.LIFT, mode)))
        if k in lift.FILES:
            requires.extend(
                (lift.DONE, marker(INTACT, mode), marker("guard-strong", mode))
            )
        if k in fit.ARMS:
            requires.extend((fit.marker(k), marker(BASE, mode)))
        if k in route.FILES:
            requires.extend((route.source(k).DONE, marker(route.PARENT, mode)))
        if k in native.DEPLOYED:
            requires.extend((native.marker(k), marker(bridge.BASE, mode)))
        if k in protect.FILES:
            requires.extend((protect.marker(k), marker(protect.h.PARENT, mode)))
        if k in EXPORTS:
            requires.extend((EXPORTS[k].DONE, marker(BASE, mode)))
        if k in bridge.FILES:
            requires.append(bridge.DONE)
        if k in bridge.EDITS:
            requires.append(marker(bridge.BASE, mode))
        if mode != "direct":
            requires.append(marker(k, "direct"))
        yield Work(
            "state-tool-" + mode + "-" + k,
            marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "state_tools.py",
                k,
                mode,
            ),
            tuple(requires),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ALL)
    parser.add_argument("mode", choices=MODE)
    args = parser.parse_args()
    run(args.model, args.mode)
