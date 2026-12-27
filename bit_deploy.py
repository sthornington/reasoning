"""Measure actual answer, game and research behavior under a fixed storage budget."""

import argparse

import bit_calibrate as b
import bit_export as e
import bit_map as m
import bit_patch as patch
import ffn_order as order
import ffn_response as response
import portable_reasoning as pr
import precision_trial as trial
import route_interactive as tool
from matched_width import FMT
from relay_study import protocol
from route_suffix import FINAL
from width_study import read

SORTED = {"order-" + arm: arm for arm in order.ARMS}
SELECTED = {"order-" + arm: arm for arm in response.FITS}
ARMS = {
    "wide": "3.43B Q4 reference",
    "aligned": "Aligned Q2",
    "mapped": "Four mapped",
    "random": "Four random",
    "weak": "Four weak",
    "shuffled": "Shuffled Q2",
    **{k: order.ARMS[v] for k, v in SORTED.items()},
    **{k: response.FITS[v] for k, v in SELECTED.items()},
}


def key(arm):
    if arm not in ARMS:
        raise ValueError("Unknown deployment")
    return "budget-" + arm


def fmt(arm):
    if arm in SELECTED:
        return response.fmt(SELECTED[arm])
    if arm in SORTED:
        return order.fmt(SORTED[arm])
    return FMT if arm == "wide" else key(arm)


def config(arm):
    info = pr.export_info(b.SOURCE, fmt(arm))
    if info["source"] != b.spec()["source"]:
        raise ValueError("Changed wide reference")
    if arm in SELECTED:
        decisions = response.verified(read(response.MARKER))
        if decisions["exports"][SELECTED[arm]] != info:
            raise ValueError("Changed layer selection")
    elif arm in SORTED:
        if order.checked(SORTED[arm]) != info:
            raise ValueError("Changed channel order")
    elif arm in m.EDITS:
        if read(patch.DONE)[arm] != info or patch.checked(arm) != info:
            raise ValueError("Invalid mixed file")
    elif arm in b.KINDS:
        if read(e.DONE)[arm] != info or any(
            info[k] != v for k, v in e.config(arm).items()
        ):
            raise ValueError("Invalid calibrated file")
    elif info["sha256"] != read(b.FOLDER.parent / "confirmed.json")["q4"]:
        raise ValueError("Invalid matched comparison")
    return {
        **tool.setup("base-q4"),
        "weights": info,
        "model": info["sha256"],
        "routes": protocol(FINAL),
        "guard": pr.PINNED,
    }


def deploy(arm, mode):
    cfg = config(arm)
    if mode == "direct":
        trial.deploy(key(arm), cfg, b.SOURCE, fmt(arm))
    else:
        pr.run(b.SOURCE, fmt(arm), mode)


def jobs():
    from campaign import Work

    lock = ("flock", ".local/gpu.lock")
    for arm in ARMS:
        marker = tool.done(key(arm))
        if arm in SELECTED:
            ready = response.MARKER
        elif arm in SORTED:
            ready = order.path(SORTED[arm]).with_suffix(".json")
        elif arm in m.EDITS:
            ready = patch.DONE
        elif arm in b.KINDS:
            ready = e.DONE
        else:
            ready = b.FOLDER.parent / "confirmed.json"
        yield Work(
            "precision-direct-" + arm,
            marker,
            (
                *lock,
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "bit_deploy.py",
                arm,
                "direct",
            ),
            (ready, pr.TOKENS, tool.done("base-q4")),
        )
    for arm in ("aligned", "mapped", "random", "weak", "shuffled"):
        yield Work(
            "precision-long-" + arm,
            pr.destination(b.SOURCE, fmt(arm), False) / "deliberating-complete.json",
            (
                *lock,
                "python3",
                "-u",
                "memory_watch.py",
                "bit_deploy.py",
                arm,
                "deliberating",
            ),
            (tool.done(key(arm)),),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("mode", choices=pr.MODES)
    args = p.parse_args()
    deploy(args.arm, args.mode)
