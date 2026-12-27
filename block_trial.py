"""Separate CPU timing, deployed tool checks, rule tests and broader live play."""

import argparse
import fcntl

import block_cut as b
import held_rules as r
import residual_bench as bench
from width_study import read

h = b.h
e = h.e
BENCH = b.BASE / "timing.json"
FILES = {h.LEAD: "Selected nineteen", **b.KEYS}


def setup():
    return bench.setup({k: e.rev.fingerprint(k) for k in FILES})


def cpu():
    with (b.BASE / "timing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not BENCH.exists():
            bench.run_suite(setup(), BENCH, e.rev.student_file)
        bench.checked(read(BENCH), setup())


def run(k, study, mode):
    panel = h if study == "records" else r
    panel.save(
        k,
        mode,
        *e.run_student(
            k, mode, panel.marker(k, mode).parent, evaluate_panel=panel.evaluate
        ),
    )


def jobs():
    from campaign import Work

    yield Work("cut-build", b.DONE, ("./run-block-cut",), (b.o.CONTROL_DONE,))
    yield Work(
        "cut-timing",
        BENCH,
        ("env", "CUDA_VISIBLE_DEVICES=", "python3", "-u", "block_trial.py", "cpu"),
        (b.DONE,),
    )
    cmd = (
        "flock",
        ".local/gpu.lock",
        ".local/research-tools/bin/python",
        "-u",
        "memory_watch.py",
        "block_trial.py",
    )
    for mode in e.pr.MODES:
        for k in b.ALL:
            for study, panel in (("records", h), ("rules", r)):
                yield Work(
                    f"{k}-{study}-{mode}",
                    panel.marker(k, mode),
                    (*cmd, k, study, mode),
                    (
                        b.marker(k),
                        h.SNAPSHOT,
                        panel.marker(h.LEAD, mode),
                        panel.marker("teacher", mode),
                    ),
                )


if __name__ == "__main__":
    import card_focus
    import channel_deploy
    import command_row
    import next_lookup
    import norm_transfer
    import order_effect
    import second_width

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "key",
        choices=(
            "cpu",
            *b.ALL,
            *command_row.LABELS,
            *order_effect.FILES,
            *norm_transfer.FILES,
            *card_focus.ALL,
            *second_width.FILES,
            *channel_deploy.FILES,
            *next_lookup.FILES,
        ),
    )
    parser.add_argument("study", nargs="?", choices=("records", "rules"))
    parser.add_argument("mode", nargs="?", choices=e.pr.MODES)
    args = parser.parse_args()
    if args.key == "cpu":
        cpu()
    elif args.study is None or args.mode is None:
        parser.error("Specify the test and answer limit")
    else:
        run(args.key, args.study, args.mode)
