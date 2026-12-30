"""Fresh randomized test of reacting to a change only when it matters."""

import argparse
import itertools
import random
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from string import ascii_uppercase

import code_fit as codes
import portable_reasoning as pr
import relay_study as r
import report_config
import selective_deploy as d
import trained_order as trained
from binding_portable import BINS, checksum
from infer import path_for
from inquiry import write
from mac_core import server
from skills_probe import LAB, digest
from width_study import read

SPLIT = "changed_fourth"
SEED = 7102846
FAMILIES = 16
BASE = r.ROOT / SPLIT
INPUTS = BASE / "inputs.json"
PARENTS = {"parent-" + k: k for k in d.REFERENCES}
STUDENTS = {
    **{k: d.edit.s.SOURCES[v] for k, v in PARENTS.items()},
    **{k: d.edit.name(*v) for k, v in d.ROLES.items()},
}


def family(i, rng, limits=(3, 4, 6)):
    early, edit, late = limits
    if not 1 <= early < edit <= late <= 6:
        raise ValueError("Invalid intervention")
    letters = rng.sample(ascii_uppercase, 24)
    levels = [letters[j : j + 3] for j in range(0, 24, 3)]
    tables = [
        list(zip(rng.sample(a, 3), rng.sample(b, 3), strict=True))
        for a, b in itertools.pairwise(levels)
    ]
    shift = rng.choice((1, 2))
    variants = []
    for changed in (0, 1):
        transitions = [dict(t) for t in tables]
        if changed:
            entries = tables[edit - 1]
            transitions[edit - 1] = {
                k: entries[(j + shift) % 3][1] for j, (k, _) in enumerate(entries)
            }
        pre = "\n".join(
            f"Step {j}: " + ", ".join(f"{a} -> {b}" for a, b in x.items()) + "."
            for j, x in enumerate(transitions, 1)
        )
        variants.append((pre, transitions))
    for number, start in enumerate(levels[0]):
        for depth in (early, late):
            for change, (pre, transitions) in enumerate(variants):
                label = start
                for transition in transitions[:depth]:
                    label = transition[label]
                question = f"{pre}\nBegin on {start}. Where are you immediately after step {depth}? Return that single letter."
                yield r.Trial(
                    f"revision-{i}-{number}-{depth}-{change}",
                    question,
                    pre,
                    transitions[0][start],
                    label,
                    "".join(sorted(levels[depth])),
                )


@cache
def fresh():
    rng = random.Random(SEED)
    rows = tuple(q for i in range(FAMILIES) for q in family(i, rng))
    if len(rows) != 12 * FAMILIES or len({q.prompt for q in rows}) != len(rows):
        raise ValueError("Incomplete revision panel")
    old = {
        q.prefix
        for split in ("depth_fit", "depth_projection", "depth_final")
        for q in r.panel(split)
    }
    if old.intersection(q.prefix for q in rows):
        raise ValueError("Unexpected overlap")
    for i in range(0, len(rows), 4):
        a, b, c, e = rows[i : i + 4]
        if (
            a.gold != b.gold
            or c.gold == e.gold
            or a.prefix != c.prefix
            or b.prefix != e.prefix
            or sum(x != y for x, y in zip(a.prompt, b.prompt, strict=True)) != 3
            or sum(x != y for x, y in zip(a.prompt, c.prompt, strict=True)) != 1
        ):
            raise ValueError("Unmatched revision")
    return rows


def prompts():
    return [(r.DIRECT, q.prompt) for q in fresh()]


def tokenize():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        LAB / STUDENTS["parent-core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    pr.verified_inputs(tok)
    inputs = pr.tokenize(tok, prompts())
    write(INPUTS, {"data": inputs, "digest": digest((prompts(), inputs))})


def tokens():
    if (
        r.protocol(SPLIT)
        != "4aae0e49c0e3a8df837c21e4a8d01d821013a0e546113b10eadb60dba61ac837"
    ):
        raise ValueError("Changed revision panel")
    info = read(INPUTS)
    if (
        info["digest"]
        != "bbbfba231ce17254b14779d3215da94701a406b6782a7f545f8bd92489624d1c"
    ):
        raise ValueError("Changed revision inputs")
    if info["digest"] != digest((prompts(), info["data"])) or set(info["data"]) != set(
        r.MODES
    ):
        raise ValueError("Wrong tokenization")
    return info


TEACHER = BASE / "teacher.json"


def marker(k, mode):
    return BASE / f"{k}-{mode}-complete.json"


_report_ids = ContextVar("report_ids", default=None)


@contextmanager
def report_identifiers():
    """Share validated model IDs for one summary and recheck before publication."""
    ids = {}
    token = _report_ids.set(ids)
    try:
        with trained.source_snapshot(), report_config.snapshot():
            yield
            for k, value in ids.items():
                if _fingerprint(k) != value:
                    raise ValueError("Model changed while producing aggregate results")
    finally:
        _report_ids.reset(token)


def fingerprint(k):
    ids = _report_ids.get()
    if ids is None:
        return _fingerprint(k)
    if k not in ids:
        ids[k] = _fingerprint(k)
    return ids[k]


def _fingerprint(k):
    if k.startswith("track-"):
        import trajectory_cut

        return trajectory_cut.checked(k)["sha256"]
    if k.startswith(("fold-", "name-")):
        import projection_fold

        return projection_fold.checked(k)["sha256"]
    if k.startswith("lookup-"):
        import next_lookup

        return next_lookup.checked(k)["sha256"]
    if k.startswith("rank-"):
        import channel_deploy

        return channel_deploy.checked(k)["sha256"]
    if k.startswith("slim-"):
        import second_width

        return second_width.checked(k)["sha256"]
    if k.startswith("focus-"):
        import card_focus

        return card_focus.info(k)["sha256"]
    if k.startswith("gain-"):
        import norm_transfer

        return norm_transfer.checked(k)["sha256"]
    if k.startswith("place-"):
        import order_effect

        return order_effect.checked(k)["sha256"]
    if k.startswith("cmd-"):
        import command_row

        return command_row.checked(k)["sha256"]
    if k.startswith("cut-"):
        import block_cut

        return block_cut.checked(k)["sha256"]
    if k.startswith("layout-"):
        import source_order

        return source_order.checked(k)["sha256"]
    if k.startswith("routing-"):
        import source_map

        return source_map.checked(source_map.KEYS[k])["sha256"]
    if k == "teacher":
        return path_for("teacher").name
    if k in codes.KEYS:
        return codes.checked(codes.KEYS[k])["sha256"]
    if k in trained.KEYS:
        return trained.checked(trained.KEYS[k])["sha256"]
    if k in PARENTS:
        return d.trace.config(d.REFERENCES[PARENTS[k]])["model"]
    return d.config(*d.ROLES[k])["model"]


def record(k, mode, fp, rows):
    return {
        "name": k,
        "model": fp,
        "mode": mode,
        "protocol": r.protocol(SPLIT),
        "inputs": tokens()["digest"],
        "answers": digest(rows),
    }


def checked(k, mode):
    fp = fingerprint(k)
    rows = r.check(read(r.path(k, SPLIT, mode)), fp, SPLIT, mode)
    if read(marker(k, mode)) != record(k, mode, fp, rows):
        raise ValueError("Unverified deployment")
    return rows


def teacher():
    import moving_revision as moving
    from teach_large import LargeTeacher

    tokens()
    moving.tokens()
    fp = fingerprint("teacher")
    engine = LargeTeacher(context=1536, memory_fraction=0.695)
    moving.teacher(engine)
    for mode in r.MODES:
        engine.thinking = mode == "deliberating"
        rows = r.collect(engine, "teacher", fp, SPLIT, mode)
        write(marker("teacher", mode), record("teacher", mode, fp, rows))
    write(TEACHER, {m: digest(checked("teacher", m)) for m in r.MODES})


def student_file(k):
    if k.startswith("track-"):
        import trajectory_cut

        return trajectory_cut.path(k)
    if k.startswith(("fold-", "name-")):
        import projection_fold

        return projection_fold.path(k)
    if k.startswith("lookup-"):
        import next_lookup

        return next_lookup.path(k)
    if k.startswith("rank-"):
        import channel_deploy

        return channel_deploy.path(k)
    if k.startswith("slim-"):
        import second_width

        return second_width.path(k)
    if k.startswith("focus-"):
        import card_focus

        return card_focus.path(k)
    if k.startswith("gain-"):
        import norm_transfer

        return norm_transfer.path(k)
    if k.startswith("place-"):
        import order_effect

        return order_effect.path(k)
    if k.startswith("cmd-"):
        import command_row

        return command_row.path(k)
    if k.startswith("cut-"):
        import block_cut

        return block_cut.path(k)
    if k.startswith("layout-"):
        import source_order

        return source_order.path(k)
    if k.startswith("routing-"):
        import source_map

        return source_map.path(source_map.KEYS[k])
    return (
        codes.path(codes.KEYS[k])
        if k in codes.KEYS
        else trained.path(trained.KEYS[k])
        if k in trained.KEYS
        else LAB / STUDENTS[k] / "portable" / (d.FMT + ".gguf")
    )


def run_student(k, mode, ids, ps, root, split):
    fp = fingerprint(k)
    file = student_file(k)
    if checksum(file) != fp:
        raise ValueError("Wrong student")
    with (
        (root / f"{k}-{mode}.log").open("w") as log,
        server(
            file,
            str(BINS / "llama-server"),
            slots=pr.BATCH,
            log=log,
            show_buffers=True,
            context_per_slot=pr.CONTEXT,
        ) as client,
    ):
        pr.check_template(client)
        engine = pr.Portable(client, pr.BATCH, mode)
        engine.thinking = mode == "deliberating"
        engine.ids = dict(zip(ps, ids, strict=True))
        rows = r.collect(engine, k, fp, split, mode)
    if checksum(file) != fp:
        raise ValueError("Changed student")
    return fp, rows


def student(k, mode):
    fp, rows = run_student(k, mode, tokens()["data"][mode], prompts(), BASE, SPLIT)
    write(marker(k, mode), record(k, mode, fp, rows))
    checked(k, mode)


def jobs():
    import moving_revision as moving
    from campaign import Work

    yield Work(
        "revision-inputs",
        INPUTS,
        ("./torch-run", "route_revision.py", "inputs"),
        (pr.TOKENS,),
    )
    yield Work(
        "revision-teacher",
        TEACHER,
        ("./vllm-run", "memory_watch.py", "route_revision.py", "teacher"),
        (INPUTS, moving.INPUTS),
    )
    for mode in r.MODES:
        for k in STUDENTS:
            key = d.trace.tag(d.REFERENCES[PARENTS[k]]) if k in PARENTS else k
            deps = (INPUTS, d.trace.tool.done(key))
            if mode == "deliberating":
                deps += (TEACHER, marker(k, "direct"))
            yield Work(
                "revision-" + k + "-" + mode,
                marker(k, mode),
                (
                    "flock",
                    ".local/gpu.lock",
                    ".local/research-tools/bin/python",
                    "-u",
                    "memory_watch.py",
                    "route_revision.py",
                    k,
                    mode,
                ),
                deps,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=("teacher", "inputs", *STUDENTS, *trained.KEYS))
    parser.add_argument("mode", choices=r.MODES, nargs="?")
    args = parser.parse_args()
    if args.key == "teacher":
        teacher()
    elif args.key == "inputs":
        tokenize()
        tokens()
    elif args.mode is None:
        parser.error("Student requires an evaluation mode")
    else:
        student(args.key, args.mode)
