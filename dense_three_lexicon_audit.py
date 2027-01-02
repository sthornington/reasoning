"""Measure changes to held inputs with each native tokenizer before scoring any decisions."""

import os
import subprocess
import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_lexicon_native as lib
import dense_three_response_support_replay as h
from binding_portable import checksum
from skills_probe import digest

lex, t, n, a = lib.lex, lib.t, lib.n, h.a
SCRIPT = Path(__file__)
ROOT = lex.ROOT / "input-audit"
TRAIN, ENGLISH, MIXED = "training", "technical", "mixed"
GROUPS = (TRAIN, *h.ALL, ENGLISH, MIXED)
TEXTS = {
    ENGLISH: (
        "A measurement is rounded to two decimal places. Distinguish instrument uncertainty from rounding error.",
        "A river gauge reports hourly changes in centimeters. Compare neighbouring stations with unequal sampling intervals.",
        "If a report corrects its initial finding, which assumptions would you revisit and why?",
        "The compiler eliminated redundant instructions while preserving the order of observable effects.",
        "The committee recorded abstentions separately. Does the change affect the denominator?",
        "Design a fair comparison of two transportation networks with irregular departures.",
    ),
    MIXED: (
        "Le café coûte 3,40 €. Le prix affiché inclut-il le service ?",
        "東京駅から京都までの乗り換えを確認してください。",
        "النتيجة تعتمد على ترتيب القياسات.",
        "Измерения повторили через полчаса.",
        "दोनों परिणामों की तुलना कीजिए।",
        "Δx = 0.25 ± 0.03 mm. 检查误差范围。",
    ),
}


def marker(arm):
    if arm not in lex.ARMS:
        raise ValueError("Bad vocabulary arm")
    return ROOT / (arm + ".json")


@cache
def panels():
    out = {TRAIN: [k for s in (a.TRAIN, *a.DEV) for k in a.requests(s)]}
    for group in h.ALL:
        src = h.source(group)
        out[group] = [k for s in a.TEST for k in src.requests(s)]
    if (
        any(len(rows) != 1152 for rows in out.values())
        or len({k for rows in out.values() for k in rows}) != 4608
    ):
        raise ValueError("Invalid input split")
    for group, sentences in TEXTS.items():
        out[group] = [("", u) for u in sentences]
    return out


@cache
def original():
    out = {}
    for group in (TRAIN, *h.ALL):
        src = a if group == TRAIN else h.source(group)
        values = []
        for s in (a.TRAIN, *a.DEV) if group == TRAIN else a.TEST:
            src.checked(s)
            values.extend(n.check_rows(src.marker(s), src.source().STORAGE, 384)[0])
        out[group] = values
    return out


def config(arm):
    return {
        "script": checksum(SCRIPT),
        "native": lib.native.built(),
        "vocabulary": checksum(lex.SCRIPT),
        "kind": arm,
        "size": lex.K,
        "activation": digest(sorted(lex.training())),
        "requests": digest(panels()),
        "body": t.validate(t.CPU)[9, t.f.BASE][0],
    }


def environment():
    path = n.z.trial.stage.b.d.source.f.v.c.base.native.c.trace.v.layer_runtime.DEST
    return dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        LD_LIBRARY_PATH=str(path) + os.pathsep + os.getenv("LD_LIBRARY_PATH", ""),
    )


def tokenize(arm, files):
    values = [
        n.prior.encode(k) if g not in TEXTS else list(k[1].encode("utf8"))
        for g in GROUPS
        for k in panels()[g]
    ]
    feed = (
        str(len(values))
        + "\n"
        + "".join(" ".join(map(str, [len(v), *v])) + "\n" for v in values)
    )
    out = marker(arm).with_suffix(".partial")
    with marker(arm).with_suffix(".log").open("wb") as log:
        subprocess.run(
            [lib.native.EXE, *files, out, "3", "lexicon"],
            check=True,
            env=environment(),
            input=feed,
            text=True,
            stderr=log,
        )
    Path(str(out) + ".ids").replace(marker(arm).with_suffix(".ids"))
    out.unlink()


def unpack(path, rows):
    ids = [list(map(int, line.split())) for line in path.read_text().splitlines()]
    if len(ids) != sum(map(len, panels().values())) or any(
        not line or min(line) < 0 or max(line) >= len(rows) for line in ids
    ):
        raise ValueError("Unusable token records")
    start = 0
    out = {}
    for group in GROUPS:
        end = start + len(panels()[group])
        out[group] = ids[start:end]
        start = end
    return out


@cache
def checked(arm, file=None):
    dest = marker(arm)
    sha, info, kept = n.STORE.load(file or dest, config(arm))
    path = dest.with_suffix(".ids")
    if checksum(path) != sha:
        raise ValueError("Changed token audit")
    if arm == lex.BASE:
        if kept or info != t.validate(t.CPU)[9, t.f.BASE][0]:
            raise ValueError("Changed reference model")
        rows = range(lex.N)
    else:
        rows = tuple(kept)
        if (
            len(rows) != lex.K
            or tuple(sorted(set(rows))) != rows
            or rows[: lex.MANDATORY] != tuple(range(lex.MANDATORY))
            or max(rows) >= lex.N
            or info["parameters"]
            != t.validate(t.CPU)[9, t.f.BASE][0]["parameters"] - (lex.N - lex.K) * n.D
        ):
            raise ValueError("Malformed compact dictionary")
        if arm == lex.LOW and rows != tuple(range(lex.K)):
            raise ValueError("Wrong prefix")
        if arm == lex.USED and not lex.training() <= set(rows):
            raise ValueError("Training token lost")
    ids = unpack(path, rows)
    mapped = {g: [[rows[k] for k in seq] for seq in v] for g, v in ids.items()}
    if arm == lex.BASE:
        if any(mapped[g] != refs for g, refs in original().items()):
            raise ValueError("Different full reference tokenization")
    elif mapped[TRAIN] != original()[TRAIN] and arm == lex.USED:
        raise ValueError("An activated token changed in training")
    return info, rows, ids, mapped


def measure(arm, group):
    _, _, _, actual = checked(arm)
    earlier = checked(lex.BASE)[3][group]
    now = actual[group]
    return (
        len(now),
        sum(x == y for x, y in zip(now, earlier, strict=True)),
        sum(map(len, earlier)),
        sum(map(len, now)),
        max(map(len, now)),
        sum(len(x) >= 488 for x in now),
    )


def run(arm):
    path = marker(arm)
    if path.is_file():
        return checked(arm)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(arm)
    with (
        t.z.export.engine().active(a.h.MODEL) as parent,
        lex.opened(parent, 9, arm) as (files, info, rows),
    ):
        tokenize(arm, files)
    n.STORE.save(
        path,
        cfg,
        [
            checksum(path.with_suffix(".ids")),
            info,
            [] if arm == lex.BASE else list(rows),
        ],
        lambda f: checked(arm, f),
    )
    for g in GROUPS:
        print("Verified input ids", arm, g, measure(arm, g), flush=True)


def jobs():
    from campaign import Work

    first = next(a.jobs())
    yield replace(
        first,
        key="portable-lexicon-build",
        marker=lib.native.BUILD,
        command=(*first.command[:-2], lib.SCRIPT.name),
        requires=(t.native.BUILD,),
    )
    prev = lib.native.BUILD
    for arm in lex.ARMS:
        yield Work(
            "portable-lexicon-ids-" + arm,
            marker(arm),
            ("flock", ".local/lexicon.lock", "python3", "-Bu", SCRIPT.name, arm),
            (
                prev,
                t.marker(t.CPU, len(t.settings(t.CPU))),
                *(h.source(g).marker(a.TEST[-1]) for g in h.ALL),
            ),
        )
        prev = marker(arm)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
