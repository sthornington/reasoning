"""Independent station, measurement and wording test. No attention features are fitted here."""

import random
import re
import sys

import rule_vote_finish as fin
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

rank, cross = fin.rank, fin.cross
ROOT = rank.ROOT / "independent"
SUBJECTS = (*cross.SUBJECTS, "maximum wind speed")
OPS = (*cross.QUESTIONS, "strictly under")
N = 24
ARMS = ("parent", *fin.STUDIES)
PIN = "e6e56856809824b407329df682324114400f24d850b1376124efd66f97ae88a7"


def cases():
    rng = random.Random(316981)
    old = cross.records()
    old_ids = {int(n) for r in old for n in re.findall(r"Card (\d+)\.", r[2])}
    ids = rng.sample(sorted(set(range(101, 999)) - old_ids), 2 * N)
    names = rng.sample(
        [
            p + q
            for p in (
                "Cen",
                "Lel",
                "Fin",
                "Vin",
                "Mep",
                "Kir",
                "Pev",
                "Rin",
                "Zan",
                "Usk",
            )
            for q in (
                "croft",
                "wick",
                "borough",
                "dale",
                "haven",
                "field",
                "mond",
                "mere",
            )
        ],
        2 * N,
    )
    dates = rng.sample(
        [f"{y}-{m:02}" for y in range(2047, 2053) for m in range(1, 13)], 2 * N
    )
    limits = rng.sample(sorted(set(range(31, 94)) - {r[1] for r in old}), N)
    out = []
    for i, cut in enumerate(limits):
        j = 2 * i

        def card(z):
            return f"Station {names[z]}. Card {ids[z]}. Sampling month {dates[z]}."

        first = f"Action FACT {names[j]}\n" if i % 2 == 0 else ""
        history = f"{card(j + 1)}\n{first}{card(j)}\nAction WEB {dates[j]}\nArchive {dates[j]}. "
        for subject in SUBJECTS:
            system = cross.g.SYSTEM.replace(
                "maximum wave height for that month in meters",
                subject + " for that month",
            ).replace("measured height", "measured value")
            for delta in (-1, 0, 1):
                value = f"{(cut + delta) / 10:.1f}"
                prompt = (
                    history
                    + f"{subject.capitalize()} {value}.\nLookups remaining: {i % 2}. Next action?"
                )
                for op in OPS:
                    question = f"For station {names[j]}'s sampling month, was the {subject} {op} {cut / 10:.1f}?"
                    out.append(
                        (
                            (system, question + "\n" + prompt),
                            (
                                "YES" if (delta >= 0) == (op == OPS[0]) else "NO",
                                str(ids[j]),
                                value,
                            ),
                        )
                    )
    if len(out) != 864 or len({q for q, g in out}) != 864 or digest(out) != PIN:
        raise ValueError("Wrong transfer set")
    return out


def marker(arm, mode="direct"):
    if (arm == "teacher" and mode in fin.MODES) or (arm in ARMS and mode == "direct"):
        return ROOT / f"{arm}-{mode}.json"
    raise ValueError("Invalid test")


def jobs():
    from campaign import Work

    cmd = fin.t.job(rank.PARENT, "direct").command[:-3]
    for arm in ARMS:
        deps = (
            [rank.DONE]
            if arm == "parent"
            else [
                rank.PASS if fin.STUDIES[arm] == rank else fin.span.DONE,
                marker("parent"),
                fin.marker(arm, "direct"),
            ]
        )
        if arm in fin.RESETS:
            deps.extend(marker(a) for a in fin.STUDIES[arm].ARMS)
        yield Work(
            "vote-independent-" + arm,
            marker(arm),
            (*cmd, "rule_vote_unseen.py", arm),
            tuple(deps),
        )
    yield Work(
        "vote-independent-teacher",
        marker("teacher", "deliberating"),
        (".local/research-tools/bin/python", "-u", "rule_vote_unseen.py", "teacher"),
        (marker("parent"),),
    )


def config(arm, mode):
    marker(arm, mode)
    base = fin.config(arm, mode)
    base.pop("tokens")
    return {**base, "cases": digest(cases()), "study": "independent"}


def summary(data, mode):
    correct = {
        i
        for i, (given, (_, gold)) in enumerate(
            zip(data["replies"], cases(), strict=True)
        )
        if fin.grade(given, gold, fin.BUDGET[mode]) == "correct"
    }
    sets = {"Replies": correct}
    for sub, name in enumerate(("Wave", "Quake", "Wind")):
        for op, kind in enumerate(("all", "below", "less than", "strictly under")):
            ids = range(4) if op == 0 else (0, op)
            sets[name + " " + kind] = {
                i
                for i in range(N)
                if all(
                    36 * i + 12 * sub + 4 * d + x in correct
                    for x in ids
                    for d in range(3)
                )
            }
    return sets


def checked(arm, mode="direct", path=None):
    doc = read(path or marker(arm, mode))
    data = doc["data"]
    if (
        doc["config"] != config(arm, mode)
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Changed transfer trial")
    if arm != "teacher":
        fin.station.validate_buffers(data["buffers"])
    if arm in fin.RESETS:
        checked("parent")
        if data["replies"] != read(marker("parent"))["data"]["replies"]:
            raise ValueError("Original responses failed to repeat")
    return summary(data, mode)


def save(cfg, data):
    arm, mode = cfg["arm"], cfg["mode"]
    dest = marker(arm, mode)
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    result = checked(arm, mode, tmp)
    tmp.replace(dest)
    print("Independent", arm, mode, {k: len(s) for k, s in result.items()}, flush=True)


async def teacher(engine, role, cfg):
    if role != "teacher":
        raise ValueError("Wrong role")
    for mode in fin.MODES:
        if marker(role, mode).is_file():
            checked(role, mode)
        else:
            save(cfg[mode], fin.collect(engine, cfg[mode], cases()))


def run(arm):
    ROOT.mkdir(parents=True, exist_ok=True)
    if arm == "teacher":
        from tool_names import run_session

        run_session(
            arm,
            {m: config(arm, m) for m in fin.MODES},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
        for mode in fin.MODES:
            checked(arm, mode)
        return
    cfg = config(arm, "direct")
    save(cfg, fin.student(cfg, marker(arm), cases()))


def paired(old, new):
    """Exact two-sided model-label swaps within whole station pairs."""
    from collections import Counter

    if not old | new <= set(range(N * 36)):
        raise ValueError("Invalid station index")
    change = [0] * N
    for j in new - old:
        change[j // 36] += 1
    for j in old - new:
        change[j // 36] -= 1
    ways = Counter({0: 1})
    for d in change:
        update = Counter()
        for prior, n in ways.items():
            update[prior + d] += n
            update[prior - d] += n
        ways = update
    p = sum(n for z, n in ways.items() if abs(z) >= abs(sum(change))) / (2**N)
    return (
        sum(d > 0 for d in change),
        sum(d < 0 for d in change),
        sum(d == 0 for d in change),
        p,
    )


def compact_rows(results, reference):
    old = results[reference]["Replies"]
    rows = []
    for key, group in results.items():
        new = group["Replies"]
        up, down, ties, p = paired(old, new)
        rows.append(
            row(
                "120B " + key if key in fin.MODES else key,
                len(new),
                len(new - old),
                len(old - new),
                up,
                down,
                ties,
                f"{p:.4f}",
                *(sum(i in new for i in range(17 + k, 864, 36)) for k in range(3)),
            )
        )
    return [
        "The net score for each station pair pools 36 answers. Improved, worse and tied count station pairs out of 24. The two-sided p value swaps the labels of the two models within each whole pair under an exchangeability assumption. These comparisons are exploratory with no adjustment for testing several files. The last three columns count complete replies for earthquake questions at equality out of 24.",
        "",
        "| File | Right | Gained | Lost | Improved | Worse | Tied | p | Below | Less than | Strictly under |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def report():
    if not marker("parent").is_file():
        return []
    results = {a: checked(a) for a in ARMS if marker(a).is_file()}
    for m in fin.MODES:
        if marker("teacher", m).is_file():
            results[m] = checked("teacher", m)
    rows = []
    for role, groups in results.items():
        for key, hits in groups.items():
            ref = results["parent"][key]
            counts = []
            for m in fin.MODES:
                if m not in results:
                    counts.extend(["–", "–"])
                else:
                    right = results[m][key]
                    counts.extend([len(hits & right), len(right - hits)])
            rows.append(
                row(
                    "120B " + role if role in fin.MODES else role,
                    key,
                    len(hits),
                    len(hits - ref),
                    len(ref - hits),
                    *counts,
                )
            )
    return [
        "### Do the weight edits transfer to new station records?",
        "",
        "Each of 24 new station pairs has three subjects, three measurements and four wordings. The 864 replies require a correct decision, identifier and value. All requires twelve correct answers in one subject. Each other row pairs a negative wording with “at least” and requires all six answers. The 24 station pairs are the independent units. No donor prompts or activation hooks are used.",
        "",
        "Gains and losses use the unmodified student. The last four columns compare the same answers with the 120B teacher at 24 and 768 tokens. Student replies have 24 tokens. A dash means the teacher result is pending.",
        "",
        *compact_rows(results, "parent"),
        "| File | Test | Right | Gained | Lost | Short kept | Short lost | Long kept | Long lost |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
