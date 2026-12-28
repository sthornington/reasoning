"""Frozen new problem pairs and interactive games for the signed calculation edits."""

import argparse
import itertools
import random
from functools import lru_cache

import layer_reserve as z
import work_orientation as o
from card_order_report import pair_counts
from followups import row
from inquiry import write
from skills_probe import Case, digest
from width_study import read

live = z.live
ROOT = o.f.ROOT / "replication"
INPUTS = ROOT / "tokens.json"
SEED = 7829143
PINNED = "53bae407017cf0dffbfee6eb9033447ea702132f7c4aad2d405010cd25c89312"
DOMAINS = (*live.KINDS, "logic", "riddle", "rule")
FILES = (
    "teacher",
    z.t.INTACT,
    o.PARENTS["intact"],
    o.TARGETS["intact"],
    "work-intact-rotate",
    "work-intact-scale",
    "delta-intact-reverse",
    "delta-intact-half",
    z.t.BASE,
    o.PARENTS["cut"],
    o.TARGETS["cut"],
    "work-cut-rotate",
    "work-cut-scale",
    "order-cut-mapped",
    *o.f.LOCAL,
    *o.f.RESTORE,
    *o.f.REFLECT,
    *o.f.STREAM,
    *o.f.BALANCE,
    *z.native.BALANCE,
    z.bridge.BASE,
    *z.native.STREAM,
    *z.trajectory.FILES,
    *z.cp.FILES,
    *z.rm.ADAPTERS,
    *o.f.parcels.ARMS,
)


@lru_cache(maxsize=1)
def panel():
    return build_panel(SEED, ("BHP", "NVY"), "repeat")


def build_panel(seed, labels, prefix):
    pool = live.panel(seed, "eval", dict.fromkeys(live.KINDS, 4))
    pool.extend(
        Case(f"{k}-{uid}", k, q, a) for k, uid, q, a in live.puzzles(seed + 1, 8)
    )
    pool.extend(live.grids(seed + 2))
    cases = []
    for kind in DOMAINS:
        selected = [q for q in pool if q.domain == kind][:16]
        if len(selected) != 16:
            raise ValueError("Missing category")
        cases.extend(
            Case(prefix + "-" + q.uid, kind, q.prompt, q.answer) for q in selected
        )
    previous = {q.prompt for q in (*live.fresh(), *live.questions())}
    if (
        len({v.uid for v in cases}) != 112
        or len({v.prompt for v in cases} - previous) != 112
    ):
        raise ValueError("Repeated instance")
    for a, b in zip(cases[::2], cases[1::2], strict=True):
        if a.uid[:-1] != b.uid[:-1] or a.answer == b.answer:
            raise ValueError("Missing contrast")
    rng = random.Random(seed + 3)
    games = [
        (keys, "".join(mapping), "".join(rng.sample("123", 3)))
        for keys in labels
        for mapping in itertools.permutations("123")
    ]
    if {v[0] for v in games} & {v[0] for v in live.layouts()}:
        raise ValueError("Repeated games")
    return cases, games


def tokenize(tasks=None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    live.pr.verified_inputs(tok)
    ps = live.pr.prompts(*(panel() if tasks is None else tasks))
    ids = live.pr.tokenize(tok, ps)["deliberating"]
    return {"digest": digest((ps, ids)), "ids": ids}


def inputs():
    data = tokenize()
    if data["digest"] != PINNED:
        raise ValueError("Tokenization changed")
    write(INPUTS, data)


def cached():
    d = read(INPUTS)
    ps = live.pr.prompts(*panel())
    if d["digest"] != PINNED or digest((ps, d["ids"])) != PINNED:
        raise ValueError("Wrong token file")
    return dict(zip(ps, d["ids"], strict=True))


def marker(k):
    if k not in FILES:
        raise ValueError("Unregistered file")
    return ROOT / (k + ".json")


def spec(k):
    marker(k)
    qs, games = panel()
    return {
        **z.spec(k),
        "cases": digest(qs),
        "layouts": digest((live.GAME, games)),
        "inputs": PINNED,
        "seed": SEED,
    }


def checked(k):
    return summary(read(marker(k)), spec(k))


def summary(data, cfg, *, tasks=None):
    qs, games = panel() if tasks is None else tasks
    hits, pairs, groups = live.check_panel(data, cfg, qs, games)
    solved = {key for key, ok in pairs.items() if ok}
    wins = {g["uid"] for g in data["games"] if g["correct"]}
    if set(groups) != set(DOMAINS) or any(len(v) != 8 for v in groups.values()):
        raise ValueError("Incomplete category")
    return {
        "answers": sum(hits.values()),
        "pairs": solved,
        "wins": wins,
        "groups": {kind: set(v) & solved for kind, v in groups.items()},
        "tokens": sum(r["length"] for r in data["rows"]),
        "seconds": sum(t for t, _ in data["calls"]),
        "buffers": sum(data["buffers"].values()),
    }


def run(k):
    options = {}
    if k in z.EDITS:
        options.update(model_path=z.adapter_base(k), adapter=z.adapter_info(k)[0])
    elif k == z.bridge.BASE:
        options.update(model_path=z.bridge.path(k))
    elif k in z.trajectory.FILES:
        options.update(model_path=z.trajectory.path(k))
    live.run_plan(marker(k), spec(k), panel_inputs=(*panel(), cached()), **options)
    checked(k)


def prepare():
    from campaign import Work

    return Work(
        "work-repeat-inputs",
        INPUTS,
        ("./torch-run", "work_repeat.py", "inputs"),
        (live.INPUTS, o.DONE),
    )


def trials(arms):
    from campaign import Work

    for k in arms:
        cmd = (
            ("./vllm-run", "memory_watch.py")
            if k == "teacher"
            else ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        )
        yield Work(
            "work-repeat-" + k,
            marker(k),
            (*cmd, "work_repeat.py", k),
            (INPUTS, z.marker(k)),
        )


def paired_interval(left, right):
    """Within-family sampling with both variations of each question kept together."""
    cases = panel()[0][::2]
    ids = [(x.uid.rsplit("-", 1)[0], x.domain) for x in cases]
    if not (left | right) <= {i for i, _ in ids}:
        raise ValueError("Unknown comparison")
    groups = [
        [int(i in right) - int(i in left) for i, k in ids if k == domain]
        for domain in DOMAINS
    ]
    rng = random.Random(SEED + 4)
    changes = sorted(
        sum(sum(rng.choices(group, k=8)) for group in groups) for _ in range(5000)
    )
    return [f"{len(right) - len(left):+d}", f"{changes[124]:+d} to {changes[4874]:+d}"]


def deadlines(cases, reference, candidate, budget):
    """Account for every teacher miss, including capped responses, pair by pair."""
    hits = live.scores(reference, cases)
    pairs, _ = live.paired_questions(cases, hits)
    done = {r["uid"]: r["done"] for r in reference["rows"]}
    if any(not r["done"] and r["length"] != budget for r in reference["rows"]):
        raise ValueError("Unexpected early termination")
    finished, _ = live.paired_questions(cases, done)
    wins, _ = live.paired_questions(cases, live.scores(candidate, cases))
    return [
        len(pairs),
        sum(pairs.values()),
        sum(not flag for flag in done.values()),
        sum(not flag for flag in finished.values()),
        sum(finished[i] and not v for i, v in pairs.items()),
        sum(wins[i] and not finished[i] for i in pairs),
        sum(wins[i] and finished[i] and not v for i, v in pairs.items()),
    ]


def deadline_report():
    key = o.TARGETS["intact"]
    lines = []
    for name, path, cases in (
        ("First", z.marker, live.fresh()),
        ("Second", marker, panel()[0]),
    ):
        if path("teacher").exists() and path(key).exists():
            lines.append(
                row(
                    name,
                    *deadlines(
                        cases, read(path("teacher")), read(path(key)), live.BUDGET
                    ),
                )
            )
    if not lines:
        return []
    return [
        "### How many teacher misses came at the token limit?",
        "",
        "The 120B teacher uses its native ending. The students can reserve time for an answer. Capped pairs contain an unfinished teacher answer at 768 tokens. Complete misses have two finished replies. The last two columns count successes by the repaired 3.22B student in those categories. All capped questions remain failures in the main test.",
        "",
        "| Panel | Pairs | Teacher correct | Capped questions | Capped pairs | Complete misses | Student solved capped | Student solved complete misses |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def report():
    if not INPUTS.exists():
        return []
    cached()
    stats = {k: checked(k) for k in FILES if marker(k).exists()}
    if not stats:
        return []
    lines = [
        "### Does the signed repair generalize to new reasoning pairs and games?",
        "",
        "We [fixed a second set](ACTIVATIONS.md#does-the-recovery-repeat-on-new-numbers-and-games) with eight pairs per family and twelve games. Each pair requires both answers. A new instance uses the same generator and difficulty. No tools, supplied work or reference answers are available during generation. The 768-token limit applies to each question and game turn. Mean tokens excludes games. Seconds sum batched model calls, excluding loading. GPU buffers cover the student server.",
        "",
        "| File | Right /112 | Pairs /56 | Teacher pairs kept | Games /12 | Teacher wins kept | Mean tokens | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    teacher = stats.get("teacher")
    for k, v in stats.items():

        def overlap(name, record=v):
            return len(record[name] & teacher[name]) if teacher else "–"

        lines.append(
            row(
                z.FILES[k],
                v["answers"],
                len(v["pairs"]),
                overlap("pairs"),
                len(v["wins"]),
                overlap("wins"),
                f"{v['tokens'] / 112:.1f}",
                f"{v['buffers']:,.2f}" if k != "teacher" else "–",
                f"{v['seconds']:.1f}",
            )
        )
    lines += [
        "",
        "Each cell gives correct pairs out of eight followed by teacher successes lost in that family. Dashes indicate a pending reference.",
        "",
        "| File | Balance | Order | Grid | Evidence | Logic | Riddle | Rule |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in stats.items():
        counts = []
        for kind in DOMAINS:
            right = v["groups"][kind]
            lost = len(teacher["groups"][kind] - right) if teacher else "–"
            counts.append(f"{len(right)} / {lost}")
        lines.append(row(z.FILES[k], *counts))
    import rank_restore

    contrasts = []
    restored = []
    for name, (parent, target) in rank_restore.ROUTES.items():
        selected, control = rank_restore.arms(name)
        restored.append((selected, (parent, target, control)))
    for prefix, base in (("stream-cut-", z.t.BASE), ("stream-fold-", z.bridge.BASE)):
        average, change, full = (prefix + k for k in ("common", "change", "both"))
        restored.extend(
            [(change, (base,)), (average, (base, change)), (full, (base, average))]
        )
    for n in z.trajectory.WIDTHS:
        match, local, rotate = z.trajectory.keys(n)
        restored.append((match, (local, rotate, z.t.BASE)))
    restored.append(
        (
            "parcel-cut-hidden",
            ("stream-cut-both", "parcel-cut-shown", "parcel-cut-random"),
        )
    )
    for target, refs in (
        (z.t.BASE, (z.t.INTACT,)),
        (
            "delta-intact-full",
            (
                z.t.INTACT,
                o.PARENTS["intact"],
                "work-intact-scale",
                "work-intact-rotate",
            ),
        ),
        ("work-cut-full", (o.PARENTS["cut"], "work-cut-scale", "work-cut-rotate")),
        ("local-cut-full", ("order-cut-mapped", "local-cut-scale", "local-cut-rotate")),
        *restored,
    ):
        for ref in refs:
            if ref in stats and target in stats:
                contrasts.append(
                    row(
                        z.FILES[ref],
                        z.FILES[target],
                        *(
                            pair_counts(stats[ref][name], stats[target][name])
                            for name in ("pairs", "wins")
                        ),
                        *paired_interval(stats[ref]["pairs"], stats[target]["pairs"]),
                    )
                )
    if contrasts:
        lines += [
            "",
            "Counts show the left file alone, both and the right file alone on identical tasks. The change is the right minus left pair count. Descriptive 95% intervals resample eight pairs within each family 5,000 times, keeping the two questions and both models together. This does not estimate uncertainty on new families.",
            "",
            "| Left | Right | Pairs | Games | Change /56 | Interval |",
            "|---|---|---:|---:|---:|---:|",
            *contrasts,
        ]
    return [*lines, "", *deadline_report()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=(*FILES, "inputs"))
    key = parser.parse_args().key
    if key == "inputs":
        inputs()
    else:
        run(key)
