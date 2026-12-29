"""Audit strict play, order formatting and arithmetic syntax in selected files."""

import re
import sys

import order_play as games
import rule_sequence_files as f
from binding_portable import checksum
from followups import row
from inquiry import write
from parcel_report import separators
from skills_probe import digest
from width_study import read

ROOT = f.ROOT / "games"
INTACT = "layout-q3-other"
ARCHIVE = ("teacher", INTACT)
ARMS = ("rerun", "seq-sparse", "seq-regret")
SHORT = {"brief-" + k: k for k in ARMS}
CAP = 256


def marker(k):
    if k in ARCHIVE:
        return games.marker(k)
    if k not in (*ARMS, *SHORT):
        raise ValueError("Unknown player")
    return ROOT / (k + ".json")


def job(k):
    import rule_joint_trial as trial
    from campaign import Work

    source = SHORT.get(k, k)
    prior = trial.job("seq-sparse" if source == "rerun" else source, "fresh")
    deps = (marker(source),) if k in SHORT else ()
    return Work(
        "rule-sequence-games-" + k,
        marker(k),
        (*prior.command[:-3], "rule_sequence_games.py", k),
        (prior.marker, games.INPUTS, *(marker(a) for a in ARCHIVE), *deps),
    )


def plan(k):
    if k in ARCHIVE:
        return games.spec(k)
    if k in SHORT:
        cfg = plan(SHORT[k])
        _, end, limit = cfg["controller"]
        return {
            **cfg,
            "role": "paired-" + k,
            "controller": [CAP, end, limit],
            "reference": digest(read(marker(SHORT[k]))),
        }
    marker(k)
    cfg = games.spec(INTACT)
    if cfg["model"] != read(f.seq.SCAN)["config"]["source"] or cfg["mode"] != "reserve":
        raise ValueError("Changed parent")
    meta = read(f.DONE)
    if digest(meta["files"]) != meta["digest"]:
        raise ValueError("Changed candidate")
    model = cfg["model"] if k == "rerun" else meta["files"][k]["sha256"]
    return {
        **cfg,
        "role": "paired-" + k,
        "model": model,
        "runtime": checksum(games.live.BINS / "llama-server"),
    }


def match(records, layouts):
    strict, spaced = set(), set()
    for i, (record, (keys, mapping, target)) in enumerate(
        zip(records, layouts, strict=True)
    ):
        if len(record["moves"]) != 2 or not record["done"]:
            if record["correct"]:
                raise ValueError("Impossible win")
            continue
        text = record["final"]
        expected = "".join(keys[mapping.index(q)] for q in target)
        if (text == expected) != record["correct"]:
            raise ValueError("Inconsistent win")
        if record["correct"]:
            strict.add(i)
        if (
            re.fullmatch(r"[A-Z](?: *[A-Z]){2}", text)
            and text.replace(" ", "") == expected
        ):
            spaced.add(i)
    if not strict <= spaced:
        raise ValueError("Normalization changed a win")
    return strict, spaced


def paired(hits, count):
    return {i for i in range(count // 2) if {2 * i, 2 * i + 1} <= hits}


def partition(records, layouts):
    """Find the first failure, starting with the model's exploratory actions."""
    total, strict, valid, correct, rescued, wrong = separators(records, layouts)
    counts = [strict, rescued, wrong]
    for steps in (0, 1, 2):
        subset = [r for r in records if len(r["moves"]) == steps]
        completed = sum(r["done"] for r in subset)
        counts.extend(
            [len(subset) - completed, completed - (valid if steps == 2 else 0)]
        )
    if min(counts) < 0 or sum(counts) != total or correct != strict + rescued:
        raise ValueError("Invalid game partition")
    return counts


def verified(doc, cfg):
    wins, both, _ = games.replay(doc, cfg)
    if cfg["mode"] == "reserve":
        cap, end, limit = cfg["controller"]
        if any(
            not 0 < n <= cap + len(end) + limit
            or (state == "limit" and n <= cap + len(end))
            for _, outputs in doc["run"]["calls"]
            for n, state in outputs
        ):
            raise ValueError("Turn exceeded its allowance or lacks a final call")
    actor = games.q.Recorded(None, games.live.BUDGET)
    actor.moves = list(doc["run"]["moves"])
    layouts = games.layouts()
    records = games.live.play(
        actor, layouts, budget=games.live.BUDGET, record_final=True
    )
    strict, spaced = match(records, layouts)
    if actor.moves or strict != wins or paired(strict, len(records)) != both:
        raise ValueError("Unexpected replay")
    return records, strict, spaced


def run(k):
    if k not in (*ARMS, *SHORT):
        raise ValueError("Cannot overwrite archived games")
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = plan(k)
    source = SHORT.get(k, k)
    path = f.seq.j.config()[2] if source == "rerun" else f.path(source)
    calls = []
    with games.live.runner(
        cfg,
        prompt_ids=games.cached(),
        run_log=marker(k).with_suffix(".log"),
        model_path=path,
        work_cap=CAP if k in SHORT else None,
    ) as batch:
        actor = games.q.Recorded(
            games.live.Timed(batch, cfg["batch"], calls), games.live.BUDGET
        )
        outcomes = games.live.play(actor, games.layouts(), budget=games.live.BUDGET)
    record = {"games": outcomes, "moves": actor.moves, "calls": calls}
    doc = {"plan": cfg, "run": record, "digest": digest(record)}
    _, a, b = verified(doc, plan(k))
    write(marker(k), doc)
    print("Verified games", k, len(a), len(b))


def fresh_row(name, doc, cases, layouts):
    if digest({k: v for k, v in doc.items() if k != "checksum"}) != doc[
        "checksum"
    ] or doc["digest"] != digest(cases):
        raise ValueError("Changed reasoning record")
    strict, spaced = match(doc["games"], layouts)
    total, exact, _, orders, *_ = separators(doc["games"], layouts)
    if total != 12 or exact != len(strict):
        raise ValueError("Wrong game counts")
    answers = [r for r in doc["rows"] if r["domain"] == "balance"]
    if len(answers) != 16:
        raise ValueError("Expected arithmetic questions")
    return row(
        name,
        sum(len(g["moves"]) == 2 for g in doc["games"]),
        len(strict),
        len(spaced),
        orders,
        sum(r["done"] for r in answers),
        sum(
            bool(r["done"] and re.fullmatch(r"-?[0-9]+", r["pred"].strip()))
            for r in answers
        ),
        sum(r["correct"] for r in answers),
    )


def report():
    import rule_joint_trial as t

    if not t.marker("seq-sparse", "fresh").exists():
        return []
    cases, layouts = t.c.fresh.panel()
    rows = []
    for name in ("teacher", "intact", "chain2", "low2", *ARMS[1:], *t.larger.ARMS):
        if name in ("teacher", "intact"):
            path = t.c.fresh.marker("teacher" if name == "teacher" else t.j.wide.MODEL)
            if name == "teacher":
                t.b.teacher("fresh")
            else:
                t.original("fresh")
        else:
            path = t.marker(name, "fresh")
            if not path.exists():
                continue
            files = (
                read(t.chain.marker(2))["data"]["files"]
                if name == "chain2"
                else read(t.study(name).DONE)["files"]
            )
            t.checked(name, "fresh", files)
        rows.append(fresh_row(name, read(path), cases, layouts))
    result = [
        "### Which missed game wins were caused by spaces?",
        "",
        "The [format check](ACTIVATIONS.md#did-reduced-files-infer-the-switch-order-but-fail-to-express-it) leaves official scores unchanged. Spaces allows only ordinary spaces between the three requested letters. Separators also allows commas. Both require two valid distinct tests and a completed final answer. The last columns check individual arithmetic answers before pairing them. Integer counts a signed or unsigned integer without any extra explanation.",
        "",
        "| File | Two tests /12 | Strict /12 | Spaces /12 | Separators /12 | Finished /16 | Integer /16 | Correct /16 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    later = []
    stages = []
    base = None
    costs = []
    results = {}
    for k in (*ARCHIVE, *ARMS, *SHORT):
        if not marker(k).exists():
            continue
        doc = read(marker(k))
        data, a, b = verified(doc, plan(k))
        calls = doc["run"]["calls"]
        results[k] = a, b
        old = results.get(SHORT.get(k))
        costs.append(
            row(
                k,
                sum(n for _, items in calls for n, _ in items),
                f"{sum(sec for sec, _ in calls):.1f}",
                *(
                    [len(now - then) for now, then in zip((a, b), old, strict=True)]
                    + [len(then - now) for now, then in zip((a, b), old, strict=True)]
                    if old
                    else ["–"] * 4
                ),
            )
        )
        stages.append(row(k, *partition(data, games.layouts())))
        strict, spaces = paired(a, len(data)), paired(b, len(data))
        if k in ("rerun", "brief-rerun"):
            base = strict, spaces
        later.append(
            row(
                k,
                len(a),
                len(b),
                len(strict),
                len(spaces),
                len(base[0] - strict) if base else "–",
                len(base[1] - spaces) if base else "–",
            )
        )
    result.extend(
        [
            "The alternate games change the button labels and require two different orders with the same hidden assignment. Both requires success on the two goals. Losses count assignments the intact rerun solved and the candidate missed under each scoring rule. The existing teacher and earlier intact records are replayed from their actions.",
            "",
            "| File | Strict /72 | Spaces /72 | Both strict /36 | Both spaces /36 | Strict losses | Spaces losses |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *later,
            "",
            "Each game appears once below. Extra separators are correct orders with spaces or commas. Wrong order requires the three valid buttons in an incorrect order. Unfinished marks a turn without a completed answer. Invalid marks a completed response that failed the move or permutation check even after allowing separators. All scores above still use the original exploration rules.",
            "",
            "| File | Strict | Extra separators | Wrong order | First unfinished | First invalid | Second unfinished | Second invalid | Final unfinished | Final invalid |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *stages,
            "",
            "The brief policy reduces the work allowance from 741 to 256 tokens per turn. A forced close still uses three boundary tokens and allows 24 for a final reply. The maximum falls from 768 to 283. Gains and losses compare the same file with the longer allowance. The first table measures losses against the intact rerun with the matching allowance. Seconds cover inference calls and exclude model loading. Total token counts include the closing policy and can fall if games end before all moves.",
            "",
            "| File | Tokens | Seconds | Strict gained | Spaces gained | Strict lost | Spaces lost |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    )
    return result


if __name__ == "__main__":
    run(sys.argv[1])
