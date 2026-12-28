"""Cross the weights used for working and answering on disjoint paired panels."""

import argparse
import json
import math
import time

import stream_stop as stop
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

s = stop.s
tr = s.tr
TOKENS = {
    1: "88aeb356753b711a52bfaf0eaa006396ba15aed6c2a7669795daaaacf2267b6f",
    2: "92bba9861c26da2e4fa060571b97cf18aa256498b602445b1b0316322e55ec74",
}
STATES = ("intact", "cut")
ARMS = {
    "empty": (None, False),
    "intact": ("intact", False),
    "cut": ("cut", False),
    "other intact": ("intact", True),
    "other cut": ("cut", True),
}
BATCH = 7
LIMIT = s.BUDGET - stop.CAP - len(stop.SUFFIX["response"])


def cases(panel):
    if panel not in TOKENS:
        raise ValueError("Unknown panel")
    qs = [q for i, q in enumerate(s.r.panel()[0]) if i // 2 % 4 == panel]
    if (
        len(qs) != 28
        or any(sum(q.domain == k for q in qs) != 4 for k in s.r.DOMAINS)
        or any(
            a.uid.rsplit("-", 1)[0] != b.uid.rsplit("-", 1)[0]
            or a.answer.casefold() == b.answer.casefold()
            for a, b in zip(qs[::2], qs[1::2], strict=True)
        )
    ):
        raise ValueError("Incomplete contrasts")
    return qs


def groups(panel):
    return [q.uid.rsplit("-", 1)[0] for q in cases(panel)[::2]]


def teacher(panel):
    return set(groups(panel)) & s.r.checked("teacher")["pairs"]


def marker(role, panel):
    if panel not in TOKENS:
        raise ValueError("Unknown panel")
    return s.sp.marker(role).with_name(f"work-cross-{panel}.json")


def job(role, panel):
    from campaign import Work

    return Work(
        f"work-cross-{role}-{panel}",
        marker(role, panel),
        ("./torch-run", "work_cross.py", role, str(panel)),
        (s.sp.marker(role), s.r.marker("teacher"), s.r.INPUTS),
    )


def config(role, panel):
    return {
        "version": 1,
        "role": role,
        "panel": panel,
        "tokens": TOKENS[panel],
        "cases": digest(cases(panel)),
        "teacher": digest(sorted(teacher(panel))),
        "reference": digest(s.sp.checked(role)),
        "cap": stop.CAP,
        "batch": BATCH,
        "suffix": stop.SUFFIX["response"],
        "limit": LIMIT,
    }


def working(engine, prompts):
    traces = []
    replies = engine.generate(prompts, stop.CAP, traces=traces)
    work = []
    for _, ids, (_, n, ended) in zip(prompts, traces, replies, strict=True):
        if len(ids) != n or 2 in ids or n > stop.CAP or (not ended and n != stop.CAP):
            raise ValueError("Invalid work history")
        work.append(ids[: ids.index(35)] if 35 in ids else ids)
    return work


def lengths(available):
    if set(available) != set(STATES) or any(
        len(v) != 28 or any(type(n) is not int or not 0 <= n <= stop.CAP for n in v)
        for v in available.values()
    ):
        raise ValueError("Invalid lengths")
    return [
        min(v[j] for v in available.values() for j in (i, i + 1))
        for i in range(0, 28, 2)
    ]


def assemble(prompts, work, counts, arm):
    writer, swapped = ARMS[arm]
    if writer is None:
        return prompts
    return [
        p + work[writer][i ^ int(swapped)][: counts[i // 2]]
        for i, p in enumerate(prompts)
    ]


def classify(qs, replies):
    out = []
    for i, (q, (text, n, ended)) in enumerate(zip(qs, replies, strict=True)):
        n -= s.BUDGET - LIMIT
        if not 0 <= n <= LIMIT or (not ended and (text or n != LIMIT)):
            raise ValueError("Changed answer budget")
        if not ended:
            out.append("timeout")
        elif text.strip().casefold() == q.answer.casefold():
            out.append("right")
        elif text.strip().casefold() == qs[i ^ 1].answer.casefold():
            out.append("partner")
        else:
            out.append("other")
    return out


def answer(engine, qs, prompts, work, counts):
    scores = {}
    for arm in ARMS:
        inputs = assemble(prompts, work, counts, arm)
        replies = []
        for i in range(0, len(inputs), BATCH):
            replies.extend(stop.finish(engine, inputs[i : i + BATCH], "response"))
        scores[arm] = classify(qs, replies)
    return scores


def verify(doc, role, panel):
    data = doc["data"]
    if doc["config"] != config(role, panel) or doc["digest"] != digest(data):
        raise ValueError("Mismatched replay")
    if (
        set(data) != {"available", "readers", "seconds", "peak"}
        or not 0 < data["seconds"] < math.inf
        or not 0 < data["peak"] < math.inf
        or set(data["readers"]) != set(STATES)
    ):
        raise ValueError("Invalid crossed trial")
    counts = lengths(data["available"])
    for results in data["readers"].values():
        if set(results) != set(ARMS):
            raise ValueError("Missing control")
        for outcomes in results.values():
            if len(outcomes) != 28 or set(outcomes) - {
                "right",
                "partner",
                "other",
                "timeout",
            }:
                raise ValueError("Invalid outcomes")
    return data["readers"], counts


def checked(role, panel):
    return verify(read(marker(role, panel)), role, panel)


def run(role, panel):
    import torch

    torch.set_num_threads(2)
    cfg = config(role, panel)
    qs = cases(panel)
    engine = tr.Student(thinking=True, role=role, direct=True)
    prompts = s.inputs(engine, qs, signature=TOKENS[panel])
    cache = s.r.cached()
    ids = [cache[p] for p in prompts]
    if (
        engine.tok.eos_token_id != 2
        or engine.tok.decode(cfg["suffix"]) != "[/THINK]Response:"
        or engine.tok.decode([35]) != "[/THINK]"
    ):
        raise ValueError("Different response tokens")
    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        fit = tr.batches(engine)["fit"]
        test = tr.bal.direct(engine.tok, "cuda", seed=s.sp.SEED)

        def probe():
            return {"direct": tr.p.run_layers(engine, test)[:2]}

        original = probe()
        prior = s.sp.checked(role)["scores"]
        if list(tr.p.metrics(original["direct"][1])) != [
            prior["intact"][k] for k in ("margin", "correct", "both")
        ]:
            raise ValueError("Wrong intact model")
        ref, indices = tr.calibrate(engine, fit, tr.config(role))
        del ref
        work = {"intact": working(engine, prompts)}
        print(role, panel, "intact work ready", flush=True)
        readers = {}
        with tr.sliced(tr.core.layers_of(engine), indices["cut"], tr.config(role)):
            base = probe()
            if (
                s.sp.analyze(base["direct"], original["direct"], base["direct"])
                != prior["cut"]
            ):
                raise ValueError("Different physical cut")
            work["cut"] = working(engine, prompts)
            available = {k: list(map(len, v)) for k, v in work.items()}
            counts = lengths(available)
            print(role, panel, "cut work ready", flush=True)
            readers["cut"] = answer(engine, qs, ids, work, counts)
            tr.same(base, probe())
        tr.same(original, probe())
        readers["intact"] = answer(engine, qs, ids, work, counts)
        tr.same(original, probe())
        del work
        torch.cuda.synchronize()
        data = {
            "readers": readers,
            "available": available,
            "seconds": time.monotonic() - start,
            "peak": torch.cuda.max_memory_allocated(),
        }
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(json.loads(json.dumps(doc)), role, panel)
    write(marker(role, panel), doc)
    results, _ = checked(role, panel)
    print(
        role,
        panel,
        {k: {a: v.count("right") for a, v in r.items()} for k, r in results.items()},
        flush=True,
    )


def solved(panel, outcomes):
    return {
        name
        for i, name in enumerate(groups(panel))
        if outcomes[2 * i : 2 * i + 2] == ["right", "right"]
    }


def pooled(role):
    from collections import defaultdict

    from paired_stream import gain_interval

    if not all(marker(role, panel).exists() for panel in TOKENS):
        return []
    sets, by_skill = defaultdict(set), defaultdict(set)
    seen = set()
    for panel in TOKENS:
        readers, _ = checked(role, panel)
        strong = teacher(panel)
        if seen & set(groups(panel)):
            raise ValueError("Repeated pair across panels")
        seen.update(groups(panel))
        for group, q in zip(groups(panel), cases(panel)[::2], strict=True):
            if group in strong:
                by_skill[q.domain].add(group)
        for reader in STATES:
            for writer in STATES:
                sets[reader, writer].update(
                    solved(panel, readers[reader][writer]) & strong
                )
    all_pairs = set.union(*by_skill.values())
    base, writer, reader = (
        sets["cut", "cut"],
        sets["cut", "intact"],
        sets["intact", "cut"],
    )
    rows = []
    for title, before, after in (
        ("Restore writer", base, writer),
        ("Restore reader", base, reader),
        ("Writer vs reader", reader, writer),
    ):
        intervals = [
            gain_interval(group, before, after)
            for group in (by_skill, {"all": all_pairs})
        ]
        rows.append(
            row(
                tr.LABELS[role],
                title,
                len(all_pairs),
                len(before),
                len(after),
                len(after - before),
                len(before - after),
                *(f"{lo:+d} to {hi:+d}" for lo, hi in intervals),
            )
        )
    return rows


def report():
    from statistics import median

    table, effects, losses, switches = [], [], [], []
    for role, name in tr.LABELS.items():
        for panel in TOKENS:
            if not marker(role, panel).exists():
                continue
            results, counts = checked(role, panel)
            strong = teacher(panel)
            by_skill = {
                k: {
                    g
                    for g, q in zip(groups(panel), cases(panel)[::2], strict=True)
                    if q.domain == k
                }
                & strong
                for k in s.r.DOMAINS
            }
            hits = {}
            for reader in STATES:
                for arm, v in results[reader].items():
                    pairs = solved(panel, v)
                    kept = hits[reader, arm] = pairs & strong
                    table.append(
                        row(
                            name,
                            panel,
                            reader,
                            arm,
                            v.count("right"),
                            len(pairs),
                            f"{len(kept)} / {len(strong)}",
                            v.count("partner"),
                            v.count("timeout"),
                        )
                    )
                    if arm in STATES:
                        swapped = results[reader]["other " + arm]
                        shifted = sum(
                            left == "right" and right == "partner"
                            for left, right in zip(v, swapped, strict=True)
                        )
                        switches.append(
                            row(name, panel, reader, arm, v.count("right"), shifted)
                        )
                        losses.append(
                            row(
                                name,
                                panel,
                                reader,
                                arm,
                                *(
                                    f"{len(gs - kept)} / {len(gs)}"
                                    for gs in by_skill.values()
                                ),
                            )
                        )

            def changes(new, old):
                return f"+{len(new - old)} / −{len(old - new)}"

            cut = hits["cut", "cut"]
            helped = hits["cut", "intact"]

            def wrong_shift(writer, results=results):
                control = results["cut"][writer]
                swapped = results["cut"]["other " + writer]
                return swapped.count("partner") - control.count("partner")

            effects.append(
                row(
                    name,
                    panel,
                    f"{median(counts):g}",
                    counts.count(0),
                    changes(helped, hits["cut", "empty"]),
                    changes(helped, cut),
                    changes(hits["intact", "cut"], cut),
                    f"{wrong_shift('intact'):+d}",
                    f"{wrong_shift('cut'):+d}",
                )
            )
    if not table:
        return []
    comparisons = [line for role in tr.LABELS for line in pooled(role)]
    combined = (
        [
            "After both panels finish, pool the disjoint pairs solved by the 120B reference. Compare restoring either stage with the fully narrowed model and then the two restorations directly. Descriptive 95% intervals resample complete teacher pairs with the observed skill counts fixed or with all pairs in one pool. These intervals describe variation across questions within one checkpoint.",
            "",
            "| Model | Comparison | Teacher | Before | After | Gained | Lost | Net by skill | Net pooled |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *comparisons,
            "",
        ]
        if comparisons
        else []
    )
    return [
        "### Does narrowing hurt the work or the final answer?",
        "",
        "Each panel contains 14 pairs outside the deadline pilot. The 120B teacher solved 12 pairs in each. The reader answers the original question after a fixed closing marker and response label. Within each pair we truncate all four work histories to their common available length, up to 741 tokens. Blank trials go straight to the answer. Each reader gets 24 tokens to finish. The two checkpoints within each comparison differ by a quarter of the feed-forward width.",
        "",
        "The first three comparisons show teacher pairs gained and lost. Starting with the cut answering, we replace blank work with intact work, then compare intact work with the cut's own work. The third comparison restores the intact reader while keeping the cut's work. The final columns count the net increase in answers matching the other question after swapping its work into the cut reader.",
        "",
        "| Model | Panel | Median tokens | Empty pairs | Intact work vs blank | Restore writer | Restore reader | Swap intact work | Swap cut work |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *effects,
        "",
        *combined,
        "An entry marked other supplies work from the opposite member of the pair. The partner column counts answers matching that member's answer. A shift toward it could reflect copying a candidate answer already in the work. The intervention needs access to several runs and measures sensitivity to text. It cannot establish independent reasoning or deployment savings.",
        "",
        "| Model | Panel | Reader | Work | Right /28 | Pairs /14 | Teacher kept | Partner /28 | Timed out |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
        *table,
        "",
        "Among correct answers with the original work, count how often changing only the work makes the reader give the other question's answer. Keep all questions in the main scores above.",
        "",
        "| Model | Panel | Reader | Writer | Initially right | Switched to partner |",
        "|---|---:|---|---|---:|---:|",
        *switches,
        "",
        "Teacher pairs lost out of those solved by the teacher, with work from the correct question.",
        "",
        row("Model", "Panel", "Reader", "Work", *s.r.DOMAINS),
        row("---", "---:", "---", "---", *(["---:"] * len(s.r.DOMAINS))),
        *losses,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=tr.LABELS)
    parser.add_argument("panel", type=int, choices=TOKENS)
    args = parser.parse_args()
    run(args.role, args.panel)
