"""Aggregate conditional rankings, matched controls and independently deployed behavior."""

from itertools import combinations
from statistics import mean

import rule_sequence as seq
import rule_sequence_files as files
import rule_sequence_games as games
import rule_sequence_transfer as transfer
from followups import row
from width_study import read


def measures(data, panels):
    return {
        p: seq.scores(
            panels[0],
            data["reference"][: len(panels[0])],
            data["rows"][0][seq.key_for(p)],
        )
        for p in seq.PAIRS
    }


def conditional(costs, wide, gap=0):
    partners = [k for k in seq.j.BLOCKS if (k in seq.j.f.WIDE) != wide]
    candidates = [k for k in seq.j.BLOCKS if k not in partners]

    def value(i, k):
        return costs[tuple(sorted((i, k)))]

    flips = compared = 0
    for a, b in combinations(candidates, 2):
        signs = [
            value(a, k) < value(b, k)
            for k in partners
            if value(a, k) != value(b, k)
            and abs(value(a, k)[0] - value(b, k)[0]) >= gap
        ]
        compared += 1
        flips += bool(signs) and any(signs) and not all(signs)
    winners = [min(candidates, key=lambda i, q=k: (value(i, q), i)) for k in partners]
    return compared, flips, len(set(winners)), winners


def full_hits(panel, scores):
    seq.validate(panel, scores)
    hit = {k: 0 for k in seq.inputs.KINDS}
    for (kind, _, target), values in zip(panel, scores, strict=True):
        hit[kind] += target == [v[0] for v in values]
    return list(hit.values())


def conditional_rows(table):
    lines = []
    for m in seq.METHODS:
        costs = {
            p: ((max(d[m]), mean(d[m])) if m == "regret" else (mean(d[m]),))
            for p, d in table.items()
        }
        for wide in (True, False):
            comparisons, reversed_count, count, winners = conditional(costs, wide)
            worse = sum(
                costs[tuple(sorted((11, k)))] > costs[tuple(sorted((24, k)))]
                for k in seq.j.BLOCKS
                if k not in seq.j.f.WIDE
            )
            lines.append(
                row(
                    m,
                    "Wide" if wide else "Regular",
                    len(winners),
                    comparisons,
                    reversed_count,
                    conditional(costs, wide, 0.25 if m == "regret" else 0.02)[1],
                    count,
                    ", ".join(map(str, sorted(set(winners)))),
                    worse if wide else "–",
                )
            )
    return lines


def timing(verified, doc):
    lines = []
    for k, (n, top, err, change, ms) in verified.items():
        meta = (
            {"bytes": files.fit.PARENT_BYTES, "parameters": files.fit.TOTAL}
            if k == "intact"
            else doc["files"][k]
        )
        lines.append(
            row(
                k,
                f"{meta['parameters']:,}",
                f"{meta['bytes']:,}",
                n,
                top,
                f"{err:.4g}",
                f"{change:.4g}",
                f"{ms:.2f}",
            )
        )
    return [
        "### Did full response measurements predict the physical files?",
        "",
        "Every leading token and both numerical scores were remeasured in a new process with activation callbacks disabled. The original file is also replayed. Errors give the largest absolute discrepancies in KL divergence and verified-token negative log probability. Time is a single median across the 72 combined prompt and verified response passes. Free generation takes additional time. Parameters include stored padding.",
        "",
        "| File | Parameters | Bytes | Positions | Same leader | KL error | Loss error | Median ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def mismatches(panel, values, kind):
    seq.validate(panel, values)
    counts = [0] * 4
    for (k, _, target), scores in zip(panel, values, strict=True):
        if k != kind:
            continue
        first = next(
            (
                i
                for i, (v, z) in enumerate(zip(scores, target, strict=True))
                if v[0] != z
            ),
            len(target),
        )
        counts[
            3
            if first == len(target)
            else 0
            if not first
            else 2
            if first == len(target) - 1
            else 1
        ] += 1
    return counts


def after_work(panel, values, skill):
    seq.validate(panel, values)
    if skill not in ("logic", "riddle"):
        raise ValueError("Expected calculation")
    outcomes = []
    for (kind, _, target), scores in zip(panel, values, strict=True):
        if kind != skill:
            continue
        end, answer = seq.inputs.spans.fresh.work.split(target)
        top = [p[0] for p in scores]
        outcomes.append(
            (
                top[end - 1] == 35,
                top[end] == answer[0],
                top[end:-1] == answer[:-1],
                top[-1] == answer[-1],
                top[end:] == answer,
            )
        )
    if not outcomes:
        raise ValueError("No calculations")
    return list(map(sum, zip(*outcomes, strict=True)))


def endings(data, panels):
    if not transfer.marker("wide-check").exists():
        return []
    # transfer.report already authenticates this panel during selection.
    doc = read(transfer.marker("wide-check"))
    if seq.digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed panel")
    rows = []
    for part, panel in enumerate(panels):
        records = doc["data"]["scores"] if part else data["rows"][0]
        ref = data["reference"][part * len(panel) : (part + 1) * len(panel)]
        for skill in ("logic", "riddle"):
            for layout in ((), *sorted({tuple(p) for p in data["winners"].values()})):
                obs = records[seq.key_for(layout)] if layout else ref
                rows.append(
                    row(
                        "Check" if part else "Select",
                        skill,
                        ", ".join(map(str, layout)) or "Intact",
                        *after_work(panel, obs, skill),
                    )
                )
            totals = [after_work(panel, v, skill) for v in records.values()]
            rows.append(
                row(
                    "Check" if part else "Select",
                    skill,
                    "Any hits, files /88",
                    *(sum(x > 0 for x in col) for col in zip(*totals, strict=True)),
                )
            )
    return [
        "### Did a correct calculation suffice for the scripted answer?",
        "",
        "This supplemental test gives the correct preceding tokens at every step. Close counts exact work boundaries. First and Text check the answer after a supplied boundary. Stop checks termination after the supplied answer. Complete requires the full answer and stop with the boundary given. File rows count examples out of six. The last row in each group counts layouts with at least one success. An alternative response format could miss all these targets.",
        "",
        "| Split | Skill | Removed | Close | First | Text | Stop | Complete |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def selection(data, panels):
    from rule_sequence_cross import PAIRS

    table = measures(data, panels)
    order = {m: seq.rank(table, m) for m in seq.METHODS}
    choices = {tuple(p) for p in data["winners"].values()}
    controls = {(6, 24), (6, 11), (14, 19), (8, 19), (19, 20)}
    rows = []
    hits = [full_hits(panels[0], points) for points in data["rows"][0].values()]
    for p in sorted(choices | controls | set(map(tuple, PAIRS.values()))):
        ranks = [order[m].index(p) + 1 for m in seq.METHODS]
        winners = ", ".join(
            m for m, r in zip(seq.METHODS, ranks, strict=True) if r == 1
        )
        values = table[p]
        rows.append(
            row(
                ", ".join(map(str, p)),
                winners or "–",
                *ranks,
                f"{mean(values['sparse']):.4f}",
                f"{mean(values['dense']):.4f}",
                f"{max(values['regret']):.4f}",
                *full_hits(panels[0], data["rows"][0][seq.key_for(p)])[:3],
            )
        )
    stats = []
    for i, panel in enumerate(panels):
        ref = data["reference"][i * len(panel) : (i + 1) * len(panel)]
        for p in ((), *sorted(choices)):
            values = data["rows"][i][seq.key_for(p)] if p else ref
            costs = seq.scores(panel, ref, values)
            stats.append(
                row(
                    "Select" if not i else "Check",
                    ", ".join(map(str, p)) or "Intact",
                    *[f"{z:.3f}" for z in costs["regret"]],
                    *full_hits(panel, values),
                )
            )
    counts = [sum(v[k] > 0 for v in hits) for k in range(5)]
    return [
        "### Can complete responses guide layer removal?",
        "",
        "The [full response test](ACTIVATIONS.md#can-a-complete-verified-response-select-a-safer-cut) checks all 88 cuts with one block in each precision class. Every later block sees the result of earlier bypasses. Each split has 36 examples with 535 response tokens. Teacher demonstrations specify requests and grounded verdicts. A checked solver supplies calculations and answers. Self substitution and rollback require exact logit agreement.",
        "",
        "Sparse averages one minus exp(−KL) at three positions. Dense uses every position. Each averages the five skill means. Regret measures increases in negative log probability on the correct token, averaging the worst position and the mean position within each response. Its score is the largest skill mean. Lower is better. The table gives ranks among all cuts for winners, previous deployments and the follow-up comparison.",
        "",
        "| Removed | Selected by | Sparse rank | Dense rank | Regret rank | Sparse | Dense | Regret | Database /12 | Web /6 | Read /6 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"Every position receives the correct preceding tokens. A hit here requires all target tokens including stop to rank first. Of 88 candidates, {counts[0]} had any complete database hit, {counts[1]} any web hit and {sum(v[0] > 0 and v[1] > 0 for v in hits)} at least one of each. Exact logic and riddle responses occurred in {counts[3]} and {counts[4]} layouts. A different valid calculation also fails this strict test.",
        "",
        "The second split changes families and evidence wording. The first five numeric columns give the average damage under the Regret rule in nats for each skill. The final columns count complete hits.",
        "",
        "| Split | Removed | Database | Web | Read | Logic | Riddle | Database /12 | Web /6 | Read /6 | Logic /6 | Riddle /6 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *stats,
        "",
        "### How often did the preferred block depend on the other cut?",
        "",
        "The [partner comparison](ACTIVATIONS.md#does-a-candidate-block-keep-its-rank-with-other-cuts-active) holds one cut fixed and orders the candidates from the opposite precision class. Reversed counts candidate pairs for which each candidate strictly beat the other with at least one partner. The last column counts how often cutting block 11 cost more than cutting 24. Large requires both directions to clear a minimum gap in the primary score. The thresholds are 0.02 for the two bounded divergence scores and 0.25 nats for Regret. These exploratory thresholds were chosen after seeing the initial counts. The comparisons share cases and weights.",
        "",
        "| Method | Candidates | Partners | Comparisons | Reversed | Large | Distinct winners | Winning blocks | 11 worse /11 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|",
        *conditional_rows(table),
        "",
        *transfer.report(table),
        *endings(data, panels),
    ]


def crossed(panels, data):
    import rule_sequence_cross as cross

    if not cross.TEST.exists():
        return []
    samples = cross.tested()
    checked = cross.stats(panels, data, samples)
    rows = []
    for k, p in cross.PAIRS.items():
        for i, panel in enumerate(panels):
            values = samples[k][i * len(panel) : (i + 1) * len(panel)]
            for kind in seq.inputs.KINDS[:3]:
                rows.append(
                    row(
                        k,
                        ", ".join(map(str, p)),
                        "Check" if i else "Select",
                        kind,
                        *mismatches(panel, values, kind),
                    )
                )
    return [
        "### Did changing one removal change where the command failed?",
        "",
        "The [four-way comparison](ACTIVATIONS.md#can-two-equally-small-deletions-switch-which-command-survives) starts from cuts with strong database or web performance on the selection set. It crosses those two choices. Each count identifies the first token that differed from the verified response, including its stop token. Complete means the entire conditional response agreed. Each question has correct history. The changed wording and other topics enter only the check set.",
        "",
        "| File | Cuts | Split | Target | Opening | Body | Stop | Complete |",
        "|---|---|---|---|---:|---:|---:|---:|",
        *rows,
        "",
        "The following compares the physical files with the initial selection scan. All four files have the same parameter count and file size. Only the selection examples entered this activation comparison.",
        "",
        "| File | Positions | Same leader | Maximum KL error | Maximum loss error |",
        "|---|---:|---:|---:|---:|",
        *(row(k, *v) for k, v in checked.items()),
        "",
    ]


def deployed(names):
    from collections import Counter

    import rule_joint_report as report
    import rule_joint_trial as trial
    import rule_joint_year as year
    import rule_sequence_cross as cross

    layout = set(names.values())
    if cross.TEST.exists():
        layout.update(cross.PAIRS)
    keys = ["chain2", *sorted(set(files.OTHER) | layout)]
    rows, comparisons, openings, costs = [], [], [], []
    for task in ("direct", "year", "fresh"):
        if task == "year":
            teacher = year.other.categories(
                year.other.season.checked("teacher")[0]["teacher"]
            )
            original = year.other.categories(
                year.checked("repeat", read(trial.isolate.DONE)["files"])
            )
            labels = ("Both Search", "Both Read")
        else:
            teacher = report.categories(task, trial.b.teacher(task))
            original = report.categories(task, trial.original(task)[0])
            labels = (
                ("All searches", "All readings") if task == "direct" else tuple(teacher)
            )
        results = {}
        for k in keys:
            path = year.marker(k) if task == "year" else trial.marker(k, task)
            if not path.exists():
                continue
            if k == "chain2":
                ctrl = read(trial.chain.marker(2))
                if ctrl["digest"] != trial.digest(ctrl["data"]):
                    raise ValueError("Invalid repair")
                meta = ctrl["data"]["files"]
            else:
                ctrl = read(trial.study(k).DONE)
                meta = ctrl["files"]
                if ctrl["digest"] != trial.digest(meta):
                    raise ValueError("Invalid deployment manifest")
            if task == "year":
                values = year.other.categories(year.checked(k, meta))
            else:
                scores, (seconds, buffers) = trial.checked(k, task, meta)
                values = report.categories(task, scores)
                costs.append(
                    row(
                        task,
                        k,
                        f"{seconds:.2f}",
                        *(f"{buffers[key]:,.2f}" for key in ("model", "KV", "compute")),
                        f"{sum(buffers.values()):,.2f}",
                    )
                )
            results[k] = values
            if task != "fresh":
                doc = read(path)
                if doc["digest"] != trial.digest(doc["data"]):
                    raise ValueError("Inconsistent actions")
                counts = Counter(
                    x["actions"][0][0]
                    for p in ("first", "second")
                    for x in doc["data"][p]["rows"]
                )
                order = ("facts", "web", "answer", "invalid", "cutoff")
                if set(counts) - set(order) or sum(counts.values()) != (
                    240 if task == "direct" else 288
                ):
                    raise ValueError("Bad actions")
                openings.append(row(task, k, *(counts[a] for a in order)))
            for label in labels:
                rows.append(
                    row(
                        task,
                        k,
                        label,
                        *trial.b.compare(
                            teacher[label], original[label], values[label]
                        ),
                    )
                )
        for a, b in dict.fromkeys(
            [
                ("chain2", names["sparse"]),
                ("chain2", names["regret"]),
                (names["sparse"], names["regret"]),
                ("open2", "ask6-20"),
                ("ask21-24", "ask21-20"),
            ]
        ):
            if a == b or a not in results or b not in results:
                continue
            for label in labels:
                v = trial.b.compare(
                    teacher[label], results[a][label], results[b][label]
                )
                comparisons.append(row(task, a, b, label, *v[1:5], *v[-2:]))
    return [
        "### Did the selected cuts preserve full decisions?",
        "",
        "Direct covers two offline catalogs. Year requires the same case to pass under both wordings. Each action gets 24 tokens. Fresh tests unaided pairs and interactive games with 768 tokens per turn. These are development panels. Direct uses the original intact run, Year the intact rerun. Each outcome compares independent success against the evidence or answer key. Kept and missed partition the teacher’s successes. The final two columns restrict changes from the intact student to those same cases.",
        "",
        "The five earlier cuts are Open2, Span2, Joint2, Low2 and High2. Chain2 is an earlier sequential repair. All have the same deployment size as the new files. The training ranks of these five cuts are retrospective comparisons.",
        "",
        "| Panel | File | Capability | Cases | Intact | Solved | Gained | Lost | Teacher | Kept | Missed | Teacher gains | Teacher losses |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Each row below compares two files on exactly the same questions. A gain and a loss can cancel in the total.",
        "",
        "| Panel | From | To | Capability | Before | After | Gained | Lost | Teacher gains | Teacher losses |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *comparisons,
        "",
        "First actions cover all 240 initial cases or all 288 presentations across the two alternate wordings. Opening a tool does not establish that the argument or subsequent decision was correct.",
        "",
        "| Panel | File | Database | Web | Answer | Invalid | Cutoff |",
        "|---|---|---:|---:|---:|---:|---:|",
        *openings,
        "",
        "Inference time excludes model loading. Buffers are runtime allocations in MiB. The number of calls and the length of the output can vary.",
        "",
        "| Panel | File | Seconds | Model | KV | Compute | Total MiB |",
        "|---|---|---:|---:|---:|---:|---:|",
        *costs,
        "",
    ]


def report():
    if not seq.SCAN.exists():
        return []
    data = seq.checked()
    panels = seq.inputs.checked()
    lines = selection(data, panels)
    if files.TEST.exists():
        doc = files.records()
        names = doc["config"]["names"]
        lines.extend(
            [
                "The selected files are "
                + ", ".join(m + " → " + k for m, k in names.items())
                + ". Identical choices share one deployment.",
                "",
            ]
        )
        lines.extend(timing(files.tested(), doc))
        lines.extend(crossed(panels, data))
        lines.extend(deployed(names))
        lines.extend(games.report())
    return lines
