"""Publish only counts and paired contrasts from the controlled button study."""

from statistics import mean

from followups import row
from infer import path_for
from skills_probe import LAB
from switch_edit import meta, spec
from switch_study import ARMS, MODES, ROOT, check, edited, panel, path, protocol, source
from width_study import SEEDS, read


def outcomes(rows, split):
    qs = panel(split)
    right = {
        i
        for i, (r, q) in enumerate(zip(rows, qs, strict=True))
        if r["done"] and r["answer"] == q.gold
    }
    counts = [
        sum(qs[i].gold == getattr(qs[i], k) for i in right)
        for k in ("observed", "anchor")
    ]
    solved = {i // 6 for i in range(0, len(qs), 6) if set(range(i, i + 6)) <= right}
    return [
        len(right),
        counts[0],
        len(right) - sum(counts),
        counts[1],
        len(solved),
        sum(not r["done"] for r in rows),
    ], solved


def results():
    from switch_sequence import results as replay

    out = [
        "## Can the student infer the untested button?",
        "",
        "After two successful tests there is only one possible mapping. Here we supply the two observations and request a single button. Each of 24 layouts has six questions. Change the lamp lit by one tested button and change which lamp is requested. Four questions require tracking both changes. Two ask about the unchanged lamp. A complete layout requires six correct letters. The three types each have 48 questions. This reading test isolates one part of the interactive game.",
        "",
        "The 2.45B student receives a fixed set of 32 attention head gains across eight blocks. On 24 training layouts we measure how the preference between the two possible letters changes with both observation and request. Absolute sensitivity picks the heads before we use any teacher answers. We fit a change toward the 120B teacher’s observed choices, penalizing movement on the fixed lamp. We compare direct and deliberating answers, answer keys, and the same deliberating answers on random or weak heads in the same blocks. The letters we compare come from the task generator. The student must generate its answer freely.",
        "",
        "Separate layouts test temporary activation changes and saved weight changes. A third set changes the wording for the one-letter test. The broader comparison above uses actual play and scores other reasoning tasks separately. [Tool checks](reports/policy.md#transfer-to-public-research-tools) use the same frozen evidence.",
        "",
    ]
    table = []
    reference = {}
    fp = path_for("teacher").name
    for split in ("fit", "test"):
        for m in MODES:
            f = path("teacher", split, m)
            if not f.is_file():
                continue
            scores, won = outcomes(check(read(f), fp, split, m), split)
            table.append(row(split, "120B " + m, *scores, "–", "–"))
            if split == "test":
                reference[m] = won
    changes = []
    for seed in SEEDS:
        file = ROOT / str(seed) / "scan.json"
        if file.is_file():
            scan = read(file)
            if scan["meta"] != meta(seed):
                raise ValueError("Stale button scan")
            for arm, d in scan["tests"].items():
                shifts = [f"{mean(c):+.3f}" for c in zip(*d["shift"], strict=True)]
                changes.append(row(seed, ARMS[arm], "Activation", *shifts))
        for arm in (None, *ARMS):
            name = edited(seed, arm) if arm else source(seed)
            done = ROOT / name / "complete.json"
            if not done.is_file():
                continue
            ident = read(LAB / name / "export.json")["digest"]
            if read(done) != {"model": ident, "test": protocol("test")}:
                raise ValueError("Changed switch results")
            if arm:
                v = read(LAB / name / "validation.json")
                if (
                    not file.is_file()
                    or v["model"] != ident
                    or read(LAB / name / "buttons.json") != spec(seed, arm)
                ):
                    raise ValueError("Changed switch edit")
                shifts = [
                    [y - x for x, y in zip(a, b, strict=True)]
                    for a, b in zip(scan["base"], v["observed"], strict=True)
                ]
                changes.append(
                    row(
                        seed,
                        ARMS[arm],
                        "Weights",
                        *(f"{mean(c):+.3f}" for c in zip(*shifts, strict=True)),
                    )
                )
            r = check(read(path(name, "test", "direct")), ident, "test", "direct")
            scores, won = outcomes(r, "test")
            lost = [len(reference[m] - won) if m in reference else "–" for m in MODES]
            table.append(
                row("test", f"{ARMS.get(arm, 'Unchanged')} · {seed}", *scores, *lost)
            )
    if table:
        out.extend(
            [
                "All students answer directly with up to 24 tokens. Lost counts complete test layouts solved by the teacher and missed by that student. Only the direct comparison shares the teacher’s response limit. The deliberating teacher has up to 768 tokens.",
                "",
                "| Split | Model | Correct /144 | Observed | Inferred | Fixed | All /24 | Cut | Lost direct | Lost long |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
                *table,
                "",
            ]
        )
    else:
        out.extend(["Measurements are pending.", ""])
    if changes:
        out.extend(
            [
                "On the separate replication layouts, interaction measures the mean change in logit margin toward the required answer across the four combinations. Fixed measures the change in preference for the stable button over the other tested button. Weight rows require independent reload and exact reproduction of the measured margins.",
                "",
                "| Seed | Supervision or control | Intervention | Interaction | Fixed |",
                "|---|---|---|---:|---:|",
                *changes,
                "",
            ]
        )
    return out + replay()
