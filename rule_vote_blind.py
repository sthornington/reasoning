"""Frozen balanced comparison transfer, with identical evidence across deployments."""

import random
import re
import sys

import rule_vote_conditional as c
import rule_vote_product_trial as t
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

h, fin = t.h, t.h.fin
ROOT = c.ROOT / "balanced"
SUBJECTS = ("maximum wave height", "total rainfall", "average daylight duration")
WORDS = ("at least", "below", "no less than", "lower than")
SEED = 317033
PIN = "dc3ca9da399ec3ebea5a26da5c517ce600675dce983dcd01767814c51ec8a707"
TEACHER = "teacher"


def generate():
    old = "\n".join(q[1] for q, _ in fin.cases() + h.u.cases() + h.third())
    rng = random.Random(SEED)
    names = rng.sample(
        [
            x + y
            for x in (
                "Alm",
                "Bor",
                "Cas",
                "Dim",
                "Ens",
                "Fov",
                "Gil",
                "Hav",
                "Ist",
                "Jas",
                "Kov",
                "Lin",
            )
            for y in ("crest", "by", "land", "run", "wood", "shore", "den", "path")
            if x + y not in old
        ],
        48,
    )
    ids = rng.sample(
        sorted(
            set(range(101, 999)) - {int(x) for x in re.findall(r"Card (\d{3})", old)}
        ),
        48,
    )
    months = rng.sample(
        [f"{y}-{m:02d}" for y in range(2061, 2067) for m in range(1, 13)], 48
    )
    cuts = [
        n
        for pair in zip(
            rng.sample(range(30, 97), 12), rng.sample(range(103, 149), 12), strict=True
        )
        for n in pair
    ]

    def card(j):
        return f"Station {names[j]}. Card {ids[j]}. Sampling month {months[j]}."

    out = []
    for i, cut in enumerate(cuts):
        j = i * 2
        # Balance the lookup history independently of threshold length.
        left = (i // 2) % 2
        action = "" if left else f"Action FACT {names[j]}\n"
        history = f"{card(j + 1)}\n{action}{card(j)}\nAction WEB {months[j]}\nArchive {months[j]}. "
        for subject in SUBJECTS:
            system = fin.cross.g.SYSTEM.replace(
                "maximum wave height for that month in meters",
                subject + " for that month",
            ).replace("measured height", "measured value")
            for delta in (-2, 0, 2):
                reading = f"{(cut + delta) / 10:.1f}"
                tail = f"{history}{subject.capitalize()} {reading}.\nLookups remaining: {left}. Next action?"
                for word in WORDS:
                    q = f"Check station {names[j]}'s assigned month. Was its {subject} {word} {cut / 10:.1f}?"
                    positive = word in ("at least", "no less than")
                    answer = "YES" if (delta >= 0) == positive else "NO"
                    out.append(
                        ((system, q + "\n" + tail), (answer, str(ids[j]), reading))
                    )
    return out


def cases():
    z = generate()
    if len({q for q, g in z}) != 864 or digest(z) != PIN:
        raise ValueError("Changed test")
    return z


def arms(s):
    return s.PARENT, s.ARMS[1], s.plain, s.ARMS[2], s.reset


def diagnostics(s):
    return (
        s.original.prefix + "-25-off",
        s.original.prefix + "-25-reverse",
        s.original.reset,
    )


def participants(s):
    return (*arms(s), *diagnostics(s))


def marker(k, mode="direct"):
    if not (
        (k == TEACHER and mode in fin.MODES)
        or (mode == "direct" and any(k in participants(s) for s in c.STUDIES))
    ):
        raise ValueError("Unknown participant")
    return ROOT / (k + "-" + mode + ".json")


def study(k):
    (s,) = (s for s in c.STUDIES if k in participants(s))
    return s


def files(s, k):
    if k in (s.PARENT, s.reset, s.original.reset):
        return t.w.p.files(s.width)
    source = s.original if k in s.original.ARMS else s
    return source.model(k), source.path(k)


def cfg(k, mode):
    marker(k, mode)
    base = fin.config(TEACHER if k == TEACHER else "parent", mode)
    base.pop("tokens")
    if k != TEACHER:
        s = study(k)
        if k in (s.PARENT, s.reset, s.original.reset):
            info = t.w.p.parent(s.base)
        else:
            info = (s.original if k in s.original.ARMS else s).records()["files"][k]
        base.update(model=info["model"], adapter=info["sha256"], arm=k)
    return {**base, "cases": digest(cases()), "study": "balanced"}


def metrics(replies, mode):
    hits = {
        i
        for i, (a, (_, g)) in enumerate(zip(replies, cases(), strict=True))
        if fin.grade(a, g, fin.BUDGET[mode]) == "correct"
    }
    complete = {j for j in range(72) if set(range(12 * j, 12 * j + 12)) <= hits}
    return hits, complete


def checked(k, mode="direct", file=None):
    doc = read(file or marker(k, mode))
    data = doc["data"]
    if (
        doc["config"] != cfg(k, mode)
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Invalid generation")
    if k != TEACHER:
        fin.station.validate_buffers(data["buffers"])
        s = study(k)
        if k in (s.reset, s.original.reset):
            checked(s.PARENT)
            if data["replies"] != read(marker(s.PARENT))["data"]["replies"]:
                raise ValueError("Restoration changed replies")
    return metrics(data["replies"], mode)


def save(config, data):
    k, mode = config["arm"], config["mode"]
    dest = marker(k, mode)
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": config, "data": data, "digest": digest(data)})
    hits, g = checked(k, mode, tmp)
    tmp.replace(dest)
    print("Balanced", k, mode, len(hits), len(g), flush=True)


async def teacher(engine, role, config):
    if role != TEACHER:
        raise ValueError("Wrong reference")
    for mode in fin.MODES:
        if marker(TEACHER, mode).exists():
            checked(TEACHER, mode)
        else:
            save(config[mode], fin.collect(engine, config[mode], cases()))


def run(k):
    ROOT.mkdir(exist_ok=True, parents=True)
    if k == TEACHER:
        from tool_names import run_session

        run_session(
            TEACHER,
            {m: cfg(k, m) for m in fin.MODES},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
        for m in fin.MODES:
            checked(k, m)
    else:
        config = cfg(k, "direct")
        save(config, fin.student(config, marker(k), cases(), files(study(k), k)))


def job(s, k):
    from campaign import Work

    if k not in participants(s):
        raise ValueError("Unregistered model")
    deps = [c.DONE, t.marker(s, s.ARMS[1], "independent")]
    if k != s.PARENT:
        deps.append(marker(s.PARENT))
    if k == s.reset:
        deps.extend(marker(a) for a in arms(s)[1:-1])
    if k in diagnostics(s):
        deps.append(marker(s.reset))
    if k == s.original.reset:
        deps.extend(marker(a) for a in diagnostics(s)[:-1])
    return Work(
        "vote-balanced-" + k,
        marker(k),
        (*t.d.pos.job().command[:-1], "rule_vote_blind.py", k),
        tuple(deps),
    )


def teacher_job():
    from campaign import Work

    return Work(
        "vote-balanced-teacher",
        marker(TEACHER, "deliberating"),
        (".local/research-tools/bin/python", "-u", "rule_vote_blind.py", TEACHER),
        tuple(marker(s.ARMS[1]) for s in c.STUDIES),
    )


def jobs():
    for index in (0, 1, 2, 3, 4):
        for s in (c.WIDE, c.SMALL):
            yield job(s, arms(s)[index])


def diagnostic_jobs():
    for i in range(3):
        for s in (c.WIDE, c.SMALL):
            yield job(s, diagnostics(s)[i])


def splits(hits):
    return [
        *(sum(i % 36 // 12 == j for i in hits) for j in range(3)),
        *(sum(i % 4 == j for i in hits) for j in range(4)),
        *(sum(i // 36 % 2 == j for i in hits) for j in range(2)),
    ]


def changes(prior, current, before, after):
    """Account for every changed response, including changed failures."""
    if len(prior) != 864 or len(current) != 864:
        raise ValueError("Wrong number of replies")
    changed = {i for i, (a, b) in enumerate(zip(prior, current, strict=True)) if a != b}
    if not (before ^ after) <= changed:
        raise ValueError("Score changed without a changed answer")
    switches = [
        ((prior[i][0].split() or [""])[0], (current[i][0].split() or [""])[0])
        for i in changed
    ]
    return [
        len(changed),
        len(before - changed),
        switches.count(("YES", "NO")),
        switches.count(("NO", "YES")),
        *(sum(i % 12 // 4 == j for i in after - before) for j in range(3)),
        *(sum(i % 12 // 4 == j for i in before - after) for j in range(3)),
    ]


def report():
    rows, details, switched = [], [], []
    refs = {
        mode: checked(TEACHER, mode)
        for mode in fin.MODES
        if marker(TEACHER, mode).is_file()
    }

    def add(name, hits, groups, base, ms, buf):
        better, worse, tied, p = h.u.paired(base, hits)
        missed = [len(refs[m][0] - hits) if m in refs else "—" for m in fin.MODES]
        rows.append(
            row(
                name,
                len(hits),
                len(hits - base),
                len(base - hits),
                len(groups),
                better,
                worse,
                tied,
                f"{p:.5g}",
                *missed,
                buf,
                f"{ms:.1f}",
            )
        )
        details.append(row(name, *splits(hits)))

    for m, (hits, groups) in refs.items():
        add(
            "120B " + m,
            hits,
            groups,
            hits,
            read(marker(TEACHER, m))["data"]["seconds"],
            "—",
        )
    for s in (c.WIDE, c.SMALL):
        if not marker(s.PARENT).is_file():
            continue
        base = checked(s.PARENT)[0]
        original = read(marker(s.PARENT))["data"]["replies"]
        for k in participants(s):
            if not marker(k).is_file():
                continue
            hits, groups = checked(k)
            data = read(marker(k))["data"]
            switched.append(row(k, *changes(original, data["replies"], base, hits)))
            add(
                k,
                hits,
                groups,
                base,
                data["seconds"],
                f"{sum(data['buffers'].values()):,.2f}",
            )
    if not rows:
        return []
    return [
        "### Can the edit keep every answer on new comparisons?",
        "",
        "All files and the [balanced test](ACTIVATIONS.md#can-the-final-layer-preserve-answers-on-a-balanced-comparison) were fixed before generating replies. The two-input constraint at 1.62 GB is the primary comparison. Other student rows use the unedited file of their own width as reference. The teacher rows use themselves. Better, Worse and Tied count station pairs across all three subjects. The two-sided test swaps labels within whole station pairs. Misses count teacher successes lost under each token limit when measured. MiB covers reported buffers. Times cover generation in batches.",
        "",
        "The initial comparison ends with each wait-origin replay. Off and reverse are follow-up controls added after observing the primary results. They silence and reverse the output of the original programmed channels. Each is followed in the schedule by a separate restoration for that width.",
        "",
        "| File | Complete /864 | Gained | Lost | Groups /72 | Better | Worse | Tied | p | Missed at 24 | Missed at 768 | MiB | Seconds |",
        "|---|" + "---:|" * 12,
        *rows,
        "",
        "Require the verdict, card identifier and reading. Each group contains all twelve wordings and offsets for one subject and record. Each subject has 288 questions. Each wording has 216. The last two columns distinguish thresholds with one and two digits before the decimal point, with 432 questions each.",
        "",
        "| File | Waves | Rain | Daylight | At least | Below | No less than | Lower than | One digit | Two digits |",
        "|---|" + "---:|" * 9,
        *details,
        "",
        "Changed includes every difference in reply text, length or completion flag. Identical wins counts the original successes reproduced exactly. The two switches count changed verdicts in either direction. Gains and losses split by the reading relative to the threshold.",
        "",
        "| File | Changed | Identical wins | YES to NO | NO to YES | Won below | Won equal | Won above | Lost below | Lost equal | Lost above |",
        "|---|" + "---:|" * 10,
        *switched,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
