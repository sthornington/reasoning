"""Frozen balanced comparison transfer, with identical evidence across deployments."""

import random
import re
import sys

import rule_vote_conditional as c
import rule_vote_product_trial as t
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


def marker(k, mode="direct"):
    if not (
        (k == TEACHER and mode in fin.MODES)
        or (mode == "direct" and any(k in arms(s) for s in c.STUDIES))
    ):
        raise ValueError("Unknown participant")
    return ROOT / (k + "-" + mode + ".json")


def study(k):
    (s,) = (s for s in c.STUDIES if k in arms(s))
    return s


def files(s, k):
    if k in (s.PARENT, s.reset):
        return t.w.p.files(s.width)
    source = s.original if k == s.plain else s
    return source.model(k), source.path(k)


def cfg(k, mode):
    marker(k, mode)
    base = fin.config(TEACHER if k == TEACHER else "parent", mode)
    base.pop("tokens")
    if k != TEACHER:
        s = study(k)
        if k in (s.PARENT, s.reset):
            info = t.w.p.parent(s.base)
        else:
            info = (s.original if k == s.plain else s).records()["files"][k]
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
        if k == s.reset:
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

    if k not in arms(s):
        raise ValueError("Unregistered model")
    deps = [c.DONE, t.marker(s, s.ARMS[1], "independent")]
    if k != s.PARENT:
        deps.append(marker(s.PARENT))
    if k == s.reset:
        deps.extend(marker(a) for a in arms(s)[1:-1])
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


if __name__ == "__main__":
    run(sys.argv[1])
