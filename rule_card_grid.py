"""Cross card identity with the question on teacher-verified training topics."""

import sys
from itertools import combinations

import rule_card_write as w
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

trace = w.trace
BASE = w.BASE
ROOT = w.ROOT / "grid"
DONE = ROOT / "capture.json"
FEATURES = ROOT / "features.bin"
N = 480


def folder(arm):
    if arm not in (BASE, "repeat"):
        raise ValueError("Unknown grid deployment")
    return ROOT if arm == BASE else ROOT / "intact"


def capture(arm):
    return folder(arm) / "capture.json"


def features(arm):
    return folder(arm) / "features.bin"


def job(arm=BASE):
    from campaign import Work

    return Work(
        "rule-card-grid" + ("-intact" if arm == "repeat" else ""),
        capture(arm),
        (*trace.job(arm).command[:-2], "rule_card_grid.py", arm),
        (trace.marker(arm), w.LATE_DONE),
    )


def design():
    for a, b in combinations(range(6), 2):
        for goal in (0, 1):
            for style in (0, 2):
                for slot, seen in enumerate((a, b)):
                    other = b if seen == a else a
                    rest = [i for i in range(6) if i != seen]
                    fixed = rest[(rest.index(other) + 1) % len(rest)]
                    for ask, shown in ((a, a), (a, b), (b, a), (b, b)):
                        yield ask, shown, goal, style, slot, seen, fixed


def cases():
    import card_order_fit as cards

    lessons = cards.lessons()[:12]
    catalog = read(cards.e.SNAPSHOT)
    names = [q["name"] for q, *_ in lessons[::2]]
    months = [q["month"] for q, *_ in lessons[::2]]
    if len(set(names)) != 6 or len(set(months)) != 6:
        raise ValueError("Incomplete lessons")
    prompts = []
    for ask, shown, goal, style, slot, seen, fixed in design():
        q, _, _, commands = lessons[2 * ask + goal]
        if (
            q["name"] != names[ask]
            or q["month"] != months[ask]
            or q["above"] != (goal == 0)
            or commands[0] != "FACT " + names[ask]
            or commands[1] != "WEB " + months[ask]
        ):
            raise ValueError("Unverified trajectory")
        display = [names[fixed]]
        display.insert(slot, names[shown])
        if (q["name"] in display) != (ask == shown) or len(set(display)) != 2:
            raise ValueError("Card collision")
        lines = [trace.b.verb_style.styles(q)[style]]
        lines.extend(cards.e.source_text(catalog, "facts", name) for name in display)
        lines.append(cards.e.source_text(catalog, "web", months[seen]))
        prompts.append(
            tuple(
                cards.e.prompt(
                    {**q, "q": "\n".join(lines), "need": "both"}, [], catalog
                )
            )
        )
    if (
        len(prompts) != N
        or len(set(prompts)) != N
        or set(prompts) & set(trace.cases()[96:])
    ):
        raise ValueError("Duplicate or shared prompts")
    return prompts


def config(arm=BASE):
    src = read(trace.marker(arm))
    return {
        "version": 1,
        "model": src["config"]["model"],
        "binary": src["data"]["binary"],
        "program": digest(trace.sources()),
        "libraries": trace.b.config()["libs"],
        "prompts": digest(cases()),
        "design": digest(list(design())),
    }


def checked(verify=False, arm=BASE):
    rec = read(capture(arm))
    data = rec["data"]
    cfg = config(arm)
    if (
        rec["config"] != cfg
        or digest(data) != rec["digest"]
        or data["binary"] != cfg["binary"]
        or len(data["top"]) != N
        or len(data["lengths"]) != N
        or not all(6 <= n <= 512 for n in data["lengths"])
        or not all(0 <= k < 131072 for k in data["top"])
        or features(arm).stat().st_size != N * (26 - trace.ARMS[arm]) * trace.STRIDE * 4
        or (verify and checksum(features(arm)) != data["trace"])
    ):
        raise ValueError("Changed training collection")
    return data


def run(arm=BASE):
    folder(arm).mkdir(parents=True, exist_ok=True)
    cfg = config(arm)
    file = trace.t.study(arm).path(arm)
    trace.checked(arm)
    if checksum(file) != cfg["model"]:
        raise ValueError("Wrong model")
    raw, data = trace.collect(arm, cases(), output=folder(arm))
    if (
        cfg != config(arm)
        or checksum(file) != cfg["model"]
        or data["binary"] != cfg["binary"]
    ):
        raise ValueError("Deployment changed")
    raw.replace(features(arm))
    write(capture(arm), {"config": cfg, "data": data, "digest": digest(data)})
    checked(True, arm)
    print("Verified", N, "training prompts")


if __name__ == "__main__":
    run(*sys.argv[1:])
