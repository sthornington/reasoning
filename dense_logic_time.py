"""Close one private work trajectory at multiple horizons and exchange its paired prefix."""

import math
import re
import sys
import time
from pathlib import Path

import dense_shield13_trial as t
from binding_portable import checksum
from skills_probe import digest
from width_study import read

h, c = t.v.h, t.c
live = h.live
ROOT = t.f.ROOT / "logic-time"
SLOTS, CONTEXT = 8, 2048
END, LIMIT = live.reserve.END, live.reserve.LIMIT
CAPS = (165, 741, 1509)
ARMS = (
    "empty",
    *(f"{cap}-{kind}" for cap in CAPS for kind in ("own", "other")),
    "replay",
)
SERVER = t.v.t.search.c.m.runtime.SERVER


def marker(k):
    t.a.sizes(k)
    return ROOT / (k + ".json")


def ordinary(k):
    return t.study.marker(k, t.m.JOINT, t.v.THINK)


def parse(q):
    people = q.prompt.split(" holds a key.")[0].removeprefix("One of ").split(", ")
    clues = re.findall(r"The holder is (not )?one of \[([A-Za-z, ]+)\]\.", q.prompt)
    groups = [(bool(neg), set(names.split(", "))) for neg, names in clues]
    if (
        len(set(people)) != 4
        or len(people) != 4
        or len(groups) != 4
        or any(not group < set(people) for _, group in groups)
        or "Exactly one of these four statements is true." not in q.prompt
    ):
        raise ValueError("Unexpected logic question")
    counts = [
        sum((person in group) != neg for neg, group in groups) for person in people
    ]
    if counts.count(1) != 1 or people[counts.index(1)] != q.answer:
        raise ValueError("Answer key mismatch")
    return people, counts, groups


def study(k):
    panel = h.dataset()
    gold = h.checked(h.TEACHER, panel)
    baseline = t.study.checked(t.study.key(k, t.m.JOINT), t.v.THINK, inputs=panel)
    qs, _, mapping = panel[0]
    qs = [q for q in qs if q.domain == "logic"]
    ids = [mapping[live.pr.DIRECT, q.prompt] for q in qs]
    if (
        len(qs) != 32
        or len(gold["logic"]) != 16
        or len(set(map(tuple, ids))) != 32
        or any(
            x[-1] != 34 or len(x) + max(CAPS) + len(END) + LIMIT >= CONTEXT for x in ids
        )
    ):
        raise ValueError("Unexpected geometry")
    for i in range(0, 32, 2):
        left, right = qs[i : i + 2]
        a, _, x = parse(left)
        b, _, y = parse(right)
        if (
            a != b
            or left.answer == right.answer
            or left.uid[:-1] != right.uid[:-1]
            or not left.uid.startswith(f"draw{i // 16}-")
            or [g for _, g in x] != [g for _, g in y]
            or sum(v != w for v, w in zip(x, y, strict=True)) != 1
        ):
            raise ValueError("Unpaired contrast")
    plan = read(ordinary(k))["plan"]
    cfg = {
        "layout": k,
        "model": plan["model"],
        "adapter": plan["adapter"],
        "student": read(ordinary(k))["checksum"],
        "teacher": read(h.marker(h.TEACHER))["checksum"],
        "baseline": len(baseline["logic"]),
        "ids": digest(ids),
        "driver": checksum(Path(__file__)),
        "caps": list(CAPS),
        "slots": SLOTS,
        "context": CONTEXT,
        "end": END,
        "limit": LIMIT,
        "runtime": checksum(SERVER),
        "codec": checksum(Path(live.pr.__file__)),
    }
    return cfg, qs, ids


def prefix(tokens):
    if 35 in tokens:
        return tokens[: tokens.index(35)], "closed"
    if tokens[-1:] == [2]:
        return tokens[:-1], "early"
    if len(tokens) != max(CAPS):
        raise ValueError("Short work")
    return tokens, "limit"


def branch(inputs, work, arm):
    if arm not in ARMS or len(inputs) != len(work) or len(inputs) % 2:
        raise ValueError("Unexpected arm")
    if arm == "replay":
        arm = "741-own"
    cap = int(arm.split("-")[0]) if arm != "empty" else 0
    swap = int(arm.endswith("-other"))
    return [p + work[i ^ swap][:cap] + END for i, p in enumerate(inputs)]


def choice(q, text):
    people = [p.casefold() for p in parse(q)[0]]
    v = text.strip().casefold()
    return people.index(v) if v in people else -1


def trial(client, qs, ids):
    engine = live.pr.Portable(client, SLOTS, "deliberating")
    direct = live.pr.Portable(client, SLOTS, "direct")
    out = {key: [] for key in ARMS}
    costs = {key: 0.0 for key in ("work", *ARMS)}
    states = []
    for offset in range(0, len(ids), SLOTS):
        inputs = ids[offset : offset + SLOTS]
        start = time.monotonic()
        raw = engine.complete(inputs, max(CAPS), cache_prompt=False)
        costs["work"] += time.monotonic() - start
        work = []
        for response in raw:
            engine.decode(response, max(CAPS))
            tokens, state = prefix(response["tokens"])
            states.append([len(tokens), state])
            work.append(tokens)
        for arm in ARMS:
            prompts = branch(inputs, work, arm)
            start = time.monotonic()
            responses = direct.complete(prompts, LIMIT, cache_prompt=False)
            costs[arm] += time.monotonic() - start
            for i, response in enumerate(responses):
                text, n, done = direct.decode(response, LIMIT)
                out[arm].append(
                    [choice(qs[offset + i], text) if done else -1, n + int(done), done]
                )
        print("Verified batch", offset + len(inputs), flush=True)
    return {"answers": out, "work": states, "seconds": costs}


def validate(data):
    answers = data["answers"]
    if (
        set(answers) != set(ARMS)
        or answers["741-own"] != answers["replay"]
        or any(len(records) != 32 for records in answers.values())
        or len(data["work"]) != 32
        or set(data["seconds"]) != {"work", *ARMS}
        or not all(0 < v < math.inf for v in data["seconds"].values())
    ):
        raise ValueError("Incomplete or nonrepeatable readouts")
    for records in answers.values():
        for pred, n, done in records:
            if (
                type(done) != bool
                or type(pred) != int
                or pred not in range(-1, 4)
                or type(n) != int
                or not 1 <= n <= LIMIT
                or (not done and pred != -1)
            ):
                raise ValueError("Invalid answer")
    for n, s in data["work"]:
        if (
            type(n) != int
            or s not in ("closed", "early", "limit")
            or not 0 <= n <= max(CAPS)
            or (s == "limit") != (n == max(CAPS))
        ):
            raise ValueError("Invalid work length")
    return data


def checked(k, file=None, setup=None):
    cfg, qs, _ = setup or study(k)
    data = c.load(file or marker(k), cfg)
    return qs, validate(data)


def run(k):
    setup = study(k)
    if marker(k).exists():
        return checked(k, setup=setup)
    cfg, qs, ids = setup
    model, adapter = t.a.p.paths(k)[0], t.adapter(k, t.m.JOINT)

    def check():
        if (
            checksum(model) != cfg["model"]
            or checksum(adapter) != cfg["adapter"]
            or checksum(SERVER) != cfg["runtime"]
        ):
            raise ValueError("Different deployment")

    check()
    ROOT.mkdir(exist_ok=True, parents=True)
    with (
        marker(k).with_suffix(".log").open("w") as log,
        live.server(
            model,
            str(SERVER),
            slots=SLOTS,
            log=log,
            context_per_slot=CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        live.pr.check_template(client)
        live.verify_adapter(client, adapter)
        data = trial(client, qs, ids)
        live.verify_adapter(client, adapter)
    check()
    c.save(marker(k), cfg, data, lambda f: checked(k, f, setup))
    print("Verified logic readouts", k, flush=True)


def job(k):
    from campaign import Work

    return Work(
        "logic-time-" + k,
        marker(k),
        (*c.d.job().command[:-2], "dense_logic_time.py", k),
        (ordinary(k),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
