"""Out-of-year evidence transfer with independent MCP lookups and fixed edits."""

import asyncio
import secrets
from functools import partial

import season_book as b
import verb_switch as s
from inquiry import write
from skills_probe import digest
from width_study import read

g = s.c.g
e = g.e
LABELS = {"first": "Familiar", "second": "Reworded"}
READY = b.ROOT / "verified.json"
TEACHERS = {"teacher": "direct", "teacher-work": "deliberating"}


def panel(book, label):
    if label not in LABELS:
        raise ValueError("Unknown wording")
    rows = g.panel(book, book.thresholds)
    for q in rows:
        if label == "second":
            op = "at least" if q["above"] else "below"
            q["q"] = (
                f"For {q['name']}, use the month on its card. Was the global maximum "
                f"earthquake magnitude {op} {q['threshold']} during that month?"
            )
    return rows


def inputs(book):
    prior = [read(g.h.x.h.SNAPSHOT), read(e.SNAPSHOT)]
    books = (g.book, g.h.x.h.cards, g.t.task.book, g.t.task.p.lookup.book)
    names = set(g.h.FRESH) | set(e.task.TOPICS) | set(g.t.task.r.WORDS)
    if (
        names.intersection(book.TOPICS)
        or any(
            set(book.TOPICS).intersection(old.TOPICS)
            or set(book.NUMBERS.values()).intersection(old.NUMBERS.values())
            for old in books
        )
        or any(
            set(book.catalog).intersection(old)
            or {v["id"] for v in book.catalog.values()}.intersection(
                v["id"] for v in old.values()
            )
            for old in prior
        )
    ):
        raise ValueError("Overlapping records")
    prompts = []
    for label in LABELS:
        cases = panel(book, label)
        if len({q["uid"] for q in cases}) != 144:
            raise ValueError("Missing cases")
        for q in cases:
            needed = e.NEEDS[q["need"]]
            if (
                ("facts" in needed) == (q["name"] in q["others"])
                or ("web" in needed) == (q["month"] == q["observation"])
                or len(set(q["others"])) != 2
                or (
                    q["observation"]
                    and "web" in needed
                    and e.target(q, book.catalog)
                    == e.target({**q, "month": q["observation"]}, book.catalog)
                )
            ):
                raise ValueError("Incorrect contrast")
            history = []
            for kind in (*needed, None):
                prompts.append(g.h.x.render(q, history, book.catalog, book))
                if kind:
                    history.append((kind, e.keys(q)[kind]))
    if len(set(prompts)) != len(prompts):
        raise ValueError("Repeated prompt")
    return digest(
        (book.catalog, book.CARDS, prompts, e.NEEDS, [panel(book, k) for k in LABELS])
    )


async def prepare():
    from mcp_client import connect

    if not b.SOURCE.exists():
        async with connect() as call:
            obs = {m: await call("peak_event", month=m) for m in b.DATES}
        source = {"observations": obs, "seed": secrets.randbits(64)}
        book = b.Book(source)
        write(b.SOURCE, {"source": source, "cards": book.CARDS, "seal": inputs(book)})
    print("Sealed", seal())
    await evaluate(None, "direct", label="first")
    write(READY, {"seal": seal()})


def seal():
    value = inputs(b.load())
    if value != read(b.SOURCE)["seal"]:
        raise ValueError("Changed challenge or sources")
    return value


async def evaluate(engine, mode, *, label):
    from mcp_client import connect

    book = b.load()
    async with connect() as call:
        for name, month in book.MONTHS.items():
            for kind, key in (("facts", name), ("web", month)):
                if await book.evidence(call, kind, key) != e.source_text(
                    book.catalog, kind, key, book
                ):
                    raise ValueError("Changed evidence")
        if engine is not None:
            return await e.assess(
                engine,
                call,
                mode,
                book.catalog,
                panel(book, label),
                book,
                render=g.h.x.render,
            )


def marker(role):
    if role not in TEACHERS:
        width, method = role.split("-")
        s.marker(int(width), method)
    return b.ROOT / (role + ".json")


def config(role):
    marker(role)
    signature = seal()
    if read(READY) != {"seal": signature}:
        raise ValueError("Unverified sources")
    if role in TEACHERS:
        model = {"model": e.rev.fingerprint("teacher")}
    else:
        width, method = role.split("-")
        model = s.config(int(width), method)
    limit = g.t.MODE[TEACHERS.get(role, "direct")]
    return {"seal": signature, "model": model, "limit": limit, "version": 1}


def scores(doc, book, mode="direct"):
    if set(doc) != set(LABELS):
        raise ValueError("Missing wording")
    return {
        label: g.score(
            doc[label]["rows"],
            mode,
            cases=panel(book, label),
            directory=book,
            catalog=book.catalog,
        )
        for label in LABELS
    }


def validate(role, data):
    book = b.load()
    if role in TEACHERS:
        return {"teacher": scores(data, book, TEACHERS[role])}
    if (
        not 10080 <= data["state"] <= 10400
        or set(data["trials"]) != set(s.MODES)
        or not 0 < sum(data["buffers"].values()) < 1e6
        or any(
            not 0 <= p["switch"] <= p["seconds"] < 1e5
            for d in data["trials"].values()
            for p in d.values()
        )
    ):
        raise ValueError("Invalid run")
    results = {mode: scores(d, book) for mode, d in data["trials"].items()}

    def opening(mode, label):
        return [r["actions"][0] for r in data["trials"][mode][label]["rows"]]

    for a, c in (("00", "01"), ("10", "11")):
        for k in LABELS:
            if opening(a, k) != opening(c, k):
                raise ValueError("Different first reply")
    return results


def checked(role):
    doc = read(marker(role))
    if config(role) != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed model or results")
    return validate(role, doc["data"]), doc["data"]


def save(role, cfg, data):
    result = validate(role, data)
    if config(role) != cfg:
        raise ValueError("Run changed")
    write(marker(role), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(role)[0] != result:
        raise ValueError("Replay mismatch")
    for mode, labels in result.items():
        for label, score in labels.items():
            print(role, mode, label, {k: len(v) for k, v in score.items()}, flush=True)


async def teacher(engine, role, cfg):
    data = {
        k: {"rows": await evaluate(engine, TEACHERS[role], label=k)} for k in LABELS
    }
    save(role, cfg, data)


def run(role):
    if role == "prepare":
        return asyncio.run(prepare())
    cfg = config(role)
    if role in TEACHERS:
        from tool_names import run_session

        run_session(
            role,
            cfg,
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    else:
        panels = tuple((k, partial(evaluate, label=k)) for k in LABELS)
        data = s.execute(cfg["model"], marker(role), panels)
        save(role, cfg, data)


def job(role):
    from campaign import Work

    py = (".local/research-tools/bin/python", "-u")
    if role == "prepare" or role in TEACHERS:
        return Work(
            "season-" + role,
            READY if role == "prepare" else marker(role),
            (*py, "season_trial.py", role),
            (g.h.x.h.SNAPSHOT, e.SNAPSHOT) if role == "prepare" else (READY,),
        )
    width, method = role.split("-")
    return Work(
        "season-" + role,
        marker(role),
        ("flock", ".local/gpu.lock", *py, "memory_watch.py", "season_trial.py", role),
        (READY, s.marker(int(width), method)),
    )


if __name__ == "__main__":
    import sys

    run(sys.argv[1])
