"""Private paired catalogs with independent lookup, reading, and 120B comparisons."""

import asyncio
import random
import secrets
import sys
import time
from collections import defaultdict
from itertools import product

import dense_decision_files as files
from binding_portable import checksum
from compact_lora_trial import budgets
from inquiry import write
from skills_probe import digest
from width_study import read

v, t, d = files.v, files.t, files.d
e = t.search.c.g.e
ROOT = v.ROOT / "blind"
SEALED = ROOT / "seal.json"
SHORT = "direct"
LONG = "deliberating"
# Registered without seeing results from the layer ranking.
ORDER = (d.ORIGINAL, d.PACKED, d.ARMS[0], *files.ORDER)
BOTH = (d.ORIGINAL, d.PACKED, d.DECISIONS[0], d.DECISIONS[3], d.RETURN)
TEACHER = "teacher"
N = 8


def private_names(rng):
    starts = "bdflmnprst"
    ends = "lnrst"
    used = set()
    while len(used) < 2 * N:
        name = "".join(
            rng.choice(chars) for chars in (starts, "aeiou", starts, "aeiou", ends)
        ).title()
        if name not in used and name not in v.data.NAMES:
            used.add(name)
            yield name


class Book:
    def __init__(self, seed, signal, decoy):
        rng = random.Random(seed)
        self.TOPICS = list(private_names(rng))
        months = rng.sample(
            [f"{y}-{m:02}" for y in (2017, 2018) for m in range(1, 13)], 2 * N
        )
        self.MONTHS = dict(zip(self.TOPICS, months, strict=True))
        numbers = rng.sample(range(111, 999), 2 * N)
        self.CARDS = [
            f"{name} exhibit. Sample month {month}. Catalog card {number}."
            for name, month, number in zip(self.TOPICS, months, numbers, strict=True)
        ]
        self.catalog = {}
        self.questions = []
        for i in range(N):
            bound = rng.choice((63, 65, 67, 71, 73, 75, 77))
            high = bound + int(i % 2 == 1)
            for idx, flag in ((i, signal), (i + N, decoy)):
                self.catalog[months[idx]] = {
                    "id": f"sim{idx:02}",
                    "magnitude": (high if flag else bound - 1) / 10,
                }
            for above, kind in product((0, 1), ("both", "read")):
                op = "at least" if above else "less than"
                name = self.TOPICS[i]
                clause = f"Using the sample month for the {name} exhibit, was that month's highest earthquake magnitude worldwide {op} {bound / 10}?"
                q = {
                    "name": name,
                    "card": str(numbers[i]),
                    "month": months[i],
                    "above": bool(above),
                    "threshold": bound / 10,
                    "need": kind,
                    "uid": f"{i}-{signal}-{decoy}-{above}-{kind}",
                    "q": clause,
                    "family": i,
                    "signal": signal,
                    "decoy": decoy,
                }
                self.questions.append(q)
        rng.shuffle(self.questions)

    def render(self, q, history, catalog, directory):
        if directory is not self or catalog is not self.catalog:
            raise ValueError("Mismatched catalog")
        i = q["family"] + N
        other = self.MONTHS[self.TOPICS[i]]
        distract = [self.CARDS[i], e.source_text(catalog, "web", other, self)]
        request = {**q, "q": "\n".join([q["q"], *distract])}
        system, user = e.prompt(request, history, catalog, self)
        return (
            system
            + " All exhibit records and observations in this exercise are simulated.",
            user,
        )

    async def evidence(self, call, kind, key):
        if call is not None:
            raise ValueError("Offline sources only")
        return e.source_text(self.catalog, kind, key, self)


def books(seed):
    return [Book(seed, a, b) for a, b in product((0, 1), repeat=2)]


def signature(seed):
    cases = []
    paired = defaultdict(list)
    for book in books(seed):
        for q in book.questions:
            history = []
            initial = book.render(q, history, book.catalog, book)
            for k in e.NEEDS[q["need"]]:
                history.append((k, e.keys(q)[k]))
            end = book.render(q, history, book.catalog, book)
            if (e.target(q, book.catalog) == "YES") != (q["signal"] == q["above"]):
                raise ValueError("Unbalanced comparisons")
            if q["need"] == "both":
                paired[q["family"], q["above"], q["decoy"]].append((initial, end))
            cases.append((q, initial, end, book.catalog, book.CARDS))
    if len({x[0]["uid"] for x in cases}) != N * 16 or len(paired) != N * 4:
        raise ValueError("Unexpected comparison count")
    for (q, a), (r, b) in paired.values():
        if (
            q != r
            or len(a[1]) != len(b[1])
            or sum(x != y for x, y in zip(a[1], b[1], strict=True)) != 1
        ):
            raise ValueError(
                "The initial query leaked a measurement or multiple digits changed"
            )
    return digest(cases)


def seal():
    doc = read(SEALED)
    if doc["input"] != signature(doc["seed"]) or doc["order"] != [
        list(ORDER),
        list(BOTH),
    ]:
        raise ValueError("Different blind evaluation")
    return doc


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not SEALED.is_file():
        seed = secrets.randbits(64)
        tmp = SEALED.with_suffix(".pending")
        write(
            tmp,
            {
                "seed": seed,
                "input": signature(seed),
                "order": [list(ORDER), list(BOTH)],
            },
        )
        tmp.replace(SEALED)
    seal()


def marker(k, mode):
    if mode not in (SHORT, LONG) or k not in (
        TEACHER,
        *(ORDER if mode == SHORT else BOTH),
        *(d.ROW_EDITS if mode == SHORT else ()),
    ):
        raise ValueError("Unregistered file or budget")
    return ROOT / (mode + "-" + k + ".json")


def config(k, mode):
    marker(k, mode)
    base = {
        "version": 1,
        "panel": seal()["input"],
        "budget": e.pr.MODES[mode],
        "key": k,
    }
    if k == TEACHER:
        return {**base, "model": e.rev.fingerprint("teacher")}
    cfg = t.config(k, "tools")
    return {
        **base,
        **{a: cfg[a] for a in ("model", "adapter", "batch", "runtime")},
        "guidance": digest(e.guidance()) if mode == LONG else None,
    }


def score(rows, mode, seed):
    passed = {"search": set(), "reading": set()}
    if len(rows) != 4:
        raise ValueError("Missing book")
    for book, group in zip(books(seed), rows, strict=True):
        for q, r in zip(book.questions, group, strict=True):
            if q["uid"] != r["uid"]:
                raise ValueError("Changed question")
            out = e.score(q, r["actions"], book.catalog, e.pr.MODES[mode], book)
            if out["minimal"]:
                passed["reading" if q["need"] == "read" else "search"].add(
                    (q["family"], q["above"], q["decoy"], q["signal"])
                )
    for kind in ("search", "reading"):
        passed[kind + " pairs"] = {
            key[:-1]
            for key in passed[kind]
            if key[-1] == 0 and (*key[:-1], 1) in passed[kind]
        }
    return passed


def checked(k, mode, file=None):
    doc = read(file or marker(k, mode))
    record = doc["data"]
    if (
        doc["config"] != config(k, mode)
        or digest(record) != doc["digest"]
        or not 0 < record["seconds"] < 1e5
    ):
        raise ValueError("Changed autonomous comparison")
    if k != TEACHER:
        costs = record["buffers"]
        if set(costs) != {"adapter", "compute", "model", "KV"} or not all(
            0 < x < 1e5 for x in costs.values()
        ):
            raise ValueError("Invalid runtime costs")
    if k in (d.RETURN, d.STAGE_RESET, d.MARGIN_RESET):
        checked(d.PACKED, mode)
        if read(marker(d.PACKED, mode))["data"]["rows"] != record["rows"]:
            raise ValueError("Autonomous replay failed")
    return score(record["rows"], mode, seal()["seed"])


async def collect(engine, mode, seed):
    output = []
    for book in books(seed):
        output.append(
            await e.assess(
                engine,
                None,
                mode,
                book.catalog,
                book.questions,
                book,
                render=book.render,
            )
        )
    return output


def save(k, mode, cfg, record):
    path = marker(k, mode)
    tmp = path.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": record, "digest": digest(record)})
    summary = checked(k, mode, tmp)
    tmp.replace(path)
    print("Verified", k, mode, {a: len(b) for a, b in summary.items()}, flush=True)


async def teacher(engine, k, configs):
    for mode, cfg in configs.items():
        if marker(k, mode).is_file():
            checked(k, mode)
            continue
        start = time.monotonic()
        rows = await collect(engine, mode, seal()["seed"])
        save(k, mode, cfg, {"rows": rows, "seconds": time.monotonic() - start})


def run(k, mode=SHORT):
    if k == TEACHER:
        from tool_names import run_session

        run_session(
            k,
            {s: config(k, s) for s in (SHORT, LONG)},
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
        return
    cfg = config(k, mode)
    path = t.model(k)
    edit = t.trained.path("plain")
    log = marker(k, mode).with_suffix(".log")
    if checksum(path) != cfg["model"] or checksum(edit) != cfg["adapter"]:
        raise ValueError("Different deployment")
    with (
        log.open("w") as stream,
        e.server(
            path,
            str(t.search.c.m.runtime.SERVER),
            slots=cfg["batch"],
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=edit,
        ) as client,
    ):
        e.pr.check_template(client)
        t.search.criterion.verify_adapter(client, edit)
        engine = e.Student(client, mode, cfg["batch"])
        start = time.monotonic()
        rows = asyncio.run(collect(engine, mode, seal()["seed"]))
        seconds = time.monotonic() - start
    if checksum(path) != cfg["model"] or checksum(edit) != cfg["adapter"]:
        raise ValueError("Deployment changed during run")
    save(
        k,
        mode,
        cfg,
        {
            "rows": rows,
            "seconds": seconds,
            "buffers": budgets(log.read_text(errors="replace"), k, adapter=True),
        },
    )


def jobs(long=False):
    from campaign import Work

    py = (".local/research-tools/bin/python", "-u", "dense_blind.py")
    if not long:
        yield Work("decisions-seal", SEALED, (*py, "prepare"))
        yield Work(
            "decisions-teacher",
            marker(TEACHER, LONG),
            (*py, TEACHER),
            (SEALED, files.REPLAY),
        )
    mode, order = (LONG, BOTH) if long else (SHORT, ORDER)
    for i, k in enumerate(order):
        deps = [files.REPLAY, SEALED, t.trained.DONE, marker(TEACHER, mode)]
        if mode == LONG:
            deps.append(marker(d.RETURN, SHORT))
        if i:
            deps.append(marker(order[i - 1], mode))
        yield Work(
            "decisions-blind-" + mode + "-" + k,
            marker(k, mode),
            (*d.job().command[:-2], "dense_blind.py", k, mode),
            tuple(deps),
        )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(*sys.argv[1:])
