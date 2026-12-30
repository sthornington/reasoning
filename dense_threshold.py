"""Test a numerical threshold reversal with the original evidence, tools and files."""

import asyncio
import math
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path

import dense_history_year as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

base, t, y = h.base, h.t, h.y
s, trial = y.season, y.t
e = s.e
ROOT = h.ROOT / "threshold"
READY = ROOT / "verified.json"
SHORT, LONG, WIDE = "teacher", "teacher-work", "wider"
LAYER = base.cut.CHOSEN
ARMS = (h.START, h.CHOSEN, LAYER, h.WEAK, h.CYCLE, t.RESET)
LAYOUTS = t.fit.f.CUTS
ROLES = (SHORT, LONG, WIDE, *(f"{k}-{a}" for a in ARMS for k in LAYOUTS))


def flip(q, catalog):
    measurement = Decimal(str(catalog[q["month"]]["magnitude"]))
    old = Decimal(str(q["threshold"]))
    high = measurement >= old
    whole = (measurement * 10).to_integral_value(
        rounding=ROUND_FLOOR if high else ROUND_CEILING
    )
    value = float((whole + (1 if high else -1)) / 10)
    token = str(q["threshold"])
    if q["q"].count(token) != 1 or len(str(value)) != len(token):
        raise ValueError("Ambiguous threshold")
    new = {**q, "threshold": value, "q": q["q"].replace(token, str(value))}
    if (
        s.e.target(q, catalog) == s.e.target(new, catalog)
        or e.keys(q) != e.keys(new)
        or not 0 < abs(measurement - Decimal(str(value))) <= Decimal("0.1")
    ):
        raise ValueError("Counterfactual did not reverse the verdict")
    return new


def panel(book, label):
    cases = [flip(q, book.catalog) for q in s.panel(book, label)]
    if len({q["uid"] for q in cases}) != len(cases) or len(cases) != 144:
        raise ValueError("Missing threshold tests")
    return cases


def seal():
    book = s.b.load()
    cases = [panel(book, label) for label in s.LABELS]
    for a, b in zip(*cases, strict=True):
        if a["q"] == b["q"] or {**a, "q": b["q"]} != b:
            raise ValueError("Wordings use different records")
    return {
        "source": s.seal(),
        "new": digest(cases),
        "driver": checksum(Path(__file__)),
    }


async def evaluate(engine, mode, label):
    from mcp_client import connect

    book = s.b.load()
    async with connect() as call:
        for name, month in book.MONTHS.items():
            for kind, key in (("facts", name), ("web", month)):
                if await book.evidence(call, kind, key) != e.source_text(
                    book.catalog, kind, key, book
                ):
                    raise ValueError("Changed MCP source")
        if engine is not None:
            return await e.assess(
                engine,
                call,
                mode,
                book.catalog,
                panel(book, label),
                book,
                render=s.g.h.x.render,
            )


def marker(role):
    if role not in ROLES:
        raise ValueError("Unknown deployment")
    return ROOT / (role + ".json")


def original(role):
    marker(role)
    if role in s.TEACHERS:
        return s.marker(role), None, None
    if role == WIDE:
        return (
            trial.marker(y.PARENT, y.MODE),
            trial.model(y.PARENT),
            trial.trained.path("plain"),
        )
    k, arm = role.split("-")
    if arm == LAYER:
        return base.marker(k, arm), base.source(k, arm)[0], None
    adapter = t.fit.path(k, arm) if arm in t.fit.ARMS else None
    return h.marker(k, arm), base.source(k, h.START)[0], adapter


def reference(role):
    marker(role)
    if role in s.TEACHERS:
        return s.checked(role)[0]["teacher"]
    if role == WIDE:
        trial.checked(y.PARENT, y.MODE)
    else:
        k, arm = role.split("-")
        src = base if arm == LAYER else h
        src.checked(src.key(k, arm), y.MODE)
    return s.scores(
        {l: read(original(role)[0])["data"][l] for l in s.LABELS}, s.b.load()
    )


def config(role):
    src, model, adapter = original(role)
    spec = seal()
    if spec != read(READY):
        raise ValueError("Changed threshold test")
    prior = read(src)["config"]
    if role in s.TEACHERS:
        if s.config(role) != prior:
            raise ValueError("Teacher changed")
    elif (
        prior["model"] != checksum(model)
        or prior["adapter"] != (checksum(adapter) if adapter else None)
        or prior["mode"] != "direct"
        or prior["budget"] != 24
        or prior["panel"] != y.MODE
        or prior["runtime"] != trial.search.c.m.runtime.checked()
    ):
        raise ValueError("Student or tool setup changed")
    return {"source": checksum(src), "spec": spec, "prior": prior, "role": role}


def checked(role, file=None):
    doc = read(file or marker(role))
    data = doc["data"]
    if doc["config"] != config(role) or doc["digest"] != digest(data):
        raise ValueError("Stale threshold results")
    student = role not in s.TEACHERS
    if set(data) != set(s.LABELS) | ({"buffers"} if student else set()):
        raise ValueError("Threshold results missing")
    if student:
        fields = {"model", "KV", "compute"}
        if doc["config"]["prior"]["adapter"]:
            fields.add("adapter")
        if set(data["buffers"]) != fields or not all(
            0 < z < math.inf
            for z in (
                *data["buffers"].values(),
                *(data[l]["seconds"] for l in s.LABELS),
            )
        ):
            raise ValueError("Invalid deployment measurements")
    book = s.b.load()
    result = {
        l: s.g.score(
            data[l]["rows"],
            s.TEACHERS.get(role, "direct"),
            cases=panel(book, l),
            directory=book,
            catalog=book.catalog,
        )
        for l in s.LABELS
    }
    if role.endswith("-" + t.RESET):
        start = role.split("-")[0] + "-" + h.START
        checked(start)
        if trial.replay(doc, "direct") != trial.replay(read(marker(start)), "direct"):
            raise ValueError("Reopening changed the threshold decisions")
    return result


def save(role, cfg, data):
    dest = marker(role)
    tmp = dest.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    scores = checked(role, tmp)
    tmp.replace(dest)
    print("Verified", role, {k: len(v["pairs"]) for k, v in scores.items()}, flush=True)


async def teacher(engine, role, cfg):
    data = {l: {"rows": await evaluate(engine, s.TEACHERS[role], l)} for l in s.LABELS}
    save(role, cfg, data)


def run(role):
    if role == "prepare":
        ROOT.mkdir(parents=True, exist_ok=True)
        spec = seal()
        asyncio.run(evaluate(None, "direct", "first"))
        write(READY, spec)
        return
    if marker(role).exists():
        return checked(role)
    reference(role)
    cfg = config(role)
    if role in s.TEACHERS:
        from tool_names import run_session

        return run_session(
            role,
            cfg,
            teacher,
            command=["./vllm-run", "memory_watch.py", "evidence_choice.py", "worker"],
        )
    _, model, adapter = original(role)
    live = trial.search
    slots = cfg["prior"]["batch"]
    log = marker(role).with_suffix(".log")
    data = {}
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(live.c.m.runtime.SERVER),
            slots=slots,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        e.pr.check_template(client)
        if adapter:
            live.criterion.verify_adapter(client, adapter)
        for label in s.LABELS:
            student = e.Student(client, "direct", slots)
            rows = asyncio.run(evaluate(student, "direct", label))
            data[label] = {
                "rows": rows,
                "seconds": sum(z[-1] for z in student.engine.calls),
            }
    data["buffers"] = live.criterion.t.budgets(
        log.read_text(errors="replace"), role, adapter=bool(adapter)
    )
    save(role, cfg, data)


def jobs():
    from campaign import Work

    py = (".local/research-tools/bin/python", "-u", "dense_threshold.py")
    yield Work("threshold-prepare", READY, (*py, "prepare"), (s.READY,))
    for role in ROLES:
        deps = [READY, original(role)[0]]
        if role in s.TEACHERS:
            cmd = (*py, role)
        else:
            cmd = (*base.prior.i.c.d.job().command[:-2], "dense_threshold.py", role)
            if role != WIDE:
                k, arm = role.split("-")
                if arm != h.START:
                    deps.append(marker(k + "-" + ARMS[ARMS.index(arm) - 1]))
        yield Work("threshold-" + role, marker(role), cmd, tuple(deps))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
