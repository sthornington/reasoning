"""Freely decode answers to a sealed panel, with direct and budget-matched runs."""

import math
import sys
from pathlib import Path
from time import monotonic

import dense_switch as s
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, j, t = s.c, s.j, s.t
e = t.e
reserve = s.clock.g.live.reserve
SCRIPT = Path(__file__)
ROOT = s.ROOT / "student"
SHORT, LONG = "direct", "reserve"
MODES = (SHORT, LONG)
SLOTS = 12
ORDER = t.ORDER
EXTENDED = (t.WIDE, c.BASE, "transfer", "self", c.RESET)


def marker(m, mode=SHORT):
    if mode not in MODES or m not in (ORDER if mode == SHORT else EXTENDED):
        raise ValueError("Unknown answer form")
    return ROOT / (mode + "-" + m + ".json")


def setup(m, mode):
    w, ref, pair = t.deployment(m)
    cfg = {
        **ref,
        "file": marker(m, mode).stem,
        "seal": read(s.SEAL)["digest"],
        "driver": checksum(SCRIPT),
        "runtime": checksum(Path(t.t.search.c.m.runtime.SERVER)),
        "controller": checksum(Path(reserve.__file__)),
        "transport": checksum(Path(e.pr.__file__)),
        "batch": SLOTS,
        "limit": reserve.LIMIT if mode == SHORT else reserve.BUDGET,
        "prefix": [34, 35, 6566, 1058],
        "export": read(c.READY)["digest"],
    }
    return cfg, w, pair


def inputs():
    doc = checked(t.WIDE, SHORT)
    return doc["ids"]


def validate(qs, rows, budget):
    for q, (uid, text, n, done, state) in zip(qs, rows, strict=True):
        if (
            q.uid != uid
            or type(n) != int
            or not 0 < n <= budget
            or type(done) != bool
            or not isinstance(text, str)
            or (not done and text)
        ):
            raise ValueError("Invalid answer")
        if state not in (("direct",) if budget == 24 else s.clock.STATES):
            raise ValueError("Unknown termination")
    return rows


def checked(m, mode=SHORT, file=None):
    cfg = setup(m, mode)[0]
    doc = j.c.load(file or marker(m, mode), cfg)
    study = s.study()
    if (
        not math.isfinite(doc["seconds"])
        or not 0 < doc["seconds"] < 7200
        or not 0 < sum(doc["buffers"].values()) < 1e6
    ):
        raise ValueError("Missing run cost")
    if (m, mode) == (t.WIDE, SHORT):
        ids = doc["ids"]
        for split, qs in study.items():
            if len(qs) != len(ids[split]) or any(
                v[:2] != [1, 17]
                or v[-4:] != cfg["prefix"]
                or len(v) > 512
                or not all(type(k) == int and 0 <= k < 131072 for k in v)
                for v in ids[split]
            ):
                raise ValueError("Unexpected template")
    if doc["tokens"] != digest(
        doc["ids"] if "ids" in doc else read(marker(t.WIDE))["data"]["ids"]
    ):
        raise ValueError("Prompt IDs changed")
    validate(study[s.TEST], doc["rows"], cfg["limit"])
    if m == c.RESET and checked(c.BASE, mode)["rows"] != doc["rows"]:
        raise ValueError("Changed decisions after reload")
    return doc


def decode(client, ids, qs, mode):
    direct = e.pr.Portable(client, SLOTS, "direct")
    thinking = e.pr.Portable(client, SLOTS, "deliberating")
    out = []
    for i in range(0, len(qs), SLOTS):
        batch = ids[i : i + SLOTS]
        if mode == LONG:
            replies = reserve.generate(thinking, direct, [v[:-3] for v in batch])
            rows = [
                [r.text.strip() if r.done else "", r.tokens, r.done, r.state]
                for r in replies
            ]
        else:
            results = direct.complete(batch, reserve.LIMIT)
            rows = [
                [text, n + int(done), done, SHORT]
                for text, n, done in [direct.decode(z, reserve.LIMIT) for z in results]
            ]
        out.extend([[q.uid, *r] for q, r in zip(qs[i : i + SLOTS], rows, strict=True)])
        if len(out) % 96 == 0:
            print("Answered", mode, len(out), flush=True)
    return out


def run(m, mode):
    dest = marker(m, mode)
    if dest.is_file():
        return checked(m, mode)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, w, paths = setup(m, mode)
    panel = s.study()
    t.a.verify(cfg, paths)
    model, adapter = paths
    log = dest.with_suffix(".log")
    record = (m, mode) == (t.WIDE, SHORT)
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(t.t.search.c.m.runtime.SERVER),
            slots=SLOTS,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        e.pr.check_template(client)
        t.t.search.criterion.verify_adapter(client, adapter)
        ids = (
            {
                k: [client.tokens(s.SYSTEM, q.prompt) for q in qs]
                for k, qs in panel.items()
            }
            if record
            else inputs()
        )
        for k in panel:
            if any(
                client.tokens(s.SYSTEM, panel[k][i].prompt) != ids[k][i]
                for i in range(0, len(panel[k]), 47)
            ):
                raise ValueError("Changed tokenization")
        start = monotonic()
        rows = decode(client, ids[s.TEST], panel[s.TEST], mode)
        sec = monotonic() - start
        t.t.search.criterion.verify_adapter(client, adapter)
    t.a.verify(cfg, paths)
    doc = {
        "seconds": sec,
        "rows": rows,
        "tokens": digest(ids),
        "buffers": t.t.search.criterion.t.budgets(
            log.read_text(errors="replace"), w, adapter=True
        ),
    }
    if record:
        doc["ids"] = ids
    j.c.save(dest, cfg, doc, lambda file: checked(m, mode, file))
    print("Verified form decisions", m, mode, len(rows), round(sec, 2), flush=True)


def jobs(mode):
    from campaign import Work

    labels = ORDER if mode == SHORT else EXTENDED
    for m in labels:
        deps = [s.SEAL, c.READY, t.marker(c.RESET, t.TOOLS)]
        if mode == LONG:
            deps.append(marker(c.RESET))
        if m != t.WIDE:
            deps.append(marker(t.WIDE, mode))
        if m == c.RESET:
            deps.extend(marker(k, mode) for k in labels[:-1])
        yield Work(
            "forms-" + marker(m, mode).stem,
            marker(m, mode),
            (*j.c.d.job().command[:-2], SCRIPT.name, m, mode),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
