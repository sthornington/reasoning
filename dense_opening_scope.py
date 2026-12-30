"""Check opening transfer on the actual broader prompts after observing the losses."""

import math
import tempfile
from array import array
from pathlib import Path

import dense_parent_slot as u
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

h, m, s = u.h, u.m, u.s
DONE = u.ROOT / "scope.json"
SELF, DUAL, ROTATED, COPIED, PROJECTED, REMOVED = FILES = (
    "self",
    "dual",
    "self-edited",
    "dual-edited",
    "dual-projected",
    "dual-removed",
)
TITLE = "### Did the opening actually change on the broader logic prompts?"


def files():
    return {
        SELF: h.z.adapter(h.z.SELF),
        DUAL: u.adapter(u.PARENT),
        ROTATED: m.path(m.NEW),
        COPIED: u.adapter(m.NEW),
        PROJECTED: u.adapter(m.OLD),
        REMOVED: u.adapter(m.DROP),
    }


def examples():
    (qs, _, mapping), _, _ = h.f.dataset()
    ids = [mapping[(h.f.live.DIRECT, q.prompt)] for q in qs]
    if (
        len(ids) != 224
        or len(set(map(tuple, ids))) != 224
        or any(x[-1] != 34 or len(x) > 512 for x in ids)
    ):
        raise ValueError("Unexpected prompts")
    return qs, ids


def setup():
    paths = files()
    sources = [m.path(m.NEW), u.adapter(m.NEW)]
    if [checksum(x) for x in sources] != [
        m.planned()["files"][m.NEW]["adapter"],
        u.planned()["files"][m.NEW],
    ]:
        raise ValueError("Changed comparison")
    return {
        "driver": checksum(Path(__file__)),
        "program": s.built(),
        "model": s.files(s.WIDE)[1]["model"],
        "files": {k: checksum(x) for k, x in paths.items()},
        "prompts": digest(examples()),
        "motivation": [
            read(p)["digest"]
            for p in (u.marker(m.NEW, u.PANEL), u.prior.path(m.NEW, u.PANEL))
        ],
        "selection": read(u.w.m.DONE)["digest"],
    }


def score(questions, choices, token):
    if set(choices) != set(FILES) or any(
        len(x) != len(questions) for x in choices.values()
    ):
        raise ValueError("Incomplete comparison")
    groups = {}
    for i, q in enumerate(questions):
        groups.setdefault(q.domain, {}).setdefault(q.uid.rsplit("-", 1)[0], []).append(
            i
        )
    if len(groups) != 7 or any(
        len(group) != 16 or any(len(v) != 2 for v in group.values())
        for group in groups.values()
    ):
        raise ValueError("Unmatched pairs")
    out = {}
    for skill, parts in groups.items():
        indices = [i for ps in parts.values() for i in ps]
        out[skill] = {}
        for name, ref in (
            (ROTATED, SELF),
            (COPIED, DUAL),
            (PROJECTED, DUAL),
            (REMOVED, DUAL),
        ):
            before = choices[ref]
            actual = choices[name]
            out[skill][name] = [
                sum(before[i] == token for i in indices),
                sum(actual[i] == token for i in indices),
                sum(actual[i] != before[i] for i in indices),
                sum(all(actual[i] == token for i in ps) for ps in parts.values()),
                sum(actual[i] == choices[ROTATED][i] for i in indices),
            ]
    return out


def observe(model, adapter, ids, token, temp):
    dest = Path(temp) / "scores.bin"
    s.call(
        (model, adapter),
        ("measure", "-", dest),
        ids + ids[:32],
        dest.with_suffix(".log"),
    )
    width = u.w.m.VOCAB
    if dest.stat().st_size != 256 * width * 4:
        raise ValueError("Incomplete output")
    picked = []
    with dest.open("rb") as src:
        for _ in range(256):
            values = array("f")
            values.fromfile(src, width)
            best = max(values)
            if not (math.isfinite(best) and math.isfinite(values[token])):
                raise ValueError("Invalid score")
            picked.append(values.index(best))
    dest.unlink()
    if picked[:32] != picked[224:]:
        raise ValueError("Unstable replay")
    return picked[:224]


def checked(file=DONE):
    data = h.f.c.load(file, setup())
    if set(data) != {q.domain for q in examples()[0]}:
        raise ValueError("Incomplete groups")
    for table in data.values():
        if set(table) != set(FILES[2:]) or len({table[k][0] for k in FILES[3:]}) != 1:
            raise ValueError("Missing file or different original")
        for name, (a, b, n, pairs, shared) in table.items():
            if not all(
                type(v) is int and 0 <= v <= 32 for v in (a, b, n, pairs, shared)
            ) or not (
                abs(a - b) <= n <= min(32, 64 - a - b)
                and max(0, b - 16) <= pairs <= b // 2
                and (name != ROTATED or shared == 32)
            ):
                raise ValueError("Bad choice count")
    return data


def run():
    if DONE.exists():
        return checked()
    cfg = setup()
    model, _ = s.verify(s.WIDE)
    qs, ids = examples()
    token = u.w.m.checked()["tokens"][1]
    with tempfile.TemporaryDirectory(dir=u.ROOT) as temp:
        selected = {}
        for name in (*FILES, SELF, DUAL):
            output = observe(model, files()[name], ids, token, temp)
            if name in selected and selected[name] != output:
                raise ValueError("Original changed after reopening")
            selected[name] = output
            print("Verified", name, flush=True)
    h.f.c.save(DONE, cfg, score(qs, selected, token), checked)


def report():
    if not DONE.exists():
        return []
    data = checked()
    return [
        TITLE,
        "",
        "After seeing the lost logic pairs we [tested the opening again](ACTIVATIONS.md#did-the-broader-tasks-use-the-edited-opening) on the actual broader prompts. Each request is evaluated separately in the native decoder. This measures the first decision and does not rerun the games or recompute the earlier task scores. The Both column requires the target on both members. Agreement counts choices identical to edited Self, including any other token.",
        "",
        "| Task | File | Target before /32 | Target after /32 | Changed /32 | Both /16 | Agreement /32 |",
        "|---|---|---:|---:|---:|---:|---:|",
        *[
            row(k, name, *counts)
            for k, table in data.items()
            for name, counts in table.items()
        ],
        "",
    ]


def job():
    from campaign import Work

    return Work(
        "opening-scope",
        DONE,
        (*h.f.c.d.job().command[:-2], "dense_opening_scope.py"),
        (u.marker(m.NEW, u.PANEL), u.prior.path(m.NEW, u.PANEL), s.READY, u.FIRST),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
