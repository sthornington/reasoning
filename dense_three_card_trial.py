"""Test whole commands on new card numbers, with and without a given decision."""

import sys
from functools import cache
from pathlib import Path

import dense_three_card_edit as edit
import dense_three_format_trial as prior
import dense_three_route_trial as route
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, b, t, j = edit.p, route.b, route.t, route.j
SCRIPT = Path(__file__)
COUNT = route.COUNT + 192


def shifted(card, step):
    out = []
    if len(card) != 3 or not 1 <= step <= 3:
        raise ValueError("Wrong card intervention")
    for i, token in enumerate(card):
        lo = p.DIGIT + int(i == 0)
        if not lo <= token < p.DIGIT + 10:
            raise ValueError("Invalid card ID")
        out.append(lo + (token - lo + step) % (p.DIGIT + 10 - lo))
    return out


@cache
def cases():
    history = p.tr.probe.states.checked()
    queries = p.tr.commands.p
    out = []
    for q in queries.checked()[queries.N_TRAIN :]:
        if q["kind"] not in ("YES", "NO"):
            continue
        src = history[q["index"]][0]
        pos = p.card_positions(src)
        source, decoy = pos[2], pos[q["form"]]
        card = q["ids"][2:5]
        if [src[i] for i in source] != card or source[0] <= decoy[-1]:
            raise ValueError("Incorrect subject card")
        for gain in (1, 3):
            for other in (1, 3):
                seq = src.copy()
                expected = q["ids"].copy()
                expected[2:5] = shifted(card, gain)
                for sites, step in ((source, gain), (decoy, other)):
                    for i, new in zip(
                        sites, shifted([src[k] for k in sites], step), strict=True
                    ):
                        seq[i] = new
                if sum(a != b for a, b in zip(seq, src, strict=True)) != 6:
                    raise ValueError("Unexpected token change")
                out.append((q["name"], seq, expected))
    if len(out) != 96 or sorted(s for s, _, _ in out) != [
        k for k in range(12, 24) for _ in range(8)
    ]:
        raise ValueError("Incomplete card challenge")
    return out


@cache
def inputs():
    new = [seq + answer[:i] for _, seq, answer in cases() for i in (0, 2)]
    rows = route.inputs() + new
    if (
        len(rows) != COUNT
        or len({tuple(v) for v in rows}) != COUNT
        or set(map(tuple, new)) & set(map(tuple, p.tr.inputs()))
        or COUNT + len(b.d.source.repeats(COUNT)) > 1440
        or max(map(len, rows)) >= 488
    ):
        raise ValueError("Invalid panel")
    return rows


def marker(arm):
    if arm not in edit.ORDER:
        raise ValueError("Unknown card test")
    return edit.ROOT / (arm + ".json")


def config(arm):
    _, ref, _, v = edit.deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "runner": t.built(),
        "arm": arm,
        "deployment": ref,
        "fit": read(edit.READY)["digest"],
        "reference": read(prior.marker(prior.SHORT, edit.word.RESET))["digest"],
        "vector": b.checked_files()["vectors"][v],
        "prefix": digest(inputs()),
        "target": digest(cases()),
    }


def checked(arm, file=None):
    path = marker(arm)
    doc = j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Invalid command comparison")
    out = b.parse(raw.read_bytes(), COUNT)
    if (
        arm == edit.BASE
        and out[0][route.COUNT - route.SHORT : route.COUNT]
        != prior.checked(prior.SHORT, edit.word.PLUS)[0]
    ):
        raise ValueError("Original short answers changed")
    if arm == edit.RESET and out[0] != checked(edit.BASE)[0]:
        raise ValueError("Rollback mismatch")
    return out


def run(arm):
    path = marker(arm)
    if path.is_file():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, v = edit.deployment(arm)
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.execute(
        n,
        files,
        seq + [seq[i] for i in b.d.source.repeats(COUNT)],
        t.binary(n),
        path,
        b.vector(v),
    )
    verify(ref, files)
    record = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, record, lambda file: checked(arm, file))
    print(
        "Verified independent decisions and card arguments",
        arm,
        COUNT,
        round(sec, 2),
        flush=True,
    )


def jobs():
    from campaign import Work

    yield edit.job()
    deps = [edit.READY, p.marker(p.RESET), prior.marker(prior.SHORT, edit.word.RESET)]
    for arm in edit.ORDER:
        path = marker(arm)
        yield Work(
            "card-edit-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
