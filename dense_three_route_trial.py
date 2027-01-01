"""Independently generate on held evidence histories and on the short-answer panel."""

import sys
from functools import cache
from pathlib import Path

import dense_three_route_fit as edit
import dense_three_route_report as reference
from binding_portable import checksum
from skills_probe import digest
from width_study import read

tr, f, j = edit.tr, edit.f, edit.j
b, t, c = tr.b, tr.t, edit.c
SCRIPT = Path(__file__)
FIRST = 384
LATER = 372
SHORT = 384
COUNT = FIRST + LATER + SHORT


@cache
def held():
    terms = tr.commands.manifest()[0]
    positions = list(range(FIRST, 2 * FIRST))
    positions.extend(
        2 * FIRST + i for i, z in enumerate(q for q in terms if q[3]) if z[0] >= 12
    )
    if len(positions) != FIRST + LATER or min(positions[FIRST:]) < 2 * FIRST + 744:
        raise ValueError("Wrong evidence split")
    return positions


@cache
def inputs():
    dataset = tr.inputs()
    seq = [dataset[k] for k in held()] + c.test_ids()
    if (
        len(seq) != COUNT
        or len(set(map(tuple, seq))) != COUNT
        or len(seq) + len(b.d.source.repeats(COUNT)) > 1440
    ):
        raise ValueError("Repeated test prompt")
    return seq


def marker(key, arm):
    if key not in f.CUTS or arm not in edit.ORDER:
        raise ValueError("Unknown routing condition")
    return edit.ROOT / (key + "-trial-" + arm + ".json")


def config(key, arm):
    _, ref, _, v = edit.deployment(key, arm)
    return {
        "driver": checksum(SCRIPT),
        "file": ref,
        "vectors": b.checked_files()["vectors"][v],
        "fit": read(edit.marker(key))["digest"],
        "arm": arm,
        "runner": t.built(),
        "prefix": digest(inputs()),
        "prior": read(tr.trial.marker(key, f.TWICE))["digest"],
    }


def checked(key, arm, file=None):
    path = marker(key, arm)
    doc = j.c.load(file or path, config(key, arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Corrupt generation")
    out = b.parse(raw.read_bytes(), COUNT)
    if arm == edit.BASE:
        pred = reference.winners(tr.checked(key))
        if [pred[k] for k in held()] != [ids[0] for ids, _ in out[0][:-SHORT]]:
            raise ValueError("First tokens disagree with capture")
    if arm in (edit.BASE, edit.OFF):
        original = f.TWICE if arm == edit.BASE else f.ZERO
        if out[0][-SHORT:] != tr.trial.checked(key, original)[0]:
            raise ValueError("Short prompts changed on reload")
    if arm == edit.RESET and out[0] != checked(key, edit.BASE)[0]:
        raise ValueError("Different output after restoration")
    return out


def run(key, arm):
    path = marker(key, arm)
    if path.is_file():
        return checked(key, arm)
    cfg = config(key, arm)
    n, ref, files, v = edit.deployment(key, arm)
    verify = c.tr.r.t.a.verify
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
    doc = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, doc, lambda file: checked(key, arm, file))
    print(
        "Verified independent command trial",
        key,
        arm,
        len(seq),
        round(sec, 1),
        flush=True,
    )


def jobs(key):
    from campaign import Work

    yield edit.job(key)
    deps = [edit.marker(key)]
    for arm in edit.ORDER:
        path = marker(key, arm)
        yield Work(
            "route-trial-" + key + "-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, key, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
