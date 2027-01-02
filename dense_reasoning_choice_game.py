"""Cross the order of the rules with the mapping from observed signal to exit."""

import re
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryFile
from time import monotonic
from types import SimpleNamespace

import dense_reasoning_choice as m
from binding_portable import buffers, checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
e, b, q = m.e, m.b, m.b.q
cpu = e.cpu
SEED = 18270361
PLAIN, RELABEL, ORDER, BOTH = LAYOUTS = ("plain", "relabel", "reverse", "both")
RULE = re.compile(r"A (\w+) signal means exit ([AB]) wins\.")
BASE = e.BASE
ARMS = (BASE, *m.ARMS[:3])
ROOT = m.ROOT / "game"
TEACHER = "teacher"
LONG, DIRECT = b.LONG, b.DIRECT


def permute(row, layout):
    if layout not in LAYOUTS or row.skill != q.PLAY:
        raise ValueError("Unexpected rule")
    matches = list(RULE.finditer(row.user))
    if len(matches) != 2 or [v.group(2) for v in matches] != ["A", "B"]:
        raise ValueError("Missing exit assignment")
    swap = layout in (RELABEL, BOTH)
    reverse = layout in (ORDER, BOTH)
    rules = [(v.group(1), "BA"[i] if swap else "AB"[i]) for i, v in enumerate(matches)]
    if reverse:
        rules.reverse()
    text = " ".join(
        f"A {key} signal means exit {letter} wins." for key, letter in rules
    )
    user = row.user[: matches[0].start()] + text + row.user[matches[-1].end() :]
    which = [
        letter
        for key, letter in RULE.findall(user)
        if row.observation == f"The signal is {key}."
    ]
    expected = {"A": "B", "B": "A"}[row.target] if swap else row.target
    if which != [expected]:
        raise ValueError("Inconsistent game rule")
    return row._replace(user=user, target=expected)


@cache
def cases(layout, form):
    if form not in b.FORMS:
        raise ValueError("Unknown wording")
    result = []
    for v in q.build(SEED):
        if v.skill != q.PLAY:
            continue
        v = v._replace(user=re.sub(r"^Room \d+\.", f"Room {401 + v.pair}.", v.user))
        if form == b.FORMS[1]:
            v = b.test.p.reword(v)
        elif form == b.FORMS[2]:
            v = b.test.a.r.change(v)
        result.append(permute(v, layout))
    if len(result) != 2 * q.N or len(q.first(result)) != q.N:
        raise ValueError("Wrong number of independent games")
    for u, v in zip(result[::2], result[1::2], strict=True):
        if (
            u.user != v.user
            or u.move != v.move
            or u.target == v.target
            or u.observation == v.observation
            or u.pair != v.pair
            or (u.version, v.version) != (0, 1)
        ):
            raise ValueError("Unmatched game")
    return result


def parts():
    return [(layout, form) for layout in LAYOUTS for form in b.FORMS]


@cache
def prompts():
    out = []
    for pair in parts():
        rows = cases(*pair)
        out.extend(q.first(rows))
        out.extend(map(q.follow, rows))
    seen = {v for s in m.r.PANELS for v in m.r.p.all_requests(m.r.reference(s)[0])}
    seen.update(
        k for s in e.test.PANELS for f in b.FORMS for k in e.test.cohort(s).requests(f)
    )
    if len(out) != 864 or len(set(out)) != len(out) or seen.intersection(out):
        raise ValueError("Reused problem")
    return out


def modes(arm):
    if arm == TEACHER:
        return [DIRECT, LONG]
    if arm not in ARMS:
        raise ValueError("Unknown model")
    return [DIRECT]


def marker(arm):
    modes(arm)
    return ROOT / arm / "verified.json"


@cache
def model_id(arm):
    if arm == TEACHER:
        return b.infer.path_for("teacher").name
    unit = e if arm == BASE else m.runtime()
    values = [unit.checked(arm, s)["model"] for s in e.test.PANELS]
    if len(set(values)) != 1:
        raise ValueError("Model identity mismatch")
    return values[0]


@cache
def config(arm):
    return {
        "script": checksum(SCRIPT),
        "rules": [
            checksum(k)
            for k in (
                b.ref.SCRIPT,
                q.SCRIPT,
                b.test.p.SCRIPT,
                b.test.a.r.SCRIPT,
                Path(b.ref.teach_large.__file__),
                Path(b.infer.__file__),
            )
        ],
        "model": model_id(arm),
        "fit": read(m.DONE)["digest"],
        "seed": SEED,
        "inputs": b.digest(prompts()),
        "cases": [b.digest(cases(*k)) for k in parts()],
        "modes": modes(arm),
        "arm": arm,
        "runtime": None
        if arm == TEACHER
        else {**cpu.profile(m.MAIN), "cpu": False, "threads": None},
    }


@cache
def trial(arm, layout, form):
    unit = isolated(b.ref)
    unit.ROOT = ROOT / arm / layout / form
    unit.panel = SimpleNamespace(
        panel=lambda: cases(layout, form),
        first=q.first,
        advance=q.advance,
        score=q.score,
    )
    if arm != TEACHER:
        unit.BATCH = cpu.SLOTS

    def settings(mode):
        if mode not in modes(arm):
            raise ValueError("Unknown game mode")
        return {
            **config(arm),
            "layout": layout,
            "form": form,
            "mode": mode,
            "batch": unit.BATCH,
            "budget": unit.limit(mode),
        }

    unit.config = settings
    return unit


def signatures(arm):
    stamps = []
    for mode in modes(arm):
        for pair in parts():
            unit = trial(arm, *pair)
            _, start, end, _ = unit.checked(mode)
            if arm != TEACHER and any(
                n != unit.limit(mode) for _, n, stop in start + end if not stop
            ):
                raise ValueError("Unexplained early stop")
            stamps.append(read(unit.marker(mode))["digest"])
    return stamps


def checked(arm, file=None):
    info = b.ref.STORE.load(file or marker(arm), config(arm))
    if info["results"] != signatures(arm):
        raise ValueError("Different decisions")
    if arm != TEACHER and (
        set(info) != {"inputs", "start", "peak", "buffers", "bytes", "results"}
        or not 0 < info["start"] < 180
        or not 0 < info["peak"] < 32 * 2**30
        or info["bytes"] != e.s.meta(m.MAIN)["bytes"]
        or not info["buffers"]["model"] > 0
        or len(info["inputs"]) != 64
        or (arm != BASE and info["inputs"] != checked(BASE)["inputs"])
    ):
        raise ValueError("Different input tokens or deployment")
    return info


def generate(arm, engine):
    for mode in modes(arm):
        for pair in parts():
            unit = trial(arm, *pair)
            unit.ROOT.mkdir(exist_ok=True, parents=True)
            unit.run(mode, engine)
            unit.checked(mode)


def run(arm):
    if marker(arm).exists():
        return checked(arm)
    cfg = config(arm)
    if arm == TEACHER:
        generate(
            arm, b.ref.teach_large.LargeTeacher(context=1024, memory_fraction=0.695)
        )
        info = {}
    else:
        if e.mem.available() < e.mem.FLOOR + 12 * e.mem.GIB:
            raise RuntimeError("Need more headroom")
        unit = e if arm == BASE else m.runtime()
        with unit.temporary_model(arm) as (file, sha), TemporaryFile(mode="w+b") as log:
            if sha != model_id(arm):
                raise ValueError("Different standalone GGUF")
            start = monotonic()
            with cpu.mac_core.server(
                file, str(cpu.EXE), slots=cpu.SLOTS, log=log, show_buffers=True
            ) as client:
                elapsed = monotonic() - start
                ids = {k: client.tokens(*k) for k in prompts()}
                fingerprint = b.digest(list(ids.values()))
                if arm != BASE and checked(BASE)["inputs"] != fingerprint:
                    raise ValueError("Different game encoding")
                generate(arm, cpu.Engine(client, ids))
                peak = cpu.peak(client.pid)
            log.seek(0)
            info = {
                "inputs": fingerprint,
                "start": elapsed,
                "peak": peak,
                "buffers": buffers(log.read().decode(errors="replace")),
                "bytes": file.stat().st_size,
            }
    info["results"] = signatures(arm)
    b.ref.STORE.save(marker(arm), cfg, info, lambda f: checked(arm, f))
    return checked(arm)


def students():
    from campaign import Work

    for arm in ARMS:
        deps = [m.DONE]
        if arm != BASE:
            deps.append(marker(BASE))
        unit = e if arm == BASE else m.runtime()
        deps.extend(unit.marker(arm, panel) for panel in e.test.PANELS)
        yield Work(
            "reasoning-choice-game-" + arm,
            marker(arm),
            ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, arm),
            tuple(deps),
        )


def teacher():
    from campaign import Work

    return Work(
        "reasoning-choice-game-teacher",
        marker(TEACHER),
        ("./vllm-run", "memory_watch.py", SCRIPT.name, TEACHER),
        tuple(map(marker, ARMS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
        print("Verified game layouts", sys.argv[1], flush=True)
