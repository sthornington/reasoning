"""Physical deletion with an independent positional test and structural transfer."""

import sys
from functools import cache
from pathlib import Path

import dense_three_card_trial as card
import dense_three_depth_tools as evidence
import dense_three_fifth as edit
import dense_three_transfer as transfer
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, t, b, j = card.p, card.t, card.b, card.j
SCRIPT = Path(__file__)
ROOT = edit.ROOT
BUILD = ROOT / "build.json"
PANEL, GENERAL = "commands", "transfer"
N = 48 + 384 + 2 * 192
MAIN, TOOLS = "short", "tools"


def program(key):
    if key not in (MAIN, TOOLS):
        raise ValueError("Wrong runner")
    original = t.b.CPP.read_text() if key == MAIN else evidence.original.program()
    if (
        original.count("llama_model_n_layer(model) == 26") != 1
        or original.count("l_out-25") != 1
    ):
        raise ValueError("Changed native layout")
    return original.replace(
        "llama_model_n_layer(model) == 26", "llama_model_n_layer(model) == 21"
    ).replace("l_out-25", "l_out-20")


def binary(n, key=MAIN):
    if n not in (4, 5) or key not in (MAIN, TOOLS):
        raise ValueError("Unexpected deletion")
    if n == 4:
        return t.binary(n) if key == MAIN else evidence.binary(n)
    return ROOT / ("native-" + key)


def spec():
    return {
        "script": checksum(SCRIPT),
        "base": t.built(),
        "evidence": evidence.built(),
        "programs": [digest(program(k)) for k in (MAIN, TOOLS)],
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    for k in (MAIN, TOOLS):
        exe = binary(5, k)
        if doc[k] != checksum(exe) or exe.with_suffix(".cpp").read_text() != program(k):
            raise ValueError("Changed 21-block program")
    return doc


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    doc = {}
    for k in (MAIN, TOOLS):
        exe = binary(5, k)
        src = exe.with_suffix(".cpp")
        src.write_text(program(k))
        b.d.source.f.d.h.stage().z.RUNNER.build(src, exe)
        doc[k] = checksum(exe)
    j.c.save(BUILD, cfg, doc, built)


def reorder(seq):
    a, bpos, c, _ = p.card_positions(seq)
    i, j, k = (q[2] + 2 for q in (a, bpos, c))
    if (
        (j - i, k - j) != (21, 21)
        or i < 21
        or not seq[i - 1] == seq[j - 1] == seq[k - 1]
    ):
        raise ValueError("Changed card boundaries")
    return seq[: i - 21] + seq[j:k] + seq[i:j] + seq[i - 21 : i] + seq[k:]


@cache
def commands():
    q = p.tr.commands.p
    return q.checked()[q.N_TRAIN :]


@cache
def earlier():
    return [q["index"] - card.route.FIRST for q in commands()] + list(
        range(card.route.COUNT - card.route.SHORT, card.route.COUNT)
    )


@cache
def inputs(panel):
    if panel == PANEL:
        history = card.route.inputs()
        seq = [history[i] for i in earlier()]
        for first in (False, True):
            for _, prefix, truth in card.cases():
                prompt = reorder(prefix) if first else prefix
                if first and reorder(prompt) != prefix:
                    raise ValueError("Irreversible card reordering")
                seq.extend((prompt, prompt + truth[:2]))
        if len(seq) != N or set(map(tuple, seq[-192:])) & set(
            map(tuple, card.inputs())
        ):
            raise ValueError("Reused position test")
    elif panel == GENERAL:
        seq = transfer.stage().ids()
        if len(seq) != transfer.N:
            raise ValueError("Missing transfer problem")
    else:
        raise ValueError("Unknown panel")
    if (
        len({tuple(x) for x in seq}) != len(seq)
        or max(map(len, seq)) >= 488
        or len(seq) + len(b.d.source.repeats(len(seq))) > 1440
    ):
        raise ValueError("Invalid prefixes")
    return seq


def marker(panel, arm):
    if panel not in (PANEL, GENERAL) or arm not in edit.ORDER:
        raise ValueError("Unknown comparison")
    return ROOT / (panel + "-" + arm + ".json")


def reference(panel):
    if panel == PANEL:
        return card.route.marker(edit.KEY, edit.parent.BOTH)
    if panel == GENERAL:
        return transfer.stage().marker(b.RESET)
    raise ValueError("Unknown comparison")


def config(panel, arm):
    _, ref, _, vector = edit.deployment(arm)
    return {
        "driver": checksum(SCRIPT),
        "runner": built(),
        "model": ref,
        "arm": arm,
        "panel": panel,
        "cut": read(edit.READY)["digest"],
        "baseline": read(reference(panel))["digest"],
        "vector": b.checked_files()["vectors"][vector],
        "inputs": digest(inputs(panel)),
        "cases": digest(card.cases())
        if panel == PANEL
        else read(transfer.SEAL)["digest"],
    }


def checked(panel, arm, file=None):
    path = marker(panel, arm)
    doc = j.c.load(file or path, config(panel, arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Corrupt run")
    out = b.parse(raw.read_bytes(), len(inputs(panel)))
    if arm == edit.BASE and panel == PANEL:
        ref = card.route.checked(edit.KEY, edit.parent.BOTH)[0]
        if out[0][:432] != [ref[i] for i in earlier()]:
            raise ValueError("Unstable parent decisions")
    if arm == edit.RESET and out[0] != checked(panel, edit.BASE)[0]:
        raise ValueError("Unstable rollback")
    return out


def run(panel, arm):
    path = marker(panel, arm)
    if path.is_file():
        return checked(panel, arm)
    cfg = config(panel, arm)
    n, ref, files, v = edit.deployment(arm)
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    prompts = inputs(panel)
    tmp, sec = t.execute(
        n,
        files,
        prompts + [prompts[i] for i in b.d.source.repeats(len(prompts))],
        binary(n),
        path,
        b.vector(v),
    )
    verify(ref, files)
    record = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, record, lambda file: checked(panel, arm, file))
    print("Verified physical cut", panel, arm, len(prompts), round(sec, 2), flush=True)


def jobs(panel):
    from campaign import Work

    deps = [edit.READY, BUILD, reference(panel)]
    if panel == PANEL:
        yield edit.job()
        yield Work(
            "fifth-native",
            BUILD,
            (
                "flock",
                ".local/budget-export.lock",
                "python3",
                "-B",
                SCRIPT.name,
                "build",
            ),
            (t.BUILD, evidence.BUILD),
        )
    else:
        deps.append(marker(PANEL, edit.RESET))
    for arm in edit.ORDER:
        path = marker(panel, arm)
        yield Work(
            "fifth-" + panel + "-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, panel, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(*sys.argv[1:])
