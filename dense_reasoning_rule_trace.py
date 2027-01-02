"""Transform completed training games and trace the frozen student's exit bias."""

import re
import subprocess
import sys
from functools import cache
from pathlib import Path

import dense_reasoning_choice_game as g
import rule_timed
from binding_portable import checksum
from width_study import read

SCRIPT = Path(__file__)
m, b, q, c = g.m, g.b, g.q, g.m.c
PARENT = m.ARMS[0]
ROOT = m.ROOT / "rule-fit"
INPUT = ROOT / "requests.json"
DONE = ROOT / "capture.json"
DATA = ROOT / "response.bin"
SRC = ROOT / "rule.cpp"
EXE = ROOT / "readout"
N = 192


def transform(user, layout):
    """Swap literal exit labels or clause order without reading any scored answer."""
    if layout not in g.LAYOUTS:
        raise ValueError("Unknown rule")
    parts = list(g.RULE.finditer(user))
    if len(parts) != 2 or [v.group(2) for v in parts] != ["A", "B"]:
        raise ValueError("Unknown clauses")
    text = [v.group() for v in parts]
    if layout in (g.RELABEL, g.BOTH):
        text = [
            re.sub(r"exit [AB]", f"exit {k}", v)
            for v, k in zip(text, "BA", strict=True)
        ]
    if layout in (g.ORDER, g.BOTH):
        text.reverse()
    return user[: parts[0].start()] + " ".join(text) + user[parts[1].end() :]


@cache
def examples():
    pairs = [pair for skill, pair in m.r.pairs(m.r.TUNE) if skill == q.PLAY]
    if len(pairs) != 24:
        raise ValueError("Different training sample")
    result = []
    for layout in g.LAYOUTS:
        for pair in pairs:
            if {a for _, a in pair} != {"A", "B"}:
                raise ValueError("No change in teacher action")
            # Keep same observation at each index and transport the teacher action.
            for (system, user), a in sorted(pair, key=lambda v: v[1]):
                answer = {"A": "B", "B": "A"}[a] if layout in (g.RELABEL, g.BOTH) else a
                result.append(((system, transform(user, layout)), answer))
    held = set(g.prompts())
    held.update(
        k
        for p in m.e.test.PANELS
        for s in b.FORMS
        for k in m.e.test.cohort(p).requests(s)
    )
    held.update(
        k
        for p in (m.r.VERIFY, m.r.REPEAT)
        for k in m.r.p.all_requests(m.r.reference(p)[0])
    )
    prompts = {key for key, _ in result}
    if len(prompts) != N or prompts & held:
        raise ValueError("Reused diagnostic or generation example")
    return result


@cache
def settings():
    m.checked()
    return {
        "source": checksum(SCRIPT),
        "game": checksum(g.SCRIPT),
        "fit": read(m.DONE)["digest"],
        "reference": b.digest(examples()),
        "native": read(c.DONE)["digest"],
    }


def requests(file=None):
    data = b.ref.STORE.load(file or INPUT, settings())
    if len(data) != N or len({tuple(s) for s, _ in data}) != N:
        raise ValueError("Missing game inputs")
    table = {}
    for (tokens, action), (_, answer) in zip(data, examples(), strict=True):
        if (
            tokens[:2] != [1, 17]
            or tokens[-4:] != [34, 35, 6566, 1058]
            or len(tokens) > 512
            or any(type(n) != int or not 0 <= n < 131072 for n in tokens)
            or action not in c.config()["vocab"]
            or table.setdefault(answer, action) != action
        ):
            raise ValueError("Wrong action or template")
    if len(set(table.values())) != 2:
        raise ValueError("Ambiguous label")
    history = {tuple(x) for x in c.t.ids_checked()}
    if any(
        (tuple(tokens) in history) != (i < 48) for i, (tokens, _) in enumerate(data)
    ):
        raise ValueError("Unexpected overlap with training")
    return data


def encode():
    from transformers import AutoTokenizer

    if INPUT.exists():
        return requests()
    tok = AutoTokenizer.from_pretrained(
        b.infer.path_for(b.SMALL),
        padding_side="left",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    items = []
    for key, a in examples():
        _, whole, labels = m.p.fit.tokens.encode(tok, ((q.PLAY, "follow"), key, a))
        if len(labels) != 2:
            raise ValueError("Action is not one token")
        items.append([whole[:-1], labels[0]])
    ROOT.mkdir(exist_ok=True)
    b.ref.STORE.save(INPUT, settings(), items, requests)
    return requests()


def source():
    raw = c.source()
    if raw.count("row<744") != 1:
        raise ValueError("Unknown capture length")
    return raw.replace("row<744", f"row<{N}")


@cache
def config():
    return {**settings(), "inputs": read(INPUT)["digest"], "model": g.model_id(PARENT)}


def checked(file=None):
    result = b.ref.STORE.load(file or DONE, config())
    if (
        SRC.read_text() != source()
        or result != {"exe": checksum(EXE), "data": checksum(DATA)}
        or DATA.stat().st_size != 4 * c.width() * N
    ):
        raise ValueError("Different game measurement")
    return result


def collect():
    if DONE.exists():
        return checked()
    cfg = config()
    rows = requests()
    SRC.write_text(source())
    rule_timed.build(SRC, EXE)
    prompts = "".join(
        " ".join(map(str, [len(row), *row, *c.config()["vocab"]])) + "\n"
        for row, _ in rows
    )
    tmp = DATA.with_suffix(".partial")
    with m.runtime().temporary_model(PARENT) as (file, sha):
        if sha != cfg["model"]:
            raise ValueError("Different edited model")
        subprocess.run([EXE, file, tmp], input=prompts, text=True, check=True)
    tmp.replace(DATA)
    b.ref.STORE.save(DONE, cfg, {"exe": checksum(EXE), "data": checksum(DATA)}, checked)
    return checked()


def jobs():
    from campaign import Work

    yield Work(
        "reasoning-rule-inputs",
        INPUT,
        ("bash", "run-reasoning-rule-inputs"),
        (m.DONE, g.marker(PARENT)),
    )
    yield Work(
        "reasoning-rule-trace",
        DONE,
        ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name, "trace"),
        (INPUT,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["trace"]:
            collect()
        else:
            encode()
        print("Verified transformed teacher histories", N)
