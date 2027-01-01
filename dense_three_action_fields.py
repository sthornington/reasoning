"""Separate argument addressing from writing the fields of a single request."""

import sys
from functools import cache
from pathlib import Path

import dense_three_action_cross as cross
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = cross.ROOT / "fields"
PANEL, BUILD, EXE, READY = (
    ROOT / "spans.json",
    ROOT / "native.json",
    ROOT / "writer",
    ROOT / "run.json",
)
BASE, ADDRESS, FIELDS, BOTH, SHIFT, HOLD, RESET = ORDER = (
    "source",
    "address",
    "sequence",
    "both",
    "offset",
    "hold",
    "restore",
)
t, fit, N = cross.t, cross.fit, 192


def program():
    code = cross.prior.x.program(t.MAIN)

    def patch(a, b):
        nonlocal code
        if code.count(a) != 1:
            raise ValueError("Writer changed")
        code = code.replace(a, b)

    patch(
        "    size_t pick(int j) const {",
        """    int chosen=-1, start=-1;
    size_t pick(int j) const {
        if(j==chosen && start>=0) return start;""",
    )
    patch("        int n;", "        int n,arm,target,pos,length;")
    patch(
        "bool(std::cin >> n) && n > 4",
        "bool(std::cin >> n >> arm >> target >> pos >> length) && (n-=4)>4",
    )
    patch(
        "        bridge.history.clear();",
        """
        check(bridge.mode==4 && arm>=0 && arm<=6 && pos>0 && pos+length<n &&
            ((target==0 && length>=1 && length<=3) || (target==1 && length==7)), "Unexpected field layout");
        bridge.chosen=-1; bridge.start=-1;
        bridge.history.clear();""",
    )
    patch(
        "            best=bridge.choose(p,best);",
        """
            const auto original=bridge.decision;
            const int saved=bridge.slot;
            if(step==0) {
                bridge.decision[24]=1;
                bridge.slot=target;
                const int key=target==0 ? 1 : 2;
                const int initial=int(bridge.pick(key));
                if(arm==1 || arm==3 || arm==4 || arm==5) {
                    bridge.chosen=key;
                    bridge.start=arm==5 ? initial : pos+(arm==4);
                }
            } else if(arm==2 || arm==3 || arm==4) {
                bridge.decision[24]=1;
                if(target==0) {
                    constexpr int fields[4]={3,4,14,18};
                    bridge.slot=step>length+1 ? 22 : fields[step-1];
                } else {
                    bridge.slot=step>9 ? 22 : 4+step;
                }
            }
            best=bridge.choose(p,best);
            bridge.decision=original;
            bridge.slot=saved;""",
    )
    return code


@cache
def runner():
    z = isolated(cross.gate)
    z.ROOT, z.SCRIPT, z.BUILD, z.EXE, z.program = ROOT, SCRIPT, BUILD, EXE, program
    check = z.built
    z.built = lambda file=BUILD: check(file)
    return z


def question_config():
    return {
        "script": checksum(SCRIPT),
        "first": read(cross.READY)["digest"],
        "tokenizer": checksum(fit.e.c.s.tokenizer_path() / "tokenizer.json"),
    }


def span(seq, key):
    hits = [i for i in range(len(seq)) if seq[i : i + len(key)] == key]
    if len(hits) != 1 or not 0 < hits[0] < len(seq) - len(key):
        raise ValueError("No unique argument span")
    return hits[0]


def command(a, seq, start, n):
    if a == 0 and 1 <= n <= 3:
        prefix = [19267, 4061]
    elif a == 1 and n == 7:
        prefix = [1488, 34112, 1032]
    else:
        raise ValueError("Unsupported argument length")
    return prefix + seq[start : start + n] + [2]


@cache
def examples():
    return [
        (i, cross.target(q), q, seq)
        for i, (_, q, seq, _) in enumerate(cross.cases())
        if cross.target(q) != 2
    ]


@cache
def spans(file=PANEL):
    records = t.j.c.load(file, question_config())
    rows = []
    for (a, pos, length, target), (i, action, _, seq) in zip(
        records, examples(), strict=True
    ):
        if (
            a != action
            or command(a, seq, pos, length) != target
            or span(seq, seq[pos : pos + length]) != pos
        ):
            raise ValueError("Inconsistent argument location")
        rows.append((i, a, pos, length, seq))
    if len(rows) != N:
        raise ValueError("Missing searches")
    return rows


def prepare():
    if PANEL.exists():
        return spans()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        fit.e.c.s.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )
    rows = []
    for _, a, q, seq in examples():
        key = cross.prior.stage().s.g.e.keys(q)[("facts", "web")[a]]
        tokens = tok.encode(" " + key, add_special_tokens=False)[a:]
        pos = span(seq, tokens)
        expected = tok.encode(
            (" FACT " if a == 0 else " WEB ") + key, add_special_tokens=False
        ) + [2]
        if command(a, seq, pos, len(tokens)) != expected:
            raise ValueError("Field order mismatch")
        rows.append([a, pos, len(tokens), expected])
    ROOT.mkdir(exist_ok=True, parents=True)
    t.j.c.save(PANEL, question_config(), rows, spans)
    print("Verified unique argument spans", len(rows), flush=True)


def inputs():
    return [
        [arm, a, pos, n, *seq]
        for arm in range(len(ORDER))
        for _, a, pos, n, seq in spans()
    ]


def config():
    return {
        "driver": checksum(SCRIPT),
        "build": runner().built(),
        "input": digest(inputs()),
        "spans": read(PANEL)["digest"],
        "head": fit.checked()["files"][fit.BOTH],
        "model": cross.prior.trial.deployment()[1],
    }


@cache
def checked(file=READY):
    doc = t.j.c.load(file, config())
    raw = READY.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Changed writer")
    records, _, _ = t.b.parse(raw.read_bytes(), N * len(ORDER))
    original = cross.checked()[1][cross.BOTH]
    blocks = {arm: records[i * N : (i + 1) * N] for i, arm in enumerate(ORDER)}
    for k, (i, a, pos, n, seq) in enumerate(spans()):
        if blocks[BASE][k] != original[i] or blocks[RESET][k] != original[i]:
            raise ValueError("Failed replay of original source condition")
        for key, items in blocks.items():
            tokens = list(items[k][0])
            if tokens[0] != original[i][0][0]:
                raise ValueError("Source changed")
            if key in (BOTH, SHIFT) and tokens != command(
                a, seq, pos + int(key == SHIFT), n
            ):
                raise ValueError("Unexpected copy with supplied address and positions")
    return blocks


def run():
    if READY.exists():
        return checked()
    cfg = config()
    n, ref, files, _ = cross.prior.trial.deployment()
    head = fit.path(fit.BOTH)
    seq = inputs()

    def verify():
        t.t.c.tr.r.t.a.verify(ref, files)
        if checksum(head) != cfg["head"]:
            raise ValueError("Readout changed")

    verify()
    tmp, sec = t.t.execute(
        n,
        files,
        seq + [seq[i] for i in t.b.d.source.repeats(len(seq))],
        EXE,
        READY,
        head,
    )
    verify()
    raw = tmp.replace(READY.with_suffix(".bin"))
    t.j.c.save(READY, cfg, {"seconds": sec, "sha": checksum(raw)}, checked)
    print("Reproduced source controls and checked every copied token", N, flush=True)


def jobs():
    from campaign import Work

    lock = ("flock", ".local/budget-export.lock")
    yield Work(
        "tool-fields-inputs",
        PANEL,
        (*lock, "./run-block-cut", "--tool-fields-inputs"),
        (cross.READY,),
    )
    yield Work(
        "tool-fields-build",
        BUILD,
        (*lock, "python3", "-B", SCRIPT.name, "build"),
        (cross.BUILD,),
    )
    yield Work(
        "tool-fields-cross",
        READY,
        (*t.j.c.d.job().command[:-2], SCRIPT.name, "run"),
        (BUILD, PANEL, cross.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            runner().build()
            runner().built()
        elif sys.argv[1:] == ["run"]:
            run()
        else:
            prepare()
