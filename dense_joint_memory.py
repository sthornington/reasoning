"""Exchange attention state between the two Joint files on identical work prefixes."""

import subprocess
import sys
import time
from pathlib import Path

import cognition
import dense_joint_trial as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

j, d = b.j, b.d
p = d.previous.previous.p
c = j.c
ROOT = j.ROOT / "memory"
SCRIPT = Path(__file__)
EXE = ROOT / "exchange"
BUILT = ROOT / "build.json"
W, D = j.WIDTHS
WIDE, NARROW, REPEAT, FIRST, SECOND = PANELS = (
    "wide",
    "narrow",
    "repeat",
    "first",
    "second",
)
SLOTS = ("ww", "wd", "dw", "dd", "kd", "vd", "ld", "hd")
MODES = tuple(m + s for m in ("w", "d") for s in SLOTS)
OWN = ("www", "ddd")


def source():
    text = p.CPP.read_text()
    work = Path("dense_work_replay.inc").read_text()
    if text.count("int main(") != 1 or work.count("Replies finish_again(") != 1:
        raise ValueError("Unexpected native code")
    return (
        "#include <cstring>\n"
        + text.split("int main(")[0]
        + work.split("Replies finish_again(")[0]
        + SCRIPT.with_suffix(".inc").read_text()
    )


def runtime():
    return {
        "driver": checksum(SCRIPT),
        "native": digest(source()),
        "original": p.runtime(),
        "bridge": checksum(Path(b.__file__)),
        "questions": checksum(Path(cognition.__file__)),
    }


def built(file=BUILT):
    result = c.load(file, runtime())
    if (
        result != {"binary": checksum(EXE)}
        or EXE.with_suffix(".cpp").read_text() != source()
    ):
        raise ValueError("Altered decoder")
    return result


def build():
    if BUILT.is_file():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = runtime()
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    p.p.BUILD.build(cpp, EXE)
    if subprocess.check_output([EXE], env=p.env(), text=True) != "Policy checked\n":
        raise ValueError("Invalid policy")
    c.save(BUILT, cfg, {"binary": checksum(EXE)}, built)


def names(panel):
    if panel not in PANELS:
        raise ValueError("Unknown cohort")
    old = d.previous
    if panel == REPEAT:
        return old, {W: old.marker(old.files.WIDE, old.files.JOINT)}
    return d.draw(), {w: b.marker(w, j.JOINT) for w in j.WIDTHS}


def marker(panel):
    if panel not in PANELS:
        raise ValueError("Unknown cohort")
    return ROOT / (panel + ".json")


def aligned(panel):
    study, paths = names(panel)
    bench = study.suite()
    data = bench.dataset()
    (qs, games, mapping), reg, _ = data
    teacher = bench.teacher(data)
    docs = {}
    for w in paths:
        if panel == REPEAT:
            _, _, runs = study.runner().checked(
                study.files.WIDE, study.files.JOINT, data
            )
        else:
            _, _, runs = b.runner().checked(w, j.JOINT, data)
        if any(runs["mixed"]["divergence"]):
            raise ValueError("Order not stable")
        docs[w] = runs["first"]
    cfg = {
        "probe": runtime(),
        "loader": built(),
        "panel": panel,
        "inputs": reg["digest"],
        "teacher": read(bench.TEACHER)["checksum"],
        "prior": {w: read(f)["digest"] for w, f in paths.items()},
        "files": {w: b.pin(w, j.JOINT) for w in j.WIDTHS},
        "order": list(MODES),
    }
    for w, z in docs.items():
        if any(cfg["files"][w][k] != z["plan"][k] for k in ("model", "adapter")):
            raise ValueError("Inconsistent deployment")
    calls = {w: [v for _, batch in z["calls"] for v in batch] for w, z in docs.items()}
    expected = {}
    ids = []
    targets = []
    if panel in (WIDE, NARROW, REPEAT):
        owner = D if panel == NARROW else W
        if len(games) != 24 or len(teacher["games"]) != 24:
            raise ValueError("Unexpected teacher games")
        for i, (keys, mapping_order, desired) in enumerate(games):
            g = docs[owner]["games"][i]
            prompt = cognition.game_prompt(keys, g["history"], desired)
            ids.append(mapping[prompt])
            answer = "".join(keys[mapping_order.index(k)] for k in desired)
            targets.append(("games", str(i), answer, True))
            for w, z in docs.items():
                h = z["games"][i]
                if len(h["moves"]) != 2 or len(calls[w]) != 296:
                    raise ValueError("Missing moves")
                if h["history"] == g["history"]:
                    n, state = calls[w][272 + i]
                    expected[i, w] = [h["final"], n, h["done"], state]
    else:
        begin = 0 if panel == FIRST else 112
        for i, q in enumerate(qs[begin : begin + 112]):
            ids.append(mapping[bench.live.DIRECT, q.prompt])
            group = q.uid.rsplit("-", 1)[0]
            targets.append((q.domain, group, q.answer, group in teacher[q.domain]))
            for w, z in docs.items():
                v = z["rows"][begin + i]
                n, state = calls[w][begin + i]
                if v["uid"] != q.uid or n != v["length"]:
                    raise ValueError("Case mismatch")
                expected[i, w] = [v["pred"], n, v["done"], state]
    if len(ids) not in (24, 112) or any(
        not x or x[-1] != 34 or len(x) + 768 >= 1536 for x in ids
    ):
        raise ValueError("Wrong inputs")
    cfg["prompts"] = digest(ids)
    return cfg, ids, targets, expected


def batches(ids):
    for start in range(0, len(ids), 12):
        yield start, ids[start : start + 12]


def payload(ids):
    lines = []
    for start, items in batches(ids):
        lines.append(f"{start} {len(items)}")
        prompts = [
            " ".join(map(str, [start + i, len(v), *v])) for i, v in enumerate(items)
        ]
        lines.extend(prompts * 2)
    return "\n".join(lines) + "\n"


def parse(text, ids, expected):
    lines = iter(text.splitlines())
    if next(lines) != "READY":
        raise ValueError("No startup")
    result = []

    def take():
        q, k = p.prediction(next(lines))
        return [q.text, q.tokens, q.done, q.state], k

    for start, items in batches(ids):
        original = {}
        block = [{} for _ in items]
        for w in j.WIDTHS:
            for i in range(len(items)):
                rec, k = take()
                original[i, w] = rec
                if k != -1 or expected.get((start + i, w), rec) != rec:
                    raise ValueError("Original generation failed to repeat")
        for m in MODES:
            for i in range(len(items)):
                rec, k = take()
                if not 1 <= k < rec[1]:
                    raise ValueError("Invalid transition")
                if m in OWN and rec != original[i, j.WIDTHS[OWN.index(m)]]:
                    raise ValueError("Reconstruction mismatch")
                block[i][m] = [*rec, k]
        for row in block:
            for writer in ("w", "d"):
                if len({row[writer + s][4] for s in SLOTS}) != 1:
                    raise ValueError("Work changed")
        result.extend(block)
    if list(lines) != ["VERIFIED"]:
        raise ValueError("Incomplete rollback")
    return result


def verify(cfg):
    for w, v in cfg["files"].items():
        if [checksum(path) for path in j.files(w, j.JOINT)] != [
            v["model"],
            v["adapter"],
        ]:
            raise ValueError("Changed weights")


def checked(panel, file=None):
    cfg, ids, targets, expected = aligned(panel)
    doc = c.load(file or marker(panel), cfg)
    rows = doc["rows"]
    if (
        len(rows) != len(ids)
        or not 0 < doc["seconds"] < 86400
        or any(set(r) != set(MODES) for r in rows)
    ):
        raise ValueError("Incomplete results")
    for (i, w), v in expected.items():
        if rows[i][OWN[j.WIDTHS.index(w)]][:4] != v:
            raise ValueError("Changed responses")
    for r in rows:
        for w in ("w", "d"):
            if len({r[w + s][4] for s in SLOTS}) != 1:
                raise ValueError("Unmatched prefixes")
        for text, n, done, state, k in r.values():
            if not (
                1 <= k < n <= 768
                and state in ("closed", "early", "limit")
                and isinstance(done, bool)
                and (done or not text)
            ):
                raise ValueError("Wrong answer boundary")
    return targets, doc


def invoke(dest, ids, expected):
    path = dest.with_suffix(".log")
    started = time.monotonic()
    files = [f for w in j.WIDTHS for f in j.files(w, j.JOINT)]
    with path.open("w") as stream:
        proc = subprocess.run(
            [EXE, *files],
            input=payload(ids),
            stdout=subprocess.PIPE,
            stderr=stream,
            text=True,
            env=p.env(),
            check=True,
        )
    secs = time.monotonic() - started
    if path.read_text(errors="replace").count("offloaded 27/27 layers to GPU") != 2:
        raise ValueError("Incomplete GPU placement")
    return parse(proc.stdout, ids, expected), secs


def run(panel, smoke=False):
    dest = marker(panel)
    if dest.is_file():
        return checked(panel)
    cfg, ids, _, expected = aligned(panel)
    verify(cfg)
    print("Matched", len(ids), "prompts", len(expected), "known replies", flush=True)
    if smoke:
        return invoke(ROOT / "test.json", ids[:12], expected)
    rows, secs = invoke(dest, ids, expected)
    verify(cfg)
    c.save(dest, cfg, {"rows": rows, "seconds": secs}, lambda f: checked(panel, f))
    print("Verified", panel, len(rows), round(secs, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "memory-joint-build",
        BUILT,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
        (j.DONE, p.READY),
    )
    for panel in PANELS:
        deps = [
            BUILT,
            j.DONE,
            d.TEACHER,
            d.SEAL,
            d.INPUTS,
            *(b.marker(w, j.JOINT) for w in j.WIDTHS),
        ]
        if panel != WIDE:
            deps.append(marker(WIDE))
        if panel == REPEAT:
            v = d.previous
            deps.extend(
                [v.TEACHER, v.SEAL, v.INPUTS, v.marker(v.files.WIDE, v.files.JOINT)]
            )
        yield Work(
            "memory-joint-" + panel,
            marker(panel),
            (*j.c.d.job().command[:-2], SCRIPT.name, panel),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        task = sys.argv[1]
        if task == "build":
            build()
        elif task == "smoke":
            run(WIDE, True)
        else:
            run(task)
