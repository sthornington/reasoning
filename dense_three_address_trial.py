"""One learned hard attention head for model-selected contiguous copies."""

import sys
from functools import cache
from pathlib import Path

import dense_three_address_fit as f
import dense_three_fifth_trial as prior
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, b, j = f.trace.t, f.trace.b, f.j
card, word, pairs = prior.card, f.word, f.trace.pairs
SCRIPT = Path(__file__)
HEADER = SCRIPT.with_name("dense_three_address.h")
BUILD = f.ROOT / "build.json"
MAIN, TOOLS = "commands", "tools"
N = 288 + prior.N


def program(mode):
    if mode not in (MAIN, TOOLS):
        raise ValueError("Unknown runner")
    text = t.program(7) if mode == MAIN else prior.evidence.source(7)

    def change(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Changed native template " + old)
        text = text.replace(old, new)

    change("    int stage=0;", HEADER.read_text() + "\n    int stage=0;")
    change("check(f && f.peek()", "read_head(f);\n        check(f && f.peek()")
    change(
        "    if(ask) return read || write;",
        """
    auto &head=*static_cast<Bridge*>(data);
    const bool address=!std::strcmp(t->name,head.layer==6 ? "l_out-6" : "l_out-12");
    const bool query=!std::strcmp(t->name,"ffn_swiglu-18");
    if(ask) return read || write || address || query;
    if(address || query) {head.observe(t,address); return true;}""",
    )
    change(
        "llama_memory_clear(llama_get_memory(ctx), true);",
        "llama_memory_clear(llama_get_memory(ctx), true);\n        bridge.history.clear(); bridge.scores.clear();",
    )
    if mode == MAIN:
        change(
            "add(batch, t, i, i == n - 1);",
            "bridge.history.push_back(t); add(batch, t, i, i == n - 1);",
        )
    else:
        change(
            "for(int i=0;i<n;++i) add(batch,ids[i],i,i==n-1);",
            "for(int i=0;i<n;++i) {bridge.history.push_back(ids[i]); add(batch,ids[i],i,i==n-1);}",
        )
    change("bridge.stage=0;", "bridge.stage=0; bridge.slot=-2;")
    change(
        "reply.push_back(best);",
        "best=bridge.choose(p,best);\n            reply.push_back(best);",
    )
    change(
        "add(batch, best, n + step, true);",
        "bridge.history.push_back(best); add(batch, best, n + step, true);",
    )
    return text


def binary(mode):
    if mode not in (MAIN, TOOLS):
        raise ValueError("Wrong mode")
    return f.ROOT / ("native-" + mode)


def spec():
    return {
        "driver": checksum(SCRIPT),
        "source": [digest(program(m)) for m in (MAIN, TOOLS)],
        "runners": [t.built(), prior.evidence.built()],
    }


def built(file=BUILD):
    doc = j.c.load(file, spec())
    for mode in (MAIN, TOOLS):
        exe = binary(mode)
        if doc[mode] != checksum(exe) or exe.with_suffix(".cpp").read_text() != program(
            mode
        ):
            raise ValueError("Changed address runner")
    return doc


def build():
    if BUILD.exists():
        return built()
    f.ROOT.mkdir(parents=True, exist_ok=True)
    cfg = spec()
    doc = {}
    for mode in (MAIN, TOOLS):
        exe = binary(mode)
        src = exe.with_suffix(".cpp")
        src.write_text(program(mode))
        b.d.source.f.d.h.stage().z.RUNNER.build(src, exe)
        doc[mode] = checksum(exe)
    j.c.save(BUILD, cfg, doc, built)


@cache
def inputs():
    seq = pairs.checked()
    supplied = [
        x + pairs.s.WORDS[q["gold"]] + [1032]
        for x, (q, _, _) in zip(seq, pairs.examples(), strict=True)
    ]
    total = seq + supplied + prior.inputs(prior.PANEL)
    if (
        len(total) != N
        or len(set(map(tuple, total))) != N
        or N + len(b.d.source.repeats(N)) > 1440
        or max(map(len, total)) >= 488
    ):
        raise ValueError("Invalid comparison set")
    return total


def marker(arm):
    if arm not in f.ORDER:
        raise ValueError("Unknown address intervention")
    return f.ROOT / ("run-" + arm + ".json")


def config(arm):
    return {
        "runner": built(),
        "deployment": word.deployment(word.PLUS)[1],
        "fit": read(f.READY)["digest"],
        "vector": f.checked()["files"][f.BASE if arm == f.RESET else arm],
        "arm": arm,
        "inputs": digest(inputs()),
        "reference": read(card.marker(card.edit.BASE))["digest"],
    }


def checked(arm, file=None):
    path = marker(arm)
    doc = j.c.load(file or path, config(arm))
    raw = path.with_suffix(".bin")
    if checksum(raw) != doc["sha"] or not 0 < doc["seconds"] < 7200:
        raise ValueError("Corrupt run")
    out = b.parse(raw.read_bytes(), N)
    if arm == f.BASE:
        ref = card.checked(card.edit.BASE)[0]
        if (
            out[0][288 : 288 + 624]
            != [ref[i] for i in prior.earlier()] + ref[card.route.COUNT :]
        ):
            raise ValueError("Zero-gain runner changed earlier answers")
    if arm == f.RESET and out[0] != checked(f.BASE)[0]:
        raise ValueError("Address rollback failed")
    return out


def run(arm):
    path = marker(arm)
    if path.exists():
        return checked(arm)
    cfg = config(arm)
    n, ref, files, _ = word.deployment(word.PLUS)
    verify = t.c.tr.r.t.a.verify
    verify(ref, files)
    seq = inputs()
    tmp, sec = t.execute(
        n,
        files,
        seq + [seq[i] for i in b.d.source.repeats(N)],
        binary(MAIN),
        path,
        f.path(arm),
    )
    verify(ref, files)
    record = {"sha": checksum(tmp), "seconds": sec}
    tmp.replace(path.with_suffix(".bin"))
    j.c.save(path, cfg, record, lambda file: checked(arm, file))
    print("Verified copy head", arm, N, round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield f.job()
    yield Work(
        "address-native",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (t.BUILD, prior.evidence.BUILD),
    )
    deps = [BUILD, f.READY, card.marker(card.edit.BASE)]
    for arm in f.ORDER:
        path = marker(arm)
        yield Work(
            "address-generate-" + arm,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
