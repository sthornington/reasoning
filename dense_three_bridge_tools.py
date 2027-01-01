"""Use the fixed residual connection on the actual multi-turn simulated evidence tasks."""

import asyncio
import sys
from pathlib import Path

import dense_scale_serving as s
import dense_three_bridge as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

j = b.j
SCRIPT = Path(__file__)
ROOT = b.ROOT / "tools"
EXE = ROOT / "respond"
BUILD = ROOT / "compiled.json"
ORDER = b.names(b.FRESH)


def code():
    text = b.CPP.read_text()
    i = text.index("        int n;")
    end = text.index("        std::vector<llama_token> reply;", i)
    return (
        text[:i]
        + """
        int bytes;
        check(bool(std::cin >> bytes) && bytes>0 && bytes<=8192,"Wrong input length");
        std::string prompt(bytes, ' ');
        for(char &c:prompt) {
            int value;
            check(bool(std::cin>>value) && value>0 && value<=255,"Invalid byte");
            c=char(value);
        }
        llama_token ids[512];
        int n=llama_tokenize(v,prompt.data(),bytes,ids,512,false,true);
        check(n>6 && n+budget<512 && ids[0]==1 && ids[1]==17,"Invalid tool prefix");
        for(int i=0;i<n;++i) prefix<<ids[i]<<' ';
        prefix<<'\\n';
        check(bool(prefix),"Failed to store tokenization");
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
        for(int i=0;i<n;++i) add(batch,ids[i],i,i==n-1);
"""
        + text[end:]
    )


def program():
    return code().replace(
        "    Bridge bridge;",
        '    std::ofstream prefix(std::string(argv[3])+".ids");\n    Bridge bridge;',
    )


def build_config():
    return {
        "driver": checksum(SCRIPT),
        "source": digest(program()),
        "engine": b.built(),
    }


def built(file=BUILD):
    old = j.c.load(file, build_config())
    if checksum(EXE) != old or EXE.with_suffix(".cpp").read_text() != program():
        raise ValueError("Changed evidence inference")
    return old


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(program())
    b.d.source.f.d.h.stage().z.RUNNER.build(cpp, EXE)
    j.c.save(BUILD, build_config(), checksum(EXE), built)


def marker(name):
    if name not in ORDER:
        raise ValueError("Unknown comparison")
    return ROOT / (name + ".json")


def config(name):
    return {
        "driver": checksum(SCRIPT),
        "program": built(),
        "vector": b.checked_files()["vectors"][name],
        "model": b.adapter(name)[1],
        "tasks": s.config(s.ALONE, s.f.ZERO),
        "catalog": checksum(s.g.h.x.h.SNAPSHOT),
    }


def labels(ids, n):
    dup = b.d.source.repeats(n)
    if (
        len(ids) != n + len(dup)
        or ids[n:] != [ids[i] for i in dup]
        or any(
            row[:2] != [1, 17]
            or row[-4:] != [34, 35, 6566, 1058]
            or len(row) >= 488
            or any(not 0 <= v < 131072 for v in row)
            for row in ids
        )
    ):
        raise ValueError("Invalid tool inputs")
    return ids[:n]


def batches(name, tag, index):
    return ROOT / f"{name}-{tag}-{index}.bin"


def collect(path, count):
    ids = [
        list(map(int, r.split()))
        for r in path.with_suffix(".ids").read_text().splitlines()
    ]
    items, sec, rss = b.parse(path.read_bytes(), count)
    return labels(ids, count), items, sec, rss


class Engine:
    def __init__(self, name, label):
        self.name = name
        self.label = label
        self.records = []

    def generate(self, requests, limit):
        if limit != 24 or not 0 < len(requests) <= 144 or len(self.records) >= 3:
            raise ValueError("Unrecognized tool round")
        rows = [list(s.s.mac_core.render(*request).encode()) for request in requests]
        size, _, paths = b.adapter(self.name)
        path = batches(self.name, self.label, len(self.records))
        tmp, _ = b.d.source.f.v.c.base.native.execute(
            size,
            paths,
            rows + [rows[i] for i in b.d.source.repeats(len(rows))],
            EXE,
            path,
            extra=(b.vector(self.name),),
        )
        Path(str(tmp) + ".ids").replace(path.with_suffix(".ids"))
        tmp.replace(path)
        _, items, _, _ = collect(path, len(rows))
        self.records.append(
            [digest(rows), checksum(path), checksum(path.with_suffix(".ids"))]
        )
        return [
            (text.strip() if tok[-1] == 2 else "", len(tok), tok[-1] == 2)
            for tok, text in items
        ]


def verify_panel(name, label, bench, doc, cat):
    panel = bench.panel()
    saved = doc["rows"]
    if len(saved) != len(panel) or not 1 <= len(doc["records"]) <= 3:
        raise ValueError("Missing tool actions")
    active = list(range(len(panel)))
    trace = []
    elapsed = 0.0
    tokens = []
    for i, record in enumerate(doc["records"]):
        if not active:
            raise ValueError("Unexpected additional round")
        inputs = [
            list(
                s.s.mac_core.render(
                    *bench.render(
                        panel[ix],
                        [r[:2] for r in saved[ix]["actions"][:i]],
                        cat,
                        bench.book,
                    )
                ).encode()
            )
            for ix in active
        ]
        path = batches(name, label, i)
        if record != [
            digest(inputs),
            checksum(path),
            checksum(path.with_suffix(".ids")),
        ]:
            raise ValueError("Different prompt or action")
        ids, items, sec, _ = collect(path, len(active))
        elapsed += sec
        remaining = []
        for ix, prompt, (reply, text) in zip(active, ids, items, strict=True):
            done = reply[-1] == 2
            actual = s.g.e.parse(text.strip() if done else "", done, bench.book)
            if [*actual, len(reply)] != saved[ix]["actions"][i]:
                raise ValueError("Tool action changed")
            trace.append([prompt, reply[0], 0, len(prompt)])
            tokens.append(reply)
            if actual[0] in ("web", "facts") and i < 2:
                remaining.append(ix)
            elif len(saved[ix]["actions"]) != i + 1:
                raise ValueError("Extra action")
        active = remaining
    if active:
        raise ValueError("Missing tool turn")
    return trace, tokens, elapsed


def checked(name, file=None):
    doc = j.c.load(file or marker(name), config(name))
    cat = read(s.g.h.x.h.SNAPSHOT)
    traces = []
    replies = {}
    seconds = 0.0
    for label, bench in s.PANELS:
        trace, replies[label], sec = verify_panel(name, label, bench, doc[label], cat)
        traces.append(trace)
        seconds += sec
    seq = s.validate(s.ALONE, traces, doc)
    if [x[0] for x in seq] != s.reference_ids():
        raise ValueError("Different initial requests")
    scores = {
        "first": s.g.t.task.score(
            doc["first"]["rows"], "direct", cat, keep_reading=True
        ),
        "second": s.g.score(doc["second"]["rows"], "direct"),
    }
    groups = s.live.joint.categories("direct", scores)
    hits = {"search": groups["All searches"][1], "reading": groups["All readings"][1]}
    if name == b.RESET:
        _, prior, old, _, before = checked(b.PAD)
        if (
            replies != before
            or seq != prior
            or any(doc[k]["rows"] != old[k]["rows"] for k, _ in s.PANELS)
        ):
            raise ValueError("Tool histories changed on restoration")
    return hits, seq, doc, seconds, replies


def run(name):
    path = marker(name)
    if path.exists():
        return checked(name)
    cfg = config(name)
    _, ref, paths = b.adapter(name)
    b.g.tr.r.t.a.verify(ref, paths)
    data = {}
    for label, bench in s.PANELS:
        engine = Engine(name, label)
        rows = asyncio.run(bench.evaluate(engine, "direct"))
        data[label] = {"rows": rows, "records": engine.records}
    b.g.tr.r.t.a.verify(ref, paths)
    j.c.save(path, cfg, data, lambda file: checked(name, file))
    print("Verified full evidence histories", name, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "three-bridge-tools-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (b.BUILD,),
    )
    deps = [BUILD, b.READY, b.marker(b.DEV, b.RESET), s.VERIFY]
    for name in ORDER:
        path = marker(name)
        yield Work(
            "three-bridge-tools-" + name,
            path,
            (*j.c.d.job().command[:-2], SCRIPT.name, name),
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
