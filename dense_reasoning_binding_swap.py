"""Intervene on the eight candidate units under actual rule and signal changes."""

import math
import random
import struct
import subprocess
import sys
from functools import cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory, TemporaryFile

import dense_reasoning_binding_transfer as test
import rule_timed
from binding_portable import checksum
from width_study import read

e, g = test.edit, test.g
t, k = e.t, e.k
SCRIPT = Path(__file__)
ROOT = test.ROOT / "causal"
IDS = ROOT / "ids.json"
SRC = ROOT / "intervene.cpp"
EXE = ROOT / "intervene"
ARMS = (e.PARENT, e.f.PRODUCT, e.f.DIRECT)
ROWS = 384
EDITS = (
    "original",
    "signal",
    "relabel",
    "reverse",
    "signal-relabel",
    "matched reverse",
    "matched joint",
)
SEED = 70192877


def source():
    raw = e.d.c.t.probe.CPP.read_text()
    i = raw.index("    verify(argc==4")
    j = raw.index("    std::ofstream out(")
    a = raw.index("        auto original=evaluate(")
    z = raw.index("    std::string extra;")
    code = (
        raw[:i].replace("Rows=96", f"Rows={ROWS}")
        + """
    verify(argc==3,"Expected GGUF and output");
    std::vector<Input> pool(Rows);
    std::array<int,8> ids;
    for (int &j:ids) verify(bool(std::cin>>j) && j>=0 && j<Width,"Bad channel");
    int a,b;
    verify(bool(std::cin>>a>>b) && a!=b && std::min(a,b)>=0 && std::max(a,b)<Vocab,"Bad probes");
"""
        + raw[j:a]
        .replace("argv[3]", "argv[2]")
        .replace(
            "for (int row=0;row<Rows;++row)",
            "for (int pass=0;pass<2;++pass) for (int row=0;row<Rows;++row)",
        )
        + """
        auto original=evaluate(nullptr);
        auto local=tap.x;
        auto h=tap.h;
        if (!pass) {pool[row]=local; continue;}
        verify(pool[row]==local,"Replay changed");
        auto partner=[&](int label,int signal){return ((row/48)^label)*48+((row%48)^signal);};
        auto emit=[&](const std::vector<float> &v,double dist) {
            float item[]={float(std::max_element(v.begin(),v.end())-v.begin()),v[a]-v[b],float(dist)};
            out.write(reinterpret_cast<const char *>(item),sizeof(item));
        };
        emit(original,0);
        auto intervene=[&](int peer,double norm=-1) {
            auto donor=local;
            double size=0;
            for(int j:ids) {
                double dx=double(pool[peer][j])-local[j];
                size+=dx*dx;
            }
            verify(size>0 && std::isfinite(size),"Empty swap");
            double scale=norm<0 ? 1 : norm/std::sqrt(size), moved=0;
            for(int j:ids) {
                donor[j]=norm<0 ? pool[peer][j] : float(local[j]+scale*(double(pool[peer][j])-local[j]));
                double dx=double(donor[j])-local[j];
                moved+=dx*dx;
            }
            if(norm>=0) verify(std::abs(std::sqrt(moved)-norm)<1e-4*norm,"Unequal control");
            auto scores=evaluate(&donor);
            verify(tap.x==local,"Upstream input changed");
            emit(scores,std::sqrt(moved));
            return std::sqrt(moved);
        };
        double signal=intervene(partner(0,1));
        double label=intervene(partner(1,0));
        intervene(partner(2,0));
        intervene(partner(1,1));
        intervene(partner(2,0),label);
        intervene(partner(1,1),signal);
        verify(evaluate(nullptr)==original && local==tap.x && h==tap.h,"Failed activation rollback");
        verify(bool(out),"Missing scores");
        if ((row+1)%48==0) std::cout<<"Restored "<<row+1<<" probes"<<std::endl;
    }
"""
        + raw[z:]
    )
    if code.count("pass<2") != 1 or f"Rows={ROWS}" not in code:
        raise ValueError("Changed native runtime")
    return code


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown gated model")
    return ROOT / (arm + ".json")


@cache
def inventory():
    rows = []
    for group in test.SETS:
        panel = test.game(group)
        for layout in g.LAYOUTS:
            for v in panel.cases(layout, g.b.FORMS[0]):
                rows.append((g.q.follow(v), v.target))
    if len(rows) != ROWS or len({key for key, _ in rows}) != ROWS:
        raise ValueError("Incomplete game panel")
    for i, (_, label) in enumerate(rows):
        for layout, side, changes in (
            (0, 1, True),
            (1, 0, True),
            (2, 0, False),
            (1, 1, False),
        ):
            peer = ((i // 48) ^ layout) * 48 + ((i % 48) ^ side)
            if (rows[peer][1] != label) != changes:
                raise ValueError("Changed donor meaning")
    return rows


@cache
def inputs():
    return {
        "driver": checksum(SCRIPT),
        "program": e.b.digest(source()),
        "cases": e.b.digest(inventory()),
        "reference": [
            test.game(group).checked(g.BASE)["inputs"] for group in test.SETS
        ],
        "fit": read(e.DONE)["digest"],
    }


def tokens(file=None):
    info = e.b.ref.STORE.load(file or IDS, inputs())
    if info["program"] != checksum(EXE) or SRC.read_text() != source():
        raise ValueError("Different native swap program")
    lookup = {}
    for group, digest in zip(test.SETS, inputs()["reference"], strict=True):
        data = info[group]
        if e.b.digest(data) != digest:
            raise ValueError("Changed scanner or exit tokens")
        lookup.update(zip(test.game(group).prompts(), data, strict=True))
    return [lookup[key] for key, _ in inventory()]


def prepare():
    if IDS.exists():
        return tokens()
    cfg = inputs()
    ROOT.mkdir(parents=True, exist_ok=True)
    SRC.write_text(source())
    rule_timed.build(SRC, EXE)
    doc = {"program": checksum(EXE)}
    with g.e.temporary_model(g.BASE) as (file, sha), TemporaryFile(mode="w+b") as log:
        if sha != g.e.s.meta(k.MAIN)["sha256"]:
            raise ValueError("Unexpected tokenizer parent")
        with g.cpu.mac_core.server(
            file, str(g.cpu.EXE), slots=g.cpu.SLOTS, log=log, show_buffers=True
        ) as client:
            for group in test.SETS:
                doc[group] = [client.tokens(*v) for v in test.game(group).prompts()]
    e.b.ref.STORE.save(IDS, cfg, doc, tokens)
    return tokens()


@cache
def config(arm):
    marker(arm)
    tokens()
    models = {test.game(group).checked(arm)["model"] for group in test.SETS}
    if len(models) != 1:
        raise ValueError("Different files for same intervention")
    return {
        "ids": read(IDS)["digest"],
        "arm": arm,
        "model": models.pop(),
        "channels": e.checked()["channels"][:8],
    }


def checked(arm, file=None):
    data = e.b.ref.STORE.load(file or marker(arm), config(arm))
    if len(data) != ROWS:
        raise ValueError("Missing swaps")
    for row in data:
        if (
            len(row) != len(EDITS)
            or row[0][2] != 0
            or any(
                type(idx) != int
                or not 0 <= idx < 131072
                or not math.isfinite(z)
                or not 0 <= distance < 1e8
                for idx, z, distance in row
            )
            or min(v[2] for v in row[1:]) <= 0
            or any(
                not math.isclose(row[a][2], row[b][2], rel_tol=1.1e-4)
                for a, b in ((1, 6), (2, 5))
            )
        ):
            raise ValueError("Bad matched intervention")
    return data


def run(arm):
    dest = marker(arm)
    if dest.exists():
        return checked(arm)
    cfg = config(arm)
    codes = [v for _, v in t.requests()[:2]]
    if [v for _, v in t.examples()[0][:2]] != ["A", "B"]:
        raise ValueError("Wrong margin convention")
    header = " ".join(map(str, [*cfg["channels"], *codes])) + "\n"
    requests = "".join(" ".join(map(str, [len(row), *row])) + "\n" for row in tokens())
    with TemporaryDirectory(dir="/dev/shm") as work:
        out = Path(work) / "scores"
        with test.runtime(arm).temporary_model(arm) as (file, sha):
            if sha != cfg["model"]:
                raise ValueError("Different gated deployment")
            subprocess.run(
                [EXE, file, out], input=header + requests * 2, text=True, check=True
            )
        raw = out.read_bytes()
    if len(raw) != 12 * ROWS * len(EDITS):
        raise ValueError("Truncated probe")
    values = []
    for idx, gap, distance in struct.iter_unpack("<3f", raw):
        if not idx.is_integer():
            raise ValueError("Malformed token")
        values.append([int(idx), gap, distance])
    data = [values[j : j + len(EDITS)] for j in range(0, len(values), len(EDITS))]
    e.b.ref.STORE.save(dest, cfg, data, lambda f: checked(arm, f))
    return checked(arm)


def summarize(data, labels):
    """Group all layouts and both signals before resampling a room."""
    if len(data) != len(labels) or len(data) != 192:
        raise ValueError("Expected one vocabulary")

    def gap(i, j):
        return data[i][j][1] * (1 if labels[i] == "A" else -1)

    for name, opposite, same in (("signal", 1, 6), ("relabel", 2, 5)):
        paired = []
        for room in range(24):
            rows = [
                layout * 48 + room * 2 + side
                for layout in range(4)
                for side in range(2)
            ]
            paired.append(mean(gap(i, same) - gap(i, opposite) for i in rows))
        rng = random.Random(SEED)
        boot = sorted(mean(rng.choices(paired, k=24)) for _ in range(1000))
        yield name, mean(paired), boot[24], boot[974], sum(x > 0 for x in paired)


def jobs():
    from campaign import Work

    cmd = ("flock", ".local/gpu.lock", "python3", "-Bu", SCRIPT.name)
    for arm in ("tokens", *ARMS):
        prep = arm == "tokens"
        yield Work(
            "reasoning-binding-swap-" + arm,
            IDS if prep else marker(arm),
            (*cmd, arm),
            (
                *(
                    test.game(group).marker(g.BASE if prep else arm)
                    for group in test.SETS
                ),
                e.DONE if prep else IDS,
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "tokens":
            prepare()
        else:
            run(sys.argv[1])
        print("Verified native gated swaps", sys.argv[1])
