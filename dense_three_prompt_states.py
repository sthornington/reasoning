"""Compress all earlier prompt positions in RAM, preserving exact last-token controls."""

import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import dense_three_early_rank as rank
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

states = rank.states
SCRIPT = Path(__file__)
ROOT = states.ROOT / "reading"
BUILD, EXE = ROOT / "native.json", ROOT / "reading"
READY = ROOT / "statistics.json"
BUCKETS, COPIES = 16, 2
COLUMNS = sum(states.WIDTHS)
STRIDE = states.STRIDE + 4 * BUCKETS * COPIES * COLUMNS


def program():
    text = states.program()
    extra = """
    static constexpr size_t columns=COLS, buckets=BINS, copies=REPS;
    std::vector<float> sketch, block;
    size_t row=0;
    void collect(ggml_tensor *t,size_t n) {
        const auto positions=history.size();
        check(positions>1 && ggml_nelements(t)==int64_t(positions*n),"Prompt was split");
        block.resize(n*positions);
        ggml_backend_tensor_get(t,block.data(),0,block.size()*sizeof(float));
        for(auto x:block) check(std::isfinite(x),"Bad input to sketch");
        const float scale=1.0f/std::sqrt(float(positions-1));
        // A row hashes into the same signed bucket across every group and block.
        for(size_t r=0;r<copies;r++) for(size_t i=0;i+1<positions;i++) {
            uint64_t z=1+((r*ROWS+row)*512+i);
            z+=0x9e3779b97f4a7c15ULL;
            z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
            z=(z^(z>>27))*0x94d049bb133111ebULL;
            z=z^(z>>31);
            const size_t h=z%buckets;
            const float alpha=(z&0x8000000000000000ULL) ? -scale:scale;
            float *out=sketch.data()+(r*buckets+h)*columns+used;
            for(size_t k=0;k<n;k++) out[k]+=alpha*block[i*n+k];
        }
    }
"""
    extra = (
        extra.replace("COLS", str(COLUMNS))
        .replace("REPS", str(COPIES))
        .replace("BINS", str(BUCKETS))
        .replace("ROWS", str(states.N))
    )
    start = """
        constexpr int repeats[]={INDEX};
        check(j<COUNT,"Unexpected reading row");
        bridge.row=j<NROWS ? j : repeats[j-NROWS];
        bridge.sketch.assign(bridge.columns*bridge.buckets*bridge.copies,0.0f);
"""
    start = (
        start.replace("INDEX", ",".join(map(str, states.REPEATS)))
        .replace("NROWS", str(states.N))
        .replace("COUNT", str(states.N + len(states.REPEATS)))
    )
    for old, new in (
        ("    int observed=0;", extra + "    int observed=0;"),
        ("        head.used+=n;", "        head.collect(t,n); head.used+=n;"),
        ("        bridge.observed=0;", start + "        bridge.observed=0;"),
        (
            '        check(bool(raw), "Write failed");',
            """        raw.write(reinterpret_cast<const char*>(bridge.sketch.data()),bridge.sketch.size()*sizeof(float));
        check(bool(raw), "Write failed");""",
        ),
    ):
        if text.count(old) != 1:
            raise ValueError("Unexpected capture engine")
        text = text.replace(old, new)
    return text


@cache
def native():
    z = isolated(states.pilot.runner.prior.base.fresh.logic.native)
    z.ROOT, z.EXE, z.BUILD, z.SCRIPT, z.program = ROOT, EXE, BUILD, SCRIPT, program
    built = z.built
    z.built = lambda file=BUILD: built(file)
    return z


def extractor(directory):
    z = isolated(states)
    z.SCRIPT, z.EXE, z.READY = SCRIPT, EXE, directory / "sketch.json"
    z.native, z.STRIDE, z.inputs = native, STRIDE, states.inputs
    check = z.checked
    z.checked = lambda file=z.READY: check(file)
    return z


def same(before, after):
    with before.open("rb") as a, after.open("rb") as b:
        for k in range(states.N + len(states.REPEATS)):
            b.seek(STRIDE * k)
            ref = a.read(states.STRIDE)
            if len(ref) != states.STRIDE or b.read(states.STRIDE) != ref:
                raise ValueError("Final position changed")


def config():
    return {
        "driver": checksum(SCRIPT),
        "prior": checksum(states.SCRIPT),
        "controls": read(states.READY)["digest"],
        "ranking": read(rank.READY)["digest"],
        "native": native().built(),
        "buckets": BUCKETS,
        "copies": COPIES,
    }


def run():
    if READY.is_file():
        import dense_three_prompt_rank as summary

        return summary.checked()
    native().build()
    previous = states.checked()
    cfg = config()
    with TemporaryDirectory(dir="/dev/shm", prefix="reason-reading-") as tmp:
        z = extractor(Path(tmp))
        z.run()
        path = z.checked()
        same(previous, path)
        print("Verified exact final states and comparisons", flush=True)
        if cfg != config():
            raise ValueError("Changed extraction")
        env = {**os.environ, "READING_DIRECTORY": tmp}
        subprocess.run(["./run-block-cut", "--prompt-statistics"], env=env, check=True)
        import dense_three_prompt_rank as summary

        doc = summary.checked()
        if doc["raw"] != checksum(path) or cfg != config():
            raise ValueError("Wrong capture identity")
    print("Verified statistics and released temporary sketches", flush=True)


def job():
    from campaign import Work

    return Work(
        "prompt-products",
        READY,
        ("flock", ".local/prompt-products.lock", "python3", "-B", SCRIPT.name),
        (states.READY, rank.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native().build()
            native().built()
        elif len(sys.argv) == 1:
            run()
        else:
            raise ValueError("Unknown task")
