"""Factor a storage edit into its input, feed-forward and final readout changes."""

import subprocess
import sys
from pathlib import Path

import rule_vote_bits_probe as p
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

v = p.v
SOURCE = Path("rule_vote_bits_head.cpp")
HEAD = p.ROOT / "score"
LENS = {6: v.PARENT, 3: v.TABLE}
CONDITIONS = {
    v.PARENT: (6, "original"),
    v.GUIDED: (3, "guided"),
    v.FFN: (6, "guided"),
    v.TABLE: (3, "original"),
    v.SHUFFLE: (3, "shuffled"),
    v.reset: (6, "original"),
}


def build():
    lib = p.cpu.runner.BUILD
    if not HEAD.is_file():
        HEAD.parent.mkdir(exist_ok=True, parents=True)
        tmp = HEAD.with_suffix(".compile")
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-Wall",
                "-O3",
                f"-I{lib.LIB / 'ggml/include'}",
                f"-L{lib.BIN}",
                f"-Wl,-rpath,{lib.BIN}",
                str(SOURCE),
                "-lggml-cpu",
                "-lggml-base",
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(HEAD)
        write(
            HEAD.with_suffix(".build"),
            {"source": checksum(SOURCE), "binary": checksum(HEAD)},
        )
    return binary()


def binary():
    info = {"source": checksum(SOURCE), "binary": checksum(HEAD)}
    if read(HEAD.with_suffix(".build")) != info:
        raise ValueError("Rebuild changed scorer")
    return info


def replay(model, raw, n, bits):
    out = subprocess.check_output([HEAD, model, raw, str(n), str(bits)], text=True)
    data = [list(map(float, line.split())) for line in out.splitlines()]
    if len(data) != n:
        raise ValueError("Missing readout")
    for r in data:
        p.native.winner(r)
    return data


def dest(k):
    return p.marker(k).with_suffix(".scores")


def config(k):
    return {
        "model": read(v.DONE)["digest"],
        "observations": read(p.marker(k))["digest"],
        "scorer": binary(),
        "tables": {str(i): p.config(key)["model"] for i, key in LENS.items()},
    }


def verified(k, file=None):
    observations = p.checked(k)
    doc = read(file or dest(k))
    data = doc["data"]
    if (
        doc["config"] != config(k)
        or doc["digest"] != digest(data)
        or set(data) != {"3", "6"}
    ):
        raise ValueError("Inconsistent projections")
    p.native.verify(data[str(CONDITIONS[k][0])], observations)
    scores = {int(b): [p.native.winner(r) for r in rows] for b, rows in data.items()}
    if any(len(s) != len(observations) for s in scores.values()):
        raise ValueError("Unpaired replay")
    if k == v.reset and (
        scores != verified(v.PARENT) or data != read(dest(v.PARENT))["data"]
    ):
        raise ValueError("Different restored logits")
    return scores


def score(k):
    if not dest(k).exists():
        n = len(p.checked(k))
        cfg = config(k)
        data = {}
        for bits, key in LENS.items():
            file = p.files(key)[0]
            if checksum(file) != cfg["tables"][str(bits)]:
                raise ValueError("Changed table")
            data[str(bits)] = replay(file, p.marker(k).with_suffix(".bin"), n, bits)
        tmp = dest(k).with_suffix(".scoring")
        write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
        verified(k, tmp)
        tmp.replace(dest(k))
    return verified(k)


def hits(winners):
    return {
        i
        for i, (x, (_, y)) in enumerate(zip(winners, p.samples(), strict=True))
        if x == y
    }


def metrics(parent, now):
    first = set(range(36))
    prior = hits(parent)
    success = hits(now)
    changed = {i for i, (a, b) in enumerate(zip(parent, now, strict=True)) if a != b}
    return [
        len(success & first),
        len((success - prior) & first),
        len((prior - success) & first),
        sum(set(range(i, i + 3)) <= success for i in range(0, 36, 3)),
        len(success - first),
        len((success - prior) - first),
        len((prior - success) - first),
        len(changed),
    ]


def report():
    if not dest(v.PARENT).exists():
        return []
    baseline = verified(v.PARENT)[6]
    rows = []
    for k in p.ORDER:
        if not dest(k).exists():
            continue
        data = verified(k)
        table, ffn = CONDITIONS[k]
        for bits, tokens in data.items():
            rows.append(
                row(
                    k,
                    ffn,
                    table,
                    bits,
                    "Native" if bits == table else "Replay",
                    *metrics(baseline, tokens),
                )
            )
    return [
        "### Where does lower precision change the first token?",
        "",
        "Each row uses the same twelve held stations, three measurements per station and one request for missing evidence. Input and output give the shared vocabulary precision. [Replay](ACTIVATIONS.md#does-the-vocabulary-change-how-the-model-reads-or-how-it-answers) keeps the final normalized state fixed and switches only the output table. Native rows use the deployed weights. On every native row the replay must reproduce the leading verdict and competitor scores within 0.00001 and the exact winning token across all 131,072 entries. Changes and losses use the original 1.62 GB parent as reference. This small CPU diagnostic only tests the first token.",
        "",
        "| File | Feed-forward | Input | Output | Readout | Verdicts /36 | Won | Lost | Triples /12 | Tools /12 | Won | Lost | Changed /48 |",
        "|---|---|---:|---:|---|" + "---:|" * 8,
        *rows,
        "",
    ]


if __name__ == "__main__":
    build()
    for key in sys.argv[1:] or p.ORDER:
        if p.marker(key).exists():
            score(key)
    print(*report(), sep="\n")
