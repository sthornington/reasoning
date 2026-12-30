"""Recompute an answer after one prompt change, holding the calculation fixed."""

import subprocess
import sys
from pathlib import Path

import dense_opening_rule as d
from binding_portable import checksum
from followups import row
from skills_probe import digest
from width_study import read

n, g, ref = d.n, d.g, d.ref
p, c = n.p, g.c
ROOT = d.ROOT / "replay"
EXE, READY = ROOT / "rebuild", ROOT / "ready.json"
COMMON, DUAL, LOCAL = ARMS = (d.m.FULL, n.z.START, ref.LOCAL)
MASKS = (1, 2, 3)
TITLES = {1: "count", 2: "negate", 3: "both"}
TITLE = "### Does the answer follow the new question or the previous calculation?"


def source():
    text = n.source()
    header = Path(__file__).with_suffix(".inc").read_text()

    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Check native decoder")
        text = text.replace(old, new)

    replace(
        "int main(int argc,char **argv) try {",
        header + "\nint main(int argc,char **argv) try {",
    )
    replace("    test_policy();", "    test_policy(); check_work();")
    replace(
        "while(std::cin>>round>>n) d.group(round,n);",
        'while(std::cin>>round>>n) {require(round==0,"Only native originals"); d.group(round,n);}\n    transfers(d);',
    )
    return text


def runtime():
    return {
        "entry": checksum(Path(__file__)),
        "source": digest(source()),
        "baseline": n.runtime(),
    }


def built(file=READY):
    data = c.load(file, runtime())
    if data != {"binary": checksum(EXE)}:
        raise ValueError("Changed executable")
    return data


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(parents=True, exist_ok=True)
    cpp = EXE.with_suffix(".cpp")
    cpp.write_text(source())
    p.p.BUILD.build(cpp, EXE)
    if (
        subprocess.check_output([str(EXE)], env=p.env(), text=True)
        != "Policy checked\n"
    ):
        raise ValueError("Native tests failed")
    c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def marker(arm):
    if arm not in ARMS:
        raise ValueError("Unknown original")
    return ROOT / (arm + ".json")


def check_groups(qs):
    if len(qs) != 224:
        raise ValueError("Expected 56 quartets")
    for i, q in enumerate(qs):
        for mask in MASKS:
            other = qs[i ^ mask]
            if (
                q.names != other.names
                or (q.answer == other.answer) != (mask == 3)
                or (q.required == other.required) != (mask == 2)
            ):
                raise ValueError("Broken group")


def layout(arm, panel):
    marker(arm)
    mod = d if arm == COMMON else ref
    spec, _, records = mod.checked(arm, panel)
    paths = (d.layout if arm == COMMON else ref.setup)(arm, panel)[-1]
    qs, ids, _ = panel
    check_groups(qs)
    if any(records[p.ORDERS[1]]["divergence"]):
        raise ValueError("Unstable original")
    doc = records[p.ORDERS[0]]
    if [v["uid"] for v in doc["rows"]] != [q.uid for q in qs] or g.live.BATCH != 12:
        raise ValueError("Different original order")
    cfg = {
        "native": built(),
        "registration": panel[2]["digest"],
        "baseline": read(mod.marker(arm))["digest"],
        "teacher": read(g.TEACHER)["digest"],
        "model": spec["model"],
        "adapter": spec["adapter"],
        "inputs": digest(ids),
        "opening": n.choice(arm) if arm == COMMON else -1,
        "arm": arm,
    }
    if [checksum(x) for x in paths] != [cfg["model"], cfg["adapter"]]:
        raise ValueError("Changed files")
    return cfg, paths, n.sequence(doc)


def encode(ids):
    if len(ids) != 224:
        raise ValueError("Bad prompt count")
    lines = []
    for i, x in enumerate(ids):
        if i % 12 == 0:
            lines.append(f"0 {min(12, len(ids) - i)}")
        lines.append(" ".join(map(str, [i, len(x), *x])))
    return "\n".join(lines) + "\n"


def decode(text):
    lines = iter(text.splitlines())
    if next(lines) != "READY":
        raise ValueError("Missing startup")

    def response(own=False):
        a, delta = p.prediction(next(lines))
        if delta not in ((0, 1) if own else (-1,)):
            raise ValueError("Missing replay check")
        return [a.text, a.tokens, a.done, a.state, delta]

    data = [[response()] for _ in range(224)]
    for start in range(0, 224, 12):
        for mask in range(4):
            for record in data[start : start + 12]:
                record.append(response(mask == 0))
    if list(lines) != ["VERIFIED"]:
        raise ValueError("Changed output count")
    return data


def validate(data, reference):
    if len(data) != len(reference) or not data:
        raise ValueError("Missing histories")
    for history, original in zip(data, reference, strict=True):
        if len(history) != 5 or history[0] != [*original, -1]:
            raise ValueError("Original inference mismatch")
        for i, (text, used, done, state, delta) in enumerate(history):
            if not (
                isinstance(text, str)
                and type(used) is int
                and 0 < used <= 768
                and type(done) is bool
                and (done or not text)
                and state == original[3]
                and delta in ((0, 1) if i == 1 else (-1,))
            ):
                raise ValueError("Unmatched work boundary")
        if history[1][-1] == 0 and history[1][:-1] != original:
            raise ValueError("Inconsistent replay")


def checked(arm, panel, file=None):
    cfg, _, original = layout(arm, panel)
    data = c.load(file or marker(arm), cfg)
    validate(data, original)
    return data


def run(arm):
    panel = g.study()
    if marker(arm).exists():
        return checked(arm, panel)
    cfg, paths, original = layout(arm, panel)
    log = marker(arm).with_suffix(".log")
    with log.open("w") as err:
        text = subprocess.check_output(
            [str(EXE), *map(str, paths), str(cfg["opening"])],
            input=encode(panel[1]),
            env=p.env(),
            text=True,
            stderr=err,
        )
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Unexpected placement")
    data = decode(text)
    validate(data, original)
    c.save(marker(arm), cfg, data, lambda file: checked(arm, panel, file))
    print(
        "Verified frozen calculation",
        arm,
        "replay mismatches",
        sum(x[1][-1] for x in data),
        flush=True,
    )


def summarize(qs, teacher, data, mask):
    if mask not in MASKS or len(qs) != len(teacher) or len(data) != len(qs):
        raise ValueError("Invalid exchange")
    answers = [q.answer.casefold() for q in qs]

    def prediction(i, index):
        r = data[i][index]
        return r[0].strip().casefold() if r[2] else ""

    original = {
        i for i, x in enumerate(answers) if x == teacher[i] and prediction(i, 0) == x
    }
    replay = {i for i in original if not data[i][1][-1]}

    def pairs(ids):
        return [
            (j, j ^ mask) for j in sorted(ids) if j < (j ^ mask) and j ^ mask in ids
        ]

    eligible = pairs(replay)
    source = target = neither = both = stuck = 0
    for i, j in eligible:
        a, b = prediction(i, mask + 1), prediction(j, mask + 1)
        forward = a == answers[j]
        backward = b == answers[i]
        both += forward and backward
        stuck += mask != 3 and a == answers[i] and b == answers[j]
        for output, x, y in ((a, i, j), (b, j, i)):
            if output == answers[y]:
                target += 1
            elif output == answers[x]:
                source += 1
            else:
                neither += 1
    return [len(pairs(original)), len(eligible), target, source, neither, both, stuck]


def report():
    if not READY.exists():
        return []
    lines = [
        TITLE,
        "",
        "This [calculation replay](ACTIVATIONS.md#can-the-model-revise-a-decision-after-it-finishes-calculating) changes the prompt while fixing the earlier work tokens. All cached activations are rebuilt. Common uses Self with one forced opening. The other files choose their own openings. This intervention gives no credit toward autonomous performance.",
        "",
    ]
    rows = []
    for arm in ARMS:
        if not marker(arm).exists():
            continue
        panel = g.study()
        data = checked(arm, panel)
        losses = sum(x[1][-1] for x in data)
        for mask in MASKS:
            stats = summarize(panel[0], g.teacher(panel), data, mask)
            if mask == 3:
                stats[3] = stats[-1] = "–"
            rows.append(row(arm, TITLES[mask], losses, *stats))
    if not rows:
        return lines + ["The replay measurements are pending.", ""]
    return lines + [
        "Replay changes count questions with any changed path after prefilling their own work. Shared pairs require both original decisions correct from teacher and student. Eligible also requires both replays to match. Each eligible pair contributes two directions. New, old and other count individual answers. Revised pairs require both new answers. Stuck pairs keep both earlier answers. When both count and clues change, old and new coincide and are counted under new.",
        "",
        "| File | Change | Replay changes /224 | Shared pairs | Eligible | New | Old | Other | Revised pairs | Stuck pairs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def jobs():
    from campaign import Work

    cmd = (*g.c.d.job().command[:-2], "dense_work_replay.py")
    yield Work("work-replay-build", READY, (*cmd, "build"), (n.READY,))
    for arm in ARMS:
        base = d.marker(arm) if arm == COMMON else ref.marker(arm)
        yield Work(
            "work-replay-" + arm, marker(arm), (*cmd, arm), (base, READY, g.TEACHER)
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
