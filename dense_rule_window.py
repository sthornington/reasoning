"""Exchange short work intervals and their complements at a common release step."""

import math
import subprocess
import sys
from pathlib import Path

import dense_rule_fork as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

r, c, p = f.r, f.c, f.p
ROOT = f.ROOT / "window"
EXE, READY = ROOT / "window", ROOT / "ready.json"
WIDTH = 16
INSERT = ("first", "middle", "last")
RESTORE = tuple("restore " + s for s in INSERT)
MODES = ("own", "half", *INSERT, *RESTORE)


def source():
    text = f.n.source()

    def replace(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError("Check native runner")
        text = text.replace(old, new)

    main = "int main(int argc,char **argv) try {"
    head = Path(f.__file__).with_suffix(".inc").read_text()
    head += Path(__file__).with_suffix(".inc").read_text()
    replace(main, head + "\n" + main)
    replace("    test_policy();", "    test_policy(); check_fork(); check_window();")
    replace(
        "    int round,n;\n    while(std::cin>>round>>n) d.group(round,n);",
        "    experiment(d);",
    )
    return text


def runtime():
    return {
        "native": f.n.runtime(),
        "source": digest(source()),
        "driver": checksum(Path(__file__)),
    }


def built(path=READY):
    meta = c.load(path, runtime())
    if meta != {"binary": checksum(EXE)}:
        raise ValueError("Window binary changed")
    return meta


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
        raise ValueError("Window policy check failed")
    c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def marker(arm):
    r.marker(arm)
    return ROOT / (arm + ".json")


def select(qs, spans):
    if len(qs) != len(spans) or len(qs) % 2:
        raise ValueError("Unpaired reference")
    ids = []
    for j in range(0, len(qs), 2):
        if spans[j][1:3] != spans[j + 1][1:3]:
            raise ValueError("Mismatched fork")
        if spans[j][1] < 0 or (spans[j][2] + 1) // 2 < WIDTH * 3:
            continue
        if all(
            spans[i][0][2]
            and spans[i][0][0].strip().casefold() == qs[i].answer.casefold()
            for i in (j, j + 1)
        ):
            ids.extend([j, j + 1])
    return ids


def setup(arm, panel):
    span = f.checked(f.SPAN, arm, panel)
    ids = select(panel[0], span)
    cfg, files, original = r.layout(arm, panel)
    if [x[0] for x in span] != original:
        raise ValueError("Changed original")
    cfg.update(
        selection=ids,
        modes=list(MODES),
        width=WIDTH,
        runner=built(),
        code=runtime(),
        span=read(f.marker(f.SPAN, arm))["digest"],
    )
    return cfg, files, span


def encode(ids, prompts):
    first = r.encode(prompts)
    repeat = "".join(
        "1" + s[1:] if j % (f.LANES + 1) == 0 else s
        for j, s in enumerate(first.splitlines(keepends=True))
    )
    return " ".join(map(str, [len(ids), *ids])) + "\n" + first + repeat


def decode(text, ids, span):
    lines = iter(text.splitlines())
    if next(lines) != "READY" or [f.response(lines) for _ in span] != [
        x[0] for x in span
    ]:
        raise ValueError("Original replay changed")
    data = []
    for j in ids:
        tag, idx, pos, avail, release = next(lines).split()
        if tag != "WINDOW" or int(idx) != j:
            raise ValueError("Changed direction")
        obs = []
        for k in range(len(MODES)):
            tag, mode, changed, cost = next(lines).split()
            if tag != "EDIT" or int(mode) != k:
                raise ValueError("Changed intervention")
            obs.append([int(changed), float(cost), f.response(lines)])
        data.append([j, int(pos), int(avail), int(release), obs])
    for item in span:
        pred, diff = p.prediction(next(lines))
        if diff or [pred.text, pred.tokens, pred.done, pred.state] != item[0]:
            raise ValueError("Rollback failed")
    if list(lines) != ["VERIFIED"]:
        raise ValueError("Missing verification")
    validate(data, ids, span)
    return data


def validate(data, ids, span):
    if len(ids) % 2 or len(data) != len(ids):
        raise ValueError("Incomplete subset")
    for num, (j, record) in enumerate(zip(ids, data, strict=True)):
        idx, pos, avail, release, obs = record
        length = (avail + 1) // 2
        if (
            not all(type(x) is int for x in record[:4])
            or idx != j
            or [pos, avail] != span[j][1:3]
            or pos < 0
            or length < 3 * WIDTH
            or release != pos + length
            or len(obs) != len(MODES)
        ):
            raise ValueError("Changed window")
        if (
            obs[0] != [0, 0, span[j][0]]
            or obs[1][2] != span[j][7]
            or not 1 <= obs[1][0] <= length
        ):
            raise ValueError("Native reference mismatch")
        for changed, cost, reply in obs:
            name, used, done, state = reply
            if (
                type(changed) is not int
                or not 0 <= changed <= obs[1][0]
                or type(cost) not in (int, float)
                or not math.isfinite(cost)
                or cost < 0
                or type(name) is not str
                or type(done) is not bool
                or type(used) is not int
                or not release < used <= 768
                or (not done and name)
                or state not in ("closed", "early", "limit")
                or state == "limit"
                and used <= 744
            ):
                raise ValueError("Invalid interval response")
            for base in obs[:2]:
                if changed == base[0] and [changed, cost, reply] != base:
                    raise ValueError("Identical history changed")
        if (
            not 1 <= obs[2][0] <= WIDTH
            or sum(x[0] for x in obs[2:5]) > obs[1][0]
            or any(
                a[0] > WIDTH or a[0] + b[0] != obs[1][0]
                for a, b in zip(obs[2:5], obs[5:], strict=True)
            )
        ):
            raise ValueError("Inconsistent complement")
        if num % 2 and (
            j != ids[num - 1] + 1
            or [x[0] for x in obs] != [x[0] for x in data[num - 1][-1]]
        ):
            raise ValueError("Unpaired window edits")


def checked(arm, panel, file=None):
    cfg, _, span = setup(arm, panel)
    data = c.load(file or marker(arm), cfg)
    validate(data, cfg["selection"], span)
    return data


def run(arm):
    panel = f.g.study()
    path = marker(arm)
    if path.exists():
        return checked(arm, panel)
    cfg, files, span = setup(arm, panel)
    ids = cfg["selection"]
    print("Paired directions", len(ids), flush=True)
    log = path.with_suffix(".log")
    with log.open("w") as err:
        text = subprocess.check_output(
            [str(EXE), *map(str, files), str(cfg["opening"])],
            env=p.env(),
            text=True,
            stderr=err,
            input=encode(ids, panel[1]),
        )
    if "offloaded 27/27 layers to GPU" not in log.read_text(errors="replace"):
        raise ValueError("Unexpected placement")
    data = decode(text, ids, span)
    c.save(path, cfg, data, lambda file: checked(arm, panel, file))
    print("Verified window edits", arm, len(ids), flush=True)


def jobs():
    from campaign import Work

    cmd = (*f.g.c.d.job().command[:-2], "dense_rule_window.py")
    yield Work("rule-window-build", READY, (*cmd, "build"), (r.READY,))
    for arm in (r.COMMON, r.LOCAL, r.DUAL):
        yield Work(
            "rule-window-" + arm,
            marker(arm),
            (*cmd, arm),
            (READY, f.marker(f.SPAN, arm)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            build()
        else:
            run(sys.argv[1])
