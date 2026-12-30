"""Recompute all tokens after the first in each compact query model."""

import math
import subprocess
import sys
from pathlib import Path
from time import monotonic

import dense_head_sum as w
from binding_portable import checksum
from skills_probe import digest
from width_study import read

t, s = w.t, w.s
ROOT = w.ROOT / "first"
EXE, READY, DONE = (ROOT / z for z in ("first", "built.json", "scan.json"))
ONE = ((1,),)
MODES = (s.SELF, s.DONOR, s.RESET)


def source():
    code = s.source()
    pattern = (
        "x.prefix[0]==1 && x.prefix[1]==17 && x.prefix[n-2]==18 && x.prefix[n-1]==3"
    )
    if code.count("{139,134,165}") != 2 or code.count(pattern) != 1:
        raise ValueError("Recheck the cache runner")
    return code.replace("{139,134,165}", "{1}").replace(
        pattern, "n==1 && x.prefix[0]==1"
    )


def runtime():
    return {"original": s.runtime(), "source": digest(source())}


def built(file=READY):
    rec = s.c.load(file, runtime())
    if rec != {"binary": checksum(EXE)}:
        raise ValueError("Changed binary")
    return rec


def build():
    if READY.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    code = EXE.with_suffix(".cpp")
    code.write_text(source())
    s.p.p.BUILD.build(code, EXE)
    if (
        subprocess.check_output([str(EXE)], env=s.p.env(), text=True)
        != "Policy checked\n"
    ):
        raise ValueError("Changed controller")
    s.c.save(READY, runtime(), {"binary": checksum(EXE)}, built)


def call(arm, args, ids, log):
    command = [EXE, *w.files(arm), *args]
    with log.open("w") as err:
        result = subprocess.run(
            [str(z) for z in command],
            input=s.lines(ids),
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            env=s.p.env(),
            check=True,
        )
    text = log.read_text(errors="replace")
    if result.stdout != "VERIFIED\n" or "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Invalid native run")
    return s.p.budgets(text, s.b.DUAL, adapter=True)


def bank(arm):
    if arm not in w.SCANS:
        raise ValueError("No single-token test")
    return ROOT / (arm + ".bin")


def modes(arm):
    if arm not in w.ALL:
        raise ValueError("Unexpected candidate")
    split = () if arm not in w.SCANS else (s.SELF,) if arm == s.WIDE else MODES
    raw = t.VIEWS if arm in w.NEW else ()
    return (*split, *raw)


def path(arm, mode):
    if mode in t.VIEWS and arm not in w.NEW:
        return t.path(arm, mode)
    if mode not in modes(arm):
        raise ValueError("Unknown condition")
    return ROOT / (arm + "-" + mode + ".f32")


def config():
    return {
        "driver": checksum(Path(__file__)),
        "native": built(),
        "original": s.built(),
        "pack": read(w.DONE)["digest"],
        "reference": read(t.DONE)["digest"],
        "inputs": digest(t.inputs()),
    }


def verify_prefix(raw, reference):
    left = list(s.split(raw, ONE))
    if len(left) != 52 or left != list(s.split(reference, ONE)):
        raise ValueError("Unexpected first token")
    changed = False
    for _, layer, lo, next_token, hi in left:
        if hi != next_token or hi - lo != 2048:
            raise ValueError("Unexpected cache width")
        if raw[lo:hi] != reference[lo:hi]:
            if layer == 0:
                raise ValueError("Altered before attention")
            changed = True
    return changed


def checked(file=DONE, deep=False):
    data = s.c.load(file, config())
    if set(data) != set(w.ALL):
        raise ValueError("Missing files")
    orig = bank(s.WIDE).read_bytes()
    for arm, item in data.items():
        if arm in w.SCANS and (
            checksum(bank(arm)) != item["cache"]
            or verify_prefix(bank(arm).read_bytes(), orig) != (arm != s.WIDE)
        ):
            raise ValueError("Missing activation changes")
        runs = item["runs"]
        if set(runs) != set(modes(arm)):
            raise ValueError("Missing comparison")
        for mode, rec in runs.items():
            target = path(arm, mode)
            if (
                not 0 < rec["seconds"] < math.inf
                or target.stat().st_size != math.prod(t.earlier.COUNTS) * 4
                or (deep and checksum(target) != rec["predictions"])
                or set(rec["buffers"]) != {"adapter", "model", "compute", "KV"}
            ):
                raise ValueError("Changed prediction measurement")
        if (
            s.RESET in runs
            and runs[s.RESET]["predictions"] != runs[s.SELF]["predictions"]
        ):
            raise ValueError("Failed restoration")
    return data


def measure():
    if DONE.exists():
        return checked(deep=True)
    cfg = config()
    w.checked()
    w.out.checked()
    s.verify(s.WIDE)
    views = t.inputs()
    if any(row[:1] != [1] or len(row) < 2 for panel in views.values() for row in panel):
        raise ValueError("Ambiguous first token")
    data = {}
    for arm in w.ALL:
        runs = {}
        row = {"runs": runs}
        if arm in w.SCANS:
            dest = bank(arm)
            call(arm, ("extract", dest), ONE, dest.with_suffix(".log"))
            if verify_prefix(dest.read_bytes(), bank(s.WIDE).read_bytes()) != (
                arm != s.WIDE
            ):
                raise ValueError("Expected change in stored values")
            row["cache"] = checksum(dest)
        for mode in modes(arm):
            target = path(arm, mode)
            log = target.with_suffix(".log")
            start = monotonic()
            if mode in MODES:
                source = bank(s.WIDE if mode == s.DONOR else arm)
                buffers = call(arm, ("measure", source, target), views[t.VIEWS[0]], log)
            else:
                buffers = s.call(
                    w.files(arm), ("measure", "-", target), views[mode], log
                )
            runs[mode] = {
                "seconds": monotonic() - start,
                "buffers": buffers,
                "predictions": checksum(target),
            }
            print("Recorded", arm, mode, flush=True)
        data[arm] = row
    w.checked()
    w.out.checked()
    s.verify(s.WIDE)
    if config() != cfg:
        raise ValueError("Deployment changed")
    s.c.save(DONE, cfg, data, lambda file: checked(file, deep=True))


def jobs():
    from campaign import Work

    base = (*s.c.d.job().command[:-2], "dense_head_first.py")
    yield Work("head-first-build", READY, (*base, "build"), (s.READY,))
    yield Work(
        "head-first-transfer", DONE, (*base, "measure"), (w.DONE, t.SCORE, READY)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"build": build, "measure": measure}[sys.argv[1]]()
