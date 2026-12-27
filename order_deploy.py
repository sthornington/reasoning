"""Compare residual coordinate orders at fixed storage, precision and execution engine."""

import argparse
import fcntl
import shutil
import time

import channel_order as c
import interchange as task
import interchange_export as earlier
import order_transfer as new
import portable_reasoning as pr
import precision_trial as trial
import route_interactive as tools
from binding_portable import BINS, buffers, checksum, weights
from evaluate_gguf import check_template
from inquiry import write
from mac_core import server
from relay_study import protocol
from route_suffix import FINAL, FMT, SLOTS
from skills_probe import LAB, digest
from width_study import read

NAMES = {"parent": c.SOURCE, **{k: c.name(k) for k in c.ARMS}}
TITLES = {"parent": "Original order", **c.ARMS}
FORMATS = ("BF16", FMT)


def tag(arm, fmt):
    if fmt not in FORMATS or arm not in NAMES:
        raise ValueError("Unknown order trial")
    if arm == "parent" and fmt == FMT:
        return earlier.tag("mass")
    return NAMES[arm] + "-stream-" + fmt.lower()


def marker(arm, fmt):
    return c.BASE / tag(arm, fmt) / "result.json"


def conversion(arm):
    return LAB / NAMES[arm] / "portable" / (FMT + ".json")


def prepare(arm):
    data = c.check(read(c.MAP))
    model = NAMES[arm]
    with (LAB / model / "convert.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for fmt in FORMATS:
            _, info = weights(model, fmt)
            check_size(arm, fmt, info, data)
            print("Checked", arm, fmt, info["bytes"], flush=True)


def check_size(arm, fmt, info, data):
    parent = pr.export_info(c.SOURCE, fmt)
    fp = data["spec"]["source"] if arm == "parent" else data["exports"][arm]["model"]
    if (
        info["source"] != fp
        or any(parent[k] != info[k] for k in ("parameters", "bytes", "format"))
        or (arm != "parent" and info["sha256"] == parent["sha256"])
    ):
        raise ValueError("Mismatched deployment")


def config(arm, fmt, data):
    info = pr.export_info(NAMES[arm], fmt)
    check_size(arm, fmt, info, data)
    return {
        **tools.setup("base-q4"),
        "weights": info,
        "model": info["sha256"],
        "routes": protocol(FINAL),
        "guard": pr.PINNED,
    }


def verify(arm, fmt, result, data):
    cfg = config(arm, fmt, data)
    key = tag(arm, fmt)
    records = trial.replay_data(key, cfg, NAMES[arm], fmt)
    control = read(tools.done(key))
    if (
        control["spec"] != cfg
        or control["digest"] != digest(records)
        or result["spec"] != cfg
        or result["map"] != digest(data)
        or result["tasks"] != digest((task.groups("test"), new.groups()))
        or result["inputs"] != task.checked("small")["evaluation"]
        or result["records"] != control["digest"]
        or set(result["buffers"]) != {"model", "KV", "compute"}
    ):
        raise ValueError("Changed treatment or task")
    task.hits(result["answers"])
    new.solved(result["fresh"])
    n = len(result["fresh"])
    expected = sum(-(-v // SLOTS) for v in (len(result["answers"]), n))
    if len(result["timings"]) != expected or not all(t > 0 for t in result["timings"]):
        raise ValueError("Invalid timing")
    first = marker("parent", "BF16")
    if (arm, fmt) != ("parent", "BF16") and read(first)["fresh_inputs"] != result[
        "fresh_inputs"
    ]:
        raise ValueError("Changed fresh prompt tokenization")
    if (arm, fmt) == ("parent", FMT):
        source = read(earlier.done("mass"))
        if source["spec"] != cfg or source["ids"] != result["inputs"]:
            raise ValueError("Repeat uses different inputs or weights")
        task.hits(source["answers"])
    return records


def run(arm, fmt):
    data = c.check(read(c.MAP))
    cfg = config(arm, fmt, data)
    model = NAMES[arm]
    key = tag(arm, fmt)
    file = LAB / model / "portable" / (fmt + ".gguf")
    if checksum(file) != cfg["model"]:
        raise ValueError("Unverified weights")
    if not tools.done(key).exists():
        trial.deploy(key, cfg, model, fmt)
    log = marker(arm, fmt).with_suffix(".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    with (
        log.open("w") as stream,
        server(
            file, str(BINS / "llama-server"), slots=SLOTS, log=stream, show_buffers=True
        ) as client,
    ):
        check_template(client)
        main = earlier.Reader(client)
        answers = task.free(main)
        fresh = earlier.Reader(client)
        extra = task.free(fresh, new.groups())
    if checksum(file) != cfg["model"]:
        raise ValueError("Changed file after deployment")
    result = {
        "map": digest(data),
        "spec": cfg,
        "records": read(tools.done(key))["digest"],
        "tasks": digest((task.groups("test"), new.groups())),
        "inputs": digest(main.all_ids),
        "fresh_inputs": digest(fresh.all_ids),
        "buffers": buffers(log.read_text(errors="replace")),
        "answers": answers,
        "fresh": extra,
        "timings": main.timings + fresh.timings,
    }
    verify(arm, fmt, result, data)
    write(marker(arm, fmt), result)
    print("Complete", arm, fmt, "fresh", len(new.solved(extra)), flush=True)


def jobs():
    from campaign import Work

    for k in NAMES:
        if k != "parent":
            yield Work(
                "stream-convert-" + k,
                conversion(k),
                ("python3", "-u", "order_deploy.py", k, "prepare"),
                (c.MAP,),
            )
        for fmt in FORMATS:
            more = () if (k, fmt) == ("parent", "BF16") else (marker("parent", "BF16"),)
            yield Work(
                "stream-test-" + k + "-" + fmt,
                marker(k, fmt),
                (
                    "flock",
                    ".local/gpu.lock",
                    ".local/research-tools/bin/python",
                    "-u",
                    "memory_watch.py",
                    "order_deploy.py",
                    k,
                    fmt,
                ),
                (c.MAP, earlier.done("mass"), conversion(k), pr.TOKENS, *more),
            )


def prefetch():
    from campaign import MIN_FREE, STATE
    from memory_watch import GIB, available

    end = time.monotonic() + 2400
    while time.monotonic() < end:
        pending = [k for k in c.ARMS if not conversion(k).exists()]
        if not pending:
            return
        job = read(STATE)["current"] or ""
        if (
            job.startswith(
                ("stream-test-", "entry-small", "entry-dense", "interchange-gguf-")
            )
            and available() > 60 * GIB
            and shutil.disk_usage(".").free > MIN_FREE + 12 * GIB
        ):
            prepare(pending[0])
        else:
            time.sleep(6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=(*NAMES, "prefetch"))
    parser.add_argument("fmt", nargs="?", choices=(*FORMATS, "prepare"))
    a = parser.parse_args()
    if a.arm == "prefetch":
        prefetch()
    elif a.fmt == "prepare":
        prepare(a.arm)
    else:
        run(a.arm, a.fmt)
