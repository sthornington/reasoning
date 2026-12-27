"""Test the locked decision groups and unrelated skills on independent Q4 files."""

import argparse
import fcntl
import shutil
import time

import interchange as task
import interchange_fit as fit
import pair_labels
import portable_reasoning as pr
import precision_trial as trial
import route_interactive as tool
from binding_portable import BINS, buffers, checksum, weights
from evaluate_gguf import check_template
from inquiry import write
from mac_core import server
from relay_study import protocol
from route_suffix import FINAL, FMT, SLOTS, checked
from skills_probe import digest
from width_study import read

ARMS = {"base": "Starting 2.45B", **fit.ARMS}


def model(arm):
    return task.SOURCE if arm == "base" else fit.name(arm)


def tag(arm):
    return model(arm) + "-decisions-q4"


def done(arm):
    return task.BASE / tag(arm) / "complete.json"


def config(arm):
    info = pr.export_info(model(arm), FMT)
    if arm == "base":
        source = task.spec("small")["source"]
    else:
        source = read(fit.record(arm))["model"]
    if info["source"] != source:
        raise ValueError("Wrong source for Q4 run")
    return {
        **tool.setup("base-q4"),
        "weights": info,
        "model": info["sha256"],
        "routes": protocol(FINAL),
        "guard": pr.PINNED,
    }


def comparisons(arm, cfg):
    if arm != "base":
        records = trial.replay_data(tag(arm), cfg, model(arm), FMT)
        checkpoint = read(tool.done(tag(arm)))
        if checkpoint["digest"] != digest(records) or checkpoint["spec"] != cfg:
            raise ValueError("Invalid tool run")
        return records
    if cfg["weights"] != tool.setup("base-q4")["weights"]:
        raise ValueError("Wrong control")
    return (
        tool.verify("base-q4", tool.setup("base-q4")),
        checked("base", FMT)[FINAL, "direct"],
        pr.checked(model(arm), FMT, "direct")[0],
    )


class Reader:
    """Require matching token IDs, batch order, and an explicit end token."""

    def __init__(self, client):
        self.client = client
        self.all_ids = []
        self.timings = []

    def generate(self, prompts, budget):
        if budget != task.LIMIT or len(prompts) > SLOTS:
            raise ValueError("Incorrect budget")
        ids = [self.client.tokens(*p) for p in prompts]
        self.all_ids.extend(ids)
        start = time.monotonic()
        raw = self.client.request(
            "/completion",
            {
                "prompt": ids,
                "temperature": 0,
                "return_tokens": True,
                "n_predict": budget,
                "cache_prompt": True,
                "seed": 1917,
            },
            timeout=360,
        )
        replies = raw if isinstance(raw, list) else [raw]
        if [r["index"] for r in replies] != list(range(len(ids))):
            raise ValueError("Unmatched Q4 responses")
        self.timings.append(time.monotonic() - start)
        return [pr.Portable.decode(self, r, budget) for r in replies]

    mode = "direct"


def verify(arm, result):
    cfg = config(arm)
    answer_ids = task.checked("small")["evaluation"]
    data = comparisons(arm, cfg)
    if (
        result["spec"] != cfg
        or result["references"] != digest(data)
        or result["ids"] != answer_ids
        or set(result["buffers"]) != {"model", "KV", "compute"}
        or len(result["timings"]) != -(-len(result["answers"]) // SLOTS)
        or not all(t > 0 for t in result["timings"])
        or result["panel"] != task.spec("small")["panels"]["test"]
    ):
        raise ValueError("Changed deployment")
    task.hits(result["answers"])
    if arm in pair_labels.ARMS:
        import order_deploy

        pair_labels.verify(result["heldout"])
        if (
            result["heldout"]["ids"]
            != read(order_deploy.marker("parent", "BF16"))["fresh_inputs"]
        ):
            raise ValueError("Changed transfer inputs")
    return data


def convert(arm):
    # The dispatcher and the optional CPU prefetch can safely arrive together.
    lock = task.BASE / (tag(arm) + ".lock")
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        return weights(model(arm), FMT)


def prepare(arms=fit.ARMS):
    from campaign import MIN_FREE, STATE
    from memory_watch import GIB, available

    pending = list(arms)
    until = time.monotonic() + 2700
    while pending and time.monotonic() < until:
        stage = read(STATE).get("current") or ""
        ok = (
            stage.startswith(
                (
                    "interchange-fit-",
                    "mcp-interchange_",
                    "stream-test-",
                    "interchange-gguf-",
                )
            )
            and available() > 60 * GIB
            and shutil.disk_usage(".").free > MIN_FREE + 12 * GIB
        )
        if ok:
            for arm in pending.copy():
                if fit.record(arm).is_file():
                    fit.verify(arm, read(fit.record(arm)))
                    convert(arm)
                    print("Prepared Q4", arm, flush=True)
                    pending.remove(arm)
                    break
        if pending:
            time.sleep(5)


def run(arm):
    file, info = convert(arm)
    cfg = config(arm)
    if info != cfg["weights"]:
        raise ValueError("Wrong Q4 file")
    if arm != "base" and not tool.done(tag(arm)).exists():
        trial.deploy(tag(arm), cfg, model(arm), FMT)
    records = comparisons(arm, cfg)
    log = done(arm).with_suffix(".log")
    log.parent.mkdir(exist_ok=True, parents=True)
    with (
        log.open("w") as stream,
        server(
            file, str(BINS / "llama-server"), slots=SLOTS, log=stream, show_buffers=True
        ) as client,
    ):
        check_template(client)
        reader = Reader(client)
        answers = task.free(reader)
        if arm in pair_labels.ARMS:
            extra = Reader(client)
            heldout = {**pair_labels.heldout(extra), "ids": digest(extra.all_ids)}
    if checksum(file) != cfg["model"]:
        raise ValueError("Q4 weights changed during test")
    result = {
        "spec": cfg,
        "references": digest(records),
        "panel": task.spec("small")["panels"]["test"],
        "buffers": buffers(log.read_text(errors="replace")),
        "ids": digest(reader.all_ids),
        "answers": answers,
        "timings": reader.timings,
    }
    if arm in pair_labels.ARMS:
        result["heldout"] = heldout
    verify(arm, result)
    write(done(arm), result)
    print(arm, "Q4", sum(task.hits(answers)[1]), flush=True)


def jobs(arms=ARMS):
    from campaign import Work

    for arm in arms:
        more = ()
        if arm in pair_labels.ARMS:
            import order_deploy

            more = (order_deploy.marker("parent", "BF16"),)
        yield Work(
            "interchange-gguf-" + arm,
            done(arm),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "interchange_export.py",
                arm,
            ),
            (
                tool.done("base-q4"),
                pr.TOKENS,
                task.output("small"),
                *more,
                *((fit.record(arm),) if arm != "base" else ()),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "arm", choices=(*ARMS, *pair_labels.ARMS, "prepare", "prepare-pairs")
    )
    arg = p.parse_args().arm
    if arg == "prepare":
        prepare()
    elif arg == "prepare-pairs":
        prepare(pair_labels.ARMS)
    else:
        run(arg)
