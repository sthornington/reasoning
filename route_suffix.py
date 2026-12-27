"""Hold the first five transitions fixed and vary only the last three outputs."""

import argparse
import math
import random
import re
import time

from binding_portable import BINS, SMALL_FORMATS, buffers, checksum, weights
from depth_fit import FINAL, label, marker, verify
from evaluate_gguf import check_template
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from mac_core import server
from portable_reasoning import export_info
from relay_study import MODES, ROOT, check, collect, panel, path, protocol
from route_transfer import load_checked
from skills_probe import digest
from width_study import SEEDS, read

SEED = SEEDS[0]
NEW = "suffix_change"
FMT = "Q4_K_M"
PORTABLE = (FMT, *SMALL_FORMATS)
ARMS = {
    "weak": "Early window",
    "base": "Starting student",
    "mapped": "Even stops",
    "shift": "Even and odd",
    "permuted": "Even, relabeled",
    "weakquick": "Early, direct",
    "weakshift": "Early, even and odd",
    "weakpermuted": "Early, relabeled",
}
SLOTS = 24
WORDS = ("training", "alternate")


def trials():
    fixed = panel("depth_suffix")
    rng = random.Random(714301)
    out = []
    for i in range(24):
        group = fixed[i * 6 : i * 6 + 6]
        prefix = group[0].prefix
        stem, last = prefix.rsplit("\n", 1)
        pairs = re.findall(r"([A-Z]) -> ([A-Z])", last)
        targets = [b for a, b in pairs]
        shift = rng.choice([1, 2])
        change = dict(zip(targets, targets[shift:] + targets[:shift], strict=True))
        altered = (
            stem
            + "\nStep 6: "
            + ", ".join(f"{a} -> {change[b]}" for a, b in pairs)
            + "."
        )
        if (
            len(change) != 3
            or sum(a != b for a, b in zip(prefix, altered, strict=True)) != 3
        ):
            raise ValueError("Bad counterfactual")
        for word in WORDS:
            for variant, block in enumerate((prefix, altered)):
                for q in group:
                    k, step, j = map(int, q.uid.split("-")[-3:])
                    if k != i or q.prefix != prefix:
                        raise ValueError("Unmatched starts")
                    question = q.prompt[len(prefix) :]
                    if word == "alternate":
                        start = re.search(r"Start at ([A-Z])\.", question)[1]
                        question = f"\nBegin on {start}. Where are you immediately after step {step}? Return that single letter."
                    out.append(
                        q._replace(
                            uid=f"{i}-{word}-{variant}-{step}-{j}",
                            prefix=block,
                            prompt=block + question,
                            gold=change[q.gold] if variant and step == 6 else q.gold,
                        )
                    )
    if len({q.prompt for q in out}) != 576:
        raise ValueError("Unbalanced counterfactuals")
    return tuple(out)


def name(arm, fmt):
    if arm == "teacher" and fmt == "native":
        return arm
    if arm not in ARMS or fmt not in ("native", *PORTABLE):
        raise ValueError("Unknown deployment")
    if fmt in SMALL_FORMATS and arm not in ("weak", "base"):
        raise ValueError(
            "Smaller-file comparison restricted to the two matched sources"
        )
    src = label(SEED, arm)
    return src if fmt == "native" else src + "-suffix-" + fmt


def done(arm, fmt):
    return ROOT / name(arm, fmt) / "suffix-check.json"


def spec(arm, fmt):
    info = {"test": protocol(NEW), "format": fmt, "version": 1}
    if arm == "teacher":
        return {**info, "model": path_for("teacher").name}
    original = verify(SEED, arm)
    if read(marker(SEED, arm)) != original:
        raise ValueError("Wrong seed or unverified model")
    info.update(fit=digest(original), model=original["model"])
    if fmt in PORTABLE:
        record = export_info(label(SEED, arm), fmt)
        if record["source"] != original["model"]:
            raise ValueError("Different GGUF source")
        if fmt in SMALL_FORMATS:
            parent = export_info(label(SEED, arm), FMT)
            if (
                record["bf16"] != parent["bf16"]
                or record["parameters"] != parent["parameters"]
                or record["bytes"] >= parent["bytes"]
            ):
                raise ValueError("Inconsistent smaller file")
        info.update(
            weights=record,
            model=record["sha256"],
            slots=SLOTS,
            original=protocol(FINAL),
        )
    return info


def panels(arm, fmt):
    if arm == "teacher":
        return [(NEW, m) for m in MODES]
    return [(NEW, "direct")] + ([(FINAL, "direct")] if fmt in PORTABLE else [])


def checked(arm, fmt):
    saved = read(done(arm, fmt))
    entry = spec(arm, fmt)
    if saved["spec"] != entry:
        raise ValueError("Stale suffix experiment")
    if fmt in SMALL_FORMATS:
        from route_tools import location

        if read(location(fmt) / "plan.json")["models"][arm] != entry["weights"]:
            raise ValueError("Mismatched CPU and GPU exports")
    if fmt in PORTABLE:
        sizes = saved["buffers"]
        if (
            set(sizes) != {"model", "compute", "KV"}
            or not all(math.isfinite(x) and x > 0 for x in sizes.values())
            or (
                saved["seconds"] is not None
                and (not math.isfinite(saved["seconds"]) or saved["seconds"] <= 0)
            )
        ):
            raise ValueError("Missing memory or timing")
    data = {}
    for split, mode in panels(arm, fmt):
        rows = check(
            read(path(name(arm, fmt), split, mode)), entry["model"], split, mode
        )
        if digest(rows) != saved["responses"][split + "-" + mode]:
            raise ValueError("Changed responses")
        data[split, mode] = rows
    return data


def measure(engine, arm, fmt, entry):
    data = {}
    for split, mode in panels(arm, fmt):
        engine.thinking = mode == "deliberating"
        rows = collect(engine, name(arm, fmt), entry["model"], split, mode)
        data[split + "-" + mode] = digest(rows)
    return data


class Timed:
    def __init__(self, client):
        self.client = client
        self.calls = []

    def generate(self, prompts, budget):
        if self.thinking or len(prompts) > SLOTS:
            raise ValueError("Unexpected GGUF context")
        start = time.monotonic()
        values = self.client.generate(prompts, budget)
        self.calls.append([len(prompts), time.monotonic() - start])
        return values


def run(arm, fmt):
    extra = {}
    if fmt in PORTABLE:
        f, record = weights(label(SEED, arm), fmt)
        entry = spec(arm, fmt)
        if record != entry["weights"] or f.stat().st_size != record["bytes"]:
            raise ValueError("Deployment changed")
        log = done(arm, fmt).with_suffix(".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with (
            log.open("w") as stream,
            server(
                f,
                str(BINS / "llama-server"),
                slots=SLOTS,
                log=stream,
                show_buffers=True,
            ) as client,
        ):
            check_template(client)
            engine = Timed(client)
            data = measure(engine, arm, fmt, entry)
        usage = buffers(log.read_text(errors="replace"))
        if checksum(f) != record["sha256"] or set(usage) != {"model", "compute", "KV"}:
            raise RuntimeError("Mutable weights or missing device buffers")
        # Do not report partial timing after an interrupted evaluation.
        n = sum(count for count, t in engine.calls)
        extra = {
            "buffers": usage,
            "seconds": sum(t for count, t in engine.calls) if n == 864 else None,
        }
    else:
        entry = spec(arm, fmt)
        if arm == "teacher":
            from teach_large import LargeTeacher

            engine = LargeTeacher(context=1536, memory_fraction=0.695)
        else:
            engine, fp = load_checked(label(SEED, arm))
            if fp != entry["model"]:
                raise ValueError("Wrong source")
        data = measure(engine, arm, fmt, entry)
        if arm != "teacher" and fingerprint(engine.model) != entry["model"]:
            raise RuntimeError("Changed student")
    write(done(arm, fmt), {"spec": entry, "responses": data, **extra})
    checked(arm, fmt)


def job(arm, fmt="native"):
    from campaign import Work

    if arm == "teacher":
        cmd = ("./vllm-run", "memory_watch.py")
        deps = ()
    else:
        cmd = ("./torch-run",)
        deps = (marker(SEED, arm),)
        if fmt in PORTABLE:
            cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
            deps += (done(arm, "native"),)
        if fmt in SMALL_FORMATS:
            from route_tools import location

            deps += (location(fmt) / "plan.json", done(arm, FMT))
    return Work(
        f"suffix-{arm}-{fmt}", done(arm, fmt), (*cmd, "route_suffix.py", arm, fmt), deps
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=[*ARMS, "teacher"])
    p.add_argument("fmt", choices=["native", *PORTABLE])
    args = p.parse_args()
    run(args.arm, args.fmt)
