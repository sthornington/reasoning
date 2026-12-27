"""Summarize actual portable answers separately from PyTorch and activation scores."""

from binding import ROOT, TESTS, source, summarize
from binding_joint import OUT as JOINT
from binding_joint import metrics
from binding_portable import BASE, FORMATS, SLOTS, recipe, study, variants
from loop_tasks import puzzles
from skills_probe import LAB
from subtraction import ROOT as SUB
from subtraction_report import hiking_families
from teacher_report import paired_questions, scores
from training_sets import sets
from width_report import grounded, lost
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def groups(seed, name, folder=None):
    native = folder is None
    src = native and name == source(seed)
    root = WIDTH / name if native else folder
    base = ROOT / name if native else folder
    book = JOINT / name / "answers.json" if native else base / "bookings.json"
    questions = puzzles("fresh")
    return [
        *[summarize(tag, read(base / (tag + ".json")))[0]["all"] for tag in TESTS],
        metrics(read(book))["all"],
        hiking_families(SUB / name if src else base, "" if src else "hike-")[0],
        scores(read(root / "previous.json"), sets()["dev"]),
        grounded(root / "decisions.json", "dev"),
        paired_questions(questions, scores(read(root / "fresh.json"), questions))[0],
    ]


def prepared(seed):
    rows = []
    for fmt in FORMATS:
        info = []
        for name in variants(seed):
            path = LAB / name / "portable" / (fmt + ".json")
            if path.is_file():
                item = read(path)
                if (
                    any(item[k] != v for k, v in recipe(name, fmt).items())
                    or path.with_suffix(".gguf").stat().st_size != item["bytes"]
                ):
                    raise RuntimeError("Changed portable file")
                info.append(item)
        if len(info) == 2:
            if info[0]["sha256"] == info[1]["sha256"]:
                raise RuntimeError("Two exports are identical")
            a, b = [x["bytes"] for x in info]
            base = read(LAB / variants(seed)[1] / "export.json")["bytes"]
            finished = sum(
                (BASE / name / fmt / "complete.json").exists()
                for name in variants(seed)
            )
            rows.append(
                f"| {fmt.replace('_', ' ')} | {a / 1e9:.3f} | {b / 1e9:.3f} | {b / base:.1%} | {finished} / 2 |"
            )
    if not rows:
        return []
    return [
        "These sizes are measured on disk in decimal GB. The percentage compares the projected file with its native BF16 weights. Each format stores the same 2.448 billion parameters. Counts refer to finished behavior tests.",
        "",
        "| Format | Source GB | Projection GB | Fraction of native | Tests finished |",
        "|---|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def deployment():
    rows, comparisons, missed = [], [], []
    seed = SEEDS[0]
    teacher = []
    if (ROOT / "teacher/complete.json").is_file() and (
        JOINT / "teacher/complete.json"
    ).is_file():
        teacher = [
            *[
                summarize(tag, read(ROOT / "teacher" / (tag + ".json")))[0]["all"]
                for tag in TESTS
            ],
            metrics(read(JOINT / "teacher/answers.json"))["all"],
        ]
    results = {}
    signature = None
    for fmt in FORMATS:
        for name in variants(seed):
            folder = BASE / name / fmt
            if not (folder / "complete.json").exists():
                continue
            signature = signature or study()
            meta = read(folder / "complete.json")
            manifest = read(LAB / name / "portable" / (fmt + ".json"))
            if (
                any(meta[k] != v for k, v in recipe(name, fmt).items())
                or meta["study"] != signature
                or any(meta[k] != v for k, v in manifest.items())
            ):
                raise RuntimeError("Different GGUF configuration")
            current = groups(seed, name, folder)
            results[name, fmt] = current
            if fmt == "BF16":
                baseline = groups(seed, name)
            else:
                baseline = results[name, "BF16"]
                if meta["bf16"] != read(BASE / name / "BF16/complete.json")["sha256"]:
                    raise RuntimeError("Changed BF16 input")
            times = read(folder / "fresh.json")
            label = (
                ("Source" if name == source(seed) else "Projection")
                + " · "
                + fmt.replace("_", " ")
            )
            sizes = meta["buffers"]
            device = (
                f"{sum(sizes.values()) / 1024:.2f}"
                if sizes.keys() == {"model", "KV", "compute"}
                else "–"
            )
            counts = " | ".join(
                f"{sum(b.values())} / {lost(a, b)}"
                for a, b in zip(baseline, current, strict=True)
            )
            rows.append(
                f"| {label} | {meta['parameters'] / 1e9:.3f} | {meta['bytes'] / 1e9:.3f} | {device} | {times['single_ms']:.1f} | {counts} |"
            )
            if teacher:
                missed.append(
                    f"| {label} | "
                    + " | ".join(
                        str(lost(a, b))
                        for a, b in zip(teacher, current[:3], strict=True)
                    )
                    + " |"
                )
            if name != source(seed) and (source(seed), fmt) in results:
                cells = " | ".join(
                    f"{lost(b, a)} / {lost(a, b)}"
                    for a, b in zip(results[source(seed), fmt], current, strict=True)
                )
                comparisons.append(f"| {label} | {cells} |")
    doc = [
        "## How much of the edit survives in a portable file?",
        "",
        f"We convert both the unedited source and arithmetic projection for seed {seed} to GGUF and check the prompt tokens in llama.cpp. The runtime is on the GB10 with {SLOTS} slots and 512 tokens per slot. A Mac measurement is still needed. We report the model file alone. Tools and their indexes would add to deployment size.",
        "",
    ]
    doc += prepared(seed)
    if not rows:
        return doc + [
            "The queued comparison includes BF16, Q4_K_M and Q6_K. No portable run has finished yet.",
            "",
        ]
    doc += [
        "The last seven columns give correct / previously correct lost. BF16 is compared with the original PyTorch run for the same model. Each quantized file is compared with its own BF16 GGUF. The first four scores require whole families. GiB sums logged CUDA model, key and value cache, and compute buffers. This excludes other allocations and is distinct from peak memory. A dash means the runtime did not report all three. Time is median end-to-end latency on ten single one-token routing requests with prompt caching enabled.",
        "",
        "| File | Params B | GB | GiB | ms | Tickets 32 | Budgets 32 | Ferry 48 | Hiking 192 | Reason 283 | Archive 120 | Routes 320 |",
        "|---|" + "---:|" * 11,
        *rows,
        "",
    ]
    if comparisons:
        doc += [
            "At the same precision, how many successes does the projection gain / lose relative to the unedited source?",
            "",
            "| File | Tickets | Budgets | Ferry | Hiking | Reason | Archive | Routes |",
            "|---|" + "---:|" * 7,
            *comparisons,
            "",
        ]
    if missed:
        doc += [
            "Families the 120B teacher solved that the portable model missed",
            "",
            "| File | Tickets | Budgets | Ferry |",
            "|---|---:|---:|---:|",
            *missed,
            "",
        ]
    return doc
