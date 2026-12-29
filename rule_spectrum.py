"""Compare rank reduction on the actual saved factors from three students."""

import itertools
import math

import rule_cross as c
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

n = c.n
STUDENTS = {"2.69B": None, "8B": c.EIGHT, "14B": c.FOURTEEN}
KEYS = (n.PARENT, n.FULL, n.HALF)
DONE = c.r.ROOT / "rank-comparison.json"


def config():
    # Full file validations also ensure the three cohorts are complete.
    sources = {}
    for label, student in STUDENTS.items():
        if student is None:
            sources[label] = {k: c.f.checked(k)["sha256"] for k in KEYS}
        else:
            files = c.checked(student)[0]["files"]
            sources[label] = {k: files[k] for k in KEYS}
    return {"files": sources, "sites": c.SITES, "version": 1}


def factors(student, k):
    if student is None:
        import bit_tensors

        return n.p.split.load(bit_tensors.library(), k, c.f.checked(k), "cpu")
    from safetensors.torch import load_file

    tensors = load_file(str(c.path(k, student)))
    pairs = [(tensors[f"{i}.input"], tensors[f"{i}.output"]) for i in c.SITES]
    if set(c.tensors(c.SITES, pairs, c.RANKS[k], student.dims)) != set(tensors):
        raise ValueError("Unexpected native factors")
    return pairs


def measure(parent, full, half):
    import torch

    def shares(pair):
        if pair[0].shape[0] != 8 or pair[1].shape[1] != 8:
            raise ValueError("Expected rank eight")
        spectrum = n.operator_parts(pair).square()
        if not torch.isfinite(spectrum).all() or spectrum.sum() <= 0:
            raise ValueError("Invalid spectrum")
        return [float(spectrum[:i].sum() / spectrum.sum()) for i in (1, 2, 4)]

    if half[0].shape[0] != 4 or half[1].shape[1] != 4:
        raise ValueError("Expected rank four")
    return [*shares(parent), *shares(full), n.p.split.reconstruction(full, [half]) ** 2]


def validate(data):
    if set(data) != set(STUDENTS):
        raise ValueError("Incomplete cohort")
    for v in data.values():
        if len(v["rows"]) != len(c.SITES) or not 0 < v["small"] < v["large"]:
            raise ValueError("Missing layer or cost")
        for item in v["rows"]:
            a, b, d, e, f, g, loss = item
            if not (
                0 < a <= b <= d <= 1
                and 0 < e <= f <= g <= 1
                and math.isclose(loss, 1 - g, abs_tol=0.0002, rel_tol=0.005)
            ):
                raise ValueError("Truncation is inconsistent with spectrum")


def run():
    source = config()
    result = {}
    for label, student in STUDENTS.items():

        def size(k, student=student):
            file = c.f.path(k) if student is None else c.path(k, student)
            return file.stat().st_size

        inputs = [factors(student, k) for k in KEYS]
        result[label] = {
            "large": size(n.FULL),
            "small": size(n.HALF),
            "rows": [measure(*pieces) for pieces in zip(*inputs, strict=True)],
        }
    validate(result)
    if config() != source:
        raise ValueError("Deployed factors changed")
    write(DONE, {"config": source, "data": result, "digest": digest(result)})
    checked()


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed comparison")
    validate(doc["data"])
    return doc["data"]


def rank_changes(first, second, ref):
    return [
        len(first),
        len(second),
        len(first & second),
        len(second - first),
        len(first - second),
        len((second - first) & ref),
        len((first - second) & ref),
    ]


def losses(first, second):
    lost = first - second
    family = {uid.rsplit("-", 2)[0] for uid in lost}
    return lost, family


def report(panel, refs):
    if not DONE.exists():
        return []
    data = checked()
    rows, costs, decisions = [], [], []
    missed = {}
    if set(data) != {name for name, _, _ in panel} or "direct" not in refs:
        raise ValueError("Missing behaviors")
    for name, _, raw in panel:
        values = data[name]
        for layer, metrics in zip(c.SITES, values["rows"], strict=True):
            rows.append(row(name, layer, *(f"{v:.3%}" for v in metrics)))
        costs.append(
            row(
                name,
                *(
                    f"{v:,}"
                    for v in (
                        values["large"],
                        values["small"],
                        values["large"] - values["small"],
                    )
                ),
            )
        )
        full, half = [c.paired_tasks(raw[k]) for k in (n.FULL, n.HALF)]
        missed[name] = losses(full["puzzles"], half["puzzles"])
        for tag, task in (
            ("minimal", "Search /120"),
            ("pairs", "Search pairs /60"),
            ("reading", "Reading /24"),
            ("puzzles", "Puzzles /96"),
            ("logic", "Logic pairs /24"),
            ("riddle", "Letter pairs /24"),
        ):
            decisions.append(
                row(
                    name, task, *rank_changes(full[tag], half[tag], refs["direct"][tag])
                )
            )
    comparisons = []
    for a, b in itertools.combinations(missed, 2):
        shared = missed[a][0] & missed[b][0]
        comparisons.append(
            row(
                a,
                b,
                len(missed[a][0]),
                len(missed[b][0]),
                len(shared),
                len(missed[a][1] & missed[b][1]),
                *(len(shared & v["puzzles"]) for v in refs.values()),
            )
        )
    return [
        "### Did halving the adapter rank preserve the same decisions?",
        "",
        "Compare the saved rank-eight calculation adapter before and after tool protection. For each layer multiply the two factors and measure the share of squared weight magnitude in the leading one, two and four singular directions. Error compares the actual rank-four file to the protected rank-eight file by squared relative Frobenius norm. This measures only the adapter.",
        "",
        "| Student | Layer | Original one | Two | Four | Protected one | Two | Four | Error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "All comparisons use the same base at both ranks. File sizes count the added adapter alone. Base weights, runtime buffers and generation cost remain separate.",
        "",
        "| Student | Rank eight bytes | Rank four bytes | Saved bytes |",
        "|---|---:|---:|---:|",
        *costs,
        "",
        "The two ranks answer the same items with a limit of 24 tokens per response. Shared requires the same successful decisions. Gains and losses follow the move from eight to four. The last two columns restrict those changes to decisions the 120B teacher also got right at 24 tokens.",
        "",
        "| Student | Task | Eight | Four | Shared | Gain | Loss | Teacher gain | Teacher loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *decisions,
        "",
        "Compare puzzle answers lost when moving from rank eight to rank four. A shared family allows a different question from the same underlying problem. The final columns count identical losses among the teacher’s successes at each response limit. These are exploratory checks on the same 96 questions.",
        "",
        row(
            "First",
            "Second",
            "First lost",
            "Second lost",
            "Same answer",
            "Same family",
            *(f"Teacher {c.g.t.MODE[k]}" for k in refs),
        ),
        "|---|---|" + "---:|" * (4 + len(refs)),
        *comparisons,
        "",
    ]


if __name__ == "__main__":
    run()
