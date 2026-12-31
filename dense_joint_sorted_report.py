"""Publish aggregate transfer of the sorted input rows and the layer 2 interventions."""

import math
import struct
from statistics import mean

import dense_joint_report as bridge
import dense_joint_sorted_trial as trial
from followups import row
from width_study import read

patch, e, d = trial.patch, trial.e, trial.d
tap = patch.tap
START = "**Does sorting the shared directions separate reasoning from tool actions?**"


def averages(data):
    return {
        m: [mean(site["errors"][m][k] for site in data["sites"]) for k in range(4)]
        for m in e.SORT
    }


def ratio_ok(error):
    return error[0][0] < error[0][1] and error[1][1] < error[1][0]


def resolve(goal, other, current):
    """Score targeting and collateral change without awarding correctness for imitation."""
    totals = [0] * 5
    for a, b, v in zip(goal, other, current, strict=True):
        if a == b:
            totals[4] += v != a
        else:
            totals[0] += 1
            totals[1] += v == a
            totals[2] += v == b
            totals[3] += v not in (a, b)
    return totals


def endpoints(rows, mode):
    def winners(k):
        return [patch.p.winner(z["scores"][k]) for z in rows]

    original, early, now = map(winners, (e.RESTORE, e.EARLY, mode))
    return [
        *resolve(early[:192], original[:192], now[:192]),
        *resolve(original[192:], early[192:], now[192:]),
    ]


def interaction(original, early, first, later):
    return sum(
        (y - a - b + x) ** 2
        for x, y, a, b in zip(original, early, first, later, strict=True)
    )


def additivity(w, doc):
    path = patch.marker(w).with_suffix(".bin")
    if patch.checksum(path) != doc["hash"]:
        raise ValueError("Changed final activations")
    unit = struct.Struct("<" + str(tap.width(w)) + "f")
    stride = unit.size + patch.p.REC.size
    total = []
    with path.open("rb") as f:
        for k, name in enumerate(("prompt", "partial", "end", "tools")):
            cross = [0.0, 0.0]
            movements = [0.0, 0.0, 0.0]
            for z in doc["rows"][64 * k : 64 * (k + 1)]:
                raw = f.read(stride * len(tap.ORDER))

                def vector(arm, block=raw):
                    return unit.unpack_from(block, stride * tap.ORDER.index(arm))

                original, early = vector(e.HOLD), vector(e.EARLY)
                for idx, (first, later) in enumerate(
                    ((tap.FIRST, tap.LATER), (e.START, e.BODY))
                ):
                    cross[idx] += interaction(
                        original, early, vector(first), vector(later)
                    )
                for idx, m in enumerate((e.EARLY, tap.FIRST, tap.LATER)):
                    movements[idx] += z["movement"][m]
            if not movements[0] > 0 or not all(math.isfinite(x) for x in cross):
                raise ValueError("Unmeasurable interaction")
            total.append(
                row(
                    w,
                    name,
                    f"{movements[0]:.6g}",
                    *(f"{z / movements[0]:.5g}" for z in [*movements[1:], *cross]),
                )
            )
    return total


def swaps():
    outcomes = []
    fits = []
    choices = []
    totals = []
    for w in e.WIDTHS:
        if not patch.marker(w).exists():
            continue
        doc = patch.checked(w)
        totals.extend(additivity(w, doc))
        summary = doc["summary"]
        relative = summary["relative"]
        fits.append(
            row(
                w,
                *(f"{x:.6g}" for pair in relative for x in pair),
                "yes" if ratio_ok(relative) else "no",
                f"{doc['seconds']:.2f}",
            )
        )
        for m in tap.ORDER:
            v = summary["outcomes"][m]
            outcomes.append(row(w, m, f"{v[0]:.6g}", *v[1:9]))
        for m in (*e.PART, *e.SORT):
            choices.append(row(w, m, *endpoints(doc["rows"], m)))
    if not fits:
        return []
    return [
        "Layer 2 swaps on the same 256 archived histories. Early is the donor. Hold is the recipient with only layer 2 reverted. First, Later and All replace the indicated parts of its residual after this layer. Self writes the recipient's own values. Back removes the hook. Start and Body use stored weight changes alone. Restore reloads the original search adapter. Every All and Self output and every replay must exactly reproduce the expected scores and normalized states.",
        "",
        "Movement sums squared distances of the last normalized vectors from Hold. From Hold counts changed winners. The three reasoning change counts and tool changes compare with Restore. Tool results are opening tokens. Lost and Gained are relative to Restore.",
        "",
        "| Width | Edit | Movement | From Hold /256 | Prompt /64 | Partial /64 | End /64 | Tool changes /64 | Correct /64 | Lost | Gained |",
        "|---|---|" + "---:|" * 9,
        *outcomes,
        "",
        "For each activation patch, divide the sum of squared errors of each weight edit by the patch movement. Match requires smaller error for the corresponding edit on both patches. Times include tracing thirteen variants and eight duplicate histories in a shared process. This measures the intervention protocol, not deployed generation speed.",
        "",
        "| Width | First with Start | First with Body | Later with Start | Later with Body | Match | Seconds |",
        "|---|---:|---:|---:|---:|---|---:|",
        *fits,
        "",
        "For each set of 64 histories, Full sums squared normalized-state changes from Hold to Early. First and Later divide the corresponding isolated movements by Full. Patch residual is the squared error after adding those two activation changes, divided by Full. File residual uses Start and Body instead. The file calculation includes the effects of rounding and imperfect separation of input features.",
        "",
        "| Width | View | Full | First | Later | Patch residual | File residual |",
        "|---|---|---:|---:|---:|---:|---:|",
        *totals,
        "",
        "Exploratory comparison of the two starting adapters' first tokens. On disagreements, the intended reference is Early for work and the original for tools. Third counts a new choice matching neither adapter. Broken counts changes where both originally agreed. These rows measure imitation. Either starting adapter can be wrong.",
        "",
        "| Width | Edit | Work disagreements | Early | Original | Third | Broken | Tool disagreements | Original | Early | Third | Broken |",
        "|---|---|" + "---:|" * 10,
        *choices,
        "",
    ]


def behavioral():
    t = trial.stage()
    if not t.tool_marker(e.WIDE, e.HOLD).is_file():
        return []
    import dense_report

    gold = dict(dense_report.teacher()[1])
    results = {}
    stable = {}
    costs = []
    for w in e.WIDTHS:
        module, key = t.ref(w)
        results[w, "original"] = module.stage().checked(key, t.TOOLS)
        for m in (e.EARLY, *e.ARMS):
            driver = trial.endpoints if m == e.EARLY else t
            path = driver.tool_marker(w, m)
            if not path.is_file():
                continue
            results[w, m] = driver.tool_checked(w, m)
            doc = read(path)["data"]
            seconds = sum(doc[k]["seconds"] for k in ("first", "second"))
            costs.append(
                row(
                    w,
                    m,
                    "tools",
                    f"{sum(doc['buffers'].values()):.2f}",
                    f"{seconds:.2f}",
                    "—",
                    "—",
                )
            )
    if t.marker(e.WIDE, e.HOLD).is_file() and all(
        trial.endpoints.marker(w, e.EARLY).is_file() for w in e.WIDTHS
    ):
        study = d.draw()
        bench = study.suite()
        inputs = bench.dataset()
        qs = inputs[0][0]
        draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
        gold.update(bridge.old.prior.earlier.split(bench.teacher(inputs), draws))
        for w in e.WIDTHS:
            for m in ("original", e.EARLY, *e.EDITS):
                driver = trial.endpoints if m == e.EARLY else t
                if m == "original":
                    setup = study.runner().checked(d.KEY, w, inputs)
                elif driver.marker(w, m).exists():
                    setup = driver.runner().checked(w, m, inputs)
                else:
                    continue
                _, runs, docs = setup
                scores, same, _ = bridge.old.audit.result(runs, docs, draws)
                results[w, m].update(scores)
                stable[w, m] = same
                for mode, doc in docs.items():
                    costs.append(
                        row(
                            w,
                            m,
                            mode,
                            *bridge.old.prior.parallel.cost(doc),
                            "yes" if same else "no",
                        )
                    )
    outcome = []
    decision = []
    for (w, m), scores in results.items():
        original = results[w, "original"]
        for k, hits in scores.items():
            early = results[w, e.EARLY][k]
            outcome.append(
                row(
                    w,
                    m,
                    k,
                    *bridge.differences(
                        hits, gold[k], original[k], results[e.WIDE, m][k]
                    ),
                    len(hits - early),
                    len(early - hits),
                )
            )
        if (w, m) in stable and m in e.EDITS:
            ok = (w, e.RESTORE) in results and bridge.passed(
                gold, original, scores, stable[w, m] and stable[w, "original"]
            )
            decision.append(w + " " + m + (" passed." if ok else " failed."))
    return [
        "Completed tasks use the same teacher and budgets as the adapter comparison. Tool catalogs score full commands and readings. Keep, Miss and Extra compare with teacher successes. Gain and loss compare each success set with the original search adapter at that width, the corresponding wide file and Early at that width.",
        "",
        "| Width | Edit | Skill | Solved | Keep | Miss | Extra | Original gain | Original loss | Wide gain | Wide loss | Early gain | Early loss |",
        "|---|---|---|" + "---:|" * 10,
        *outcome,
        "",
        "Buffer sums and measured call times use the same conventions as the adapter table. Both reasoning orders must agree.",
        "",
        "| Width | Edit | Run | MiB | Seconds | Tokens | Repeat |",
        "|---|---|---|---:|---:|---:|---|",
        *costs,
        "",
        "A pass requires extra teacher successes on each unaided draw, no original losses on any skill and exact rollback. "
        + (" ".join(decision) if decision else "Reasoning checks pending."),
        "",
    ]


def report():
    if not e.DONE.exists():
        return []
    data = e.checked()
    means = averages(data)
    costs = [
        row(w, *(data["files"][e.key(w, e.SOFT)][k] for k in ("parameters", "bytes")))
        for w in e.WIDTHS
    ]
    detail = [
        row(
            z["layer"],
            f"{z['separation']:.5f}",
            *(f"{value:.5f}" for k in e.SORT for value in z["errors"][k][2:]),
        )
        for z in data["sites"]
    ]
    positions = [
        row(
            "Full change" if m == e.HOLD else m,
            *(f"{z:.7g}" for z in data["positions"][m]),
        )
        for m in e.PART
    ]
    return [
        START
        + " [Change the four input rows while preserving the output directions](ACTIVATIONS.md#can-we-sort-the-changes-within-the-same-four-directions). Every variant at a given width uses these same costs. The initial fifteen edits are learned at full width only. Drift receives byte-identical input rows.",
        "",
        "| Width | Parameters | Bytes |",
        "|---|---:|---:|",
        *costs,
        "",
        "Work measures squared error from Early on reasoning histories. Tools measures error from the search adapter. Divide each by the original squared difference and average all fifteen sites. Lower is better. These results hold the archived inputs fixed. Checks were visible in the initial screen. Soft uses a continuous linear map, Hard keeps two directions and Half averages the two inputs.",
        "",
        "| Edit | Fit work | Fit tools | Check work | Check tools |",
        "|---|---:|---:|---:|---:|",
        *(row(k, *(f"{q:.5f}" for q in means[k])) for k in e.SORT),
        "",
        "Separation is the sum of the leading two eigenvalues of the normalized difference on the fitting set. The other columns use the 256 check histories.",
        "",
        "| Layer | Separation | Soft work | Soft tools | Hard work | Hard tools | Half work | Half tools |",
        "|---|" + "---:|" * 7,
        *detail,
        "",
        "[Separate the component aligned with the common first token](ACTIVATIONS.md#does-the-shared-first-token-cause-the-layer-2-effect). Layer 2 mean squared output changes from Hold at six sampled positions on the same checks, before multiplying by the common adapter scale of two. This is a single-layer calculation with fixed inputs.",
        "",
        "| Component | Last | First | Interior 1 | Interior 2 | Interior 3 | Penultimate |",
        "|---|" + "---:|" * 6,
        *positions,
        "",
        *swaps(),
        *behavioral(),
    ]
