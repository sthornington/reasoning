"""Keep the reliability of reconstructed training labels separate from transfer."""

import interchange as t
import interchange_export as deployment
import interchange_fit as fit
import order_transfer as transfer
import pair_labels as label
import pair_review
import route_interactive as tools
from followups import row, wins
from interchange_report import compare, sets
from order_report import breakdown, difference
from precision_trial import count_routes
from reasoning_guard import validate
from width_study import read


def accuracy(data):
    rows = t.groups("fit")
    groups = {k: 0 for k in t.TRAIN}
    right = 0
    for item, scores in zip(rows, data, strict=True):
        answer = label.key(item)
        if scores == answer:
            groups[item["kind"]] += 1
        right += sum(x == y for x, y in zip(scores, answer, strict=True))
    return [right, *groups.values(), sum(groups.values())]


def targets():
    rows = []
    for k, title in label.ARMS.items():
        source = fit.donor(k)
        y, _ = fit.targets(source, k)
        rows.append(row(title, *accuracy(y)))
    return [
        "## Does knowing which answers should change help transfer?",
        "",
        "The 14B model often favors the same choice on both sides of a change. During training only, we tell the label generator which pairs must reverse and which must agree. Choose the assignment with the larger sum of teacher scores, subject to that rule. For a reversal, compare the two A-minus-B margins. For agreement, use the sign of their sum. The generator receives neither the right orientation nor the expected letter. The answer-key control uses the known answers directly.",
        "",
        "The first table measures the quality of the reconstructed training labels, before training the student. Each training group contains two pairs and one choice alphabet. The self control uses the starting student's own scores under the same rule.",
        "",
        "| Source | Correct /576 | Sum /48 | Correction /48 | Entry /48 | Groups /144 |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def results():
    if not all(t.output(k).is_file() for k in ("small", "dense")):
        return []
    out = targets()
    choices = {}
    cases = {}
    scores = []
    costs = []
    controls = []
    teachers = {
        k: transfer.reference(k)
        for k in transfer.SOURCES
        if transfer.marker(k).is_file()
    }
    for fmt in ("Native", "Q4"):
        for arm, title in label.ARMS.items():
            if not fit.record(arm).is_file():
                continue
            data = read(fit.record(arm))
            routes = fit.verify(arm, data)
            if fmt == "Q4":
                if not deployment.done(arm).exists():
                    continue
                data = read(deployment.done(arm))
                research, routes, guard = deployment.verify(arm, data)
                _, hits, _ = validate(guard, data["spec"]["model"], "direct")
                costs.append(
                    row(
                        title,
                        f"{data['spec']['weights']['bytes']:,}",
                        f"{sum(data['buffers'].values()):,.0f}",
                        sum(hits.values()),
                        sum(x["correct"] for x in guard["games"]),
                        *(
                            len(wins(research[tools.STANDARD][m]["rows"]))
                            for m in tools.MODES
                        ),
                    )
                )
            tag = title + " · " + fmt
            a = sets(data["answers"])["both"]
            b = label.verify(data["heldout"])
            choices[fmt, arm] = a
            cases[fmt, arm] = b
            scores.append(
                row(
                    tag,
                    len(a),
                    *breakdown(data["heldout"]["answers"]),
                    *(
                        len(teachers[k] - b) if k in teachers else "–"
                        for k in ("dense", "teacher")
                    ),
                    len(count_routes(routes)),
                )
            )
        key = (fmt, "paired14")
        if key in cases:
            for k in ("single14", "paired_self", "true_labels"):
                control = fmt, k
                if control not in cases:
                    continue
                for title, source, metric in [
                    ("Earlier", choices, compare),
                    ("Follow-up", cases, difference),
                ]:
                    matched = metric(source[control], source[key])
                    if source[control] == source[key]:
                        matched = (*matched[:-1], "No differences observed")
                    controls.append(row(fmt, label.ARMS[k], title, *matched))
    if scores:
        out += [
            "### Can the student reverse its answer on its own?",
            "",
            "All four fits set a target margin of +4 for A or −4 for B and reward either valid letter. They use the same initial weights, six matrices, rank, optimizer, training order and number of updates. The deployed model receives a single prompt, with no indication of which other prompts are related. Earlier counts complete groups from the first 128-group test. The next five columns use the 64-group follow-up. We saw that the original Q4 file failed all reversals on this panel before proposing the training method, so these are exploratory results. Missed counts follow-up groups solved by each larger model and lost by the student. Routes is a separate unrelated test.",
            "",
            "| Model | Earlier /128 | Valid /512 | Right /512 | Reversal /64 | Stable /64 | Complete /64 | Missed 14B | Missed 120B | Routes /288 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *scores,
            "",
        ]
    if controls:
        out += [
            "Compare the student trained on 14B scores with relations to the indicated control. Lost and gained count whole groups. The 95% intervals use 2,000 paired resamples and the change is in percentage points. Observing no differences cannot establish equivalence.",
            "",
            "| Runtime | Reference | Test | Kept | Lost | Gained | Change | 95% interval |",
            "|---|---|---|---:|---:|---:|---:|---|",
            *controls,
            "",
        ]
    if costs:
        out += [
            "Each Q4 file runs independently with the original tool instructions. GPU MiB sums the model, compute and cache buffers in the decision test.",
            "",
            "| Source | File bytes | GPU MiB | Direct pairs /112 | Games /24 | Tools /24 | Reading /24 |",
            "|---|---:|---:|---:|---:|---:|---:|",
            *costs,
            "",
        ]
    review = []
    for arm, title in pair_review.ARMS.items():
        marker = pair_review.marker(arm)
        if marker.is_file():
            review.append(row(title, *pair_review.hits(arm, read(marker))))
    if review:
        out += [
            "### Did the student learn the training assignments?",
            "",
            "Reopen each native model and let it answer the same 576 training prompts. Target requires matching the four assigned training labels, including any mistakes. Correct requires matching all four true answers. Then exchange the meaning of A and B while keeping the premises, wording and order of yes and no fixed. Both requires all eight true answers under the two mappings. This measures learning on familiar content.",
            "",
            "| Model | Target /144 | Correct /144 | Reversed /144 | Both /144 |",
            "|---|---:|---:|---:|---:|",
            *review,
            "",
        ]
    return out
