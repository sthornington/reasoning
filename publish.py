"""Build the LAN reading room from an explicit list of research documents."""

import html
import json
import os
import re
from datetime import datetime
from pathlib import Path

import markdown

PUBLIC = Path(".local/site")
SOURCES = [
    ("index", "Overview", "Overview", ""),
    ("mission", "Conserve intelligence", "Experiment", "MISSION.md"),
    ("width", "Dense compression", "Experiment", "reports/width.md"),
    ("binding", "Attention and quantity selection", "Experiment", "reports/binding.md"),
    ("operands", "Which quantities matter?", "Experiment", "reports/operands.md"),
    ("policy", "Learning when to search", "Experiment", "reports/policy.md"),
    ("loop", "Reasoning per token", "Experiment", "reports/loop.md"),
    ("recurrence", "Loop design", "Experiment", "LOOP.md"),
    ("activations", "Activation map", "Experiment", "reports/activations.md"),
    ("interventions", "How to isolate a circuit", "Experiment", "ACTIVATIONS.md"),
    ("cognition", "Puzzles, games & research", "Experiment", "reports/cognition.md"),
    ("retention", "Retention results", "Experiment", "reports/inquiry.md"),
    ("inquiry", "Decisions and tools", "Experiment", "INQUIRY.md"),
    ("condense", "120B to 3B", "Experiment", "CONDENSE.md"),
    ("transfer", "Transfer results", "Experiment", "reports/transfer.md"),
    ("search", "Independent search", "Experiment", "reports/research-audit.md"),
    ("mac", "Run the small model", "Experiment", "MAC.md"),
    ("core", "Distillation", "Experiment", "CORE.md"),
    ("audit", "Fresh evidence check", "Experiment", "reports/audit.md"),
    ("validation", "Held-out results", "Experiment", "reports/validation.md"),
    ("theta", "Theta steering", "Experiment", "THETA.md"),
    ("results", "Pilot findings", "Experiment", "RESULTS.md"),
    ("comparison", "14B versus 8B", "Data", "reports/dense-comparison.md"),
    ("small", "14B versus 3B", "Data", "reports/dense-versus-small.md"),
    ("runs", "All pilot runs", "Data", "reports/report.md"),
    ("guardrails", "Refusal in the 120B teacher", "Research", "GUARDRAILS.md"),
    ("weights", "Theta & weight space", "Research", "WEIGHT_SPACE.md"),
    ("research", "Cale & external memory", "Research", "RESEARCH.md"),
    ("jepa", "JEPA & retrieval", "Research", "JEPA.md"),
    ("speed", "Inference speed", "Methods", "OPTIMIZATION.md"),
    ("plan", "Research plan", "Methods", "PLAN.md"),
    ("methods", "Reproduction", "Methods", "README.md"),
]


def nav(key):
    parts = []
    group = ""
    for slug, title, section, _ in SOURCES:
        if section != group:
            if section != "Overview":
                parts.append(f"<small>{section}</small>")
            group = section
        current = ' aria-current="page"' if slug == key else ""
        parts.append(f'<a href="{slug}.html"{current}>{html.escape(title)}</a>')
    return "".join(parts)


def shell(key, title, content, toc=""):
    idx = next(i for i, s in enumerate(SOURCES) if s[0] == key)
    nxt = SOURCES[(idx + 1) % len(SOURCES)]
    when = datetime.now().astimezone().strftime("%d %b %Y · %H:%M %Z")
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)} · Reasoning Lab</title>
<link rel="icon" href="data:,"><link rel="stylesheet" href="style.css"></head>
<body><header><div><a class="logo" href="index.html"><span class="mark" aria-hidden="true">◇</span> Reasoning Lab</a>
<span>Weight-space research &nbsp; / &nbsp; GB10</span><details><summary>Contents</summary><nav>{nav(key)}</nav></details></div></header>
<div class="page"><aside><nav aria-label="Research documents">{nav(key)}</nav><div class="updated">Edition<br>{when}</div></aside>
<main id="main"><div class="section">{SOURCES[idx][2]} &nbsp; / &nbsp; {idx + 1:02} of {len(SOURCES)}</div>
{toc}{content}
<footer><span>Next</span><a href="{nxt[0]}.html">{html.escape(nxt[1])} &nbsp; →</a></footer></main></div></body></html>'''


def audit_chart():
    """Read only the published aggregate tables. Never include run files."""
    labels = {
        "Original 3B": "Parent",
        "Varied order": "Reordered",
        "Paired repair": "Paired",
        "Full width + paired training": "Full + paired",
    }
    source = Path("reports/audit.md").read_text().split("## Paired differences")[0]
    outcomes = {}
    for line in source.splitlines():
        if not line.startswith("| "):
            continue
        label, *counts = [s.strip() for s in line.strip("|").split("|")]
        if label not in labels:
            continue
        values = [float(s) for s in counts]
        metrics = outcomes.setdefault(label, {})
        if len(values) == 5:
            metrics["joint"] = values[4]
        if len(values) == 8:
            metrics.update(reason=values[2], search=values[4], format=values[5])
    plots = []
    for key, limit, title in [
        ("joint", 256, "All four record versions"),
        ("reason", 256, "Arithmetic and ordering"),
        ("search", 128, "Supported searches"),
        ("format", 128, "Instruction following"),
    ]:
        bars = []
        for label, values in outcomes.items():
            value = int(values[key])
            if not 0 <= value <= limit:
                raise ValueError("Invalid report count")
            bars.append(
                f'<div class="bar"><span>{labels[label]}</span><div><b style="width:{100 * value / limit:.2f}%"></b></div><strong>{value}</strong></div>'
            )
        plots.append(
            f'<div class="plot"><h3>{title} · {limit} cases</h3>{"".join(bars)}</div>'
        )
    return f"""<figure class="fresh"><figcaption>Fresh questions · correct answers</figcaption>
<div class="charts">{"".join(plots)}</div>
<p class="caption">The original parent has 3.43B text weights. Reordered and Paired have 3.22B each. Paired adds examples in which changing one name determines whether a record answers the question. Full + paired applies the same training to the original width. <a href="audit.html">Compare paired gains and losses</a></p></figure>"""


def transfer_chart():
    labels = {
        "Starting student GGUF": "Before",
        "120B-trained GGUF": "After",
        "120B teacher": "Teacher",
    }
    scores = {}
    source = Path("reports/transfer.md").read_text().split("## Overlap with")[0]
    for line in source.splitlines():
        if not line.startswith("| "):
            continue
        name, *cells = [item.strip() for item in line.strip("|").split("|")]
        if name in labels:
            counts = [int(value) for value in cells[:4]]
            if sum(counts) != int(cells[4]) or any(not 0 <= x <= 192 for x in counts):
                raise ValueError("Unexpected transfer totals")
            scores[name] = counts
    plots = []
    for i, title in enumerate(
        (
            "Multiplication and subtraction",
            "Completed years",
            "Middle rank of five",
            "Difference after a bonus",
        )
    ):
        bars = []
        for name, label in labels.items():
            value = scores[name][i]
            bars.append(
                f'<div class="bar"><span>{label}</span><div><b style="width:{100 * value / 192:.2f}%"></b></div><strong>{value}</strong></div>'
            )
        plots.append(f'<div class="plot"><h3>{title}</h3>{"".join(bars)}</div>')
    return f"""<figure class="fresh transfer"><figcaption>Correct out of 192 per skill · short answers</figcaption>
<div class="charts">{"".join(plots)}</div>
<p class="caption">Before and after use the same 2.81 GB format. The 120B model provided the training answers. It ran separately on the same test questions. <a href="transfer.html">See the overlap with teacher successes and harder tests →</a></p></figure>"""


def compression_chart():
    """Read only the aggregate paired arithmetic table, never the private runs."""
    report = Path("reports/width.md").read_text()
    table = report.partition("| Model | Ten · change |")[2].partition("\n\n")[0]
    scores = {}
    for line in table.splitlines():
        if not line.startswith("| "):
            continue
        name, *cells = [item.strip() for item in line.strip("|").split("|")]
        if len(cells) != 6:
            raise ValueError("Unexpected arithmetic columns")
        a, b, x, c, d, y = map(int, cells)
        for change, fixed, both in ((a, b, x), (c, d, y)):
            if (
                not max(0, change + fixed - 96)
                <= both
                <= min(change, fixed)
                <= max(change, fixed)
                <= 96
            ):
                raise ValueError("Impossible paired totals")
        scores[name] = (x, y)
    if "120B teacher" not in scores or "Narrowed · 1917" not in scores:
        return ""
    series = {
        "120B teacher": "120B teacher",
        "Parent · 1917": "3.22B parent",
        "2.63B selected · 1917": "2.63B selected",
        "2.63B near uniform · 1917": "2.63B even",
        "2.63B final six · 1917": "2.63B final six",
        "2.63B random six · 1917": "2.63B random",
        "Narrowed · 1917": "2.45B cut",
        "Paired correction · 1917": "Paired fit",
        "Ordinary correction · 1917": "Ordinary fit",
        "Keep selected six · 1917": "Keep selected",
        "Keep final six · 1917": "Keep final six",
        "Keep random six · 1917": "Keep random",
        "Keep weakest six · 1917": "Keep weakest",
    }
    plots = []
    for i, title in enumerate(("Ten-kilometer changes", "One-kilometer changes")):
        bars = []
        for name, label in series.items():
            if name in scores:
                n = scores[name][i]
                bars.append(
                    f'<div class="bar"><span>{label}</span><div><b style="width:{100 * n / 96:.2f}%"></b></div><strong>{n}</strong></div>'
                )
        plots.append(f'<div class="plot"><h3>{title}</h3>{"".join(bars)}</div>')
    return f"""<figure class="fresh compression"><figcaption>How much subtraction survives compression?</figcaption>
<div class="charts">{"".join(plots)}</div>
<p class="caption">Each column counts 96 hiking problems. All four answers must be correct, including two where a changed distance should have no effect. The 2.63B models keep six blocks intact or spread capacity almost evenly. All rows from the 2.45B cut down use the same smaller budget. Each response has a 12-token limit. First training run, seed 1917. <a href="width.html">Compare individual losses, controls and replications →</a></p></figure>"""


def dispatch_line(state):
    """Render a dispatch snapshot using fixed descriptions and counts only."""
    titles = {
        "work-literal": "Tracing answer digits in working text",
        "logic-map": "Comparing changes of premise at 52 sites",
        "logic-teacher": "120B · matched deduction problems",
        "precision-map": "Mapping the effect of precision in 26 layers",
        "precision-edits": "Verifying three equal-size files",
        "matched-core-deliberating": "3.22B Q4 · reasoning and games",
        "matched-wide-direct": "3.43B Q4 · short answers and games",
        "matched-wide-deliberating": "3.43B Q4 · reasoning and games",
        "live-inputs": "Checking inputs for fresh tests",
        "live-teacher-ordinary": "120B · fresh reasoning and games",
        "live-core-ordinary": "3.22B Q4 · fresh reasoning and games",
        "live-core-reserve": "3.22B Q4 · live answer deadline",
        "live-small-ordinary": "1.96B Q4 · fresh reasoning and games",
        "prefix-joint": "Testing interactions between restored layers",
        "prefix-fit": "Refitting four projections at fixed deployment size",
        "live-small-reserve": "1.96B Q4 · live answer deadline",
        "prefix-effect": "Tracing the effect of a premise during generation",
        "work-path": "Tracking attention and feed-forward effects on final answers",
        "drift-fit": "1.96B · sequential weight corrections",
        "threshold-replay-teacher": "120B · research decisions under new thresholds",
        "deadline-core": "3.22B · extended reasoning",
        "deadline-wide": "Trained 3.43B · extended reasoning",
        "deadline-teacher": "120B · extended reasoning",
        "deadline-student": "Unedited 3.43B · extended reasoning",
        "deadline-small": "1.96B Q4 · extended reasoning",
    }
    categories = {
        "logic-fit-": "Learning changes in the teacher’s decisions",
        "logic-patch-": "Editing four attention outputs",
        "logic-verify-": "Checking a reloaded logic edit",
        "logic-": "Testing deduction and prior successes",
        "prefix-export-": "Exporting a conditional update",
        "prefix-direct-": "Checking tools and prior decisions",
        "precision-direct-": "Fixed storage · tools and short answers",
        "precision-long-": "Fixed storage · reasoning and games",
        "live-": "Fresh reasoning and games · answer policies",
        "trace-long-": "Compressed Q4 · reasoning and games",
        "trace-direct-": "Compressed Q4 · tools and short answers",
        "trace-convert-": "Exporting compressed weights to Q4",
        "paired-letter-check-": "Decision tests with reversed labels",
    }
    current = state.get("current") or ""
    title = titles.get(current) or next(
        (v for k, v in categories.items() if current.startswith(k)),
        "Compression and transfer",
    )
    stamp = datetime.fromisoformat(state["time"]).strftime("%H:%M")
    counts = [state[k] for k in ("complete", "eligible", "waiting")]
    if any(type(n) is not int or n < 0 for n in counts):
        raise ValueError("Invalid dispatch count")
    if not current:
        title = "Queue snapshot"
    return (
        f'<div class="dispatch"><strong>{title}</strong>'
        f"<span>At {stamp} · {counts[0]:,} steps complete · {counts[1]:,} eligible · {counts[2]:,} waiting</span>"
        '<a href="width.html">Queue details →</a></div>'
    )


def queue_status():
    path = Path(".local/queue-check.json")
    if not path.is_file():
        return ""
    data = json.loads(path.read_text())
    checked = datetime.fromisoformat(data["checked"]).strftime("%d %b %H:%M %Z")
    jobs = [*data["running"], *data["started"]]
    busy = "GPU reserved" if data["gpu_reserved"] else "GPU lock free"
    if jobs:
        titles = {
            "route-teacher": "120B routing comparison",
            "route-transfer": "routing weight transfers",
            "loop-off": "single-pass checks",
            "campaign": "dense compression and transfer",
        }
        work = "Running or queued · " + ", ".join(titles.get(job, job) for job in jobs)
    elif data["review"]:
        work = "Stopped for review"
    elif data["gpu_reserved"]:
        work = "GPU reserved outside this queue"
    else:
        work = "Queue finished · no experiment running"
    review = " · Needs review" if data["review"] and jobs else ""
    snapshot = Path(".local/results/inquiry/width/queue.json")
    if "campaign" in jobs and snapshot.is_file():
        summary = dispatch_line(json.loads(snapshot.read_text()))
        return f'<p class="caption">Last check · {html.escape(checked)} · <span>{busy}{review}</span></p>{summary}'
    return f'<p class="caption">Last check · {html.escape(checked)} · {html.escape(work)} · {busy} · Latest output {int(data["age_minutes"])} min before check{review}</p>'


def tool_comparison(report):
    """Draw from the aggregate policy document only."""

    def rows(header):
        table = report.partition(header)[2].partition("\n\n")[0]
        for line in table.splitlines():
            if line.startswith("| 120B |"):
                yield [x.strip() for x in line.strip("|").split("|")][1:]

    values = {}
    for word, mode, _, card, repeat, month, exact, _, _ in rows(
        "| Model | Template | Mode | Malformed first |"
    ):
        if not (
            0 <= int(exact) <= min(int(card), int(month)) <= 24
            and 0 <= int(repeat) <= int(card) <= 24
            and int(repeat) + int(month) <= 24
        ):
            raise ValueError("Impossible interactive counts")
        values[word, mode] = [int(exact), int(repeat)]
    for word, short, _, long, *_ in rows(
        "| Model | Template | Direct | Direct pairs |"
    ):
        for mode, score in (("Direct", short), ("Deliberating", long)):
            if not 0 <= int(score) <= 24:
                raise ValueError("Invalid reading count")
            if (word, mode) in values:
                values[word, mode].append(int(score))
    labels = {
        ("Name", "Direct"): "Example · 24",
        ("Name", "Deliberating"): "Example · 768",
        ("Prose", "Direct"): "Prose · 24",
        ("Prose", "Deliberating"): "Prose · 768",
    }
    if not all(len(values.get(k, ())) == 3 for k in labels):
        return ""

    def plot(column, title):
        bars = []
        for k, label in labels.items():
            n = values[k][column]
            bars.append(
                f'<div class="bar"><span>{label}</span><div><b style="width:{n / 24:.2%}"></b></div><strong>{n}</strong></div>'
            )
        return f'<div class="plot"><h3>{title}</h3>{"".join(bars)}</div>'

    compact = ""
    if "### Which feed-forward blocks recover correct actions for seed 1917?" in report:
        compact = '<p class="caption"><a href="policy.html#how-much-of-the-transferred-behavior-survives-a-smaller-file">Compare the compressed files →</a> &nbsp; <a href="policy.html#which-feed-forward-blocks-recover-correct-actions-for-seed-1917">Inspect all 26 block swaps →</a></p>'
    return f"""{compact}<figure class="fresh"><figcaption>120B teacher · 24 research decisions</figcaption>
<div class="charts">{plot(0, "Correct with independent search")}{plot(2, "Correct with both records supplied")}</div>
<p class="caption">Each row uses the same 24 questions. Example shows the search syntax. Prose describes it in words. The number gives the token limit per response. The 768-token runs also enable deliberation.</p>
<details><summary>How often did it repeat a successful lookup?</summary>
{plot(1, "Same card retrieved twice · lower is better")}
<p class="caption">Repeating the first request spends the second and final call, leaving no way to retrieve the measurement. <a href="policy.html#where-do-interactive-tool-calls-break-down">See action counts and matched reading scores →</a></p></details></figure>"""


def reasoning_comparison(report, model="120B"):
    title = "120B teacher" if model == "120B" else model
    header = "| Capability | Model | Direct | Long | Kept | Gained | Lost |"
    table = report.partition(header)[2].partition("\n\n")[0]
    entries = {}
    for line in table.splitlines():
        if not line.startswith("| "):
            continue
        cells = [v.strip() for v in line.strip("|").split("|")]
        if len(cells) != 12 or cells[1] != model:
            continue
        label = cells[0]
        cap = 24 if label == "Switch game" else 16
        direct, long, kept, gained, lost = map(int, cells[2:7])
        if (
            label in entries
            or min(direct, long, kept, gained, lost) < 0
            or direct != kept + lost
            or long != kept + gained
            or direct + gained > cap
            or (model == "120B" and int(cells[9]) != gained)
        ):
            raise ValueError("Invalid paired reasoning counts")
        entries[label] = (direct, long, kept, gained, lost)
    if not entries:
        return ""
    if len(entries) != 8 or "Switch game" not in entries:
        raise ValueError("Missing an unaided reasoning capability")
    games = entries.pop("Switch game")
    d, l, _, gained, lost = map(sum, zip(*entries.values(), strict=True))

    def plot(i, title):
        bars = []
        for label, counts in entries.items():
            n = counts[i]
            bars.append(
                f'<div class="bar"><span>{html.escape(label)}</span><div><b style="width:{n / 16:.2%}"></b></div><strong>{n}</strong></div>'
            )
        return f'<div class="plot"><h3>{title}</h3>{"".join(bars)}</div>'

    return f"""<figure class="fresh"><figcaption>{html.escape(title)} · unaided reasoning</figcaption>
<div class="charts">{plot(0, f"Direct · {d} of 112 pairs")}{plot(1, f"Deliberating · {l} of 112 pairs")}</div>
<p class="caption">Each bar counts complete pairs out of 16. The model must solve both variants after one change to the problem. Deliberating gained {gained} pairs and lost {lost}. The mode and response limit change together, from 24 to 768 tokens.</p>
<p class="caption">The separate interactive game required two tests followed by a sequence of actions. The model solved {games[0]} of 24 games directly and {games[1]} with deliberation. <a href="cognition.html#which-reasoning-successes-depend-on-the-response-mode">Compare answers, paired losses and token use →</a></p></figure>"""


def decision_comparison(report):
    """Read only the public aggregate tables, preserving missing runs."""

    def series(header, col, limit):
        body = report.partition(header)[2].partition("\n\n")[0]
        rows = {}
        for line in body.splitlines()[1:]:
            if not line.startswith("| "):
                continue
            cells = [x.strip() for x in line.strip("|").split("|")]
            label, value = cells[0], int(cells[col])
            if label in rows or not 0 <= value <= limit:
                raise ValueError("Invalid decision aggregate")
            rows[label] = value
        return rows

    answers = series("| Model | Valid /1024 |", 7, 128)
    tools = series("| Model | Independent | Groups /12 |", 1, 24)
    exported = series("| Q4 model | File bytes | GPU MiB | Batch ms |", 7, 24)
    if not answers or not tools or not exported:
        return ""
    labels = {
        "Starting 2.45B": "Before",
        "Options alone": "Format only",
        "Self plus options": "Self",
        "Ordinary plus options": "14B scores",
        "Swaps plus options": "14B + swap",
        "Mispaired plus options": "Mispaired",
    }

    def bars(native, portable, maximum):
        cells = []
        for key, title in labels.items():

            def show(value, mode):
                if value is None:
                    return '<span class="missing">Pending</span>'
                return f'<span class="mark {mode}"><i style="width:{100 * value / maximum:.2f}%"></i><b>{value}</b></span>'

            cells.append(
                f'<div class="measure"><span>{title}</span><div>{show(native.get(key), "native")}{show(portable.get(key), "portable")}</div></div>'
            )
        return "".join(cells)

    base = {**answers, "Starting 2.45B": answers.get("2.45B")}
    q4 = {
        key.removeprefix("Q4 · "): n
        for key, n in answers.items()
        if key.startswith("Q4 · ")
    }
    return f"""<figure class="decisions"><figcaption>Which gains survive deployment? · 2.45B parameters</figcaption>
    <p class="legend"><span>Native BF16</span><span>Standalone Q4</span></p>
    <div class="charts">
    <div class="plot"><h3>Complete decision groups · 128</h3>{bars(base, q4, 128)}</div>
    <div class="plot"><h3>Independent research decisions · 24</h3>{bars(tools, exported, 24)}</div>
    </div>
    <p class="caption">A group requires eight correct replies under two sets of option letters. The research tasks require the model to find both records and cite the deciding values. All training variants here reward using one of the two permitted letters. Format only gives no signal about which one is right. <a href="cognition.html#does-the-student-learn-when-a-change-should-alter-the-decision">Compare retained cases and controls →</a></p></figure>"""


def channel_comparison(report):
    header = "| Model | Original | Original + | Compact | Compact + | Kept | Missed | Additional | All four |"
    body = report.partition(header)[2].partition("\n\n")[0]
    rows = []
    seen = set()
    for line in body.splitlines():
        if not line.startswith("| "):
            continue
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) != 9 or cells[0] in seen:
            raise ValueError("Malformed channel comparison")
        seen.add(cells[0])
        values = [int(x) for x in cells[1:5] + cells[-1:]]
        if min(values) < 0 or max(values) > 24 or values[-1] > min(values[:4]):
            raise ValueError("Inconsistent research counts")
        marks = "".join(
            f'<td style="background:rgba(20,129,111,{v / 48:.3f})">{v}</td>'
            for v in values
        )
        rows.append(f'<tr><th scope="row">{html.escape(cells[0])}</th>{marks}</tr>')
    if not rows:
        return ""
    return f"""<figure class="order-grid">
    <h2>Can the same weights survive a change in instructions?</h2>
    <p>Each cell counts correct research decisions out of 24. A plus sign means the instructions include a sample answer. The last column counts decisions solved under all four wordings.</p>
    <div class="scroll"><table><thead><tr><th>Model or order</th><th>Original</th><th>Original +</th><th>Compact</th><th>Compact +</th><th>All four</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <p class="caption">Below the 120B reference, each row uses the same 2.45B student reordered before Q4 export. Each file occupies 1.55 GB. <a href="cognition.html#which-teacher-decisions-survive-under-the-same-instructions">Inspect retrieval and reading →</a> &nbsp; <a href="cognition.html#can-reordering-channels-protect-reasoning-during-compression">See how the weights changed →</a></p></figure>"""


def live_overlap(report, scores):
    """Only compare matched deadline successes on the current 120B panel."""
    if ("120B", "ordinary") not in scores:
        return ""
    header = "| Student | Skill | Teacher | Ordinary | Recovered | Lost | Shared | Cut | Error | Student only |"
    lines = report.partition(header)[2].partition("\n\n")[0]
    models = [name for name in ("3.22B Q4", "1.96B Q4") if (name, "reserve") in scores]
    if not lines or not models:
        return ""
    table = {}
    for line in lines.splitlines():
        if not line.startswith("| "):
            continue
        name, skill, *values = [s.strip() for s in line.strip("|").split("|")]
        if name not in models:
            continue
        t, start, gained, lost, shared, cut, error, extra = map(int, values)
        n = {"All pairs": 112, "Switch game": 24}.get(skill, 16)
        if (
            (name, skill) in table
            or min(map(int, values)) < 0
            or start + gained - lost != shared
            or lost > start
            or start + gained > t
            or shared + cut + error != t
            or t + extra > n
        ):
            raise ValueError("Invalid matched counts")
        table[name, skill] = (t, shared, extra)
    skills = [
        k
        for name, k in table
        if name == models[0] and k not in ("All pairs", "Switch game")
    ]
    if len(skills) != 7:
        raise ValueError("Incomplete matched counts")
    for name in models:
        for i, key in enumerate(("All pairs", "Switch game")):
            total, shared, extra = table[name, key]
            if (
                total != scores["120B", "ordinary"][i]
                or shared + extra != scores[name, "reserve"][i]
            ):
                raise ValueError("Mismatched reserve scores")
        if (
            tuple(sum(table[name, k][i] for k in skills) for i in range(3))
            != table[name, "All pairs"]
        ):
            raise ValueError("Mismatched skill totals")
    columns = "".join(f'<th scope="col">{m.split()[0]}</th>' for m in models)
    rows = []
    for skill in [*skills, "All pairs", "Switch game"]:
        total = table[models[0], skill][0]
        if any(table[name, skill][0] != total for name in models):
            raise ValueError("Mismatched teacher")
        cells = "".join(f"<td>{table[name, skill][1]}</td>" for name in models)
        rows.append(
            f'<tr><th scope="row">{html.escape(skill)}</th><td>{total}</td>{cells}</tr>'
        )
    return f"""<details class="overlap"><summary>Which teacher successes survived?</summary>
<p>Each student column counts the same pairs or games the 120B teacher solved, with the deadline enabled for the student. A question pair counts only if both answers are right.</p>
<div class="scroll"><table><thead><tr><th scope="col">Skill</th><th scope="col">120B</th>{columns}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<a href="cognition.html#which-fresh-teacher-successes-did-the-deadline-recover">See recoveries and remaining errors →</a></details>"""


def live_chart(report):
    header = "| Model | Policy | Right /224 | Pairs /112 | Missing | Games /24 | Missing games | Cut | Forced | Tokens | Seconds | GPU MiB |"
    rows = report.partition(header)[2].partition("\n\n")[0]
    labels = {
        ("120B", "ordinary"): "120B teacher",
        ("3.22B Q4", "ordinary"): "3.22B ordinary",
        ("3.22B Q4", "reserve"): "3.22B deadline",
        ("1.96B Q4", "ordinary"): "1.96B ordinary",
        ("1.96B Q4", "reserve"): "1.96B deadline",
    }
    scores = {}
    for line in rows.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        key = tuple(cells[:2])
        if key in labels:
            pairs, games = int(cells[3]), int(cells[5])
            if key in scores or not 0 <= pairs <= 112 or not 0 <= games <= 24:
                raise ValueError("Invalid live results")
            scores[key] = (pairs, games)
    if ("3.22B Q4", "reserve") not in scores:
        return ""
    plots = []
    for i, (title, total) in enumerate(
        [("Reasoning pairs /112", 112), ("Games won /24", 24)]
    ):
        bars = []
        for key, label in labels.items():
            if key in scores:
                value = scores[key][i]
                bars.append(
                    f'<div class="bar"><span>{label}</span><div><b style="width:{value * 100 / total:.2f}%"></b></div><strong>{value}</strong></div>'
                )
        plots.append(f'<div class="plot"><h3>{title}</h3>{"".join(bars)}</div>')
    return f"""<figure class="fresh compression"><figcaption>Fresh questions and games</figcaption>
<div class="charts">{"".join(plots)}</div>
<p class="caption">Each reply gets 768 tokens. The deadline sets aside the last 27 for an answer when needed. Both runs of each student use the same weights. Earlier experiments below used different cases. <a href="cognition.html#does-reserving-the-answer-work-on-fresh-questions">See the losses, timing and game moves →</a></p>
{live_overlap(report, scores)}</figure>"""


def retention_chart(report):
    """Show only completed runs, on the same set of teacher successes."""
    header = "| Student | 192 | 384 | 576 | 768 | Kept | Time | Wrong | Both | Ceiling | Games /24 |"
    rows = report.partition(header)[2].partition("\n\n")[0]
    labels = {
        "Native · Unedited Ministral 3B": "3.43B original",
        "Native · Matched 3.43B training": "3.43B trained",
        "Native · First 3.22B export": "3.22B trained",
        "Q4 · Matched 3.43B training": "3.43B trained · Q4",
        "Q4 · First 3.22B export": "3.22B trained · Q4",
        "Q4 · Mixed · 5120": "2.45B mixed · Q4",
        "Q4 · Mixed · 3072": "1.96B mixed · Q4",
        "Q4 · Local function · 3072": "1.96B local · Q4",
        "Q4 · Reference states · 3072": "1.96B aligned · Q4",
    }
    values = {}
    total = None
    for line in rows.splitlines():
        if not line.startswith("| "):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        name = cells[0]
        if name not in labels:
            continue
        kept, timeout, wrong, both = map(int, cells[5:9])
        counts = (kept, timeout, wrong + both)
        if total is None:
            total = sum(counts)
        if (
            name in values
            or min(kept, timeout, wrong, both) < 0
            or sum(counts) != total
            or not 0 < total <= 112
            or int(cells[9]) != kept + timeout
        ):
            raise ValueError("Mismatched teacher successes")
        values[name] = counts
    if not values:
        return ""
    bars = []
    for name, label in labels.items():
        if name not in values:
            continue
        keep, late, miss = values[name]
        parts = "".join(f'<i style="width:{n / total:.4%}"></i>' for n in values[name])
        bars.append(
            f'<div class="outcome"><span>{label}</span><div aria-hidden="true">{parts}</div><strong>{keep}</strong><strong>{late}</strong><strong>{miss}</strong></div>'
        )
    return f"""<figure class="retained">
    <figcaption>What happened to the {total} pairs the 120B teacher solved?</figcaption>
    <div class="outcome key"><span>Student</span><div></div><strong>Kept</strong><strong>Time</strong><strong>Error</strong></div>
    {"".join(bars)}
    <p class="caption">Each pair requires two correct replies. Time counts pairs lost solely to the 768-token limit. Error means at least one completed reply failed, even if its partner timed out. Each bar covers the same teacher successes. <a href="cognition.html#how-much-of-the-reasoning-gap-is-unfinished-work">See deadlines and skill gaps →</a></p></figure>"""


def overview():
    charts = []
    for label, values in [
        ("Both dates correct, strict", (28, 10, 47)),
        ("Both dates correct, equations allowed", (28, 28, 47)),
        ("Abstention when a date was missing", (49, 0, 0)),
        ("Correct with both records retrieved", (23, 0, 32)),
    ]:
        bars = "".join(
            f'<div class="bar"><span>{name}</span><div><b style="width:{value * 2}%"></b></div><strong>{value}</strong></div>'
            for name, value in zip(["3B", "8B", "14B"], values)
        )
        charts.append(f'<div class="plot"><h3>{label}</h3>{bars}</div>')
    inquiry = Path("INQUIRY.md").read_text()
    lead = inquiry.split("\n\n")[1]
    lead_html = markdown.markdown(lead.replace("](#", "](inquiry.html#"))
    history = inquiry.partition("\n## How the student reached 712.7 MB\n")[2]
    history = history.partition("\n## Other experiments\n")[0]
    history_html = markdown.markdown(history.replace("](#", "](inquiry.html#"))
    return f"""
<h1>Can we conserve intelligence?</h1>
{queue_status()}
<p class="lead">We seek the smallest local model that preserves 100% of a strong teacher’s reasoning, logic, tool use and judgment. <a href="mission.html">How we test it →</a></p>
<section class="latest"><small>Current study</small>{lead_html}
<details><summary>How the student reached 712.7 MB</summary>{history_html}</details>
<a href="inquiry.html#can-the-compact-model-still-tell-which-premise-changed">Reading decisions after compression →</a> &nbsp;
<a href="inquiry.html#did-the-new-reader-work-in-the-weights">Changing two channels →</a> &nbsp;
<a href="inquiry.html#could-the-smaller-model-learn-the-final-correction">Independent weight repair →</a> &nbsp;
<a href="inquiry.html#did-choosing-different-weights-restore-correct-decisions">Selecting weights by activation →</a> &nbsp;
<a href="inquiry.html#where-did-the-premise-signal-change">Equal-size layer tests →</a> &nbsp;
<a href="inquiry.html#does-the-comparison-edit-generalize-to-reasoning-and-games">Unaided reasoning and games →</a>
<details><summary>Earlier studies</summary><p>
<a href="inquiry.html#is-the-first-token-where-the-smaller-attention-stack-goes-wrong">What happens when we repair just the first token? →</a> &nbsp;
<a href="inquiry.html#can-two-attention-heads-take-over-the-work-of-four">What survived halving the query heads? →</a> &nbsp;
<a href="inquiry.html#what-happened-after-we-turned-the-attention-measurement-into-a-weight-edit">From attention values to an independent weight edit →</a> &nbsp;
<a href="inquiry.html#which-teacher-successes-survived-on-the-fresh-questions">Fresh student scores →</a> &nbsp;
<a href="cognition.html#can-the-student-reuse-a-partial-deduction">Testing partial deductions →</a> &nbsp;
<a href="inquiry.html#does-saving-the-wider-students-instructions-rescue-the-smaller-files">What changed when we transferred attention states? →</a> &nbsp;
<a href="inquiry.html#what-could-the-teacher-solve-on-the-new-questions">New teacher scores →</a> &nbsp;
<a href="inquiry.html#did-any-execution-find-the-missing-answer">How far could answer selection get us? →</a> &nbsp;
<a href="inquiry.html#how-much-did-the-choice-of-runner-change-the-effect-of-editing">Which gains became losses? →</a> &nbsp;
<a href="inquiry.html#does-full-generation-stay-stable-in-both-orders">Checking full answers in two orders →</a> &nbsp;
<a href="cognition.html#what-transfers-to-two-fresh-draws-with-fixed-inference">Fresh teacher comparison →</a> &nbsp;
<a href="inquiry.html#can-we-make-the-next-decision-repeatable">Separating prompts during inference →</a> &nbsp;
<a href="inquiry.html#did-the-same-reasoning-gains-survive-shuffling-the-requests">Which reasoning gains repeated? →</a> &nbsp;
<a href="inquiry.html#did-the-wider-model-just-need-more-time-for-logic">Logic at twice the work budget →</a> &nbsp;
<a href="inquiry.html#could-four-rows-recover-the-same-searches">What changed after editing four rows →</a> &nbsp;
<a href="inquiry.html#how-much-reasoning-did-the-same-file-recover">Reasoning and search in a single file →</a> &nbsp;
<a href="inquiry.html#can-one-adapter-protect-reasoning-and-tool-use">Separating reasoning and search in one file →</a> &nbsp;
<a href="inquiry.html#could-we-compensate-for-errors-already-in-the-input">Choosing weights to compensate for earlier errors →</a> &nbsp;
<a href="inquiry.html#does-a-good-weight-choice-depend-on-the-incoming-state">Swapping the inputs to each layer →</a> &nbsp;
<a href="inquiry.html#did-the-final-layers-cause-the-additional-error">What the last two layers changed →</a> &nbsp;
<a href="inquiry.html#does-sorting-weights-by-changes-in-the-input-help">Which channels should we keep? →</a> &nbsp;
<a href="inquiry.html#can-the-model-use-both-sides-of-a-threshold">Two records at the same threshold →</a> &nbsp;
<a href="inquiry.html#can-the-student-adjust-for-how-it-got-the-evidence">The rank two correction →</a> &nbsp;
<a href="inquiry.html#did-the-edited-model-complete-searches-independently">Searches with opposite questions →</a> &nbsp;
<a href="inquiry.html#did-the-static-edit-help-the-model-reason-on-its-own">Unaided reasoning after the edit →</a> &nbsp;
<a href="inquiry.html#did-the-last-layer-still-distinguish-opposite-questions">The final layer and verdicts →</a> &nbsp;
<a href="inquiry.html#can-the-surviving-channels-replace-what-we-remove">A physical reduction to 1.27 GB →</a> &nbsp;
<a href="inquiry.html#what-if-we-keep-the-original-preference-and-add-only-the-teacher-signal">Keeping the original preference →</a> &nbsp;
<a href="inquiry.html#how-much-of-the-change-followed-the-question-alone">Question wording and document matching →</a> &nbsp;
<a href="inquiry.html#did-the-reversal-repeat-on-new-documents">New document decisions →</a> &nbsp;
<a href="inquiry.html#did-the-same-file-preserve-searches">Searches with the same weights →</a> &nbsp;
<a href="inquiry.html#did-doing-the-work-help-once-we-supplied-the-answer-field">Immediate or delayed answers? →</a> &nbsp;
<a href="inquiry.html#why-did-the-lookup-gains-reverse-on-earlier-questions">When lookup decisions reversed →</a> &nbsp;
<a href="inquiry.html#did-using-the-same-weights-throughout-help">Reasoning with search enabled →</a> &nbsp;
<a href="inquiry.html#did-the-student-finish-its-own-answers">Why the final answer was missing →</a> &nbsp;
<a href="inquiry.html#did-protecting-search-tokens-prevent-lost-searches">Which searches broke? →</a> &nbsp;
<a href="inquiry.html#did-the-intervention-teach-more-than-the-answers">Internal effects or final answers? →</a> &nbsp;
<a href="inquiry.html#why-did-the-same-intervention-stop-changing-decisions">When an edit changes the score but preserves the answer →</a> &nbsp;
<a href="inquiry.html#where-did-deliberation-change-the-answer">Same questions with time to think →</a> &nbsp;
<a href="inquiry.html#did-the-selected-layer-help-on-fresh-questions">Fresh decisions and search losses →</a> &nbsp;
<a href="inquiry.html#did-predictions-from-different-layers-cancel-the-shared-shift">Multiple layers →</a> &nbsp;
<a href="inquiry.html#what-can-the-teacher-do-with-time-to-deliberate">192 independent answers →</a> &nbsp;
<a href="inquiry.html#does-moving-the-edit-solve-the-prediction-problem">All 26 student layers →</a> &nbsp;
<a href="inquiry.html#did-eight-coordinates-beat-one-teacher-score">One teacher score or eight coordinates? →</a> &nbsp;
<a href="inquiry.html#what-changed-when-we-turned-on-the-tool-adapter">What changed with the tool adapter on? →</a> &nbsp;
<a href="inquiry.html#did-the-eight-directions-transfer-to-the-138-gb-student">Standalone transfer →</a> &nbsp;
<a href="inquiry.html#what-did-a-second-teacher-attempt-recover">The 37 unfinished puzzles →</a> &nbsp;
<a href="inquiry.html#can-a-layer-recover-the-effect-of-combining-two-clues">What changes when two clues interact? →</a> &nbsp;
<a href="inquiry.html#did-the-two-weight-edits-work-together">Combining the two edits →</a> &nbsp;
<a href="inquiry.html#how-much-did-the-answer-format-matter">Unaided answers and invalid replies →</a> &nbsp;
<a href="inquiry.html#what-survived-in-the-smaller-student">What survived in the smaller student? →</a> &nbsp;
<a href="inquiry.html#can-the-same-puzzle-change-when-we-rename-the-options">Names, letters and unfinished answers →</a> &nbsp;
<a href="inquiry.html#what-happens-when-we-repair-the-count">The counting experiment →</a> &nbsp;
<a href="inquiry.html#what-did-the-student-learn-from-final-answers">Teaching logic from final answers →</a> &nbsp;
<a href="inquiry.html#did-the-seven-pair-loss-repeat-on-new-questions">Two fresh reasoning draws →</a> &nbsp;
<a href="inquiry.html#could-the-teacher-guided-logic-edit-move-the-answers-far-enough">A lower bound for repairing a decision →</a> &nbsp;
<a href="inquiry.html#did-correcting-the-full-layer-output-help-the-deployed-model">Down projections and search losses →</a> &nbsp;
<a href="inquiry.html#does-closer-activation-matching-predict-better-reasoning">Why a closer internal match can still lose on reasoning →</a> &nbsp;
<a href="inquiry.html#did-the-teacher-check-which-record-it-was-reading">The teacher and the distracting record →</a> &nbsp;
<a href="inquiry.html#can-we-predict-which-choices-a-weight-edit-will-change">Predicting the effect of a weight edit →</a> &nbsp;
<a href="inquiry.html#did-the-constraints-save-correct-requests">Protecting tool requests →</a> &nbsp;
<a href="inquiry.html#why-did-one-pair-change-order-between-measurements">Checking how we measure a decision →</a> &nbsp;
<a href="inquiry.html#what-did-compression-actually-break">Reasoning errors and game formatting →</a> &nbsp;
<a href="inquiry.html#which-layers-help-when-the-student-cites-the-right-number-but-decides-incorrectly">Testing the verdict with two competing records →</a> &nbsp;
<a href="inquiry.html#did-the-layer-ranking-repeat">Testing the same layers twice →</a> &nbsp;
<a href="inquiry.html#can-the-trained-adapter-preserve-independent-tool-use">Searches after compression →</a> &nbsp;
<a href="inquiry.html#how-much-reasoning-did-the-organized-parent-retain">Where the student trails the teacher →</a> &nbsp;
<a href="inquiry.html#did-the-compact-files-retain-broader-reasoning">Reasoning pairs and interactive games →</a> &nbsp;
<a href="inquiry.html#can-an-activation-map-guide-edits-across-the-vocabulary">Preserving vocabulary scores →</a> &nbsp;
<a href="inquiry.html#where-did-the-smaller-file-lose-decisions">What caused the lost decisions? →</a> &nbsp;
<a href="inquiry.html#did-the-student-keep-the-teachers-successes">The 120B teacher with both budgets →</a> &nbsp;
<a href="inquiry.html#did-the-smaller-edit-also-help-reasoning">Logic gains and the controls →</a> &nbsp;
<a href="inquiry.html#can-the-model-tell-who-is-in-the-puzzle">Which names compete for the answer? →</a> &nbsp;
<a href="inquiry.html#how-much-did-protecting-individual-positions-help">Can a smaller edit protect tool use? →</a> &nbsp;
<a href="inquiry.html#did-search-survive-the-temporal-edit">Search losses after the gate edit →</a> &nbsp;
<a href="inquiry.html#when-do-the-lost-answers-disappear">When the weight changes helped →</a> &nbsp;
<a href="inquiry.html#did-the-static-gate-recover-the-same-answers">How much of the repair survived in the saved file? →</a> &nbsp;
<a href="inquiry.html#what-survives-the-students-own-calculation">Which rule survives calculation? →</a> &nbsp;
<a href="inquiry.html#did-the-search-repair-transfer-to-another-year">Search under new wording →</a> &nbsp;
<a href="inquiry.html#did-the-logic-survive-the-repair">Did the logic survive the search repair? →</a> &nbsp;
<a href="inquiry.html#which-short-answer-gains-survived-calculation">Which teacher successes survived with time to think? →</a> &nbsp;
<a href="inquiry.html#did-the-projected-edit-recover-complete-searches">Which searches did the edit recover? →</a> &nbsp;
<a href="inquiry.html#can-changing-individual-three-bit-values-reduce-interference">Editing individual three-bit weights →</a> &nbsp;
<a href="inquiry.html#can-we-keep-both-logic-and-search">Combining search and logic in one file →</a> &nbsp;
<a href="inquiry.html#which-change-disrupted-the-tool-decisions">Which channels disrupted search? →</a> &nbsp;
<a href="inquiry.html#did-transferring-the-gate-recover-the-same-answers">Which answers survived transfer →</a> &nbsp;
<a href="inquiry.html#do-the-same-channels-work-at-a-smaller-width">Moving a gate into the 2.39B model →</a> &nbsp;
<a href="inquiry.html#did-the-predicted-recoveries-happen">Forecasts checked against fresh answers →</a> &nbsp;
<a href="cognition.html#how-much-of-the-reasoning-gap-came-before-the-cut">Reasoning before and after the physical cut →</a> &nbsp;
<a href="inquiry.html#which-individual-recoveries-could-we-predict">Predicting which answers recover →</a> &nbsp;
<a href="inquiry.html#did-the-stored-gate-improve-complete-answers">Testing complete replies from the edited file →</a> &nbsp;
<a href="inquiry.html#can-we-trace-the-instruction-failure-to-a-gate">Tracing a logic failure to 24 gate rows →</a> &nbsp;
<a href="cognition.html#does-the-timing-gain-survive-a-longer-calculation">Equal budgets on two logic panels →</a> &nbsp;
<a href="inquiry.html#what-changed-when-we-added-one-irrelevant-card">The effect of one irrelevant record →</a> &nbsp;
<a href="inquiry.html#did-the-paraphrase-fit-improve-tool-decisions">How the input weights affected tool choices →</a> &nbsp;
<a href="cognition.html#which-of-the-thinking-teachers-successes-fit-in-a-short-student-reply">What the short answer preserves →</a> &nbsp;
<a href="inquiry.html#did-the-search-gain-transfer-to-new-evidence">Searching unfamiliar records →</a> &nbsp;
<a href="inquiry.html#did-the-model-read-the-tool-names-differently-or-choose-different-output-tokens">Reading a tool name and choosing a reply →</a> &nbsp;
<a href="inquiry.html#did-protecting-the-old-activations-protect-the-decisions">Testing one protected weight row →</a> &nbsp;
<a href="inquiry.html#does-restoring-two-rows-after-the-first-turn-help">Turning off the edit after one request →</a> &nbsp;
<a href="inquiry.html#can-the-student-request-evidence-and-then-stop">Choosing a tool and knowing when to stop →</a> &nbsp;
<a href="inquiry.html#did-the-longer-instruction-or-the-extra-work-hurt">What happened before the first work token →</a> &nbsp;
<a href="inquiry.html#how-much-does-the-teacher-gain-from-time-to-think">The 120B teacher with time to think →</a> &nbsp;
<a href="inquiry.html#can-one-loaded-model-reproduce-the-timing-gain">One model and a timed weight change →</a> &nbsp;
<a href="inquiry.html#can-the-change-fit-in-one-set-of-weights">Four static weight edits →</a> &nbsp;
<a href="inquiry.html#what-happens-when-all-four-names-compete">Four competing answers →</a> &nbsp;
<a href="inquiry.html#did-the-teachers-choices-identify-useful-weight-changes">Teacher-guided changes across two widths →</a> &nbsp;
<a href="inquiry.html#did-changing-24-rows-fix-the-rule-switch">Changing 24 rows to correct a logic error →</a> &nbsp;
<a href="inquiry.html#when-does-a-weaker-response-look-like-a-better-one">Response size and direction →</a> &nbsp;
<a href="inquiry.html#did-the-scale-repair-save-the-same-teacher-decisions">Scale repair and teacher decisions →</a> &nbsp;
<a href="inquiry.html#did-the-sorting-result-repeat-at-239b">Sorting at 2.39B and 2.69B →</a> &nbsp;
<a href="inquiry.html#can-we-read-the-instruction-and-the-clues-separately">Separating instructions from clues →</a> &nbsp;
<a href="inquiry.html#did-the-original-work-recover-the-lost-answers">Swapping the intermediate work →</a> &nbsp;
<a href="inquiry.html#did-sorting-the-same-surviving-weights-protect-their-computation">Sorting and packing results →</a> &nbsp;
<a href="inquiry.html#which-direct-logic-gains-survived-deliberation">Which logic gains survived →</a> &nbsp;
<a href="inquiry.html#can-we-undo-just-the-changes-that-cause-unnecessary-searches">What happened after undoing selected edits →</a> &nbsp;
<a href="interventions.html#can-we-keep-the-scales-of-important-surviving-weights">Sorting at two widths →</a> &nbsp;
<a href="interventions.html#when-should-the-model-stop-searching">When to stop searching →</a> &nbsp;
<a href="inquiry.html#can-we-move-a-search-skill-to-the-better-reasoning-file">Transferring a search skill →</a> &nbsp;
<a href="inquiry.html#does-the-best-internal-score-identify-the-best-cut">Four cuts at 2.39B →</a> &nbsp;
<a href="inquiry.html#can-we-restore-calculation-ability-without-losing-searches">Calculation and search repairs →</a> &nbsp;
<a href="inquiry.html#why-did-opposite-clues-help-under-one-instruction">What the clue swaps revealed →</a> &nbsp;
<a href="inquiry.html#did-the-edit-still-help-with-768-tokens">Equal token limits →</a> &nbsp;
<a href="inquiry.html#did-the-layer-ranking-protect-corrected-decisions">Corrected decisions →</a> &nbsp;
<a href="interventions.html#can-paired-teacher-decisions-guide-a-physical-width-cut">Dense channel selection →</a> &nbsp;
<a href="inquiry.html#does-halving-the-adapter-preserve-the-same-skills">Three students at two ranks →</a> &nbsp;
<a href="inquiry.html#did-the-game-gain-repeat-on-other-buttons">36 more games →</a> &nbsp;
<a href="inquiry.html#did-the-input-projection-protect-the-14b-model">14B protection test →</a> &nbsp;
<a href="inquiry.html#did-more-consistent-clue-weights-improve-reasoning">Three clue edits →</a> &nbsp;
<a href="inquiry.html#what-does-the-teacher-gain-from-deliberation">Teacher deliberation →</a> &nbsp;
<a href="inquiry.html#what-survived-a-change-in-clue-structure">Fresh logic transfer →</a> &nbsp;
<a href="inquiry.html#does-practicing-every-assignment-of-names-help">Logic under renaming →</a> &nbsp;
<a href="inquiry.html#did-the-student-stop-after-finding-the-observation">Decisions after lookup →</a> &nbsp;
<a href="inquiry.html#did-the-239b-model-learn-when-to-refresh-a-record">14B to 2.39B transfer →</a> &nbsp;
<a href="inquiry.html#when-does-the-14b-model-refresh-the-record">Stale evidence →</a> &nbsp;
<a href="inquiry.html#can-later-cuts-correct-earlier-errors">Three 2.39B exports →</a> &nbsp;
<a href="inquiry.html#which-searches-can-the-14b-student-teach">14B search results →</a> &nbsp;
<a href="inquiry.html#can-we-keep-just-two-of-the-four-layer-updates">Two-layer test →</a> &nbsp;
<a href="inquiry.html#what-transferred-to-the-8b-student">8B replication →</a> &nbsp;
<a href="inquiry.html#did-protecting-tool-inputs-also-protect-reasoning">Reasoning and game results →</a> &nbsp;
<a href="inquiry.html#can-the-calculation-adapter-leave-tool-inputs-alone">Search recovery at two adapter sizes →</a> &nbsp;
<a href="inquiry.html#did-the-reasoning-gain-repeat-on-fresh-questions">Fresh reasoning test →</a> &nbsp;
<a href="inquiry.html#could-we-simply-weaken-the-tool-adapter">Reasoning repair →</a> &nbsp;
<a href="inquiry.html#does-the-student-still-notice-the-wrong-measurement">Lookup behavior →</a> &nbsp;
<a href="inquiry.html#what-happened-in-the-smaller-arithmetic-model">Arithmetic study →</a> &nbsp;
<a href="inquiry.html#what-changed-in-the-live-test">Live results →</a> &nbsp;
<a href="cognition.html#how-much-of-the-reasoning-gap-is-unfinished-work">Unfinished work →</a>
</p></details>
<details><summary>More experiments</summary><div><a href="cognition.html#does-the-edit-preserve-unaided-thinking">Unaided comparison →</a>
<a href="inquiry.html#did-targeting-the-full-command-recover-usable-searches">Earlier search recovery and reasoning losses →</a>
<a href="cognition.html#does-revisiting-six-layers-help-complete-the-route">Repeating layers →</a>
<a href="policy.html#do-more-reasoning-tokens-help">Reasoning budgets →</a>
<a href="binding.html#does-the-model-choose-the-right-name-and-stop">Argument selection →</a>
<a href="binding.html#do-the-edits-preserve-research-tool-use">Tool decisions →</a>
<a href="binding.html#can-the-model-tell-which-evidence-it-lacks">Evidence and attention →</a>
<a href="binding.html">Attention edits →</a>
<a href="operands.html">Which quantities matter? →</a>
<a href="policy.html">When to search →</a>
<a href="width.html">Compression and queue →</a>
<a href="loop.html">Reasoning per token →</a>
<a href="activations.html">Explore the activation map →</a>
<a href="cognition.html">Puzzles, games and research →</a>
<a href="retention.html">Retention results →</a>
<a href="inquiry.html">New reasoning and search tests →</a></div></details></section>
{live_chart(Path("reports/cognition.md").read_text())}
{retention_chart(Path("reports/cognition.md").read_text())}
{channel_comparison(Path("reports/cognition.md").read_text())}
{decision_comparison(Path("reports/cognition.md").read_text())}
{reasoning_comparison(Path("reports/cognition.md").read_text())}
{reasoning_comparison(Path("reports/cognition.md").read_text(), "2.45B transplant · 1917")}
{tool_comparison(Path("reports/policy.md").read_text())}
{compression_chart()}
{transfer_chart()}
<h2>Can it find the evidence on its own?</h2>
<p>The portable model got 45 of 50 fictional book questions right when given the two relevant records. When required to find those records itself in two searches, it got just 8 supported answers. The teacher got 49. Changing how the search engine handled the student’s second query raised the student to 35. The same rule helped by just one answer on real questions.</p>
<a href="search.html">Read the search tests and evidence replay →</a>
<h2>Earlier work on the 3B starting model</h2>
{audit_chart()}
<h2>Can a second model edit the weights?</h2>
<p>We asked three sizes of Theta to steer the same part of a dense 8B model. The 1B editor raised correct handling of both conflicting instructions from 65 to 69 cases out of 72. A direct edit reached 70. Getting the model to request a lookup for specific facts proved harder.</p>
<a href="theta.html">Inspect the edits, reversals and examples →</a>
<h2>What larger models give us</h2>
<p>When given two fictional records, the 14B parent handled a changed publication date more reliably. With the birth date missing, it guessed an age every time. Knowledge of when to search deserves its own test.</p>
<figure><figcaption>Intact dense models · correct out of 50</figcaption><div class="charts">{"".join(charts)}</div>
<p class="caption">Same archive, grouped batches and short-answer budget. The 8B model ran out of tokens on 49 of 50 fictional searches. Its poor search score reflects that limit. <a href="results.html#comparing-the-intact-dense-models">Read the comparison</a></p></figure>
<h2>Where the intervention mattered</h2>
<p>Muting one feed-forward block in the 3B parent improved its ability to report a false entry from 37 to 46 of 48. When told to ignore that entry, performance fell from 46 to 39. The narrower question is whether we can change the balance without losing judgment.</p>
<a href="results.html#does-it-use-evidence-better-or-copy-it-more-readily">See the reversible layer tests →</a>
<h2>Reading guide</h2>
<div class="reading"><a href="theta.html">Can Theta guide an edit?<span>Measured changes to 4.2 million weights in Ministral 8B.</span></a>
<a href="research.html">What did Cale show?<span>Recounted results, scoring checks and alternative explanations.</span></a>
<a href="jepa.html">What should the model search for?<span>Retrieval experiments and a proposed test of predictive representations.</span></a>
<a href="speed.html">How much faster can we iterate?<span>Kernel timings and the impact of batching similar prompts.</span></a>
<a href="plan.html">What would justify more hardware?<span>Retention targets, size comparisons and spending criteria.</span></a>
<a href="runs.html">How did each run perform?<span>All pilot conditions, abstentions, truncations and paired changes.</span></a></div>"""


EXTENSIONS = ["tables", "fenced_code", "toc", "sane_lists"]


def aggregate_html(md, text):
    """Keep the Markdown DOM small by rendering isolated result tables separately."""
    tag = "REPORTTABLEFRAGMENT{}END"
    pattern = r'(?:^\|[^\n]*\|\n){3,}(?=\n|\Z)'
    # Only split plain tables in this generated archive. Keep references,
    # embedded HTML and code under the original full-document parser.
    if any(s in text for s in ("REPORTTABLEFRAGMENT", "```", "~~~", "<pre")):
        return md.convert(text)
    tables = []
    parser = markdown.Markdown(extensions=EXTENSIONS)

    def reserve(match):
        block = match[0]
        if (match.start() and text[match.start() - 2:match.start()] != "\n\n") or any(
            s in block for s in ("[", "<", "`")
        ):
            return block
        tables.append(parser.reset().convert(block))
        return tag.format(len(tables) - 1) + "\n"

    document = md.convert(re.sub(pattern, reserve, text, flags=re.MULTILINE))
    rendered, count = re.subn(
        "<p>" + tag.format(r"(\d+)") + "</p>", lambda m: tables[int(m[1])], document
    )
    if count != len(tables):
        raise ValueError("Incomplete aggregate table rendering")
    return rendered


def render(key, title, src):
    text = Path(src).read_text()
    if key in ("comparison", "small", "runs"):
        text = "# " + title + "\n\n" + re.sub(r"^# [^\n]+\n", "", text)
    for slug, _, _, filename in SOURCES:
        if filename:
            text = text.replace("](" + filename, "](" + slug + ".html")
    # A local program is cited by name. No source tree is exposed.
    text = re.sub(
        r"\[([^\]]+)\]\(([\w.-]+\.py|fetch-kernels|torch-run|vllm-run)\)",
        r"\1 (`\2`)",
        text,
    )
    md = markdown.Markdown(extensions=EXTENSIONS)
    body = aggregate_html(md, text) if key == "cognition" else md.convert(text)
    body = body.replace("<table>", '<div class="scroll" tabindex="0"><table>').replace(
        "</table>", "</table></div>"
    )
    links = "".join(
        f'<a href="#{item["id"]}">{html.escape(item["name"])}</a>'
        for h in md.toc_tokens
        for item in h["children"]
    )
    toc = (
        f'<details class="toc"><summary>On this page</summary>{links}</details>'
        if links
        else ""
    )
    return shell(key, title, body, toc)


def write(name, content):
    tmp = PUBLIC / (name + f".{os.getpid()}.tmp")
    tmp.write_text(content)
    os.replace(tmp, PUBLIC / name)


def main():
    PUBLIC.mkdir(parents=True, exist_ok=True)
    pages = {
        slug + ".html": render(slug, title, path)
        for slug, title, _, path in SOURCES
        if path
    }
    pages["index.html"] = shell("index", "Overview", overview())
    for name, body in pages.items():
        for ref in re.findall(r'href="([^"]+)"', body):
            if ref.startswith(("https://", "http://", "data:", "style.css")):
                continue
            page, _, fragment = ref.partition("#")
            target = pages[page or name]
            if fragment and f'id="{fragment}"' not in target:
                raise ValueError((name, ref))
    write("style.css", Path("reading.css").read_text())
    for name, body in pages.items():
        write(name, body)
    print("Published", len(pages), "HTML pages under", PUBLIC)


if __name__ == "__main__":
    from check_queue import report_slot

    with report_slot() as ready:
        if ready:
            main()
        else:
            print("Deferred LAN build until a later queue check to protect shared RAM")
