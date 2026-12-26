"""Build the LAN reading room from an explicit list of research documents."""

import html
import os
import re
from datetime import datetime
from pathlib import Path

import markdown

PUBLIC = Path(".local/site")
SOURCES = [
    ("index", "Overview", "Overview", ""),
    ("core", "Distillation", "Experiment", "CORE.md"),
    ("validation", "Held-out results", "Experiment", "reports/validation.md"),
    ("theta", "Theta steering", "Experiment", "THETA.md"),
    ("results", "Pilot findings", "Experiment", "RESULTS.md"),
    ("comparison", "14B versus 8B", "Data", "reports/dense-comparison.md"),
    ("small", "14B versus 3B", "Data", "reports/dense-versus-small.md"),
    ("runs", "All pilot runs", "Data", "reports/report.md"),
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
    lead = Path("CORE.md").read_text().split("\n\n")[1]
    return f"""
<h1>How much reasoning can we keep?</h1>
<p class="lead">The aim is a compact, local model that can work through new problems, recognize missing facts and retrieve them from a separate archive.</p>
<section class="latest"><small>Latest experiment</small><p>{html.escape(lead)}</p><a href="core.html">Read the distillation log →</a></section>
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
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists"])
    body = md.convert(text)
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
    tmp = PUBLIC / (name + ".tmp")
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
    main()
