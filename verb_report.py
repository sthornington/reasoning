"""Distinguish logit response, rereading changed inputs and complete requests."""

import verb_rows as r
from followups import row


def report():
    import capacity_live as live
    import capacity_starts as starts
    import slot_report
    import verb_switch_report

    first, free, tools, resources, paths = [], [], [], [], []
    for n in r.vote.slots.SIZES:
        if not r.marker(n).exists():
            continue
        trial = r.checked(n)
        parent = r.vote.sources(n)[0]
        first.append(row(r.m.ALL[parent], "Original", *trial["baseline"], "–"))
        keys = [r.key(n, method) for method in r.METHODS]
        for k in keys:
            v = trial["files"][k]
            first.append(row(r.m.ALL[k], "Output", *v["output"], "–"))
            first.append(row(r.m.ALL[k], "Tied", *v["tied"], v["disagreement"]))
            resources.append(
                row(
                    r.m.ALL[k],
                    f"{v['parameters']:,}",
                    f"{v['bytes']:,}",
                    v["changed"],
                    f"{v['norm']:.4f}",
                )
            )
        for k in (parent, *keys):
            if live.marker(k, "direct").exists():
                scores, doc = live.checked(k, "direct")
                vals = verb_switch_report.routes(
                    doc, r.vote.slots.transfer.combined(scores)
                )
                paths.append(row(r.m.ALL[k], *vals))
            if not starts.marker(k).exists():
                continue
            _, exact = starts.checked(k)
            hits = exact[1]
            a, b, c = hits[:12], hits[12:24], hits[24:36]
            free.append(
                row(
                    r.m.ALL[k],
                    sum(a),
                    sum(b),
                    sum(c),
                    sum(x and y for x, y in zip(b, c, strict=True)),
                    sum(x and y and z for x, y, z in zip(a, b, c, strict=True)),
                    sum(hits[36:48]),
                    sum(hits[48:]),
                )
            )
        for mode in live.TOOLS:
            tools.extend(slot_report.tool_comparison(parent, keys, keys[0], mode))
    if not first:
        return []
    return [
        "### Do two tied verb rows work after the student rereads the question?",
        "",
        "The [matched fit](ACTIVATIONS.md#can-two-tied-rows-separate-requests-from-verdicts) uses twelve training questions with three evidence states. The two controls pool the increases within each question or exchange which request receives them. The tables use twelve other questions with the same three conditions. Each request verb takes two tokens. Only the first token row of each verb changes.",
        "",
        "Output changes the scores at a fixed final state. Tied also uses the same two packed rows to read the question. In this reconstruction each correct first token must beat every other vocabulary token. Changed counts different winning tokens after rereading the prompt on all 60 trials. Pairs require both requests. Triples also require the right verdict token given complete evidence.",
        "",
        "| File | Test | Verdict /12 | FACT /12 | WEB /12 | Logic /12 | Letters /12 | Pairs /12 | Triples /12 | Changed /60 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *first,
        "",
        "These are complete exact replies from the reloaded file at 24 tokens. The model sees no prefix. Only finished replays appear here. The independent search and reading results follow as they become available.",
        "",
        "| File | Verdict /12 | FACT /12 | WEB /12 | Pairs /12 | Triples /12 | Logic /12 | Letters /12 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *free,
        "",
        "The two Q6 rows occupy 5,040 bytes together. Changed counts individual bytes that differ. Norm measures the change of the decoded rows.",
        "",
        "| File | Parameters | File bytes | Changed | Norm |",
        "|---|---:|---:|---:|---:|",
        *resources,
        "",
        "These independent direct runs allow 24 tokens per turn. Right start counts exact initial requests. The following seven columns assign each of 192 searches to one outcome. Extra means a call after the student had all necessary evidence. Last counts calls made unnecessarily on 48 readings.",
        "",
        "| File | Right start | First | Repeat | Second | Extra | Invalid | Wrong answer | Win | Last |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *paths,
        "",
        *tools,
    ]
