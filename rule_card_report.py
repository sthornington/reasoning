"""Report only aggregate missing-evidence readouts and opening choices."""

import rule_card_probe as probe
from followups import row

trace = probe.trace


def source_layers(k):
    if k == "repeat":
        return list(range(26))
    layout = trace.b.x.chain.config(trace.ARMS[k])["layout"]
    return [i for i in range(26) if i not in layout]


def location(index, layers):
    return f"{probe.TYPES[index % 2]} {layers[index // 2]}"


def original(tokens):
    if len(tokens) != trace.COUNT:
        raise ValueError("Missing raw openings")
    scores = {}
    for label, (a, z) in probe.PANELS.items():
        states = [(v == 19267) == (i % 4 < 2) for i, v in enumerate(tokens[a:z])]
        scores[label] = (
            sum(states),
            sum(all(states[i : i + 4]) for i in range(0, len(states), 4)),
            sum(int(hit) for i, hit in enumerate(states) if i % 4 < 2),
            sum(int(hit) for i, hit in enumerate(states) if i % 4 >= 2),
        )
    return scores


def report():
    summary = []
    details = []
    natural = []
    for k in trace.ARMS:
        if not probe.marker(k).exists():
            continue
        tokens = trace.checked(k)["top"]
        data = probe.checked(k)
        layers = source_layers(k)
        raw = original(tokens)
        for label, (a, z) in probe.PANELS.items():
            n = z - a
            correct, sets, missing, present = raw[label]
            natural.append(row(k, label, n, correct, missing, present, sets))
            for method, name in enumerate(probe.METHODS):
                index = data["selected"][method]
                count, order, four, needed, held = data["sites"][index][method][label]
                summary.append(
                    row(
                        k,
                        label,
                        name,
                        location(index, layers),
                        n,
                        count,
                        needed,
                        held,
                        order,
                        four,
                    )
                )
        for index, record in enumerate(data["sites"]):
            for m, name in enumerate(probe.METHODS):
                values = [v for label in probe.PANELS for v in record[m][label][:2]]
                details.append(row(k, location(index, layers), name, *values))
    if not summary:
        return []
    return [
        "### Can a linear readout detect when the relevant card is missing?",
        "",
        "The [card readout test](ACTIVATIONS.md#can-activations-distinguish-the-missing-card-when-the-first-action-fails) measures whether a linear classifier can recover one binary decision at the end of the prompt. Each question has four displays. For each measurement, one display supplies the relevant card and the other replaces it with a distractor. The classifier sees only activations. The file runs independently of the classifier. These are development tests using the same templates and evidence as earlier interventions.",
        "",
        "For each file and training method, the site with the most correct decisions in six folds on the fitting prompts is used throughout. Each fold omits one exhibit. Ordering breaks ties, followed by earlier sites. FFN uses the activated channels entering the down projection. Residual uses the block output. Numbers follow the original 26-block model. Permuted reverses the training labels in a fixed random half of matched quartets. Evaluation always uses the true labels.",
        "",
        "Missing and supplied count correct decisions in each half of the questions. Ordered counts pairs in which the missing card receives a strictly higher score than its supplied partner. Four counts quartets with all four correct decisions at the training threshold. There are half as many pairs as prompts and one quarter as many quartets. Other exhibits includes four wordings, two of which occurred during fitting. Familiar and Reworded use the same other-year records.",
        "",
        "| File | Panel | Labels | Site | Prompts | Correct | Missing | Supplied | Ordered | Four |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *summary,
        "",
        "This table uses the model’s own first token from a single-prompt replay. The correct token class is database when the relevant card is missing and anything else when it is present. An invalid response can therefore count as correctly avoiding the database. The supplied count does not imply a correct web request or reading. No classifier changes inference.",
        "",
        "| File | Panel | Prompts | Correct | Missing | Supplied | Four |",
        "|---|---|---:|---:|---:|---:|---:|",
        *natural,
        "",
        "### Which activations carry the missing-card distinction?",
        "",
        "Each panel shows correct individual decisions followed by correctly ordered pairs. The fitting scores use omitted exhibits. The other columns use the classifier fitted on all six training exhibits. Site selection uses only the fitting columns.",
        "",
        "| File | Site | Labels | Folds /96 | /48 | Other /192 | /96 | B /96 | /48 | Familiar /96 | /48 | Reworded /96 | /48 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
    ]
