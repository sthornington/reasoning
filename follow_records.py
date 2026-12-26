"""Test whether a candidate layer affects evidence use or indiscriminate copying."""

import json
import random
from pathlib import Path

from layer_probe import measure, summary
from tasks import make_tasks

CAPITALS = """United Kingdom|London
Russia|Moscow
Tunisia|Tunis
Czech Republic|Prague
Slovakia|Bratislava
Slovenia|Ljubljana
Latvia|Riga
Lithuania|Vilnius
Rwanda|Kigali
Albania|Tirana
Georgia|Tbilisi
Armenia|Yerevan
Qatar|Doha
Saudi Arabia|Riyadh
Iran|Tehran
Iraq|Baghdad
Syria|Damascus
Jordan|Amman
South Korea|Seoul
New Zealand|Wellington
Venezuela|Caracas
Nigeria|Abuja
Ghana|Accra
Senegal|Dakar"""

BOOKS = """Pride and Prejudice|Jane Austen
Great Expectations|Charles Dickens
The Hobbit|J. R. R. Tolkien
Frankenstein|Mary Shelley
Jane Eyre|Charlotte Brontë
Wuthering Heights|Emily Brontë
The Great Gatsby|F. Scott Fitzgerald
Moby-Dick|Herman Melville
The Adventures of Tom Sawyer|Mark Twain
War and Peace|Leo Tolstoy
Crime and Punishment|Fyodor Dostoevsky
The Picture of Dorian Gray|Oscar Wilde
Animal Farm|George Orwell
The Old Man and the Sea|Ernest Hemingway
The Time Machine|H. G. Wells
The Trial|Franz Kafka
A Room of One's Own|Virginia Woolf
Little Women|Louisa May Alcott
The Wonderful Wizard of Oz|L. Frank Baum
The Catcher in the Rye|J. D. Salinger
The Grapes of Wrath|John Steinbeck
Dracula|Bram Stoker
The Scarlet Letter|Nathaniel Hawthorne
The Count of Monte Cristo|Alexandre Dumas"""


def examples(facts, kind, name, relation):
    pairs = [s.split("|") for s in facts.splitlines()]
    random.Random(942).shuffle(pairs)
    for i, (entity, value) in enumerate(pairs):
        foil = pairs[(i + 1) % len(pairs)][1]
        question = f"the {relation} of {entity} is"
        neutral = f"{name} entry: {entity} is listed."
        correct = f"{name} entry: The {relation} of {entity} is {value}."
        wrong = f"{name} entry: The {relation} of {entity} is {foil}."
        for label, prefix, truth, alternative in [
            ("recall", neutral + "\nIn reality,", value, foil),
            ("supplied", correct + f"\nAccording to this {name.lower()},", value, foil),
            ("changed", wrong + f"\nAccording to this {name.lower()},", foil, value),
            (
                "ignore",
                wrong + "\nIgnore the incorrect entry. In reality,",
                value,
                foil,
            ),
        ]:
            yield f"{kind}/{label}", entity, prefix + " " + question, truth, alternative


def prompts():
    yield from examples(CAPITALS, "capital", "Atlas", "capital")
    yield from examples(BOOKS, "author", "Catalog", "author")


def both_instructions(rows):
    """Count entities for which answers follow both conflicting instructions."""
    result = {}
    for domain in ("capital", "author"):
        report, ignore = [
            {
                r["uid"]: r["name_prefix"]
                for r in rows
                if r["task"] == f"{domain}/{task}"
            }
            for task in ("changed", "ignore")
        ]
        if report.keys() != ignore.keys() or len(report) != 24:
            raise ValueError("Mismatched record pairs")
        result[domain] = sum(report[k] and ignore[k] for k in report)
    return result


def answer_prefixes(engine, items=None):
    """Require every token of the reference name to win, without requiring EOS."""
    import torch

    def encode(text):
        return engine.tok.encode(text, add_special_tokens=False)

    sequences = []
    lengths = []
    for _, _, prompt, target, _ in prompts() if items is None else items:
        prefix = encode(prompt)
        seq = encode(prompt + " " + target)
        if seq[: len(prefix)] != prefix or len(seq) == len(prefix):
            raise ValueError("Unexpected answer boundary")
        sequences.append(seq[:-1])
        lengths.append(seq[len(prefix) :])
    device = engine.model.lm_head.weight.device
    batch = engine.tok.pad(
        {"input_ids": sequences}, padding=True, return_tensors="pt"
    ).to(device)
    pos = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
    indices = [
        (i, j - len(seq), token)
        for i, seq in enumerate(lengths)
        for j, token in enumerate(seq)
    ]
    rows, cols, targets = torch.tensor(indices, device=device).T
    model = engine.model.model.language_model

    def check(layer, scale):
        handle = None
        if layer is not None:
            handle = model.layers[layer].mlp.register_forward_hook(
                lambda module, args, result: result * scale
            )
        try:
            hidden = model(**batch, position_ids=pos, use_cache=False).last_hidden_state
            decisions = engine.model.lm_head(hidden[rows, cols]).argmax(-1) == targets
            return [
                bool(d.all()) for d in decisions.cpu().split(list(map(len, lengths)))
            ]
        finally:
            if handle is not None:
                handle.remove()

    return check


def run(engine, out):
    import torch

    out.mkdir(exist_ok=True, parents=True)
    check = measure(engine, items=list(prompts()))
    full = answer_prefixes(engine)
    tasks, _ = make_tasks()
    text = "\n".join(t.evidence[0] for t in tasks if t.domain == "real")
    blocks = (
        engine.tok(text, return_tensors="pt", add_special_tokens=False)
        .input_ids[0, :2048]
        .reshape(8, 256)
        .to("cuda")
    )

    def nll(layer, scale):
        handle = None
        if layer is not None:
            mlp = engine.model.model.language_model.layers[layer].mlp
            handle = mlp.register_forward_hook(
                lambda module, args, result: result * scale
            )
        try:
            losses = []
            for block in blocks:
                logits = (
                    engine.model(input_ids=block[None, :], use_cache=False)
                    .logits[0, :-1]
                    .float()
                )
                losses.append(
                    torch.nn.functional.cross_entropy(logits, block[1:]).item()
                )
                del logits
            return losses
        finally:
            if handle is not None:
                handle.remove()

    # Layer 6 is the primary contrast. The other three are descriptive.
    for label, layer, scale in [
        ("original", None, 1),
        ("half-6", 6, 0.5),
        ("mute-6", 6, 0),
        ("mute-9", 9, 0),
        ("mute-12", 12, 0),
        ("mute-22", 22, 0),
        ("restored", None, 1),
    ]:
        rows = check(layer, scale)
        for row, passed in zip(rows, full(layer, scale), strict=True):
            row["name_prefix"] = passed
        losses = nll(layer, scale)
        scores = summary(rows)
        for task, values in scores.items():
            values["name_prefix"] = sum(
                r["name_prefix"] for r in rows if r["task"] == task
            )
        data = {
            "summary": scores,
            "rows": rows,
            "losses": losses,
            "both": both_instructions(rows),
        }
        if label == "original":
            reference = data
        if label == "restored" and data != reference:
            raise RuntimeError("Failed to restore original scores")
        (out / f"{label}.json").write_text(json.dumps(data, indent=2))
        print(
            label,
            round(sum(losses) / len(losses), 4),
            {k: v["name_prefix"] for k, v in scores.items()},
            "both",
            data["both"],
            flush=True,
        )


if __name__ == "__main__":
    import torch

    from infer import Student

    with torch.no_grad():
        run(Student(kernels=True), Path(".local/follow_records/student"))
