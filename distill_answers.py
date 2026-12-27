"""Fit the same dense core to a large teacher, its own outputs or generated reference answers."""

import argparse
import json
from collections import Counter

from core_eval import SYSTEM
from core_fit import ntext
from host_snapshot import fingerprint, host_snapshot
from skills_probe import LAB, digest, evaluate, load_engine
from training_sets import DATA, sets
from transfer import fit


def aligned(rows, sources):
    expected = digest(rows)
    by_name = {}
    for who, data in sources.items():
        if data["digest"] != expected:
            raise ValueError("Question digest changed")
        answers = {p["uid"]: p for p in data["rows"]}
        if (
            len(answers) != len(rows)
            or len(data["rows"]) != len(rows)
            or set(answers) != {r.uid for r in rows}
        ):
            raise ValueError("Duplicate or missing generation")
        by_name[who] = answers
    return [
        (r, {who: items[r.uid]["pred"].strip() for who, items in by_name.items()})
        for r in rows
        if all(
            items[r.uid]["done"] and items[r.uid]["pred"].strip()
            for items in by_name.values()
        )
    ]


def training_examples(source, rows):
    matched = source in ("dense", "nemotron_shared")
    if source == "nemotron_shared":
        source = "nemotron"
    records = {
        name: json.loads((DATA / name / "fit.json").read_text())
        for name in (("nemotron", "core", "dense") if matched else ("nemotron", "core"))
    }
    pairs = aligned(rows, records)
    return [
        {
            "uid": row.uid,
            "user": row.prompt,
            "system": SYSTEM,
            "kind": row.domain,
            "gold": row.answer if source == "reference" else preds[source],
        }
        for row, preds in pairs
    ]


def store(engine, out):
    import torch

    path = out / "model"
    model = engine.model
    # One CPU transfer per underlying tensor, respecting tied embeddings.
    state = host_snapshot(model)
    # Some serializers remove tied aliases in place. Keep every original name
    # for fingerprinting, sharing the already staged tensors with the writer.
    model.save_pretrained(path, state_dict=state.copy())
    engine.tok.save_pretrained(path)
    size = sum(f.stat().st_size for f in path.glob("*.safetensors"))
    info = {
        "parameters": ntext(engine),
        "bytes": size,
        "digest": fingerprint(model, state),
    }
    (out / "export.json").write_text(json.dumps(info))
    print("Saved", info, flush=True)
    del model, state
    torch.cuda.empty_cache()


def train(a):
    import torch

    torch.manual_seed(a.seed)
    out = LAB / a.label
    if out.exists():
        raise FileExistsError("Use a new name")
    groups = sets()
    rows = training_examples(a.source, groups["fit"])
    out.mkdir(parents=True)
    print("Rows", Counter(r["kind"] for r in rows), flush=True)
    metadata = {
        "settings": vars(a),
        "rows": len(rows),
        "uid_digest": digest([r["uid"] for r in rows]),
        "fit_digest": digest(rows),
    }
    (out / "training.json").write_text(json.dumps(metadata, indent=2))
    engine = load_engine("core")
    engine.model.requires_grad_(False)
    merges = fit(engine, rows, a)
    for merge in merges:
        merge(a.scale)
    del merges, merge
    with torch.no_grad():
        evaluate(engine, groups["dev"], out / "dev.json")
        if a.score_only:
            from challenge import challenge

            evaluate(engine, challenge(), out / "challenge.json")
            evaluate(engine, groups["test"], out / "test.json")
        else:
            store(engine, out)


def validate(label):
    import torch

    from audit import audit_inputs
    from core_calibration import packed
    from core_eval import evaluate as check

    out = LAB / label
    info = json.loads((out / "export.json").read_text())
    engine = load_engine(label)
    assert fingerprint(engine.model) == info["digest"]
    print("Restored all dense parameters", flush=True)
    groups = sets()
    for part in ("dev", "test"):
        scores = evaluate(engine, groups[part], out / f"reload-{part}.json")
        if part == "dev":
            assert scores == json.loads((out / "dev.json").read_text())["rows"]
            print("Identical development outputs after reload", flush=True)
    with torch.no_grad():
        check(
            engine,
            audit_inputs(),
            packed(engine.tok, "test", 128)[64:].to("cuda"),
            out / "guard.json",
        )


if __name__ == "__main__":
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument(
        "--source",
        choices=["nemotron", "core", "reference", "dense", "nemotron_shared"],
    )
    p.add_argument("--seed", type=int, default=1917)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--validate", action="store_true")
    p.add_argument(
        "--score-only",
        action="store_true",
        help="Score the merged weights in memory, without saving a checkpoint",
    )
    args = p.parse_args()
    if not args.label.isidentifier() or args.label in (
        "student",
        "middle",
        "dense",
        "core",
        "wide",
    ):
        p.error("Use a fresh run name")
    if args.validate:
        validate(args.label)
    elif args.source:
        train(args)
    else:
        p.error("Select a source or --validate")
