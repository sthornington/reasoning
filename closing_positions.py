"""Localize a joint feed-forward substitution by position and check competing tokens."""

from contextlib import contextmanager

import closing_edit as c
from core_fit import backbone_of
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

FILE = c.BASE / "position-check.json"
PANELS = {"map": "Addition", "replicate": "Subtraction", "product": "Multiplication"}
METHODS = {"original": "Full block", "edit": "Stored edit"}
MASKS = {"last": "Last token", "prior": "Earlier", "all": "All"}


def choose(original, alt, idx, pos, region):
    if region == "all":
        return alt
    if region not in MASKS:
        raise ValueError("Unknown position")
    a, b = (original, alt) if region == "last" else (alt, original)
    out = a.clone()
    out[idx, pos] = b[idx, pos]
    return out


def discrepancies(a, b, d, pos):
    """Compare full and edited MLPs at exactly the same incoming activation."""
    import torch

    n = torch.arange(a.shape[1], device=a.device)[None, :]
    before = (b.float() - a.float()).square().sum(-1)
    after = (b.float() - d.float()).square().sum(-1)
    return torch.stack(
        [
            t[m].sum()
            for m in (n == pos[:, None], n < pos[:, None])
            for t in (before, after)
        ]
    )


@contextmanager
def intervene(source, original, edited, sites, idx, pos, method, region, sums):
    handles = []
    try:
        for k in sites:
            base, wide, fitted = (c.mlps(v)[k] for v in (source, original, edited))

            def apply(module, args, out, wide=wide, fitted=fitted):
                if method == "baseline":
                    sums.append(discrepancies(out, wide(args[0]), fitted(args[0]), pos))
                    return out
                donor = wide if method == "original" else fitted
                return choose(out, donor(args[0]), idx, pos, region)

            handles.append(base.register_forward_hook(apply))
        yield
    finally:
        for h in handles:
            h.remove()


def measure(models, batches, sites, method, region):
    import torch

    student, donor, _ = models
    engine = donor if method == "reference" else student
    values = []
    errors = []
    for x, idx, pos in batches:
        with intervene(
            *models,
            [] if method == "reference" else sites,
            idx,
            pos,
            method,
            region,
            errors,
        ):
            h = backbone_of(engine)(input_ids=x, use_cache=False).last_hidden_state[
                idx, pos
            ]
        ids = torch.tensor([c.CLOSE, c.END], device=x.device)
        pair = h.float() @ engine.model.lm_head.weight.index_select(0, ids).float().T
        logits = engine.model.lm_head(h).float()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        best = logits.argmax(1)
        dist = logits.softmax(-1).index_select(1, ids)
        values.append(
            torch.stack(
                [
                    pair[:, 0] - pair[:, 1],
                    (best == c.CLOSE).float(),
                    (best == c.END).float(),
                    dist[:, 0],
                    dist[:, 1],
                ],
                1,
            )
        )
    output = torch.cat(values).reshape(-1, 2, 5)
    result = {
        "margins": output[:, :, 0].tolist(),
        "rates": output[:, :, 1:].mean(0).tolist(),
    }
    if errors:
        sums = torch.stack(errors).sum(0).reshape(2, 2)
        result["ratios"] = (sums[:, 1] / sums[:, 0]).sqrt().tolist()
    return result


def protocol(locked, rep):
    return {
        "selection": c.digest(locked),
        "replication": c.digest(rep),
        "panels": digest([list(c.cases(k)) for k in PANELS]),
        "sites": locked["sites"]["high"],
    }


def check(data, locked, rep):
    if data["spec"] != protocol(locked, rep) or set(data["panels"]) != set(PANELS):
        raise ValueError("Mismatched position scan")
    for k, observations in data["panels"].items():
        if set(observations) != {
            "reference",
            "baseline",
            *(m + "-" + s for m in METHODS for s in MASKS),
        }:
            raise ValueError("Incomplete position test")
        for v in observations.values():
            if (
                len(v["margins"]) != len(list(c.cases(k)))
                or len(v["rates"]) != 2
                or any(
                    len(z) != 4
                    or not all(0 <= f <= 1 for f in z)
                    or sum(z[:2]) > 1.00001
                    for z in v["rates"]
                )
            ):
                raise ValueError("Incomplete position measurements")
            c.distance(v["margins"], observations["reference"]["margins"])
        if k in c.SPLITS:
            src = locked if k == "map" else rep
            if (
                observations["baseline"]["margins"] != src["base"]
                or observations["reference"]["margins"] != src["target"]
            ):
                raise ValueError("Activation baseline mismatch")
        if k == "replicate" and (
            observations["original-all"]["margins"] != rep["swaps"]["high"]
            or observations["edit-all"]["margins"] != rep["edits"]["high"]["replicate"]
        ):
            raise ValueError("Reloaded donor does not reproduce earlier swap")
    return data


def run():
    import torch

    from reasoning_guard import original_id

    locked, rep = c.verified()
    spec = protocol(locked, rep)
    src, fp = c.load_checked(c.SOURCE)
    donor = c.load_engine("student")
    fit, g = c.load_checked(c.name("high"))
    if (
        fp != locked["spec"]["recipient"]
        or g != rep["exports"]["high"]["digest"]
        or original_id(donor, "student") != locked["spec"]["donor"]
    ):
        raise ValueError("Invalid input weights")
    data = {"spec": spec, "panels": {}}
    with torch.inference_mode():
        for k in PANELS:
            tokens = c.inputs(src.tok, k)
            batches = list(c.data(tokens, src.tok.pad_token_id))
            models = src, donor, fit
            rows = {
                n: measure(models, batches, spec["sites"], n, None)
                for n in ("reference", "baseline")
            }
            for method in METHODS:
                for region in MASKS:
                    rows[method + "-" + region] = measure(
                        models, batches, spec["sites"], method, region
                    )
            if (
                c.margins(src, batches) != rows["baseline"]["margins"]
                or c.margins(fit, batches) != rows["edit-all"]["margins"]
            ):
                raise ValueError("Rollback or saved model mismatch")
            data["panels"][k] = rows
            print(k, rows["baseline"]["ratios"], flush=True)
    if c.fingerprint(src.model) != fp or c.fingerprint(fit.model) != g:
        raise ValueError("Changed scan model")
    original_id(donor, "student")
    write(FILE, check(data, locked, rep))


def job():
    from campaign import Work

    return Work(
        "closing-positions",
        FILE,
        ("./torch-run", "closing_positions.py"),
        (c.done("high"), c.REPLAY),
    )


def results():
    if not FILE.is_file():
        return []
    data = check(read(FILE), *c.verified())
    positions = []
    tokens = []
    for k, title in PANELS.items():
        runs = data["panels"][k]
        target = runs["reference"]["margins"]
        for key, label in (
            ("reference", "Unedited"),
            ("baseline", "Route fit"),
            ("original-all", "Full block"),
            ("edit-all", "Stored edit"),
        ):
            for state, z in zip(("Open", "Closed"), runs[key]["rates"], strict=True):
                n = len(target)
                tokens.append(
                    row(
                        title,
                        label,
                        state,
                        n,
                        round(n * z[0]),
                        round(n * z[1]),
                        f"{100 * z[2]:.3f}",
                        f"{100 * z[3]:.3f}",
                    )
                )
        for method, label in METHODS.items():
            base = c.distance(runs["baseline"]["margins"], target)
            values = [
                c.distance(runs[method + "-" + s]["margins"], target) for s in MASKS
            ]
            ratios = runs["baseline"]["ratios"] if method == "edit" else []
            positions.append(
                row(
                    title,
                    label,
                    *[f"{z:.3f}" for z in [base, *values]],
                    *([f"{v:.3f}" for v in ratios] if ratios else ["–", "–"]),
                )
            )
    return [
        "### Which positions carry the measured effect?",
        "",
        "Apply the four chosen blocks to the last token of the supplied calculation, to all preceding tokens, or to all positions. Columns through All show distance from the unedited model in log odds. Smaller is closer. The final two columns compare the output error of the stored edit with the output error of the unchanged route fit on the same inputs. Below one means a closer match. Only additions entered selection or fitting.",
        "",
        "| Problems | Intervention | Initial | Last | Earlier | All | Error ratio last | Earlier |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        *positions,
        "",
        "The comparison above uses two possible tokens. Here we let every vocabulary token compete. Wins count how often a marker was the most likely next token under BF16 decoding. Mean percentages include all examples, even when a different token wins.",
        "",
        "| Problems | Model | State | Cases | Close wins | End wins | Mean close % | Mean end % |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        *tokens,
        "",
    ]


if __name__ == "__main__":
    run()
