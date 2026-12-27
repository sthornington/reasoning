"""Fit full-prefix feed-forward corrections and test transfer of whole distributions."""

import argparse
import math
from contextlib import contextmanager
from statistics import mean

import closing_edit as c
import closing_positions as positions
from core_fit import backbone_of
from followups import row
from inquiry import write
from relay_study import check, path
from skills_probe import digest
from width_study import read

ARMS = {"context": "All positions", "rotation": "Rotated output"}
BASE = c.BASE / "all_positions"
SAVED = BASE / "fitted.json"


def name(arm):
    if arm not in ARMS:
        raise ValueError("Unknown context fit")
    return "closing_context_" + ("fit" if arm == "context" else arm)


def candidates(seed):
    return (
        {name(a): "Position fit · " + title for a, title in ARMS.items()}
        if seed == c.SEED
        else {}
    )


def done(arm):
    return c.ROOT / name(arm) / "complete.json"


def plan():
    locked, rep = c.verified()
    pos = positions.check(read(positions.FILE), locked, rep)
    return {
        "spec": pos["spec"],
        "check": digest(pos),
        "penalty": c.PENALTY,
        "rotation": 128,
        "source": c.spec()["recipient"],
    }


def fit(x, y):
    """Primal form of the same ridge estimator used for the last position."""
    import torch

    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("Misaligned inputs")
    gram = x.T @ x
    lam = gram.diagonal().sum() * (c.PENALTY / len(x))
    if not 0 < lam.item() < math.inf:
        raise ValueError("Invalid energy")
    gram.diagonal().add_(lam)
    return torch.cholesky_solve(x.T @ y, torch.linalg.cholesky(gram)).T.contiguous()


def corrections(student, original, batches, sites):
    import torch

    result = {}
    for i in sites:
        block = c.mlps(student)[i]
        donor = c.mlps(original)[i]
        xs, ys = [], []
        for tokens, _, pos in batches:
            keep = (
                torch.arange(tokens.shape[1], device=tokens.device)[None, :]
                <= pos[:, None]
            )

            def gate(module, args, out, keep=keep, xs=xs):
                xs.append(args[0][keep].float())

            def delta(module, args, out, keep=keep, ys=ys, donor=donor):
                ys.append(donor(args[0])[keep].float() - out[keep].float())

            a = block.down_proj.register_forward_hook(gate)
            b = block.register_forward_hook(delta)
            try:
                backbone_of(student)(input_ids=tokens, use_cache=False)
            finally:
                a.remove()
                b.remove()
        x, y = torch.cat(xs), torch.cat(ys)
        if len(x) != sum(int((t[2] + 1).sum()) for t in batches):
            raise RuntimeError("Padded or missing position")
        result[i] = fit(x, y)
        print("Context rows", i, len(x), flush=True)
    return result


@contextmanager
def apply(engine, updates, arm):
    import torch

    name(arm)
    original = []
    norms = []
    try:
        for k, d in updates.items():
            layer = c.mlps(engine)[k].down_proj
            w = layer.weight
            delta = d if arm == "context" else d.roll(128, 0)
            if w.shape != delta.shape:
                raise ValueError("Wrong projection size")
            u = (w.float() + delta).to(w.dtype)
            norm = (u.float() - w.float()).norm().item()
            if not 0 < norm < math.inf:
                raise ValueError("No finite change")
            original.append((layer, w))
            layer.weight = torch.nn.Parameter(u, requires_grad=False)
            norms.append(norm)
        yield norms
    finally:
        for layer, w in original:
            layer.weight = w


def probabilities(model, batches):
    import torch

    values = []
    for x, idx, pos in batches:
        h = backbone_of(model)(input_ids=x, use_cache=False).last_hidden_state[idx, pos]
        values.append(model.model.lm_head(h).float().softmax(-1))
    return torch.cat(values)


def distance(p, q):
    import torch

    if (
        p.shape != q.shape
        or p.ndim != 2
        or not torch.isfinite(p).all()
        or not torch.isfinite(q).all()
    ):
        raise ValueError("Invalid distributions")
    return (p - q).abs().sum(1).mul(0.5).tolist()


def study():
    import torch

    from reasoning_guard import original_id

    info = plan()
    student, fp = c.load_checked(c.SOURCE)
    donor = c.load_engine("student")
    prev, prev_id = c.load_checked(c.name("high"))
    _, rep = c.verified()
    if (
        fp != info["source"]
        or original_id(donor, "student") != c.spec()["donor"]
        or prev_id != rep["exports"]["high"]["digest"]
    ):
        raise ValueError("Wrong models")
    data = {
        k: list(c.data(c.inputs(student.tok, k), student.tok.pad_token_id))
        for k in positions.PANELS
    }
    indices = info["spec"]["sites"]
    with torch.inference_mode():
        updates = corrections(student, donor, data["map"], indices)
        start = {k: probabilities(student, b) for k, b in data.items()}
        with c.swap(student, donor, indices):
            target = {k: probabilities(student, b) for k, b in data.items()}

        def compare(engine):
            return {
                k: distance(probabilities(engine, b), target[k])
                for k, b in data.items()
            }

        record = {
            "plan": info,
            "base": compare(student),
            "last": compare(prev),
            "edits": {},
        }
        for arm in ARMS:
            with apply(student, updates, arm) as norms:
                meta = {
                    "plan": info,
                    "arm": arm,
                    "norms": norms,
                    "distances": compare(student),
                    "reload": c.margins(student, data["product"]),
                }
                output = c.save(student, arm, meta, naming=name)
                record["edits"][arm] = {"metadata": meta, "model": output["digest"]}
            if c.fingerprint(student.model) != fp or any(
                not torch.equal(start[k], probabilities(student, b))
                for k, b in data.items()
            ):
                raise RuntimeError("Failed context rollback")
        original_id(donor, "student")
        if c.fingerprint(prev.model) != prev_id:
            raise ValueError("Control changed")
        write(SAVED, record)


def verified():
    record = read(SAVED)
    if record["plan"] != plan() or set(record["edits"]) != set(ARMS):
        raise ValueError("Changed context fit")
    values = [record["base"], record["last"]]
    for a, info in record["edits"].items():
        folder = c.LAB / name(a)
        meta = read(folder / "closing.json")
        if (
            info["metadata"] != meta
            or info["model"] != read(folder / "export.json")["digest"]
            or meta["arm"] != a
            or meta["plan"] != record["plan"]
        ):
            raise ValueError("Changed context edit")
        values.append(meta["distances"])
    for v in values:
        for k in positions.PANELS:
            if len(v[k]) != 2 * len(list(c.cases(k))) or not all(
                0 <= x <= 1.00001 for x in v[k]
            ):
                raise ValueError("Invalid probability comparison")
    return record


def evaluate(arm):
    import torch

    result = verified()["edits"][arm]
    model, fp = c.load_checked(name(arm))
    batches = list(c.data(c.inputs(model.tok, "product"), model.tok.pad_token_id))
    with torch.inference_mode():
        if fp != result["model"] or result["metadata"]["reload"] != c.margins(
            model, batches
        ):
            raise ValueError("Failed reload")
    rows = c.collect(model, name(arm), fp, c.FINAL, "direct")
    if c.fingerprint(model.model) != fp:
        raise ValueError("Changed weights")
    write(done(arm), {"model": fp, "answers": digest(rows), "edit": digest(result)})


def jobs():
    from campaign import Work
    from policy_public import job as public

    yield Work(
        "fit-all-positions",
        SAVED,
        ("./torch-run", "context_fit.py", "fit"),
        (positions.FILE,),
    )
    for arm in ARMS:
        yield Work(
            "reload-all-" + arm,
            done(arm),
            ("./torch-run", "context_fit.py", arm),
            (SAVED,),
        )
        yield public(name(arm))


def results():
    from closing_report import successful
    from depth_fit import sample_name
    from route_restore_report import mcp

    if not SAVED.exists():
        return []
    data = verified()
    _, rep = c.verified()
    rows = []
    for key, title in {
        "base": "Original route fit",
        "last": "Last position",
        **ARMS,
    }.items():
        hits = tools = lost = gained = "–"
        if key in ARMS:
            result = data["edits"][key]
            distances = result["metadata"]["distances"]
            model = route = name(key)
            fp = result["model"]
            marker = done(key)
            identity = {"edit": digest(result)}
        elif key == "last":
            distances = data[key]
            model = route = c.name("high")
            fp = rep["exports"]["high"]["digest"]
            marker = c.done("high")
            identity = {"replication": digest(rep)}
        else:
            distances = data[key]
            model = c.SOURCE
            route = sample_name(c.SEED, "weakpermuted", "plain")
            fp = data["plan"]["source"]
            marker = None
        if marker is None or marker.is_file():
            replies = check(read(path(route, c.FINAL, "direct")), fp, c.FINAL, "direct")
            if marker is not None and read(marker) != {
                "model": fp,
                "answers": digest(replies),
                **identity,
            }:
                raise ValueError("Wrong context responses")
            correct = successful(replies)
            if key == "base":
                reference = correct
            else:
                lost, gained = len(reference - correct), len(correct - reference)
            hits = len(correct)
            successes = mcp(model, fp)
            tools = len(successes) if successes is not None else "–"
        rows.append(
            row(
                title,
                *[f"{mean(distances[k]):.4f}" for k in positions.PANELS],
                hits,
                lost,
                gained,
                tools,
            )
        )
    return [
        "### Does fitting earlier positions reproduce the full intervention?",
        "",
        "Compare complete next-token distributions with a temporary swap of the same four blocks. Mean total variation is zero for an exact match. The all-position fit uses every unpadded token of the same 24 addition pairs. The rotated control moves the correction by 128 output coordinates. We do not fit subtractions or multiplications. Free responses use reloaded weights. Lost and gained compare routes with the original route fit. Tools counts correct independent decisions with the original instructions.",
        "",
        "| Model | Addition | Subtraction | Multiplication | Routes /288 | Lost | Gained | Tools /24 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=["fit", *ARMS])
    arm = p.parse_args().arm
    if arm == "fit":
        study()
    else:
        evaluate(arm)
