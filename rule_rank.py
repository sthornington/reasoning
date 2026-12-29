"""Sort existing protected adapter directions by the decision changes they carry."""

import argparse
import itertools
import math
from contextlib import ExitStack, contextmanager

import rule_cross as c
import rule_spectrum as spectrum
import rule_structure as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

n, r, f = c.n, c.r, c.f
STUDENTS = {a.name: a for a in (c.EIGHT, c.FOURTEEN)}
PAIRED, SINGLE, LEADING, ALL = "families", "individual", "magnitude", "full"
FIT = (PAIRED, SINGLE)
ARMS = (LEADING, *FIT)
NAMES = {
    ALL: "Rank eight",
    LEADING: "Leading four",
    PAIRED: "Family margins",
    SINGLE: "Individual margins",
}
SUBSETS = tuple(itertools.combinations(range(8), 4))
BLOCK = 8


def marker(student):
    return student.root / "rank-choice.json"


def path(student, key):
    if key not in FIT:
        raise ValueError("Only new subsets may be written")
    return student.root / ("rank-" + key + ".safetensors")


def config(student):
    original = c.checked(student)[0]
    cfg, raw = f.configuration(n.PARENT)
    pairs, counts = n.p.split.families(raw)
    if counts != [17, 16] or cfg["layers"] != c.SITES:
        raise ValueError("Unexpected teacher coverage")
    return {
        "version": 1,
        "student": student.source,
        "sites": c.SITES,
        "weights": {k: original["files"][k] for k in (n.FULL, n.HALF)},
        "coverage": counts,
        "pairs": digest(pairs),
        "teacher": cfg["teacher"],
        "training": r.TOKENS["train"],
        "replication": r.TOKENS["replication"],
        "structure": s.TOKENS,
        "cases": s.CASES,
        "batch": BLOCK,
        "scale": f.dl.ALPHA / f.dl.RANK,
        "limit": c.direct.LIMIT,
        "tool_inputs": c.g.inputs(read(c.g.h.x.h.SNAPSHOT)),
    }, pairs


def selections(derivatives, counts):
    import torch

    g = derivatives.detach().cpu().double()
    if (
        g.shape != (4 * sum(counts), 8)
        or len(counts) != 2
        or min(counts) < 1
        or not torch.isfinite(g).all()
    ):
        raise ValueError("Need two tasks and eight directions")
    discard = torch.ones(len(SUBSETS), 8, dtype=g.dtype)
    discard.scatter_(1, torch.tensor(SUBSETS), 0)
    errors = (g @ discard.T).reshape(-1, 4, len(SUBSETS))

    def objective(grouped):
        return sum(v.square().mean((0, 1)) for v in grouped.split(counts)) / 2

    score = {PAIRED: objective(errors.mean(1, keepdim=True)), SINGLE: objective(errors)}
    rows = {LEADING: 0, **{k: int(v.argmin()) for k, v in score.items()}}
    return {
        k: {
            "indices": list(SUBSETS[i]),
            "family": float(score[PAIRED][i]),
            "single": float(score[SINGLE][i]),
        }
        for k, i in rows.items()
    }


def restrict(pair, indices):
    if tuple(indices) not in SUBSETS:
        raise ValueError("Expected four sorted directions")
    a, b = pair
    return a[indices].contiguous(), b[:, indices].contiguous()


def identical(a, b):
    import torch

    return all(
        torch.equal(x, y)
        for p, q in zip(a, b, strict=True)
        for x, y in zip(p, q, strict=True)
    )


@contextmanager
def scales(body, sites, pairs, gains):
    import torch.nn.functional as F

    def scale(a, b, values):
        def hook(module, args, out):
            x = args[0]
            z = F.linear(x, a.to(x))
            return out + (f.dl.ALPHA / f.dl.RANK) * F.linear(
                z * values.to(z)[:, None, :], b.to(x)
            )

        return hook

    with ExitStack() as active:
        for i, (a, b), values in zip(sites, pairs, gains, strict=True):
            proj = body.layers[i].mlp.down_proj
            active.callback(proj.register_forward_hook(scale(a, b, values)).remove)
        yield


def batches(tok, split, pairs=None, device="cuda"):
    import torch

    if split == "train":
        packed = f.encode(tok, pairs, False)
        records = []
        for pair in packed:
            gap = f.distinguishing(pair[0][1], pair[1][1])
            for j, (prompt, answer) in enumerate(pair):
                records.append(
                    (prompt + answer[:gap], (answer[gap], pair[1 - j][1][gap]))
                )
        if len(records) != 132:
            raise ValueError("Incomplete training families")
        for i in range(0, len(records), BLOCK):
            rows = records[i : i + BLOCK]
            seq = [torch.tensor(ids, device=device) for ids, _ in rows]
            ids = torch.nn.utils.rnn.pad_sequence(
                seq, batch_first=True, padding_value=tok.pad_token_id
            )
            pos = (
                torch.arange(len(rows), device=ids.device),
                ids.new_tensor([len(v) - 1 for v in seq]),
            )
            yield (ids, pos), ids.new_tensor([v for _, v in rows])
    elif split == "replication":
        (ids, (_, loc)), labels = f.s.payload(tok, split, device)
        for i in range(0, len(ids), BLOCK):
            sub = ids[i : i + BLOCK]
            yield (
                (sub, (torch.arange(len(sub), device=ids.device), loc[i : i + BLOCK])),
                labels[i : i + BLOCK],
            )
    else:
        raise ValueError("No answers from the evaluation set may guide selection")


def margin(engine, hidden, labels):
    logits = engine.model.lm_head(hidden).float().gather(1, labels)
    return logits[:, 0] - logits[:, 1]


def sensitivity(engine, body, full, batch):
    import torch

    inputs, labels = batch
    plain = f.s.x.forward(body, inputs)
    with f.install(body, c.SITES, full):
        ref = f.s.x.forward(body, inputs)
    gains = torch.ones(len(c.SITES), len(ref), 8, device=ref.device, requires_grad=True)
    with torch.enable_grad(), scales(body, c.SITES, full, gains):
        output = f.s.x.forward(body, inputs)
        values = margin(engine, output, labels)
        deriv = torch.autograd.grad(values.sum(), gains)[0]
    if not torch.equal(output, ref) or not torch.equal(
        plain, f.s.x.forward(body, inputs)
    ):
        raise ValueError("Unit gains or rollback changed the hidden states")
    if not torch.isfinite(deriv).all():
        raise ValueError("Invalid sensitivities")
    return deriv.cpu(), margin(engine, ref, labels)


def save(student, key, params):
    from safetensors.torch import load_file, save_file

    target = path(student, key)
    tmp = target.with_suffix(".partial")
    tensors = c.tensors(c.SITES, params, 4, student.dims)
    save_file(tensors, str(tmp))
    values = load_file(str(tmp))
    loaded = [
        (values[f"{i}.input"].cuda(), values[f"{i}.output"].cuda()) for i in c.SITES
    ]
    if (
        set(values) != set(tensors)
        or not identical(loaded, params)
        or tmp.stat().st_size != c.path(n.HALF, student).stat().st_size
    ):
        raise ValueError("Changed factors or size")
    if target.exists() and checksum(target) != checksum(tmp):
        raise ValueError("Different previous file")
    tmp.replace(target)
    return loaded


def scan(engine, body, models, choices):
    from collections import defaultdict

    stats = {k: defaultdict(list) for k in ARMS}
    for inputs, labels in batches(engine.tok, "replication"):
        full = models[ALL]
        base = f.s.x.forward(body, inputs)
        delta, reference = sensitivity(engine, body, full, (inputs, labels))
        for key in ARMS:
            for j, site in enumerate(c.SITES):
                factors = full.copy()
                factors[j] = models[key][j]
                with f.install(body, c.SITES, factors):
                    actual = (
                        margin(engine, f.s.x.forward(body, inputs), labels) - reference
                    )
                omitted = sorted(set(range(8)) - set(choices[j][key]["indices"]))
                predicted = -delta[j][:, omitted].sum(1)
                stats[key][str(site)].extend(
                    zip(predicted.tolist(), actual.tolist(), strict=True)
                )
        if not base.equal(f.s.x.forward(body, inputs)):
            raise ValueError("Site rollback failed")
    return {
        k: {i: [list(pair) for pair in v] for i, v in groups.items()}
        for k, groups in stats.items()
    }


def train(engine, body, student, cfg, pairs):
    import torch

    def load(k):
        return [(a.cuda(), b.cuda()) for a, b in spectrum.factors(student, k)]

    full = load(n.FULL)
    leading = load(n.HALF)
    if not identical(leading, [restrict(q, list(range(4))) for q in full]):
        raise ValueError("Rank four is not the leading subset")
    derivatives = [
        sensitivity(engine, body, full, batch)[0]
        for batch in batches(engine.tok, "train", pairs)
    ]
    choices = [selections(g, cfg["coverage"]) for g in torch.cat(derivatives, dim=1)]
    models = {ALL: full, LEADING: leading}
    for key in FIT:
        factors = [
            restrict(pair, v[key]["indices"])
            for pair, v in zip(full, choices, strict=True)
        ]
        models[key] = save(student, key, factors)
    return models, choices


def run(student):
    import torch

    torch.set_num_threads(2)
    spec, pairs = config(student)
    if c.signature(student.role) != student.source:
        raise ValueError("Changed model")
    engine = c.infer.Student(role=student.role, direct=True)
    c.setup(engine.tok)
    s.verified(r.live.pr.tokenize(engine.tok, s.requests()))
    engine.model.requires_grad_(False)
    body = f.s.t.core.backbone_of(engine)
    if len(body.layers) != student.depth:
        raise ValueError("Changed backbone")
    with torch.no_grad():
        models, choices = train(engine, body, student, spec, pairs)
        print("Selected", [[v[k]["indices"] for v in choices] for k in FIT], flush=True)
        data = {
            "choices": choices,
            "files": {k: checksum(path(student, k)) for k in FIT},
            "scan": scan(engine, body, models, choices),
            "structure": {},
            "results": {},
        }
        for key in (ALL, *ARMS):
            with f.install(body, c.SITES, models[key]):
                data["structure"][key] = c.direct.collect(
                    c.BASE, c.Batches(engine), s.questions(), c.BATCH
                )
                if key in FIT:
                    data["results"][key] = c.measure(engine)
            print("Finished", key, flush=True)
    validate(student, data)
    if config(student)[0] != spec or c.signature(student.role) != student.source:
        raise ValueError("Changed deployment during trial")
    write(marker(student), {"config": spec, "data": data, "digest": digest(data)})
    checked(student)


def validate(student, data):
    if (
        len(data["choices"]) != len(c.SITES)
        or set(data["files"]) != set(FIT)
        or set(data["results"]) != set(FIT)
        or set(data["structure"]) != {ALL, *ARMS}
        or set(data["scan"]) != set(ARMS)
    ):
        raise ValueError("Incomplete intervention")
    for entry in data["choices"]:
        if set(entry) != set(ARMS) or entry[LEADING]["indices"] != list(range(4)):
            raise ValueError("Unmatched controls")
        for scores in entry.values():
            if tuple(scores["indices"]) not in SUBSETS or any(
                not 0 <= scores[t] < math.inf for t in ("family", "single")
            ):
                raise ValueError("Invalid choice")
        for key, field in ((PAIRED, "family"), (SINGLE, "single")):
            if entry[key][field] != min(v[field] for v in entry.values()):
                raise ValueError("Selection did not minimize predicted error")
    results = {}
    for k in FIT:
        if (
            path(student, k).stat().st_size != c.path(n.HALF, student).stat().st_size
            or checksum(path(student, k)) != data["files"][k]
        ):
            raise ValueError("Invalid export")
        results[k] = c.grade(data["results"][k])
    for layers in data["scan"].values():
        if set(layers) != set(map(str, c.SITES)) or any(
            len(v) != 96
            or any(len(row) != 2 or not all(map(math.isfinite, row)) for row in v)
            for v in layers.values()
        ):
            raise ValueError("Missing margin data")
    qs = s.questions()
    for d in data["structure"].values():
        if (
            d["digest"] != digest(qs)
            or not 0 < d["seconds"] < math.inf
            or any(
                q.uid != v["uid"]
                or not 0 < v["length"] <= c.direct.LIMIT
                or not v["done"]
                and v["pred"]
                for q, v in zip(qs, d["rows"], strict=True)
            )
        ):
            raise ValueError("Changed structure test")
        r.live.scores(d, qs)
    return results


def checked(student):
    doc = read(marker(student))
    if doc["config"] != config(student)[0] or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed selection study")
    return doc["data"], validate(student, doc["data"])


def job(student):
    from campaign import Work

    return Work(
        "rule-rank-" + student.name.lower(),
        marker(student),
        ("./torch-run", "rule_rank.py", student.name),
        (
            student.done,
            s.INPUTS,
            r.INPUTS,
            r.marker("teacher", "train"),
            s.marker("teacher", s.LONG),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("student", choices=STUDENTS)
    run(STUDENTS[cli.parse_args().student])
