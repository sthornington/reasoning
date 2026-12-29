"""Reinstate calculation responses in the input space left after tool protection."""

import math
from contextlib import ExitStack, contextmanager

import rule_null as n
from inquiry import write
from skills_probe import digest
from width_study import read

r, f, p, b = n.r, n.f, n.p, n.b
FULL, FLIP, HALF, SMALL_FLIP = r.rm.REPAIR
RANKS = {FULL: 8, FLIP: 8, HALF: 4, SMALL_FLIP: 4}
CONTROLS = {FULL: FLIP, HALF: SMALL_FLIP}
PROJECTIONS = {8: n.FULL, 4: n.HALF}
RIDGE = 0.01
PROBE_DIGEST = "4a2176599011a04a1542803c6eaa1a5739171301bea81a448b6948875fd7e7fd"
DONE = f.marker(FULL)


def config():
    cfg, _ = f.configuration(n.PARENT)
    previous = n.checked()
    return {
        **n.config(),
        "ranks": RANKS,
        "projected": {k: previous["files"][k]["sha256"] for k in PROJECTIONS.values()},
        "process": cfg["process_tokens"],
        "curriculum": cfg["curriculum"],
        "ridge": RIDGE,
        "probes": PROBE_DIGEST,
        "repair": 1,
    }


def fit(pair, tools, work):
    """Solve for the smallest damped correction inside the tool null space."""
    import torch

    q, w = p.basis(pair)
    tools, work = (a.detach().cpu().double() for a in (tools, work))
    if any(
        x.ndim != 2
        or x.size(1) != w.size(1)
        or not len(x)
        or not torch.isfinite(x).all()
        or x.norm(dim=1).min() <= 0
        for x in (tools, work)
    ):
        raise ValueError("Invalid calibration")
    _, sigma, vt = torch.linalg.svd(tools, full_matrices=False)
    basis = vt[sigma > n.CUTOFF * sigma[0]]

    def project(x):
        return x - (x @ basis.T) @ basis

    fixed = project(w)
    if w.shape[1] - len(basis) < len(w) or torch.linalg.matrix_rank(fixed) != len(w):
        raise ValueError("Insufficient free dimensions")
    x = work / work.norm(dim=1, keepdim=True)
    z = project(x)
    delta = x @ (w - fixed).T
    gram = z @ z.T
    damping = RIDGE * gram.diagonal().mean()
    if damping <= 1e-12 or delta.norm() <= 1e-12:
        raise ValueError("No identifiable repair")
    gram.diagonal().add_(damping)
    repair = torch.linalg.solve(gram, delta).T @ z
    fitted = fixed + repair
    if not (x @ (w - fitted).T).norm() < delta.norm():
        raise ValueError("Failed to reduce calibration error")
    kept = torch.linalg.qr(fixed.T).Q
    output = torch.linalg.svd(fitted @ x.T, full_matrices=False).U
    factors = {}
    stats = {}
    parent = tuple(v.detach().cpu() for v in pair)
    for k, control in CONTROLS.items():
        rank = RANKS[k]
        left = output[:, :rank]
        u, s, vh = torch.linalg.svd(left.T @ fitted, full_matrices=False)
        if s[-1] <= 1e-10 * s[0]:
            raise ValueError("Degenerate rank")
        a = s.sqrt()[:, None] * vh
        c = (q @ left @ u) * s.sqrt()
        reflected = 2 * (a @ kept) @ kept.T - a
        for key, aa in ((k, a), (control, reflected)):
            raw = (aa, c)
            if not torch.allclose(n.operator_parts(raw), s, atol=1e-10, rtol=1e-10):
                raise ValueError("Control spectrum changed")
            file = tuple(v.half().contiguous() for v in raw)
            factors[key] = file
            stats[key] = {
                "dimension": len(basis),
                "positions": len(tools),
                "work": len(x),
                "distance": p.split.reconstruction(parent, [raw]) ** 2,
                "rounded": p.split.reconstruction(parent, [file]) ** 2,
                "spectrum": float((n.operator_parts(file) - s).norm() / s.norm()),
                "response": n.residuals(tools, parent, {key: file})[key][0],
                "error": n.residuals(x, parent, {key: file})[key][1],
            }
    verify(stats)
    return factors, stats


def verify(stats):
    if set(stats) != set(RANKS):
        raise ValueError("Missing comparison")
    for v in stats.values():
        if not (
            0 < v["dimension"] <= v["positions"]
            and 0 < v["work"]
            and 0 <= v["response"] < 0.001
            and 0 <= v["error"] < math.inf
            and 0 <= v["spectrum"] < 0.002
            and 0 < v["distance"] < math.inf
            and abs(v["rounded"] - v["distance"]) < 0.002 * max(1, v["distance"])
        ):
            raise ValueError("Invalid projection, correction or rounding")
    for k, ctrl in CONTROLS.items():
        if not math.isclose(
            stats[k]["distance"], stats[ctrl]["distance"], rel_tol=1e-9, abs_tol=1e-10
        ):
            raise ValueError("Unmatched control")


def positions(pair):
    """Indices into the target, including the first distinguishing answer."""
    if len(pair) != 2:
        raise ValueError("Need both versions")
    starts, answers = zip(*(n.work.split(y) for _, y in pair), strict=True)
    gap = f.distinguishing(*answers)
    result = []
    for j, start in enumerate(starts):
        close = start - 1
        idx = [0, close // 2, close, start + gap]
        if sorted(set(idx)) != idx:
            raise ValueError("Overlapping work states")
        result.append((idx, answers[j][gap], answers[1 - j][gap]))
    return result


def batch(tok, examples, device):
    import torch

    flat = [e for pair in examples for e in pair]
    ids, (rows, cols, labels) = n.transfer.batch(flat, tok.pad_token_id, device)
    indices, winners, others = [], [], []
    offset = 0
    for pair in examples:
        for (_, y), (points, good, bad) in zip(pair, positions(pair), strict=True):
            indices.extend(i + offset for i in points)
            offset += len(y)
            winners.append(good)
            others.append(bad)
    if len(labels) != offset or labels[indices[3::4]].tolist() != winners:
        raise ValueError("Wrong prediction positions")
    return (ids, (rows[indices], cols[indices])), torch.tensor(
        list(zip(winners, others, strict=True)), device=device
    )


def work_states(engine, body, sites, parent, cfg):
    import torch

    pairs = f.configuration(n.PARENT)[1]
    lessons = n.work.lessons(pairs)
    epochs = n.work.encoded(engine.tok, lessons, n.PARENT)
    if digest(lessons) != cfg["curriculum"] or digest(epochs) != cfg["process"]:
        raise ValueError("Training changed")
    groups = epochs[0]
    if len(groups) != 72:
        raise ValueError("Unexpected training sample")
    states = {i: [] for i in sites}
    with f.install(body, sites, parent):
        for start in range(0, len(groups), 4):
            inputs, _ = batch(engine.tok, groups[start : start + 4], "cuda")
            _, measured = b.capture(body, sites, inputs)
            for i in sites:
                states[i].append(measured[i].cpu())
    return {i: torch.cat(rows) for i, rows in states.items()}


def probes(tok):
    qs = r.validate_cases()["replication"]
    lookup = r.cached("replication", "deliberating")
    pairs = []
    decoder = n.work.LocalDecoder(tok)
    for i in range(0, len(qs), 2):
        group = []
        for q in qs[i : i + 2]:
            fields = n.work.fields_for(q.domain, q.prompt, q.answer)
            prefix = tok.encode(n.work.render(fields, 0), add_special_tokens=False)
            y = (
                prefix
                + n.work.BOUNDARY
                + tok.encode(" " + q.answer, add_special_tokens=False)
                + [2]
            )
            decoder.check(y, q.answer)
            group.append((lookup[r.live.DIRECT, q.prompt], y))
        pairs.append(group)
    if (
        digest(pairs) != PROBE_DIGEST
        or len(qs) != 96
        or any(q.domain != r.DOMAINS[(i // 4) % 2] for i, q in enumerate(qs))
    ):
        raise ValueError("Changed independent probes")
    return pairs


@contextmanager
def interventions(body, inputs, sites, main, alternate, site):
    """Replace the adapter response only at the distinguishing answer token."""

    if site not in sites or len(set(sites)) != len(sites):
        raise ValueError("Unknown intervention site")
    pos = tuple(t[3::4] for t in inputs[1])

    with ExitStack() as stack:
        for i, a, other in zip(sites, main, alternate, strict=True):
            fn = f.s.c.condition(a)
            if i == site:

                def swap(module, args, out, rule=fn, donor=other):
                    result = rule(module, args, out)
                    result[pos] = out[pos] + f.dl.adapter(args[0], *donor)[pos]
                    return result

                fn = swap
            stack.callback(
                body.layers[i].mlp.down_proj.register_forward_hook(fn).remove
            )
        yield


def held_out(engine, gg, body, sites, parent, files, layers):
    import torch

    models = {
        k: p.split.load(gg, k, files[k] if k in files else f.checked(k), "cuda")
        for k in (*RANKS, *PROJECTIONS.values())
    }
    tool_batch, _ = b.probes(engine.tok, "cuda")
    _, independent = b.capture(body, sites, tool_batch)
    inputs, labels = batch(engine.tok, probes(engine.tok), "cuda")
    before = b.s.x.forward(body, inputs)
    with f.install(body, sites, parent):
        expected, states = b.capture(body, sites, inputs)
    for i, site in enumerate(sites):
        pairs = {k: tuple(t.cpu() for t in ps[i]) for k, ps in models.items()}
        ref = tuple(t.cpu() for t in parent[i])
        web, argument, direct = independent[site].split([48, 48, 96])
        for name, x in (
            ("web", web),
            ("argument", argument),
            ("direct", direct),
            ("work", states[site]),
        ):
            layers[i][name] = n.residuals(x, ref, pairs)

    def margins(hidden):
        scores = engine.model.lm_head(hidden[3::4]).float().gather(1, labels)
        return (scores[:, 0] - scores[:, 1]).tolist()

    scores = {"base": margins(before), "parent": margins(expected)}
    for k, factors in models.items():
        with f.install(body, sites, factors):
            main = b.s.x.forward(body, inputs)
        scores[k] = {"all": margins(main)}
        if k not in CONTROLS:
            continue
        for site in sites:
            with interventions(body, inputs, sites, factors, factors, site):
                if not torch.equal(main, b.s.x.forward(body, inputs)):
                    raise ValueError("Self intervention changed predictions")
            with interventions(body, inputs, sites, factors, models[CONTROLS[k]], site):
                altered = b.s.x.forward(body, inputs)
            if not torch.equal(
                main.view(96, 4, -1)[:, :3], altered.view(96, 4, -1)[:, :3]
            ):
                raise ValueError("Changed an earlier position")
            scores[k][str(site)] = margins(altered)
        with f.install(body, sites, factors):
            if not torch.equal(main, b.s.x.forward(body, inputs)):
                raise ValueError("Failed to restore the edited model")
    if not torch.equal(before, b.s.x.forward(body, inputs)):
        raise ValueError("Failed to restore the original model")
    return scores


def trial(engine, gg, body, cfg):
    sites = cfg["layers"]
    batches = p.web.batches(engine.tok, "cuda")
    base = [b.s.x.forward(body, group) for group in batches]
    parent = p.split.load(gg, n.PARENT, f.checked(n.PARENT), "cuda")
    tools = n.inputs(engine, body, sites)
    work = work_states(engine, body, sites, parent, cfg)
    layers = []
    params = {k: [] for k in RANKS}
    for i, pair in zip(sites, parent, strict=True):
        factors, stats = fit(pair, tools.pop(i), work.pop(i))
        for k, values in factors.items():
            params[k].append(tuple(v.cuda() for v in values))
        layers.append({"site": i, "predicted": stats})
        print("Repaired", i, stats[FULL]["error"], flush=True)
    result = p.measure(
        engine, gg, body, sites, batches, base, parent, params, layers, ranks=RANKS
    )
    result["interventions"] = held_out(
        engine, gg, body, sites, parent, result["files"], layers
    )
    return result


def validate(cfg, data):
    p.validate(cfg, data, methods=RANKS, verify=verify, ranks=RANKS)
    keys = {*RANKS, *PROJECTIONS.values()}
    for layer in data["layers"]:
        for v in layer["predicted"].values():
            if v["positions"] != 504 or v["work"] != 576:
                raise ValueError("Wrong calibration count")
        for tag in ("web", "argument", "direct", "work"):
            values = layer[tag]
            if set(values) != keys or any(
                len(x) != 2 or not all(0 <= num < math.inf for num in x)
                for x in values.values()
            ):
                raise ValueError("Invalid replication errors")
    responses = data["interventions"]
    if set(responses) != {"base", "parent", *keys}:
        raise ValueError("Missing calculation probe")
    for k, measurements in responses.items():
        if k not in keys:
            measurements = {"all": measurements}
        expected = {"all"}
        if k in CONTROLS:
            expected.update(map(str, cfg["layers"]))
        if set(measurements) != expected or any(
            len(row) != 96 or not all(map(math.isfinite, row))
            for row in measurements.values()
        ):
            raise ValueError("Missing activation intervention")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Repair changed")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-repair",
        DONE,
        ("./torch-run", "rule_repair.py"),
        (n.DONE, f.marker(n.PARENT), r.INPUTS, r.marker("teacher", "train")),
    )


if __name__ == "__main__":
    cfg = config()
    result = p.execute(cfg, trial)
    if cfg != config():
        raise ValueError("Source changed")
    validate(cfg, result)
    write(DONE, {"config": cfg, "data": result, "digest": digest(result)})
    checked()
