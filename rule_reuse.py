"""Test transfer of a search direction across two different rule adapters."""

import math

import rule_match as m
import rule_work as work
from inquiry import write
from skills_probe import digest
from width_study import read

p, r, f, s = m.p, m.r, m.f, m.s
PARENT = work.VALID
NEW, TRANSFER, NEW_FLIP, TRANSFER_FLIP = r.REUSE
CONTROLS = {NEW: NEW_FLIP, TRANSFER: TRANSFER_FLIP}
DONE = f.marker(NEW)


def config(prior=None):
    parent = f.checked(PARENT)
    donor = f.checked(p.PARENT)
    edited = (m.checked() if prior is None else prior)["files"][m.COMMAND]
    if (
        any(parent["layers"] != x["layers"] for x in (donor, edited))
        or parent["source"] != donor["source"]
    ):
        raise ValueError("The adapters must use the same layers and base")
    return {
        "version": 1,
        "source": parent["source"],
        "parent": parent["sha256"],
        "donor": donor["sha256"],
        "edited": edited["sha256"],
        "layers": parent["layers"],
        "rank": p.RANK,
        "alpha": p.ALPHA,
        "catalogs": list(p.web.TOKENS),
        "targets": m.SAMPLES,
        "starts": list(p.web.WEB),
        "batch": p.BATCH,
    }


def transfer(q, donor, edited):
    """Recover the unique omitted output axis and express it in new coordinates."""
    import torch

    old, _ = p.basis(donor)
    b = old.T @ edited[1].detach().cpu().double()
    if b.shape != (p.dl.RANK, p.RANK) or torch.linalg.matrix_rank(b) != p.RANK:
        raise ValueError("Missing or ambiguous donor direction")
    direction = old @ torch.linalg.svd(b, full_matrices=True).U[:, -1]
    within = q.T @ direction
    share = float(within.square().sum())
    if not 1e-12 < share <= 1 + 1e-10:
        raise ValueError("No shared direction")
    basis = torch.linalg.qr(within[:, None], mode="complete").Q
    return (basis, 0), share


def project(pair, xy, full, donor, edited):
    import torch

    q, w = xy
    total = full.sum(0)
    measured = (torch.linalg.eigh((total + total.T) / 2).eigenvectors, 0)
    copied, share = transfer(q, donor, edited)
    singular = torch.linalg.eigh(w @ w.T).eigenvectors
    axes = {NEW: measured, TRANSFER: copied}
    for key, control in CONTROLS.items():
        axes[control] = m.mirror(axes[key], singular)[0]
    params, stats = p.project(pair, xy, full, axes)
    source = tuple(t.detach().cpu() for t in pair)
    for key, (u, j) in axes.items():
        info = stats[key]
        info["rounded_removed"] = p.split.reconstruction(source, [params[key]]) ** 2
        info["share"] = share
        info["alignment"] = abs(float(u[:, j] @ measured[0][:, 0]))
        info["overlap"] = abs(float(u[:, j] @ copied[0][:, 0]))
    verify(stats)
    return params, stats


def verify(stats):
    if set(stats) != set(r.REUSE):
        raise ValueError("Missing direction comparison")
    for k, v in stats.items():
        if not (
            0 <= v["raw_error"] < 1e-10
            and 0 <= v["error"] < 0.002
            and 0 < v["removed"] <= 1
            and abs(v["removed"] - v["rounded_removed"]) < 0.001
            and 1e-12 < v["share"] <= 1 + 1e-10
            and v["share"] == stats[NEW]["share"]
            and 0 <= v["alignment"] <= 1 + 1e-10
            and 0 <= v["overlap"] <= 1 + 1e-10
            and math.isfinite(v["missing"])
            and math.isfinite(v["seen"])
            and v["missing"] + v["seen"]
            <= stats[NEW]["missing"] + stats[NEW]["seen"] + 1e-8
        ):
            raise ValueError("Invalid reconstruction, geometry or change prediction")
    if abs(stats[NEW]["overlap"] - stats[TRANSFER]["alignment"]) > 1e-10:
        raise ValueError("Inconsistent direction comparison")
    for k, control in CONTROLS.items():
        a, b = stats[k], stats[control]
        field = "alignment" if k == NEW else "overlap"
        if not (
            abs(a[field] - 1) < 1e-10
            and b[field] < 1
            and abs(a["removed"] - b["removed"]) < 1e-10
            and abs(a["rounded_removed"] - b["rounded_removed"]) < 0.001
        ):
            raise ValueError("Unmatched weight displacement")


def trial(engine, gg, body, cfg):
    sites = cfg["layers"]
    batches = p.web.batches(engine.tok, "cuda")
    parent = p.split.load(gg, PARENT, f.checked(PARENT), "cuda")
    donor = p.split.load(gg, p.PARENT, f.checked(p.PARENT), "cpu")
    edited = p.split.load(gg, m.COMMAND, f.checked(m.COMMAND), "cpu")
    base = [s.x.forward(body, b) for b in batches]
    bases = [p.basis(pair) for pair in parent]
    full = m.likelihood(engine, body, sites, parent, bases)
    params = {k: [] for k in r.REUSE}
    layers = []
    for i, site in enumerate(sites):
        updated, stats = project(parent[i], bases[i], full[i], donor[i], edited[i])
        for key, ps in updated.items():
            params[key].append(tuple(t.cuda() for t in ps))
        layers.append({"site": site, "predicted": stats})
        print("Reused", site, flush=True)
    return p.measure(engine, gg, body, sites, batches, base, parent, params, layers)


def validate(cfg, data, prior=None):
    p.validate(cfg, data, methods=r.REUSE, verify=verify)
    if prior is None:
        prior = m.checked()
    for panel, rows in data["panels"].items():
        if rows["base"] != prior["panels"][panel]["base"]:
            raise ValueError("Changed unedited recipient")


def checked():
    prior = m.checked()
    cfg = config(prior)
    doc = read(DONE)
    if doc["config"] != cfg or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed direction comparison")
    validate(cfg, doc["data"], prior)
    return doc["data"]


def job():
    from campaign import Work

    return Work(
        "rule-reuse",
        DONE,
        ("./torch-run", "rule_reuse.py"),
        (m.DONE, f.marker(p.PARENT), f.marker(PARENT), r.marker("teacher", "train")),
    )


def report():
    if not DONE.exists():
        return []
    from followups import row
    from rule_protect_report import effects, interval

    data = checked()
    parent = f.checked(PARENT)
    geometry, singles, scores, sizes = [], [], [], []
    for key, info in {PARENT: parent, **data["files"]}.items():
        sizes.append(
            row(
                r.ALL[key],
                info["rank"],
                f"{info['adapter_parameters']:,}",
                f"{info['bytes']:,}",
            )
        )
    panel = data["panels"]["independent"]
    for entry in data["layers"]:
        site, stats = entry["site"], entry["predicted"]
        info = stats[TRANSFER]
        geometry.append(
            row(
                site,
                f"{info['share']:.2%}",
                f"{info['alignment']:.4f}",
                *(f"{stats[v]['rounded_removed']:.4%}" for v in r.REUSE),
            )
        )
        for key, label in r.REUSE.items():
            actual = effects(panel["parent"], panel[key][str(site)])
            values = stats[key]
            singles.append(
                row(
                    site,
                    label,
                    *(
                        f"{x:+.4f}"
                        for x in [values["missing"], values["seen"], *actual]
                    ),
                )
            )
    for group, panel in data["panels"].items():
        for key, label in {
            "base": "2.69B recipient",
            "parent": r.ALL[PARENT],
            **r.REUSE,
        }.items():
            record = panel[key]["all"] if key in r.REUSE else panel[key]
            diff = effects(panel["parent"], record)
            scores.append(
                row(
                    group.capitalize(),
                    label,
                    sum(record["start"][::2]),
                    sum(record["start"][1::2]),
                    *(f"{x:+.3f}" for x in [*diff, diff[0] - diff[1]]),
                    interval(panel["parent"], record)
                    if group == "independent" and key != "parent"
                    else "–",
                )
            )
    return [
        "### Can search directions transfer between adapters?",
        "",
        "The [direction comparison](ACTIVATIONS.md#can-the-same-direction-restore-searches-after-calculation-training) starts with the Verified calculation adapter. Transferred recovers the omitted direction from the earlier Whole command file at each layer and projects it into the new adapter’s output space. Remeasured uses complete command and reading likelihoods from the original calibration catalog. Each reflection preserves the amount of weight removed before rounding. All files use the same 2.69B student.",
        "",
        "| File | Rank | Added parameters | Added bytes |",
        "|---|---:|---:|---:|",
        *sizes,
        "",
        "Shared is the squared length of the original unit vector inside the calculation adapter’s output space. Alignment is the absolute cosine of the transferred and remeasured directions after projection. The final four columns report squared weight change relative to the squared calculation update after rounding.",
        "",
        "| Layer | Shared | Alignment | Remeasured | Transferred | Remeasured reflection | Transferred reflection |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *geometry,
        "",
        "The first two changes are predicted mean log probability gains per token for the complete responses on calibration pairs. The last two are observed first-token web margin changes on independent pairs, replacing one layer at a time. A positive margin change favors a web start even if a direct answer would be correct. These measures have different units.",
        "",
        "| Layer | File | Predicted command | Predicted reading | Missing margin | Supplied margin |",
        "|---|---|---:|---:|---:|---:|",
        *singles,
        "",
        "With all four layers edited, starts count first-token choices among 24 cases per condition. Changes are relative to Verified calculation. Contrast subtracts the supplied shift from the missing shift. The 95% interval resamples twelve independent catalog topics. [Search results](reports/cognition.md#do-the-rule-edits-keep-earlier-reasoning-and-tool-decisions) require complete correct tool use.",
        "",
        "| Catalog | File | Starts missing | Starts supplied | Missing shift | Supplied shift | Contrast | 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|---|",
        *scores,
        "",
    ]


if __name__ == "__main__":
    cfg = config()
    result = p.execute(cfg, trial)
    if cfg != config():
        raise ValueError("Changed selection files")
    validate(cfg, result)
    write(DONE, {"config": cfg, "data": result, "digest": digest(result)})
    checked()
