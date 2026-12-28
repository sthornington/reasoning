"""Direct control for the incremental value of exchanging the refit correction."""

import argparse

import projection_exchange as x
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = x.t


def key(n):
    return f"track-{n}-plainpick"


def marker(n):
    return t.marker(n).with_name(f"projection-gain-{n}.json")


def select(panel):
    return [
        min(range(a, b), key=lambda i: x.error(panel, panel["layers"][str(i)][0]))
        for a, b in x.RANGES
    ]


def reference(n):
    doc = read(x.marker(n))
    cfg = x.config(n)
    if doc["config"] != cfg or doc["digest"] != digest(doc["results"]):
        raise ValueError("Stale selection inputs")
    results = doc["results"]
    x.validate(n, cfg, results)
    return {
        **cfg,
        "criterion": "own-error",
        "scan": doc["digest"],
        "layers": select(results["discover"]),
    }, results["repeat"]


def checked(n):
    cfg, repeat = reference(n)
    doc = read(marker(n))
    result = doc["result"]
    if (
        doc["config"] != cfg
        or digest(result) != doc["digest"]
        or t.path(key(n)).stat().st_size != cfg["bytes"]
        or len(result["sha256"]) != 64
    ):
        raise ValueError("Stale error-only control")
    x.error(repeat, result["losses"])
    return {**cfg, **result}


def run(n):
    import torch

    import bit_tensors
    import card_focus
    import writer_distill

    torch.set_num_threads(2)
    cfg, repeat = reference(n)
    base, fit, _ = x.sources(n)
    drops = t.checked(base)["drop"]
    for k in (base, fit):
        if checksum(t.path(k)) != cfg["inputs"][k]:
            raise ValueError("Changed input")
    sha = x.export(bit_tensors.library(), base, fit, key(n), cfg["layers"], cfg)
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        payload = x.panels(engine.tok, "cuda")["repeat"]
        body = t.core.backbone_of(engine)
        original = x.forward(body, payload)
        ref = x.differences(original)
        if ref.square().sum(1).tolist() != repeat["energy"]:
            raise ValueError("Changed intact response")
        with writer_distill.decoded(engine, gg, t.path(base), drops, True):
            prior = x.forward(body, payload)
            if x.losses(prior, ref) != repeat["cut"]:
                raise ValueError("Different unmodified cut")
            with writer_distill.decoded(engine, gg, t.path(key(n)), drops, False):
                losses = x.losses(x.forward(body, payload), ref)
            if not torch.equal(prior, x.forward(body, payload)):
                raise ValueError("Cut restoration failed")
        if not torch.equal(original, x.forward(body, payload)):
            raise ValueError("Intact restoration failed")
    if sha != checksum(t.path(key(n))) or reference(n)[0] != cfg:
        raise ValueError("Changed control during replay")
    result = {"sha256": sha, "losses": losses}
    x.error(repeat, losses)
    write(marker(n), {"config": cfg, "result": result, "digest": digest(result)})
    checked(n)
    print(n, cfg["layers"], x.error(repeat, losses))


def job(n):
    from campaign import Work

    return Work(
        f"projection-gain-{n}",
        marker(n),
        ("./torch-run", "projection_gain.py", str(n)),
        (x.marker(n),),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("n", type=int, choices=t.WIDTHS)
    run(cli.parse_args().n)
