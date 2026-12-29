"""Record a case-level activation forecast before free decoding on the fifth panel."""

import rule_fifth as f
import rule_guidance as g
from inquiry import write
from skills_probe import digest
from width_study import read

DONE = f.ROOT / "forecast.json"


def job():
    from campaign import Work

    return Work(
        "rule-fifth-forecast",
        DONE,
        ("./torch-run", "rule_forecast.py"),
        (f.INPUTS, g.DONE),
    )


def config():
    cfg = g.config()
    return {
        "version": 1,
        "model": cfg["model"],
        "selection": cfg["selection"],
        "nearby": cfg["nearby"],
        "arms": cfg["arms"],
        "prompts": digest(g.panel_prompts(f)),
        "group": g.GROUP,
    }


def ensure_blind():
    if any(
        f.marker(k, b).exists() or (f.ROOT / str(b) / (k + ".json")).exists()
        for b, files in ((24, f.SHORT), (768, f.LONG))
        for k in (*files, "teacher")
    ):
        raise ValueError("Forecast cannot follow decoding")


def checked():
    doc = read(DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed forecast")
    g.validate(doc["data"], ("Fifth",))
    return doc["data"]["Fifth"]


def run():
    ensure_blind()
    cfg = config()
    inputs = g.panel_prompts(f)
    table = {k: {} for k in g.FORMS}
    with g.model() as (engine, body, _):
        for i in range(0, len(inputs), g.GROUP):
            batch = g.payload(engine.tok, inputs[i : i + g.GROUP])
            rows = g.exchange(engine, body, batch, cfg)
            for arm, results in rows.items():
                for j, k in enumerate(g.FORMS):
                    table[k].setdefault(arm, []).extend(
                        results[j * g.GROUP : (j + 1) * g.GROUP]
                    )
    data = {"Fifth": table}
    g.validate(data, ("Fifth",))
    ensure_blind()
    if config() != cfg:
        raise ValueError("Changed conditions")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()
    print("Recorded before independent generation", len(inputs))


if __name__ == "__main__":
    run()
