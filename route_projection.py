"""Do directions that decode an earlier answer influence the final six-step decision?"""

import argparse
from contextlib import contextmanager
from statistics import mean

from core_fit import backbone_of
from depth_fit import label, marker, verify
from host_snapshot import fingerprint
from inquiry import write
from relay_edit import logits
from relay_study import DIRECT, ROOT, panel, protocol
from route_targets import ARMS, STOPS, alphabet
from route_transfer import load_checked
from skills_probe import digest
from transfer import encode
from width_study import SEEDS, read

PANEL = "depth_projection"
MODELS = ("base", "mapped", *ARMS)
CONTROL = 797023


def file(seed, arm):
    return ROOT / label(seed, arm) / "route-projection.json"


def metadata(seed, arm):
    info = verify(seed, arm)
    if read(marker(seed, arm)) != info or arm not in MODELS:
        raise ValueError("Unverified source")
    return {
        "source": digest(info),
        "model": info["model"],
        "start": info["spec"]["start"],
        "stops": list(STOPS),
        "control": CONTROL,
        "panel": protocol(PANEL),
    }


def basis(weights, donors, random):
    import torch.nn.functional as F

    delta = weights[donors] - weights
    direction = F.normalize(delta, dim=-1)
    other = F.normalize(
        random - (random * direction).sum(-1, keepdim=True) * direction, dim=-1
    )
    if (delta.norm(dim=-1) < 1e-6).any() or (other.norm(dim=-1) < 0.99).any():
        raise ValueError("Degenerate contrast")
    return direction, other


@contextmanager
def swap(layer, donors, direction, axis):
    def intervention(module, args, output):
        h = output[:, -1].float()
        displacement = ((h[donors] - h) * direction).sum(-1, keepdim=True)
        changed = output.clone()
        changed[:, -1] = (h + displacement * axis).to(output.dtype)
        return changed

    handle = layer.register_forward_hook(intervention)
    try:
        yield
    finally:
        handle.remove()


def batches(tok, device):
    import torch

    cases = panel(PANEL)
    # Three depths per set. Only the longest prompt goes into the model.
    for j in range(0, len(cases), 36):
        block = cases[j : j + 36]
        data = [
            encode(tok, {"system": DIRECT, "user": q.prompt, "gold": q.gold})
            for q in block
        ]
        if len(block) != 36 or any(len(y) != 2 for x, y in data):
            raise ValueError("Invalid projection batch")
        x = torch.tensor([a for a, b in data], device=device).view(4, 3, 3, -1)
        y = torch.tensor([b[0] for a, b in data], device=device).view(4, 3, 3)
        if any(len(set(group)) != 9 for group in y.flatten(1).tolist()):
            raise ValueError("Probe labels overlap")
        if (
            not ((x[:, :-1] != x[:, 2:]).sum(-1) == 1).all()
            or not ((x[:, :, 1:] != x[:, :, :1]).sum(-1) == 1).all()
        ):
            raise ValueError("Mismatched earlier queries")
        yield x[:, 2].flatten(0, 1), y.transpose(0, 1).reshape(3, -1)


def measure(engine, start):
    import torch

    body = backbone_of(engine)
    letters = alphabet(engine)
    head = engine.model.lm_head
    if head.bias is not None:
        raise ValueError("Expected unshifted readout")
    device = letters.device
    rng = torch.Generator().manual_seed(CONTROL)
    results = {str(step): [] for step in STOPS}
    with torch.inference_mode():
        for x, targets in batches(engine.tok, device):
            index = torch.arange(len(x), device=device)
            final = targets[-1]
            chosen = {}

            def read_at(offset, chosen=chosen):
                def capture(module, args, output):
                    z = (
                        body.norm(output[:, -1]).float()
                        @ head.weight[letters].float().T
                    )
                    chosen[offset] = letters[z.argmax(1)]

                return capture

            layers = [body.layers[start + stop - 1] for stop in STOPS]
            handles = []
            try:
                for i, layer in enumerate(layers):
                    handles.append(layer.register_forward_hook(read_at(i)))
                base = logits(engine, x)
            finally:
                for h in handles:
                    h.remove()
            for i, step in enumerate(STOPS):
                w = head.weight[targets[i]].float() * body.norm.weight.float()
                # A common table supplies all starts, with no repeated route labels.
                effects = []
                for offset in (1, 2):
                    donor = (index.view(-1, 3).roll(-offset, dims=1)).flatten()
                    noise = torch.randn(w.shape, generator=rng).to(device)
                    route, sham = basis(w, donor, noise)
                    original = base[index, final] - base[index, final[donor]]
                    pair = []
                    for direction in (route, sham):
                        with swap(layers[i], donor, route, direction):
                            z = logits(engine, x)
                        new = z[index, final] - z[index, final[donor]]
                        pair.extend(
                            (original - new, ((original > 0) & (new < 0)).float())
                        )
                    effects.append(torch.stack(pair, dim=1))
                avg = torch.stack(effects).mean(0)
                if not torch.isfinite(avg).all():
                    raise ValueError("Invalid activation contrast")
                decoded = (chosen[i] == targets[i]).float().view(-1, 3).sum(1)
                for hits, vals in zip(
                    decoded.tolist(), avg.view(-1, 3, 4).mean(1).tolist(), strict=True
                ):
                    results[str(step)].append([int(hits), *vals])
            if not logits(engine, x).equal(base):
                raise RuntimeError("Projection did not roll back")
    return results


def run(seed, arm):
    meta = metadata(seed, arm)
    engine, fp = load_checked(label(seed, arm))
    if fp != meta["model"]:
        raise ValueError("Wrong student")
    results = measure(engine, meta["start"])
    if fingerprint(engine.model) != fp:
        raise RuntimeError("Probe changed weights")
    write(file(seed, arm), {"spec": meta, "results": results})


def jobs(seed):
    from campaign import Work

    for arm in MODELS:
        yield Work(
            f"route-projection-{seed}-{arm}",
            file(seed, arm),
            ("./torch-run", "route_projection.py", str(seed), arm),
            (marker(seed, arm),),
        )


def report():
    from condition_report import interval
    from depth_fit import ARMS as titles
    from followups import row
    from relay_depth import STUDY

    values = []
    count = STUDY[PANEL][1]
    for seed in SEEDS:
        for arm in MODELS:
            dest = file(seed, arm)
            if not dest.is_file():
                continue
            record = read(dest)
            if record["spec"] != metadata(seed, arm):
                raise ValueError("Mismatched route projection")
            for step in STOPS:
                data = record["results"][str(step)]
                if len(data) != count:
                    raise ValueError("Missing projection families")
                hits, effect, flips, control, noise = zip(*data, strict=True)
                diff = [a - b for a, b in zip(effect, control, strict=True)]
                values.append(
                    row(
                        seed,
                        titles.get(arm, "Starting model"),
                        step,
                        f"{sum(hits)}/{3 * count}",
                        f"{mean(effect):+.3f}",
                        f"{mean(control):+.3f}",
                        f"{mean(diff):+.3f}",
                        interval(diff),
                        round(6 * sum(flips)),
                        round(6 * sum(noise)),
                    )
                )
    notes = [
        "### Does an earlier answer influence the final choice?",
        "",
        "On 16 separate sets we give the model only the six-step query. Read the strongest letter among 26 at the second and fourth layers of the chosen window. Earlier counts correct intermediate letters. Then switch one component of the last prompt state to its value for a different start. The component is the direction separating the two earlier letters in the frozen output projection. The control moves the same distance in an orthogonal random direction.",
        "",
        "Effect and Control measure the shift in final logit margin toward the donor’s answer. Intervals resample whole sets for the difference. Switches count positive margins that became negative in 96 ordered comparisons. These diagnostic interventions use known routes. The independently scored student receives no such information.",
        "",
    ]
    if not values:
        return notes + ["Results are pending.", ""]
    return notes + [
        "| Seed | Fit | Step | Earlier | Effect | Control | Difference | 95% interval | Switches | Control switches |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *values,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("arm", choices=MODELS)
    args = parser.parse_args()
    run(args.seed, args.arm)
