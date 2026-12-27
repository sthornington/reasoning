"""Hold recipient input fixed and transplant a donor change from a context with a different comparison."""

from activation_map import OUT, forward, modules
from inquiry import write


def transplant(output, batch, source):
    x = output.reshape(-1, 6, *output.shape[1:])
    if source == 0:
        return output.index_select(0, batch["donor"])
    delta = x[:, source + 1].float() - x[:, source].float()
    y = x.clone()
    y[:, 0] = x[:, 0].float() + delta
    y[:, 1] = x[:, 1].float() - delta
    return y.flatten(0, 1)


def compare_origins(engine, batches, base, sites):
    results = {}
    for site in sites:
        module = dict(modules(engine))[site]
        changes = []
        for idx in (0, 2, 4):
            row = []
            for batch, (m0, _, _) in zip(batches, base, strict=True):

                def apply(mod, args, out, batch=batch, idx=idx):
                    return transplant(out, batch, idx)

                hook = module.register_forward_hook(apply)
                try:
                    m1 = forward(engine, batch)[0]
                finally:
                    hook.remove()
                signs = batch["signs"][:, None] * m0.new_tensor([1, -1])
                row.extend(((m0[:, :2] - m1[:, :2]) * signs).mean(1).tolist())
            changes.append(row)
        c, l, h = changes
        control = [(a + b) / 2 for a, b in zip(l, h, strict=True)]
        results[site] = {
            "cross": c,
            "same": control,
            "contrast": [a - b for a, b in zip(c, control, strict=True)],
            "flipped": [0] * len(c),
            "control_flips": [0] * len(c),
        }
    write(OUT / "origin.json", results)
