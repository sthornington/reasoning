"""Estimate output sensitivity to suppressing each gated feature, using the parent."""

import argparse
import time

from core_calibration import packed, path
from core_fit import layers_of
from infer import Student


def estimate(engine, batches, seed):
    import torch

    torch.manual_seed(seed)
    engine.model.requires_grad_(False)
    backbone = engine.model.model.language_model
    layers = layers_of(engine)
    scores = torch.zeros(
        (len(layers), layers[0].mlp.down_proj.in_features), device="cuda"
    )

    def watch(i):
        def before(module, args):
            feature = args[0]

            def effect(grad):
                scores[i].add_(
                    (grad.float() * feature.detach().float()).square().sum((0, 1))
                )

            feature.register_hook(effect)

        return before

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(watch(i))
        for i, layer in enumerate(layers)
    ]
    start = time.monotonic()
    try:
        for j, batch in enumerate(batches):
            z = backbone.embed_tokens(batch.to("cuda")).detach().requires_grad_()
            h = backbone(inputs_embeds=z, use_cache=False).last_hidden_state
            # Draw from the frozen parent's predictive distribution. Accumulate squared
            # gradient times activation on every position, including prior context.
            pick = torch.randperm(h.numel() // h.shape[-1], device="cuda")[:512]
            logits = engine.model.lm_head(h.flatten(0, 1)[pick]).float()
            target = torch.multinomial(logits.detach().softmax(-1), 1).flatten()
            loss = torch.nn.functional.cross_entropy(logits, target, reduction="sum")
            loss.backward()
            del logits, loss, h, z
            if j % 4 == 3:
                torch.cuda.synchronize()
                print(
                    "sensitivity batch",
                    j + 1,
                    "seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    finally:
        for hook in handles:
            hook.remove()
    assert torch.isfinite(scores).all() and torch.all(scores.sum(dim=1) > 0)
    return scores.cpu()


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--role", default="student")
    p.add_argument("--seed", type=int, default=436)
    p.add_argument("--blocks", type=int, default=256)
    a = p.parse_args()
    engine = Student(role=a.role, kernels=False)
    ids = packed(engine.tok, "fit", a.blocks, a.seed)
    folder = path(a.role, a.seed, a.blocks)
    folder.mkdir(exist_ok=True, parents=True)
    parts = []
    for i, group in enumerate((ids[: a.blocks * 3 // 4], ids[a.blocks * 3 // 4 :])):
        parts.append(estimate(engine, group.split(8), a.seed + i))
        torch.save(parts[-1], folder / f"sensitivity-{i}.pt")
    torch.save(torch.stack(parts), folder / "sensitivity.pt")
