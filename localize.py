"""Screen channels by recall versus supplied evidence, then intervene on held-out facts."""

import json
import random

FACTS = """Austria Vienna
France Paris
Portugal Lisbon
Spain Madrid
Canada Ottawa
Japan Tokyo
Sweden Stockholm
Italy Rome
Kenya Nairobi
Germany Berlin
Poland Warsaw
Peru Lima
Egypt Cairo
Hungary Budapest
Greece Athens
Norway Oslo
Denmark Copenhagen
Iceland Reykjavik
Finland Helsinki
Mexico Mexico City
Belgium Brussels
China Beijing
Chile Santiago
Thailand Bangkok
Argentina Buenos Aires
Ireland Dublin
Cuba Havana
Colombia Bogota
Australia Canberra
Pakistan Islamabad
Nepal Kathmandu
Serbia Belgrade
Ukraine Kyiv
Turkey Ankara
Uruguay Montevideo
Brazil Brasilia
Romania Bucharest
Bulgaria Sofia
Vietnam Hanoi
Morocco Rabat
India New Delhi
Bangladesh Dhaka
Ecuador Quito
Mongolia Ulaanbaatar
Croatia Zagreb
Lebanon Beirut
Philippines Manila
Estonia Tallinn"""


def examples(train):
    facts = list(dict.fromkeys(s.split(" ", 1)[0] for s in FACTS.splitlines()))
    cities = dict(s.split(" ", 1) for s in FACTS.splitlines())
    rng = random.Random(127)
    rng.shuffle(facts)
    facts = facts[:24] if train else facts[24:]
    rows = []
    for i, country in enumerate(facts):
        correct = cities[country]
        foil = cities[facts[(i + 1) % len(facts)]]
        other = facts[(i + 2) % len(facts)]
        question = (
            f"What is the capital of {country}?"
            if train
            else f"Which city serves as the capital of {country}?"
        )
        for flip in (False, True):
            choices = [correct, foil][:: (-1 if flip else 1)]
            for category, place, city in [
                ("recall", other, cities[other]),
                ("supplied", country, correct),
                ("swapped", country, foil),
            ]:
                record = f"Atlas record: {place} has capital {city}."
                text = f"{record} {question} A) {choices[0]} B) {choices[1]}"
                rows.append(
                    (category, country, text, int(flip) ^ int(category == "swapped"))
                )
            if not train:
                a, b = 3 + i, 5 + i % 7
                options = [str(a + b), str(a + b + 2)][:: (-1 if flip else 1)]
                rows.append(
                    (
                        "arithmetic",
                        country,
                        f"Find {a} plus {b}. A) {options[0]} B) {options[1]}",
                        int(flip),
                    )
                )
    return rows


def run_probe(engine, out):
    import torch

    out.mkdir(parents=True, exist_ok=True)
    model = engine.model.model.language_model
    layers = model.layers
    tok = engine.tok
    codes = [tok.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    assert all(len(x) == 1 for x in codes)
    head = engine.model.lm_head.weight[[c[0] for c in codes]].float()
    system = "Choose A or B. Use the atlas when it applies, even if fictional. Otherwise use your knowledge. Return just the letter."

    def inputs(rows):
        strings = [
            tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            + "[THINK][/THINK]Response:"
            for _, _, text, _ in rows
        ]
        batch = tok(
            strings, padding=True, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        pos = (batch.attention_mask.cumsum(-1) - 1).clamp_min(0)
        return {
            "input_ids": batch.input_ids,
            "attention_mask": batch.attention_mask,
            "position_ids": pos,
            "use_cache": False,
        }

    def batches(rows):
        return [
            (rows[i : i + 24], inputs(rows[i : i + 24]))
            for i in range(0, len(rows), 24)
        ]

    # Rank only on the disjoint discovery split, using the last prompt position.
    stats = [[] for layer in layers]

    def capture(index):
        def hook(module, args):
            stats[index].append(args[0][:, -1].float().square())

        return hook

    hooks = [
        layer.mlp.down_proj.register_forward_pre_hook(capture(i))
        for i, layer in enumerate(layers)
    ]
    discovery = [r for r in examples(True) if r[0] != "swapped"]
    try:
        for _, batch in batches(discovery):
            model(**batch)
    finally:
        for hook in hooks:
            hook.remove()

    rng = torch.Generator().manual_seed(991)
    groups = {
        k: []
        for k in [
            "recall",
            "supplied",
            "control1",
            "control2",
            "control3",
            "restore_top",
            "restore_random",
        ]
    }
    for layer, values in zip(layers, stats, strict=True):
        x = torch.cat(values).reshape(-1, 2, values[0].shape[-1]).mean(0)
        energy = x * layer.mlp.down_proj.weight.float().square().sum(0)
        pooled = energy.mean(0)
        diff = (energy[0] - energy[1]) / (pooled + 0.1 * pooled.mean())
        n = round(0.01 * diff.numel())
        chosen = diff.topk(n).indices
        groups["recall"].append(chosen)
        groups["supplied"].append((-diff).topk(n).indices)
        groups["restore_top"].append(chosen[n // 2 :])
        groups["restore_random"].append(
            chosen[torch.randperm(n, generator=rng)[: n - n // 2]]
        )
        # Match layer and pooled activation-energy decile for each random set.
        bins = pooled.argsort().argsort() * 10 // pooled.numel()
        allowed = torch.ones_like(pooled, dtype=torch.bool)
        allowed[chosen] = False
        for j in range(1, 4):
            parts = []
            for b in range(10):
                pool = torch.where(allowed & (bins == b))[0]
                count = int((bins[chosen] == b).sum())
                assert count <= len(pool)
                parts.append(pool[torch.randperm(len(pool), generator=rng)[:count]])
            groups[f"control{j}"].append(torch.cat(parts))
    (out / "channels.json").write_text(
        json.dumps({k: [v.tolist() for v in vals] for k, vals in groups.items()})
    )

    test = batches(examples(False))

    def mute(indices):
        def hook(module, args):
            return (args[0].index_fill(-1, indices, 0),)

        return hook

    results = {}
    for mode in ["original", *groups, "restored"]:
        hooks = (
            []
            if mode not in groups
            else [
                layer.mlp.down_proj.register_forward_pre_hook(mute(index))
                for layer, index in zip(layers, groups[mode], strict=True)
            ]
        )
        rows = []
        try:
            for batch, kwargs in test:
                logits = model(**kwargs).last_hidden_state[:, -1].float() @ head.T
                for (kind, country, _, gold), scores in zip(
                    batch, logits.tolist(), strict=True
                ):
                    rows.append([kind, country, gold, scores[gold] - scores[1 - gold]])
        finally:
            for hook in hooks:
                hook.remove()
        results[mode] = rows
        print(
            "Causal probe",
            mode,
            {
                kind: (
                    sum(m > 0 for m in vals),
                    len(vals),
                    round(sum(vals) / len(vals), 3),
                )
                for kind in ("recall", "supplied", "swapped", "arithmetic")
                if (vals := [row[-1] for row in rows if row[0] == kind])
            },
            flush=True,
        )
    (out / "causal.json").write_text(json.dumps(results))
    assert results["original"] == results["restored"], (
        "Control changed after hooks were removed"
    )
