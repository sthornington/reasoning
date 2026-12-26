# Can Theta identify which weights are safe to remove?

See [the direct steering experiment](THETA.md) for a measured comparison of Theta, a direct weight gradient, and matched controls on Ministral 8B.

**Use Theta to predict the consequences of an intervention. Test those predictions on the actual network before considering permanent edits.** The most important comparison is recall of a fact from memory versus using that same fact when supplied. A component that also supports copying an unfamiliar name, understanding a relation, writing a search query or explaining an answer has a cost if removed.

The [first 3B experiment](RESULTS.md#can-we-selectively-weaken-recall) found no clear selectivity. After muting candidates picked from activation differences, performance on unseen countries fell within the range of three matched controls. This gives a concrete baseline for judging any proposed improvement from Theta.

## What Theta currently supports

[Weight Space Labs](https://weightspacelabs.ai/theta/) and the [Theta paper](https://arxiv.org/abs/2612.25075) describe an autoencoder trained to reconstruct parameters. It packs 256 weights into a token, represents it with 128 latent dimensions and uses windows of 2,048 tokens. The twofold reduction applies to the latent representation. Decoding restores the original matrix shapes, so the ratio cannot be counted as inference savings. The reference [encoding pipeline](https://github.com/weightspacelabs/theta/blob/e389fc60f3961e72bec04a58a647c07d8971f879/src/theta/pipeline_weight_space.py) also retains the input state dictionary.

The [released results](https://github.com/weightspacelabs/theta#readme) include a small six-layer GPT-2 with a language loss of 4.75. Reconstructing it with Theta-3B raised loss to 6.49, with refinement bringing it to 5.75. That makes unedited reconstruction a necessary control. I found no published demonstration of selective factual ablation in a multi-billion-parameter reasoning model.

### Compatibility measured on this machine

The [layer position code](https://github.com/weightspacelabs/theta/blob/e389fc60f3961e72bec04a58a647c07d8971f879/src/theta/lape.py) looks up the tensor's full name and shape. I verified that the three Theta releases share the same descriptor index digest. [theta_check.py](theta_check.py) compares the [published index](https://huggingface.co/weightspacelabs/theta-200M/tree/f7e7f518f777035b8cb0dedf835603145c3caedf/preprocessing) with the projection names in each model's checkpoint index and its configured shapes.

| Model | Gate, up and down tensors | Exact descriptor matches on disk | After replacing the prefix with the current Transformers wrapper's prefix |
|---|---:|---:|---:|
| Ministral 3B | 78 | 0 | 0 |
| Ministral 8B | 102 | 102 | 0 |
| Ministral 14B | 120 | 0 | 0 |

For 8B, retain the checkpoint naming convention or explicitly supply the corresponding cached descriptor for each runtime key. For missing entries, the release documents generating descriptors with a separate embedding model. Do not silently substitute a differently shaped layer. This was a metadata test. No Theta inference was needed and the table says nothing about its ability to interpret a particular channel.

## What to take from the seven references

| Work | Transferable idea | First use here |
|---|---|---|
| [Theta](https://arxiv.org/abs/2612.25075) | A learned representation of weight windows | Predict measured intervention effects on held-out blocks. Keep the decoder out of the first test. |
| [G.pt](https://arxiv.org/abs/2209.12892) | Generate parameter updates conditioned on a performance target and a starting model | Save pairs of original and recovered blocks, with multiple behavior scores. Revisit learned proposals once there are enough independent training examples. |
| [Permutation Equivariant Neural Functionals](https://arxiv.org/abs/2302.14040) | A hidden channel's position can be arbitrary | Permute the gate and up rows and matching down columns together. Predictions about which channels matter should follow the permutation. |
| [Text-to-LoRA](https://arxiv.org/abs/2506.06105) | A learned generator can produce task-specific adapters | Compare a reversible retrieval adapter with a shared core. Count adapter parameters and storage. Its demonstrations require a trained generator. |
| [Universal Hypernetworks](https://arxiv.org/abs/2604.02215) | Parameter and architecture descriptions can drive generation across architectures | Consider a shared predictor of small recovery updates across widths. Descriptors alone provide no guarantee of preserving a specific parent’s skills. |
| [CrossGMN](https://arxiv.org/abs/2610.01649) | Refine an initialized target using a trained source before distillation | The closest match for the fixed-student experiment. Compare with ridge recovery and response distillation first. The paper's acceleration results concern vision and implicit representations. |
| [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) | Form a specific diagnosis, make a small edit, run the network and reconsider | Record a prediction for each edit and its reversal. The reported Qwen intervention targets looping. Selective forgetting is a different hypothesis. |

## What would demonstrate understanding?

[ROME](https://arxiv.org/abs/2202.05262) motivates tests that trace factual recall. [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) shows that localization alone can fail to select the best place to edit. [Activation-Supported Parameter Decomposition](https://arxiv.org/abs/2609.37731) is especially relevant because it grounds weight components in the activation features they read and write. [A counterfactual study of weight-space programming](https://arxiv.org/abs/2612.07194) cautions that a familiar weight pattern can persist after the behavior changes.

1. **Find candidates.** The [local probe](localize.py) compares 24 capital questions with an unrelated atlas record versus a relevant one, in both answer orders. At the last prompt position, estimate the contribution of each gated channel using squared activation times squared output-column norm. Identify roughly 1% per layer with stronger relative activity under recall. Only the discovery split selects channels.
2. **Predict and intervene.** Muting these channels should preferentially reduce recall on 24 different countries. Supplied and contradictory records should still guide the answer, and arithmetic should survive. Measure correct-minus-wrong choice logits and both answer orders. Compare the reverse preference and three sets matched by layer and contribution decile. Restore half the channels by rank versus at random, then remove all hooks and verify exact recovery. This is a test of a candidate circuit. Reversing a hook alone proves only that the implementation is reversible.
3. **Try to disprove it.** The control record changes relevance and lexical overlap. A positive signal may be a context-selection mechanism. Repeat with unrelated relations, paraphrases, free answers, a neutral record that repeats the entity without giving the answer, and tasks requiring the same name in a search query. Count a country as one underlying example. A failure to meet the prediction rules out this ranking on this probe. It cannot rule out other representations.
4. **Test Theta's incremental value.** Use the 8B descriptor matches. For each channel, associate its gate and up rows with the matching down column, whose elements span many row tokens. Compute held-out causal effects for small groups. Fit the same lightweight predictor to norms and layer ID, activation statistics, Theta features, and their combination. Hold out whole layers and relations. Compare with shuffled descriptors, raw weights at matched dimension, and the permutation test. If Theta adds no out-of-sample predictive value, drop it.
5. **Only then select cuts.** Require a reliable recall-specific effect with little cost to supplied evidence, language, reasoning and search. Try attenuation before deletion. Test a smaller physically sliced model, refit its surviving weights and check the result after reload. The random and ordinary activity cuts in [surgery.py](surgery.py) establish baselines for the cost of undirected compression. Neither is evidence of a factual memory circuit.

A successful transfer into 3B and a causal account of the 14B parent's weights are distinct findings. Report each separately.
