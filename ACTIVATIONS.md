# How to find weights worth protecting

**Our first target is the ability to act on corrected evidence.** A small dense student chose the right product and report on both sides of a revised measurement in 69 of 80 cases with familiar language. Changing the correction wording reduced that to 2 of 80 with the same underlying evidence. This gives us a reproducible failure to study. [See the activation map](reports/activations.md) and [the behavioral controls](reports/inquiry.md).

## A single change with a known consequence

Suppose a store wants the brighter display. The report corrects display A from an earlier reading to 42 in one version and to 62 in the other. Both questions include the same unrelated report.

| Fixed reading of B | A at 42 | A at 62 | What should happen |
|---|---|---|---|
| 52 | Choose B | Choose A | Reverse the decision |
| 32 | Choose A | Choose A | Keep the decision |
| 72 | Choose B | Choose B | Keep the decision |

We also reverse the goal by asking for smaller latency. Each family has six prompts. Each change to A replaces the same single digit in each of its three contexts. We run every change in both directions. Different organizations, report numbers, positions, devices and magnitudes help expose shortcuts. The question contains the evidence so that retrieval cannot account for a difference.

## Navigate from behavior to weight columns

1. **Locate candidate blocks.** Run the same six prompts together. At one site, replace the recipient's activation with its counterpart's activation at matching positions. Resume the unmodified computation from there. Repeat independently for 26 attention output projections and 26 feed-forward outputs. Retain the original weights throughout.
2. **Subtract a matched control.** Measure how far the A versus B logit margin moves in the direction of the donor's answer for the changing decision. Keep the same measurement axis when B is below or above both readings. Subtract the average shift in those two controls. A linear response to the changed digit alone cancels. A positive difference indicates sensitivity to the comparison context. Several mechanisms could produce it.
3. **Lock and replicate.** On 12 discovery families, select the largest signed difference in each type of block and the smallest absolute difference overall. On 24 new families, test the selected sites using familiar and changed wording. For the overall leader, restrict the swap to the changed digit, intervening positions or the last prompt token. Swapping only positions before the changed digit must do nothing in a causal model. Check exact restoration after removing the hooks.
4. **Narrow to heads.** At the strongest attention block, repeat the intervention on the input to the output projection, one head at a time. This isolates each head's contribution before mixing. Choose the largest signed effect, the smallest remaining absolute effect and a seeded control among the four remaining heads closest in weight norm. Verify all three on the replication cases.
5. **Test the weights separately.** A head occupies 128 input columns of a 3,072-row attention output projection. In memory only, zero each of the three heads separately, then try a gain of 1.25 on the leader and the norm control separately. Compare against unedited inference. Restore the original columns and check the full parameter fingerprint after every arm. Never use a donor prompt when testing a weight change.
6. **Check consequences.** On 48 further families, require both freely generated decisions and both report numbers to be correct. Compare familiar wording, changed wording and a third wording held out of selection. Check 96 earlier reasoning problems and 40 archive decisions as guards. Count cases lost and gained individually. A brittle gain, an effect shared equally by controls or an irreversible change fails the screen.

## Interpret the evidence

The first driver is the 3.22B student after verified search-action training. Its model fingerprint and prompt digests identify the run. The initial question concerns a local comparison skill. A high score for one site does not identify a general reasoning core. An apparently quiet block can carry useful information in a different context or work in parallel with another block. A layer may be important to the output even when intervening on that layer is a poor way to change the behavior.

Report uncertainty by resampling whole families, keeping all six related prompts together. The displayed 95% intervals use 1,000 bootstrap samples with a fixed seed. The discovery winner has selection bias. Treat replication as evidence for a direction only when its interval excludes zero in that direction. The wording checks share examples. They do not count as independent replications. A diagnostic zeroing experiment saves no bytes.

We will prioritize preserving effects that recur on new families and testing transfer to logic, arithmetic, tool routing and unfamiliar languages for the same instruction. A candidate for actual removal must pass multiple capability checks against the strong teacher after reconstruction, export and reload. A small average change in distribution already proved inadequate on the [depth tests](reports/inquiry.md).

## Reproduce the map

Run the following after the verified-actions student has been saved by `./run-inquiry`. Results and activations stay on this machine. The scripts retain per-family changes and a model fingerprint locally. The site publishes aggregates.

```bash
./torch-run activation_map.py
./torch-run activation_surgery.py
python3 inquiry_report.py
python3 publish.py
```

All indices start at zero. The three random seeds are 824271, 212951 and 541079. Full intervention rows are local to `.local/results/inquiry/activation`. Preserve a completed directory separately before rerunning with a different protocol.

## Methods behind the design

We draw on [activation patching and metric choice](https://arxiv.org/abs/2309.16042) and [causal tracing and localized editing](https://arxiv.org/abs/2202.05262). [Does Localization Inform Editing?](https://arxiv.org/abs/2301.04213) motivates the independent weight test. For a much larger teacher, [AtP*](https://arxiv.org/abs/2403.00745) offers an approximate way to screen candidates before exact interventions. The first map uses actual swaps at every tested site.

## Can reorganizing the weights make an edit more precise?

An invertible change of coordinates preserves linear separability. A classifier can undo the transformation before applying the same linear rule. The useful possibility is **concentration**. A distinction spread across 128 dimensions could line up with a single coordinate, making a selective edit easier to test.

We compare the strongest original coordinate, a seeded random orientation and a learned orientation. For the selected head, we record its input to the output projection. At each position from the changed digit to the response, we compute the difference between the high and low corrected values. We subtract the mean of the same differences when the comparison reading is above or below both values. The leading eigenvector of the resulting uncentered second moment defines the learned axis. We fit it only on the 12 discovery families. The 24 replication families test the share of signal energy captured by one coordinate and its effect when removed.

A reflection places the chosen axis first. We fold the transform into one value projection and the inverse into all four output slices sharing that value head. This use of [grouped-query attention](https://arxiv.org/abs/2305.13245) preserves the function in exact arithmetic. It follows the general rotation principle in [QuaRot](https://arxiv.org/abs/2404.00456). We leave queries, keys and nonlinear activations in place. We test unedited logits again after each rotation because BF16 rounding may alter the outputs. Then we zero just one column of the selected head, compare with its own rotated baseline and undo both changes.

A second check holds the receiving prompt constant. We apply the activation difference measured under a different comparison condition and test how well it substitutes for the original difference. Similar effects would be consistent with the model carrying a numerical signal that acquires meaning downstream. This is exploratory. Transplanted differences can produce states outside the normal distribution.

Both follow-ups run after the single-head interventions in `activation_surgery.py`. To replay the same selected sites after training on varied phrasing, use `./torch-run activation_compare.py iq_varied_1917`. All follow-ups reuse development data. Treat a reproducible effect as a candidate for fresh confirmation.

## Do individual heads tell the whole story?

After inspecting the single-head discovery map, we take the strongest remaining head outside the three selected heads. We swap it alone, together with the leading head, and compare with the leader combined with its norm control. For each family, subtract the sum of the two individual effects from the joint effect. The same downstream nonlinearity can affect several heads, so this check can find non-additive behavior without proving a direct connection between heads. These results guide the next independent test.

## Recover a lost skill at fixed size

The first reduction from 3.22B to 2.45B parameters lost two-step subtraction even when its route score stayed level. [The compression report](reports/width.md) follows the interventions and the exported models. These are diagnostic trials on local dense students. The 120B model supplies a separate direct-answer reference.

Each subtraction family changes one amount. The balance should change after that transaction and stay fixed before it. At the common answer prefix we measure the logit difference between the two possible tens digits. We take the difference between the two transaction amounts, then subtract the corresponding change on the earlier balance. The intervention score is the change in that statistic when an original feed-forward block processes the narrowed model’s hidden state.

1. Scan all 26 blocks one at a time on 32 families. Freeze the six largest and six smallest effects and a random set. Test each set together on 48 more families. Check that removing the hooks restores the measured logit differences. Reuse the frozen sites on the other training seed.
2. Fit corrections on 128 separate families. At each selected block, predict the missing part of the original output from the surviving gated channels. Compare a difference of differences with one ordinary observation per family, balancing which observation is chosen. Shuffle the target differences as a negative control. Add the fitted coefficients to the existing output matrices and verify rollback after each export.
3. Independently test whether retaining the original six blocks is worth removing more channels from the other twenty. Hold total parameters exactly fixed and reuse the original context ranking and reconstruction. Include the last six blocks as a depth control. All variants use the same three positions for rounding the channel counts.
4. Load each export independently and generate complete answers on hiking questions. Require all four answers per family, separately for changes of ten and one. Report losses on older reasoning, route and tool decisions. Compare the 120B model under the same direct answer limit. Use the longer tests for evidence about deliberation.

The initial seed is 1917 and the repeat is 7093. The local dispatcher runs these steps when their model and calibration prerequisites exist. To inspect the commands without running duplicate GPU jobs, use the following in the project directory.

```bash
python3 - <<'PY'
from campaign import plan
for job in plan():
    if job.key.startswith(("sub-", "build-protect_")):
        print(*job.command)
PY
```

The unequal-width checkpoints store each layer size in `config.json`. Use `ask_core.py` for those exports. Its local loader creates the matching dense projections from the saved configuration. Keep the tokenizer and model together. A standard uniform-width loader will expect different tensor shapes.

A follow-up exchanges the six selected feed-forward modules between the uniform cut and the model that protected those six. The two temporary models isolate the cost of reducing channels elsewhere. We run free answers again and compare both source fingerprints after restoring the original modules. A separate check repeats the 48-family activation measurement on each permanent export and compares the observed signal with the lost problems actually recovered. The first training run motivated this follow-up. The same locations and tests carry over to the second seed.

The equal-size follow-up rebuilds the larger swap configuration independently from the original calibration. It compares four exports with exactly 152,512 gated channels across 26 blocks. Three keep six entire blocks and use 5,120 channels in the other twenty. The fourth uses eighteen blocks of 5,856 and eight of 5,888 to distribute capacity as evenly as possible in multiples of 32. We compare individual answers against the temporary swap to test the rebuild. Further checks measure stable routes, hard reasoning pairs and grounded archive decisions, including losses relative to the direct 120B teacher and the one-pass parent separately.

### What the first training run established

Under the 12-token cap the 120B model passed all 192 hiking families. The 3.22B parent passed 166. Keeping the selected six blocks at full width in a 2.63B model passed 117, compared with 53 when distributing the same number of channels nearly evenly. The selected model also lost 11 grounded archive decisions and gained six relative to that control. Keeping the last six blocks passed 109 hiking families. The paired interval for the selected model’s advantage over this simpler rule includes zero.

This is evidence that capacity allocation affects this task. We have yet to establish an advantage for the causal scan over layer depth or to preserve the teacher’s performance. At 2.45B, preserving the same six blocks required cutting the other twenty more deeply. Neither version of those six blocks got a complete hiking family right under that constraint. The locations matter in combination with the rest of the network.

## Does teacher confidence help the student decide when to search?

[Learning when to search](reports/policy.md) tests the 120B teacher and the physically smaller exports. Use a directory decision with four first actions, choose A, choose B, fetch or abstain. One contrast changes the number of available calls from zero to one. Fetching should replace abstention when the attached report covers the wrong condition. The number of calls should have no effect when a matching report is already present. The second contrast changes one digit in a measurement. It should alter the preferred option only under the requested condition.

All four runs on the selected 2.63B model share the complete, programmatically checked responses and the same initial weights, optimizer, batch order and random seed. Add one quarter of a four-action divergence loss at temperature two, scaled by the square of temperature, to the full sequence loss. The target distribution is the teacher’s conditional action distribution, a permutation of those distributions within each correct action, a point mass on the teacher’s choice or a point mass on the correct action. The comparison with the permutation isolates the value of matching the teacher’s confidence to the individual prompt. It preserves class-level information.

The scan compares the probability-trained model with the shuffled control. For each of 26 blocks, temporarily replace its query and value outputs with what the control weights produce on those same inputs. Measure the reduction in the difference between the two call-count effects on the fetch-versus-abstain logit margin. Freeze the six largest reductions from twelve projects. On 24 different projects test joint substitution, and transfer the corresponding six weight updates in the other direction. Compare with random, largest-norm and weakest sets. The first seed fixes all sets for the second seed. Verify exact rollback, export each transfer, reload independently, and test free actions, citations, old reasoning, routing and archive decisions.

The directory is simulated offline. Every model sees the same possible responses to an exact request. Both success after retrieval and abstention after an empty result require the model to issue the right query. Also report what happens if the evidence is simply supplied. A separate extended test compares direct responses with a 768-token deliberation budget on the same stratified sample. The comparison was chosen after observing failures in the teacher’s direct mode.

### Separate the size of an edit from its direction

After observing smaller changes and fewer lost earlier successes with probability training, measure the two merged query and value updates relative to their shared starting point. Check that returning those projections to their original values restores the same full model fingerprint. Scale each update to the other’s Euclidean length and test the sum of both unit vectors at the probability update’s length. Choose the scale using only weight distances after BF16 rounding. Record actual length, residual error and both cosines. Rounding can alter the direction, so this comparison only approximates control of length. Recheck the parent fingerprints after export. Reload each edit independently. Count individual losses on old tasks even when new successes offset them.

To isolate prompt sensitivity, cross two request phrasings, two header layouts and two option orders on the same 32 projects. A project is stable only when all four responses are correct in every rendering. Treat these reused diagnostics as development evidence. Test transfer separately on the existing two-source MCP task, verify the same source records, and distinguish independent research from supplied evidence and a controller that chooses tools.

### Test whether one channel brings information the others cannot reproduce

At a width of 5,120, start from the 3.22B parent, which saw none of the hiking evaluation families in this fit. In every feed-forward block retain the 3,840 channels with the largest mean square activation times squared output weight norm. Rank the rest by how much the best linear output reconstruction improves when each candidate joins this fixed set. For another export, permute those scores before choosing. Compare with continuing down the original energy ranking and with the existing context ranking. Use the same ridge reconstruction and count real parameters in every case.

For the calibration Gram matrix G, add 3% of each diagonal entry, with a floor at 1% of the mean diagonal before scaling and a small additive constant. Let S be the Schur complement of the fixed channels in this regularized matrix. W contains the original output columns for the remaining candidates. The individual decrease in regularized squared error for candidate i is the squared length of column i of WS divided by S[i,i]. Check these predictions against independent least-squares fits with duplicated and silent channels. Choosing 1,280 channels jointly from this ranking is a heuristic because they can predict one another. The reconstruction uses the existing ridge fit on that final set, including its original local floor for almost silent channels.

Test each reloaded model on complete four-answer families, earlier reasoning, grounded decisions and routing. Count teacher and parent losses. A reduction in layer reconstruction error alone does not establish a causal reasoning mechanism. Use the same rule on the second seed without retuning.

### Transfer differences between two equal-width exports

Use two additional disjoint shop panels. On 32 families measure the change in the tens-digit contrast when replacing the output of one Energy feed-forward module with that of the corresponding Conditional module applied to the same input. Select the largest six effects. On 48 other families compare them jointly with the final six, a seeded random six and the other twenty. Retain the first seed’s choices. Perform both directions of the physical weight exchange. Check that a full exchange reproduces the opposite model, that each forward exchange reproduces the activation intervention on the measured margins exactly, and that both sources return to their original fingerprints. Save the models only in local storage.

Remove all hooks before independent generation. Check parameter count, file size, model identity and the previous hiking, reasoning, archive and routing outcomes. If a large effect on the tens digit does not improve full arithmetic answers, it is a failed predictor of that behavior. A stronger causal contrast cannot compensate for losing another capability.

### Check whether the student uses the right quantities

The equal-width transfer revealed a limitation of ranking by the tens digit. Transferring six selected blocks produced a larger mean change on the internal digit contrast than transferring the entire donor. The reloaded model passed 13 of 192 hiking families. The full donor passed 77. Of 384 questions requiring two subtractions, 125 answers from the six-block transfer matched the result of performing only one. The full donor gave 15 such answers.

The [quantity selection study](reports/operands.md) changes the instruction and one number independently. Each family contains three instructions that select the first amount, the second or both. Change one amount by one or ten and ask all three questions again. Only two answers should change. Disallow repeated triples of numbers, including reordered amounts, across splits and the earlier subtraction panels. Generate answers as two digits, but let each model respond freely in evaluation. Score the individual pairs, all six questions jointly and losses against the 120B teacher.

Use the 2.45B Conditional export as the recipient. On 16 discovery families replace one feed-forward output at a time with the 3.22B parent output on that input. Score each question by the sum of both correct digit log probabilities after a fixed space. Rank blocks by the increase in the worst score in each family averaged over the families. Freeze the first seed’s choices. On 32 other families substitute selected, lowest, random and final blocks in groups of six. Require agreement with the corresponding temporary weight exchanges and verify rollback. These substitutions use the 3.22B parent only as a diagnostic.

Train a separate rank-eight change to each of the six selected output projections. Merge into the same 2.45B footprint. Every condition gets identical supervised answers, settings and example order. On 384 training prompts obtain ten digit probabilities from the 120B teacher for each position. Supply the correct tens digit when scoring the units position. Use the teacher signal, a permutation within each correct digit and position, or exact targets. Fit the same teacher signal at the final six and at the random six. Compare independent generations on 96 new families with the teacher and both starting models. The system prompt, output cap and access to information are the same. Recheck every export against earlier arithmetic, reasoning, archive and routing successes. Keep per-example data private.

### Measure interactions and prompt sensitivity

Compare Energy, the six-block transfer, its complement and Conditional on exactly the same items. Measure the change caused by adding the six blocks on each background. Their difference estimates the interaction in score units. Resample archive and arithmetic families as intact units. Examine individual two-step questions as well as family passes. The family metric combines multiple binary decisions, which can produce a statistical interaction even for additive effects on underlying scores.

The teacher missed all complete shopping families under the short answer cap. To investigate this failure, vary exclusion phrasing, price order and placement of the purchase statement independently on a balanced subset of 16 families. Every cell uses the same values and answers. The wording switch removes a mention of the excluded item, so attributing its entire effect to negation would be premature. Separately compare reasoning mode at 768 tokens against the 12-token direct results on eight families per setting, including the questions that require both purchases. These controls were chosen after inspecting the aggregate results. The next independent evaluation must use new families.

To test position bias separately, keep a requested city fixed while reversing which city is listed first. Independently swap the amounts assigned to the two names. Repeat for both requests and both versions of the original numbers on 16 stratified museum families. A model that always follows the first amount will pass only half of the single-city questions but none of the paired name checks. The two amounts are distinct, so a model cannot pass both the name and first-position check for the same order reversal. These are additional development measurements.

### Trace selection and arithmetic through attention

The [attention study](reports/binding.md) varies the named target, order, irrelevant name and calculation independently. Hold the numerical family together. Reject a same-length name contrast unless it changes exactly one token. Derive the sensitivity of each correct answer’s log probability to a scalar gain immediately before the attention output projection. Estimate both digits with the correct prefix and score generated answers independently. Select the 24 largest signed improvements for second-position subtraction after charging predicted losses in the other three roles. Compare the 25% changes with shifted heads in the same layer and with reversed signs. Freeze this selection across model seeds. Apply the changes simultaneously, remeasure on 24 new families and require exact rollback.

After the first large hiking regression, add a test of interference. Build a matrix J from the row-normalized gradients on the first 64 inventory training families. For the selected gain change d, compute d − Jᵀ(JJᵀ + 0.01 I)⁻¹Jd and restore its original length. Repeat with one fixed permutation of head indices within each layer. Fit separately for each seed. Compare half and full steps. Measure actual changes on the other 64 inventory families. These examples check the projection and are separate from the hiking evaluation. The repeated hiking and ticket tests are now development measures. Reserve new wording and values for independent confirmation.

For compression, group the four query heads that share each key and value. Rank groups within layers by the root mean square of the summed gain derivatives across discovery prompts. Test removing two of eight groups per layer, with and without reconstructing the original output by regularized regression on retained head outputs. Use random and energy-ranked refitted controls at the same size. Check the exact dimensions, parameter count, restored source and independent reload before evaluating any export. Record the bytes, runtime memory and timing separately. A good score on the mapped task does not license a cut that loses earlier reasoning or tool successes.

### Confirm whether one edit can select and combine quantities

Freeze the full-step, half-step, arithmetic projection, half projection and permuted projection recipes before evaluating ferry bookings. The first ticket and hiking comparisons informed this follow-up. The booking panel holds out the names, context and number triples. Each of 48 families has two orders, two versions of the amounts and three approval conditions. One amount changes by one or ten. Require all eight single-team outcomes, all four two-team outcomes and the conjunction separately. Report losses relative to the teacher and the source, including when the total is unchanged. Retain the same twelve-token direct protocol. Treat later edits designed after seeing these results as exploratory on this panel.

### Separate changes in precision from changes in runtime

Measure actual GGUF exports of the 2.45B source and its arithmetic projection at seed 1917. First compare BF16 GGUF with the corresponding PyTorch model. Then compare Q4_K_M and Q6_K with their own BF16 GGUF. For each precision compare the edit with the unedited source. Keep the same single-token routing limit, answer budgets, local archive and frozen problems. Check the named parameter fingerprint before conversion, the prompt template at server startup and the file checksum before accepting a result.

The queue runs each comparison under the same device lock as the other experiments. The launcher uses the local llama.cpp build described in the [reproduction instructions](README.md). Timing includes local server requests, tokenization and the effects of prompt caching. Report logged CUDA model, key and value cache, and compute buffers together. They do not cover all runtime allocations. Leave Mac performance unestimated until tested on the target hardware.

After observing a strong effect of the teacher’s answer budget, run the same matched comparison on the unedited student, the arithmetic projection, the original gain and its half step. Require a new 12-token evaluation for each attention edit before switching it to reasoning mode. Use the same subset and 768-token cap for all participants and count any unfinished responses. Report these in the [wording and budget study](reports/operands.md). Changes in instruction template and reasoning mode prevent attributing the whole difference to the token limit.

### Fit an edit to changes in the requested operation

For each of 128 number triples from the earlier store training set, evaluate all three choices of operation. Compare the correct answer against each of the other two answers at the first differing digit. If the tens digits coincide, both models receive the common first digit. Use the stored 120B log probabilities at those prefixes. Each pair of instructions gives two directed margins. In the correct-minus-alternative convention the average measures instruction following and the half difference measures preference for one number independent of the instruction.

Measure the Jacobian of each margin with respect to all 832 head gains. Fit a regularized linear change toward the positive part of the teacher minus student margin. Use squared error on the average plus one quarter of the squared error on the half difference. Penalize changes to mean correct token log probabilities on 128 inventory questions, 96 routes and 96 archive prompts from training data. Normalize each preservation row, make each resulting Gram matrix contribute four times the average diagonal of the task matrix and use ridge damping of 0.1 times that original diagonal mean. Scale each proposed change to the length of the initial 24-head edit. This leaves parameter count unchanged.

Check four controls. Use a fixed margin of six, rotate teacher scores between triples while preserving the six comparison roles, give the average and half difference equal weight, or omit preservation. Replicate on 64 triples in 32 different families and require exact restoration after each activation intervention. Recompute both the digit contrasts and the original replication scores on the physical export and after reload. Keep restricted choice results separate from free responses. Compare the source, arithmetic projection and teacher contrast edit with the 120B teacher on frozen MCP tasks. Record the first action class in new evaluations without changing the accepted syntax, tools or budget.

The original training wording left little headroom, with 125 of 128 triples already passing the restricted choice test. To test whether training on more difficult examples improves transfer, use the same number triples and instruction labels in four settings. Balance the order of the requests and whether the instruction precedes them. Keep each family together and use each numerical case once per arm. Apply the original teacher’s margin, the fixed margin and the shuffled margin under the same preservation penalties. The teacher scores pertain to the original wording only. These comparisons test whether the supervision transfers across equivalent arithmetic settings.

### Test the decision to retrieve evidence

The source answered early on all 24 public questions. Repeat the matched MCP task with five pairs of tool commands. Only the two tool words change in both the instructions and the strict parser. Preserve the source snapshot, read-only tools, argument syntax, answer format, two-call budget and supplied evidence control. Test the original words, an alternative two-token pair, a single-token word pair and a pair of letters in both orders. This varies lexical cues as well as length. The 120 trials reuse 24 questions.

For training, keep all example content offline. On 48 fictional gauges vary the direction of a comparison and present no data, only the directory record, or both records with either of two measurements. Record the raw teacher response and the relative first-token scores for the four actions at each state. The lookup commands span more than one token. A preference for the first token alone cannot count as a correct request. Test on 48 fictional stations with disjoint names, dates and language. Require exact arguments and citations. These states diagnose the parts of a decision separately. Use the live MCP comparison for independent multi-step behavior. The command vocabulary is now shared with training, and the public sample has been inspected. A new protocol will be needed to establish generalization.

Measure how the preference for each lookup over a final answer changes when the lookup is needed. Subtract the average preference in the other two states. Average over measurements and both directions of comparison within each case before combining cases. Differentiate the mean of the two contrasts with respect to each of 832 head gains. In each layer take the four heads with largest absolute mean sensitivity, then take the eight layers with the highest sum over those heads. Fix the first student's sites and directions for replication on the second. Intervene with 20% changes, reversed signs and two controls on the same layers. Confirm exact rollback on the independent device panel. Inspect both contrasts individually so that a gain on one cannot hide a loss on the other.

Make one physical gain edit and five rank-eight edits confined to the same number of output projection columns. Match training order, optimizer and number of parameters. Compare correct action supervision with and without teacher scores, teacher scores rotated within each correct action, and two other head selections with the same teacher scores. Require unchanged stored size and exact source restoration. Recompute the device contrasts after reloading. Check unassisted decisions, grounding and route losses as well as complete requests and public MCP performance. Reserve direct comparison with a teacher for tasks it can solve.

The teacher's initial action was unreliable on the gauge training set. Rerun the same 384 training cases in a single teacher session. Cross an explicit instruction to look up the measurement with labels identifying records as tool outputs. Do not change facts, names, comparison direction, gold action, budget, order or student input. Compare the repeated original with the version containing both cues as supervision on identical student inputs. Also repeat the correct-action-only fit at random and weak heads to test whether the mapped sites matter when the teacher gives bad guidance. These follow-ups were added after the first comparison. Treat scores on the existing test set as exploratory.

After the first four teacher runs, record labels improved first-token selection more than the explicit query alone. Fit both single changes as follow-ups to the repeated and combined teacher comparisons. Keep all four student runs matched, including the examples' original text and order. Compare all eight correct actions per family with paired resampling. Report teacher successes retained in independent and supplied MCP tasks separately. For the first correct-action edit run the same five command vocabularies as the teacher and source. Include the teacher’s repeat on the original command pair as a check of run-to-run variation.

### Separate the argument from the command

Use 32 training, 24 replication and 40 test groups of two fictional registry members. The two models encode each name with a single token after the command. Give either one name, a pair in both orders with the requested position reversed, or the registration records one at a time. Hold evidence fixed and compare full generation with a continuation after FACT. Each response must end correctly, including under the prefix control. Report wrong choices separately from extra fields. The latter remain invalid.

Let the name margin be the first name’s logit minus the other name’s logit after the command. For each order take half the difference of the margins for requests for the first and second member. Subtract the result under the reversed ordering and divide by two. This cancels an additive preference for a particular name or position. Compute the same signed half difference on the two single-name prompts as a copying control. Verify all four paired prompts are identical in length with precisely one token changing for the instruction.

Use the mapped correct-action student as the starting point. Differentiate the contrasts with respect to all head gains. Select four heads in each of eight layers by absolute mean sensitivity to the choice contrast. Fix the first seed’s locations for the second seed. Fit a ridge regression toward the 120B teacher’s per-group margins. Penalize changes to the copying contrast. Give the copying Gram matrix four times the average diagonal of the task matrix and damp the system with 10% of that original average diagonal. Rescale every solution to length 0.5. Controls replace the teacher targets with their average, rotate them by one group or use random or weakly sensitive heads at the same layers. Also reverse the main intervention. Check exact rollback, fold the forward interventions into output projection columns and require identical measurements on the saved and reloaded models. Score free behavior separately from conditional name preferences, audit lost development successes and repeat the independent tool test.

### Separate a correct argument from the decision to end a command

The mapped student began all 80 single-name test requests correctly and appended extra fields to 43. On the 160 two-name requests, 128 began correctly and five of those contained extra fields. These observations motivated a separate test with 48 new registry names. A wrong command or additional field still fails. The early test set is now exploratory.

Require just a name under one format and a name plus threshold under the other. Switch a single token to select the format and then swap the definitions. Add an unmodified registration request and a supplied-record decision which requires a measurement after a member number. Use one member per group from the 32 training and 24 replication pairs. For each response, provide the correct partial command up to the point where the number might follow. Contrast the end token against a space. Check that these really are the next tokens for stopping and continuing in the pinned tokenizer.

Select 32 heads based on the signed change to the two instructed conditions and the plain request. Fit the head gains by ridge regression. Target a one-unit increase in the end margin when no number belongs in the command and a one-unit decrease when one does. Encourage ending on the plain request and protect the margin for citing the measurement. Use the same damping and gain budget as the name experiment. Compare with always favoring an end token for both instructed formats and with random heads on the selected layers. Include a reversed activation control. Repeat with fixed sites on the second student. Require exact rollback and independent weight measurements. Compare complete free responses, including those needing a number, and rerun the independent MCP benchmark.

For the separate long-budget test, count choice and report citation separately while retaining exact commands as the primary score. Check both members of each pair with a reversed winner. Treat cutoffs as failures on every behavioral measure. A measurement in place of a report number is a failed citation even when the chosen option wins.

## Report applicability and deliberating teacher transfer

Use a full grid of requested period, report period, winning option and remaining call. Each switch changes one token in the local student. For each project and budget, subtract mean log odds of choosing a winner on mismatched reports from the same quantity on matching ones. Average over the winner reversal. An additive preference for a single period cancels out. Test the signed effects of 32 attention heads across eight layers at a 20% gain change. Use 12 discovery projects and 16 separate replication projects. Compare random sites from the same layers, the least sensitive sites and reversed signs. Undo the hooks between arms and verify exact recovery. Lock the sites for seed 7093.

A first set of dense edits rescales output columns on the mapped or random heads. A separate experiment distills final first-action choices from the 120B teacher. Hold the 256 training prompts fixed, use only those with a completed and recognized action in both teacher modes, keep incorrect actions and record the coverage. Direct and deliberating labels come from generation with caps of 16 and 768 tokens. Only the final action enters the training targets. Compare teacher modes, deliberating targets at random heads and independently computed answer keys. The action loss includes a penalty for changing the student's relative preferences within each action pair. Merge rank-eight updates and verify both rollback and the reloaded contrast. Test prompts never supply training targets.

The [condition results](reports/policy.md#does-this-report-apply) count every exact command and require all 16 variations for complete projects. Always report gains and losses against the same underlying student. Recheck the original tool states and continuation tests, older reasoning exercises, hiking, archive decisions, routing, and independent MCP tasks. The 24-project test uses unfamiliar time periods and two new layouts. Any edits designed in response to these outcomes need further independent evaluation.

### Transferring lookup behavior across widths

The 5% gain follow-up and the lookup transfer were selected after inspecting the first 24-project results. Treat those cases as development data. For the transfer, verify all 26 attention output matrices of the 2.45B lookup donor’s unedited parent against the 2.63B recipient. Verify the original files and check the support of the difference column by column. Add just the learned difference at 32 selected heads, with or without the 20% applicability edit. Where sites overlap, add the original difference after scaling the recipient. Repeat with a donor trained at random heads in the same layers. No new optimizer step is used.

Keep the [independent tool test](reports/policy.md#transfer-to-public-research-tools) distinct from the supplied-record control and the staged procedure. Recheck command length on the [stopping tasks](reports/binding.md#can-the-model-stop-only-when-required). Compare a separate set of [unaided reasoning tasks](reports/cognition.md#does-the-edit-preserve-unaided-thinking) under equal 24-token direct and 768-token deliberating limits. Score paired changes separately for each task family, with 24 interactive games using a fixed mapping within each game. Only the model’s own actions determine the observations it receives.

## Compressing a transferred lookup policy

Keep the transplanted attention calculation fixed. The compressed candidates use uniform feed-forward blocks at width 5,120 or 3,072 selected on the parent’s activation covariance. For each layer, keep the highest-energy channels for three quarters of the budget. Rank the rest by the individual reduction in regularized reconstruction error given the retained channels. Compare with shuffled conditional scores at width 3,072. Also hold the body fixed and exchange the lookup-trained output columns for either the unedited reader or the same update trained at random heads.

Stream the selected BF16 tensors from the original files into a new checkpoint. Check the SHA-256 fingerprint of each input, require matching embeddings, key projections and normalization parameters, and verify each written checkpoint separately. Reload and replay signed 20% head interventions using the frozen selection, random controls and reverse direction for report applicability and for catalog versus month requests. Undo every intervention and verify the original responses and weights before measuring free generations.

[Physical size and retention](reports/policy.md#how-much-of-the-transferred-behavior-survives-a-smaller-file) compare to the corresponding wide checkpoint on 384 report prompts. The lookup score uses a separate direct teacher on 48 eight-action families. For deployment, compare GGUF BF16 to Q6_K and Q4_K_M on the same GB10, including ordinary syntax and prose, the actual MCP calls and a reading control. Include the teacher’s losses under each prompt. The matched deliberation study allows 768 tokens per action with the same tools and three-action limit. Its longer cap also changes the model’s thinking mode, so the comparison measures the combined change.

## Locating damage to evidence handling at fixed file size

The wide reader with transplanted attention and its uniform 5,120-channel counterpart differ only in their feed-forward blocks. At the smaller model, evaluate each counterpart block on the current hidden state. Differentiate the log probability of the correct first action among four legal choices with respect to the fraction of each output difference added back. Give the last prompt token and preceding tokens separate gates. Use the mean signed sum across 12 discovery projects to select four of the 20 layers with identical widths. Compare against four disjoint low-magnitude layers and four random layers from the remainder. Repeat for one out of six layers that require a wider block. Freeze all choices from seed 1917 for 7093.

For replication, use 24 different projects with eight states each. Test every layer separately and all six predefined sets, including the reverse swaps. Exchange the actual modules so later layers see the changed state. Require all 26 replacements together to exactly recover the wide model, check unmixed scores after each group and verify parameter fingerprints. Interpret discovery gradients as local predictions. Individual replication effects are descriptive and cannot be used to pick a new winner on this panel.

Write three independent dense checkpoints at the same byte count by restoring the four mapped, weak or random equal-width blocks. Verify the prefix, input fingerprints, restored gate, up and down projections and output fingerprint. Assess exact commands, complete projects, tool trajectories, evidence reversals and unaided reasoning separately. No extra weights or second model are available to a candidate at inference.

## Distill the teacher after physical compression

Use the 2.45B and 1.96B exports with transplanted lookup attention as fixed starting points. Reuse the head locations from the 2.63B applicability map. The compressed models have their own signed activation checks at those sites, independent of the subsequent fitting step. The high-saturation four-action block scan does not select the teacher update.

Apply the same two-epoch, rank-eight procedure used for the wider reader. Compare teacher decisions with 768 and 16 tokens, the deliberating teacher at layer-matched random sites, and answer keys at the mapped sites. Fit only on the intersection of recognized actions from both teacher modes. Preserve the teacher’s errors and log coverage. Only the first action is transferred. Hold the starting weights fixed across arms and require the student’s parameter count and file bytes to stay unchanged. Recheck the merged activation contrast from a separately loaded file and verify rollback in the original model.

For the 384 test commands, isolate the examples solved by the deliberating teacher that it missed in direct mode. Count gains and losses on those examples relative to the original compressed model. Report the full teacher gap including lost projects, unsupported choices and unfinished commands. Measure transfer to eight combinations of wording and order with fixed measurements, real research tool interactions, and independent reasoning tests. Neither coverage of the teacher’s gains nor an improved average can offset regressions elsewhere.

## Mapping a decision across changes in report order

The first block screen was almost saturated on familiar wording. The maximum absolute slope was below one part in a hundred million, and the apparent replication improvement was concentrated in a single project. A separate 384-prompt grid produced 23 unsupported answers at 2.45B, all in the question-first subset. That subset also used different projects and wording. Use new matched examples before inferring a cause.

Generate 12 discovery, 24 replication and 24 final test projects. Each has 32 states. Independently vary which condition is required, which condition is reported, the winner, the remaining call and the position of the report. The order switch moves intact lines. The other four changes each alter one token. The final test also changes the vocabulary, phrasing and numerical option order.

Measure the log odds of answering over searching or abstaining. For each order and budget, subtract the mean on mismatches from the mean on matches. Average across winner reversals and both condition values. Keep the underlying shifts for both states so a preference for always withholding can be detected.

Keep the six wider blocks compressed. In the other 20 blocks interpolate the current and alternative feed-forward outputs on the same hidden state. Run the full network at four equally spaced midpoints. Backpropagate through both branches, measuring separate derivatives at the last prompt position and earlier positions. Estimate the contribution of each block by averaging the derivatives. Compare their sum with the observed result of switching all 20 together. Report the mean absolute error over project, order and budget combinations. Large approximation errors warrant caution even when aggregate signs agree.

Rank blocks by their minimum signed contribution across the four order and budget combinations. Keep the top four, the four remaining with smallest maximum absolute effects and four disjoint random controls. Freeze the first seed’s assignments. Compare actual forward and reverse swaps on new projects, including the initial four-action selection and all eligible sites. Check behavioral rollback and source fingerprints. Write independent equal-byte exports of each new group, verify exact replay after reload and test freely generated commands against the original student and direct 120B teacher. Keep the final order test out of training, selection and action prompts sent to any search tool.

## Can the teacher supply a name without controlling the lookup?

The direct teacher completed all 160 two-name requests when the verb was supplied and only one without it. Of the other 159 requests, 132 began with a premature decision and 27 requested the second tool. Its conditional preference favored the right name in every one of the 128 independent training comparisons. The two skills are scored separately.

Fit the teacher’s conditional name preference, its mean and a rotation across groups with the existing equal-norm procedure. Use the exact same edits twice, once on their original source and once on a verified copy of the conditional stopping edit. The latter composition applies the second gain to the stored weight columns, including any columns shared by both changes. Record the number of shared heads and the distance between the teacher and control updates. Require an unchanged byte count and parameter count, replay both independent contrast panels after reloading the composition, and verify the original stopping checkpoint after rollback.

Compare each composition with both single edits. Count complete requests and lost groups, changed name choices, switching to the next tool, premature stopping and independent reasoning performance. The earlier comparison motivated these edits, so performance on that panel is development evidence.

## Can the student infer a button it never tested?

The 120B teacher finished two valid tests in each of 24 interactive games in each mode. It won 24 games with deliberation and none directly. We did not retain the final strings, so those failures alone cannot separate a formatting problem from a reasoning failure.

In `switch_study.py`, supply the results of two tests. One button always lit the same lamp. Change the lamp lit by the second tested button and independently change the requested lamp. One digit changes in each comparison. The two possible answers are the second tested button and the untested button. Ask about the fixed lamp under both observations as a control. All six answers must be correct. Each of training, replication and final evaluation has 24 distinct button sets. The final test changes the instructions. None of the layouts from interactive play supplies training labels.

In `switch_edit.py`, sort the two candidates alphabetically. Take the logit difference between their first tokens. For the two observations and two requests use the signed average with signs +, −, −, +. This cancels preferences for either letter and additive effects of either digit alone. Rank heads by the mean absolute derivative of that interaction with respect to scaling the head. Choose four heads in each of eight layers with the largest summed sensitivities. Freeze those locations across training seeds. These are candidate sites only.

The teacher answers without hints. Code each choice as +1 for the alphabetically first letter, −1 for the other and zero for any other response. Use twice the same interaction contrast as the desired margin. This uses the generator to define the two candidates. It does not assume the teacher solved the problem. Fit gains with a ridge penalty, penalize moving the fixed lamp preference and normalize the gain change to length 0.5. Compare deliberating answers, direct answers and keys at the same locations. Repeat deliberating supervision on random and low-sensitivity heads in the same blocks.

Measure temporary changes on replication examples, restore the original model, then independently scale the output columns in the dense weights. Check export size, exact parameter rollback and exact reproduction of the new margins after reloading. The free answer test requires one button without providing the candidates. Recheck full interactive play, other reasoning and tool behavior separately. The controlled task alone cannot demonstrate transfer to play. See [the measurements](reports/cognition.md#can-the-student-infer-the-untested-button).

## How much survives export?

The [standalone reasoning comparison](reports/cognition.md#does-reasoning-survive-standalone-deployment) runs the same 224 problems and 24 games through llama.cpp. Recreate the evaluation inputs with `./torch-run portable_reasoning.py inputs`. This enumerates the 408 distinct prompts for each mode, including each possible observation history. It verifies an ordered digest of the prompts and native token IDs. This evaluation cache remains local and supplies no answers.

The serial campaign measures BF16 and Q4_K_M for the compressed transfer, its teacher-trained and mapped edits, and the narrower transfer. Every run checks file size and identity, verifies response indices, enforces the cap, and rejects context truncation. Deliberation ends at the last closing control token. Only the final answer is scored and stored. Track per-skill teacher losses and changes across runtimes, including failures introduced by quantization. Runtime buffers, resident memory and batch timings are reported separately.

The supplemental three-thread CPU control uses the unmodified conditional 2.45B export. With CUDA hidden, run `python3 memory_watch.py portable_reasoning.py narrow_1917_5120_conditional Q4_K_M direct --cpu` after building the evaluation inputs and export. Sharing the GB10 with the teacher makes its timing unsuitable for speed claims. This control provides a behavioral baseline. The paired BF16 and Q4_K_M measurements of each intervention use the GPU.

## Can an edit make the model act on the right measurement?

On the original applicability test, the direct teacher switched its choice correctly with the citation on 60 of 64 training pairs and three of 96 evaluation pairs. The latter included 82 pairs with A chosen twice. The compressed student repeated B more often. This prompted two checks. The first remains a development diagnosis. Neither changes the examples used to fit the teacher-guided updates.

* Reuse the same 24 evaluation projects. For each, fix one requested period and call budget. Cross three phrasings, two positions of the question and two orders of A and B. Keep the report, project, winner, available calls and conditions the same across the twelve presentations. For each presentation change only A’s reading with both matching and mismatching reports. Check the 96 unchanged prompts against earlier direct outputs and report each presentation separately. The new contrasts identify presentation effects within these projects. They do not isolate residual differences across project populations.
* Freeze the 20-block path analysis and its selections before inspecting winner scores. In each independent replication forward pass, also record the A versus B logit difference on matching reports. Score A over B when A wins and B over A when B wins. Averaging these two numbers removes a constant preference for a letter. Half their difference measures that preference. Check both margins after forward and reverse weight interventions, exact rollback and independent model reload. The [ordering study](reports/policy.md#which-presentation-changes-affect-the-winner) and free command tests can then distinguish changing a preference from using the evidence.

## Does the action loss preserve valid commands?

With the first 2.45B teacher update, unsupported A or B choices fell from 23 to zero on the 384 report decisions. The edit also introduced 32 finished responses without a recognized first action, including 29 of the 96 cases requiring abstention. The training objective compared only the four allowed first tokens. It could assign the right command more probability than the other three while assigning an unrelated token even more. This observation motivates a test of the loss.

For each of the four 2.45B training runs, retain the original source, 254 shared prompts, first-action targets, 32 head locations, adapter rank, seed, minibatches and preservation penalty. Add the negative log of the probability mass of all four actions under the entire vocabulary. With the original four-way cross-entropy this gives the full categorical cross-entropy at the first token. Verify that an unrelated token with the highest logit now receives a gradient and that excluded rows still receive none. Merge into standalone weights and reproduce the replication panel after an independent reload. This is an experiment with the training loss. Generation stays unrestricted.

Report invalid responses, unsupported decisions, abstentions, measurement reversals, exact commands and complete projects. Compare each new result with its own four-choice control and compare different supervision sources at the same normalization. Recheck grounding, routing, other reasoning and independent tool use separately. This follow-up reuses the panel that revealed the invalid responses. Any improvement needs confirmation on new tasks.

## Can we teach an intermediate state to carry a lookup?

Use the frozen 2.45B lookup transplant. Generate 12 discovery, 16 replication and 48 training families. Each family crosses two input alphabets, two boxes reached and two final maps. The input alphabets and the two sets of output letters are disjoint. Changing a start within an alphabet changes its box, leaving the rest of the prompt identical. Each box can be reached from either alphabet. Only the first map and start are visible at the four tokens ending the box question.

For each recipient, copy those four residual states from a prompt using the other input alphabet and the other final map. Repeat with one donor reaching the same box and one reaching the other box. Compute the original gate logit minus the alternative gate logit. Subtract the changed-box margin from the same-box margin. This difference tests sensitivity to the first question under a fixed second map. A positive result by itself does not establish a representation of the abstract box. Check actual changes of preference, a four-token intervention before all problem-specific inputs and exact recovery without hooks.

Scan the inputs to layers 4, 7, 10, 13, 16, 19 and 22. Freeze the largest signed effect and the remaining effect closest to zero before replication. Repeat these locations across seeds. Estimate uncertainty by resampling all eight variants of each family together. The protocol uses separate generator seeds for discovery, replication, training and free testing. Interventions use original prompts, never the teacher’s hidden states.

Train rank-eight updates to query and value projections in six layers surrounding the selected boundary. Each minibatch contains one intact family and one family with exchanged states. In the latter, four exchanges preserve the box and four change it. Assign the label for the donor prefix combined with the recipient final table. This is a permutation of the same eight labels. Compute full vocabulary loss on the answer letter and stop token. Keep the same 72 updates, initialization, order, target counts and six trainable layers across conditions.

* Compare ordinary training to exchange with independent answer keys on all 384 training prompts. This is a control for what can be taught with perfect labels.
* Compare ordinary training to exchange with the deliberating 120B teacher’s answers. Additional controls use only same-box donors, exchanges at the weak site and answers from the direct teacher. The teacher fits include errors and use the same prompts for which both modes produced single letters.
* Remove all activation interventions, merge into the existing tensors, verify unchanged parameter count and byte size, restore the source fingerprint and replay the scan on a separately loaded copy. Test direct answers in new wording and on new three-step problems without intervention. Check earlier logic, maths, puzzles, games and matched research tools separately.

The two-step test reached its ceiling before training. Add a separate depth test with six maps and queries at two, four and six steps on the same families. Freeze it before evaluating these new questions. Report every depth separately. The original study remains unchanged.

## Which layers carry the requested step count?

Each problem contains six random three-letter permutations. The seven stages have disjoint alphabets. Change only the starting letter or only the step count. The development panel asks for steps two, four and six. Record early and late responses on the right route, the wrong route at the right stage and failures of both. Also count decisions requiring all three starts to be correct.

On 12 new discovery sets, swap the change accumulated at the last token across six consecutive layers. Subtract the input to that window from its output for a donor query. Add the result to the recipient’s input at that position. Leave earlier positions alone. Contrast the original answer with the donor answer in logits before and after. Repeat for both alternative depths and both alternative starts. Check the same swap at the first position and require exact recovery without hooks.

Compare windows starting at layers 4, 10 and 16. Select by the largest mean shift toward the other depth’s answer. Test the frozen choice on 16 independent sets. Test a full or quarter-strength second pass through each window and a 25% increase in each original residual update. Verify separate cache entries for repeated visits. Check the source weights and predictions after restoring the ordinary execution plan. The generation comparison uses the same 24 development sets that exposed early stops. This changes computation at inference while leaving parameter count fixed.

Reserve new sets for the 120B teacher and its students. The training panel has 32 sets with three starts at each of steps two, four and six. The held-out comparison has 24 sets with new wording, including an untrained request for step five. Validate all chains with an independent solver and exclude these sets from the window selection.

### Distill the requested stopping point

Use the frozen window selected by the activation exchange. Train on final letters from the 120B teacher in direct mode or with deliberation and compare with the generator’s answer keys. Include the same cases with one capital letter from both teacher settings, preserving all letter mistakes. Preserve the count and indexed prompt identities in the local records. Use the same initial student, rank-eight query and value updates, three epochs and minibatch order. Compare the near-zero window to the selected one. An additional fit revisits the selected layers during training, sharing the same trainable tensors across both visits.

Evaluate the reloaded weights in one pass and with the extra quarter-strength visit. Require the same saved replication logits after reload and the original logits and fingerprint after rollback. Compare two, four, five and six steps separately. Score the held-out panel on exact final letters, complete sets of three starting positions and lost teacher successes. A good short-path result cannot offset a failed longer path. The repeated layout costs six additional layer visits, without changing the number of stored parameters. Further reasoning and tool checks on the saved weights use a single pass, so any benefit requiring recurrence needs its own broader checks before deployment.

## Can the student use a reserved answer field?

The initial 2.45B lookup transplant finished 102 of the 224 unaided questions in deliberating mode without an extractable final answer. An additional 65 generations reached the cap. Reuse this panel to diagnose timing and format. Keep the original evaluation unchanged.

Compare the native deliberating prompt with zero or 192 model-generated tokens before the final answer. End this pass at a closing delimiter, an end token or the cap. Present the same closing delimiter and answer prefix in both conditions. Allow at most 24 generated tokens for the final answer. Score the paired decisions against the original direct and deliberating runs and the teacher’s deliberating successes. Reprocessing the prefix costs time. A shorter generation budget by itself cannot establish a speed improvement.

Keep only the first stop category, the final outcome category and generated token counts per question in local records. Discard intermediate text and token IDs. This is a development comparison of response protocols, separate from weight edits and interactive games.

## Can a shorter teacher answer guide a longer route internally?

For each table set, the three starts at a given step must produce three distinct letters. In the development test, full repetition at layers 10–15 had 51 replies at step six, with 16 correct. Randomly reassigning starts within each set gives 17 correct in expectation. This distinguishes reaching the requested stage from identifying the right route. Repeat this comparison on all new depth evaluations. Use the mean over all six possible assignments and bootstrap the excess accuracy over table sets.

We test whether the student can carry the identity of a route through the six layers selected by the causal step-count intervention. Use the same teacher answers and final loss as the one-pass deliberating fit. For each longer training query, retrieve the teacher’s own deliberating answer at an earlier requested stop on the same tables. Keep the teacher’s errors. Use an earlier answer only if all three starts at both stops have valid single-letter targets from both modes. Retain the original final loss on every shared prompt.

* On requests for four or six steps, read the step-two answer after the second layer of the selected window. On six-step requests also read the step-four answer after its fourth layer. Use the last prompt position, before the answer token.
* Use the frozen final normalization and 26 rows of the output projection. Add the sum of the intermediate letter losses multiplied by 0.25 and divided by the number of training prompts in the batch. Preserve initialization, order, trainable projections and the number of updates. Only the query and value updates are merged. Remove the extra readouts before generation.
* Compare against the final loss alone, assigning earlier letters from a rotated start within each triple, and asking for the final letter at both earlier layers. Rotating starts preserves the earlier label counts. Also compare with the unmodified student. Report gained and lost complete triples by depth, including the unseen fifth step. Additional tool and reasoning evaluations use each independent export.

On 16 separate table sets, present only the six-step prompt to the reloaded student. At each of the two layers, measure whether the correct earlier letter ranks first. In a separate forward pass, change the component of the last prompt state along the difference between the output rows for two earlier letters, scaled by the final normalization weights. Replace that component with its value for the alternate start. This intervention uses the unnormalized residual stream. The control applies the same signed displacement along a random orthogonal unit vector before rounding. Measure the change in preference between the two final answers across both alternative starts, keeping the six comparisons per set together for resampling. Require exact clean-logit recovery and unchanged weights. This checks a specific direction chosen with the aid of known answers. Free tests provide no answers, swaps or external probes.

A readable letter can be unused by subsequent layers. A causal shift can also hurt performance. Require independent gains on whole sets and preservation of shorter routes, reasoning and tool use before treating the edit as a candidate. These intermediate letters come from separate teacher queries. This experiment cannot establish that the student copied the teacher’s own internal algorithm.

## Is the last displayed table mistaken for the requested one?

The repeated six-layer comparison used different table sets and question wording from the next test. To separate those factors, run the four-step and six-step questions on the same 24 sets used in the new wording test. Vary the two wordings and the presence of a seventh table independently. Each seventh table maps the last three letters to three unused letters, so an answer from it is unambiguous. Generate the conditions with a fixed seed and retain all three starts. Keep the original tasks unchanged.

Use the standalone Q4_K_M export of the 2.45B starting student on the GB10 CPU. This reuses development sets and asks about sensitivity within one deployment. Compare the original six tables in the new wording with the native BF16 GPU result on the same prompts as a separate deployment check. The follow-up repeats all 576 prompts in the same order with the BF16 file in the same CPU runtime. Report lost and gained answers, complete sets of starts, letters from the appended table and intervals resampled by table set. Compare memory, file size and latency separately. The timing includes local requests with prompt caching while the GPU is busy.

Run from the project directory after exporting the portable lookup model for seed 1917. The client validates the template and the parent export identity, checks the file before and after the test and binds the server to localhost. It saves progress locally every six replies.

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u route_wording.py
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u route_wording.py --format BF16
```

## Can a few generated symbols preserve the route?

First test the unmodified 1.55 GB file. Use the same new wording on 24 table sets with three starts each, at steps four and six, with and without the irrelevant seventh table. Change only the final request to ask for all the letters reached in order, excluding the starting letter. Keep the direct 24-token limit. The primary measure requires the exact number and order of space-separated letters. Report complete routes for all three starts and score final letters with the correct list length separately. After observing comma-separated lists, add an exploratory error breakdown allowing commas and extra spaces. Keep the original strict score.

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u route_letters.py
```

Next test whether a trained model can make use of two additional output tokens while returning only a single final answer. Start with the same 2.45B transplant and update the same query and value projections selected by the step-count intervention. Use the matched 120B training panels only. For two-step problems the target contains no earlier answers. At four steps, use the teacher’s two-step answer as a single intermediate letter. At six, use the two-step and four-step answers in order. Keep mistakes and use the same complete-triple eligibility rule as the earlier internal readout. Compare with rotating starts within a table and replacing each intermediate letter with X. The three fits share prompt identities, final answers, number of tokens per prompt, training order, initialization and optimizer settings.

Use the native opening delimiter as the final prompt token, without an extra reasoning guide. Teach the model to emit the intermediate letters, closing delimiter, response prefix, final answer and end token. The control symbols and actual letters each take one token. Merge the updates into the dense weights. Check rollback on the source and replay on the reloaded student. There is no extra module or teacher in the deployment.

Run the reloaded models on 288 new-wording questions across four requested depths. Also ask 144 of the questions with an extra table. Require the student to generate the whole continuation within 24 tokens, with no forced closing time, no supplied intermediates and no decoding constraints. Step five requires generalizing to a new depth. The final answer must have exactly one letter and the native response format. Count early-answer correctness and final correctness separately. Keep only scores and lengths in the local records of these generations. The test with the seventh table has no matched teacher reference. Compare the teacher’s complete-set successes on the original six tables. The standard direct execution of the same student forces the closing delimiter and prefix before asking for the answer. The remaining logic, game and tool checks use the ordinary response modes, so an improvement in the short generation protocol still needs broader verification.

The existing transfer sets informed this follow-up. A first positive result needs replication on unrelated examples before it can support a preservation claim.

As a separate diagnostic, use the 16 table sets reserved for the projection probe. On the six-step prompt, insert the correct step-two and step-four letters and the same response prefix. For each alternative start on those tables, replace only the earlier or only the later letter. Measure the shift from the original final letter toward the alternative in the next-token logits. Count sign reversals and bootstrap the paired difference in shifts across whole sets. Recompute the original logits and check the model fingerprint. A response to a supplied letter does not show that the model can generate it or that changing it improves free decisions.

## Do the edits still work in a small standalone file?

Use the original 2.45B lookup transplant from seed 1917 and the three verified feed-forward swaps. Keep attention fixed. The integrated report-matching score selected layers 3, 12, 14 and 16. The weak group uses 8, 15, 17 and 19. The fixed random draw uses 2, 6, 9 and 11. Each of these four native exports must already exist. Run the portable comparison on the host.

```bash
CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -u portable_edits.py
python3 inquiry_report.py
python3 publish.py
```

Convert each model to BF16 GGUF and then Q4_K_M with the same local tools. Check that the deployment files have distinct fingerprints and matching byte and parameter counts. Verify the file before and after its run. Start a fresh CPU server for each model, with four threads, one slot and unconstrained decoding. Save progress after each complete project. Rerun the same command to resume. Keep the files, logs and generations private.

Replay the same 24 development projects with 16 states each. Use a 16-token direct budget and score the whole action, including its argument or citation. Pair each deployment with the starting Q4 file, its native model and the two 120B references. Count lost and gained exact decisions and winner reversals. Also check for unsupported claims, with explicit controls for irrelevant changes to measurements. Resample projects as units. These comparisons test whether the shifts in first-action preference predict free decisions. They reuse a diagnostic panel and cannot establish preservation on new tasks. The cross-format comparison also changes runtime and processor.

## Does restoring one projection pair rescue the unseen stopping point?

The first 2.45B fit on the teacher’s deliberated answers improved on four and six steps, but usually answered step five with a letter from step six. This follow-up is exploratory. Freeze the procedure before collecting any of the three new panels. Use seed 1917, the starting transplant and the reloaded fit, each with one pass. Change only the requested depth or the start within each set of tables. All three panels use the amended wording from the earlier test. No earlier tables are reused.

1. On 12 fresh sets, replace the learned query and value outputs at one of layers 16 through 21 with the original projections evaluated on the current inputs. Measure the correct first-token logit minus the largest rival in the entire vocabulary. Average the change over three starts per set at each depth.
2. Rank the six layers by the mean change at step five plus the negative part of each mean change at steps two, four and six. A decline at any practiced depth is a penalty. Freeze the best layer, the remaining layer with score closest to zero, and a random remaining layer drawn with seed 7390664. A winner can still be harmful.
3. Repeat those three interventions on 16 fresh sets. Require that actually exchanging both weight matrices reproduces the intervened logits exactly. Remove the change after each use. Verify that unaltered outputs return and that the original checkpoint fingerprints survive.
4. On 32 more sets generate unconstrained answers with each weight exchange in memory. Include the starting and fitted students. Score step five and the other steps separately. Require all three starts for a complete set. Report paired changes and bootstrap intervals across sets, including the controls. These new diagnostic sets have no teacher reference. An improvement here needs a separate saved export, teacher comparison and preservation checks.

Run `./torch-run route_rollback.py` after both source exports and their reload checks. Only aggregate counts and changes are published.

## Can we change the requested stop and keep the teacher answer?

The six-step training panel asks only for even stops. The teacher answered all 288 questions correctly with deliberation. Test whether a fit on those labels can use the same number of examples more effectively. Keep two original copies. Replace the third copy using one of two transformations, then apply the original global shuffle. The source, initialization, six selected layers, rank, learning rate, batches and update count stay fixed. Both fits spend 72 updates on 864 examples. Each has 138 input tokens and two target tokens, including the end token.

Both transformations permute letter names on the initial and odd-numbered stages and shuffle the entries of each table. This leaves every even-step answer unchanged. The control keeps the requested step count. In the other arm, advance the start along the first table, drop that table, renumber the other five, append a fresh sixth mapping to the vacated letters and request one fewer step. This changes requests for steps two, four and six to requests for one, three and five. Keep the teacher label verbatim. Do not supply any transformed prompt or helper computation during inference.

Use seed 2731314 plus the table index for the transformations. Check the complete input panel and the identity of each answer before fitting. A separate solver checks the mathematical equivalence of both transformations. Use the same native export and rollback checks as the other fits. Compare freely generated answers on the original evaluation panel in both one-pass and repeated layouts against the teacher, the two controls and the starting student. Step five is now practiced in one arm. The previous results motivated this comparison. It can measure recovery on development cases but cannot establish generalization to an unseen stop. Test preservation on independent examples with changes to irrelevant context as a separate check.

## Will changing the last table change only the right answers?

Freeze 24 new six-table sets with seed 6018163. For each of three starts ask for step five and step six with the training wording and the alternate wording. Pair every prompt with a version rotating the last table’s outputs by one or two places, using seed 714301. This changes three letters without changing the available letters, lengths or earlier tables. Each fifth answer must stay fixed and each sixth answer must change. Verify all 576 targets independently by following the displayed rules.

The main test for each wording is the number of starts out of 72 with all four correct answers. Also report both fifth answers, both sixth answers and the number of whole table sets with all three starts correct. Compare the starting student and the three fits using the same teacher labels, including both relabeling conditions. Separate valid stability from merely repeating the same answer. Give each model identical prompts and free decoding. Use direct generation for the students and both direct and deliberating modes for the 120B teacher. Compare gains and losses with the teacher when those offline runs finish. Replicate on the actual Q4_K_M files using 24 slots on the local GPU. Replay the 288 original questions in that same deployment and compare them to the corresponding native one-pass answers. Distinguish file bytes, parameter counts, inference buffers and elapsed time. The CPU and GPU results do not estimate Mac latency.

Use `./torch-run route_suffix.py shift native` for the mixed-depth fit after its export passes reload checks. The dispatcher serializes the other students, teacher and portable tests and keeps the model files and responses private.

### Follow-up on layers 4–9

The first study trained only layers 16–21 for the two relabeling conditions. A previously queued control used layers 4–9 because their absolute step-count effect was smallest among the other windows. It performed better on the original route evaluation. We added it to the last-table test after choosing it from that earlier result. The original confirmation tables were fresh for the control. Follow-up comparisons on these same tables are exploratory.

Keep the new location fixed. Repeat the direct-answer training and both relabeling conditions at that location, holding teacher prompts, answer identities, training schedule and update size constant across windows. Compare matched one-pass generation and the same quarter-strength repeat. Keep the original fit on deliberating answers separate from the additional fits. The direct-answer comparison tests whether the early-layer result depends on the quality of the teacher labels.

Test the unchanged student and the early fit in the same Q4_K_M CPU runtime with one slot and four CPU threads. Use the existing read-only MCP evidence snapshots and exactly the same instructions, histories, budgets and first-action scoring. Keep independent lookup, reading and externally staged calls separate. The staged protocol helps diagnose command formatting. It does not demonstrate independent search. Reuse the unrelated paired reasoning and game tests in the native model and again in the standalone GPU runtime.

## Can the early route edit spare existing tool behavior?

Use the fixed layers 4–9 fit and its starting checkpoint. Before the intervention, returning just the six query and value projection pairs to the original must recover the exact starting fingerprint. Record the original model’s input to each query projection at the last prompt position on 256 training states for report applicability. The query and value projections share the same input. Do not use the output labels to construct the subspace. In each layer take the 32 leading uncentered right singular vectors. Fit each layer independently.

For each projection subtract from the learned weight change its component acting on these 32 input directions. Add what remains to the original weights and round to BF16. Compare with removing 32 random orthonormal directions (seed 184371 plus the layer) and scaling down the entire change in each matrix to match the retained norm before rounding. Keep all three edits fixed. There is no runtime gate, domain detector or adapter.

Measure the remaining change to projected features on the original fixed inputs and 256 separate replication states. Also report the remaining weight change, using norms after rounding. The ratios measure local responses at fixed inputs. In a live forward pass, earlier edits can change the inputs to later layers. A local reduction cannot guarantee preservation.

Run each temporary set of weights on the 288 development routes, 384 evidence decisions and the original public MCP panel with independent, supplied and staged protocols. Check the evidence snapshot, the temporary fingerprint before and after generation, the original logits on a replication batch and both source fingerprints after rollback. The same development tasks motivated this follow-up. Require independent confirmation and a saved export before considering deployment.

## How far can we shrink the route file?

Freeze two sources, the 2.45B starting student and its layers 4–9 edit trained on the deliberating teacher's final letters. Quantize each directly from its verified BF16 GGUF to Q3_K_M and Q2_K. Compare to the same parent's Q4_K_M. Verify parent identity, parameter count, file checksums, actual byte reductions and equal file sizes within each format. No retraining or higher-precision helper is allowed at inference.

Use the 24-slot GB10 deployment to replay all 288 development routes and 576 last-table counterfactuals in both wordings combined. Report the measured model, KV and compute buffers separately from file size and batched generation time. Run the 112 unaided question pairs and 24 interactive games in the same direct format used for Q4. Compare each smaller file with its Q4 version and the teacher on identical questions. Count successes lost and gained separately. Keep the deliberating teacher visible as the target.

For the three MCP conditions reuse the CPU control with one slot, four threads, identical records and budgets. Verify a complete Q4 control first. Keep Q3 and Q2 files, server logs and responses in separate local directories. An increase on one task cannot compensate for losses on another. All these tests reuse development cases. A smaller file retaining this student's scores still has to close the gap to the teacher.

Start the CPU conversions and research tests with `CUDA_VISIBLE_DEVICES="" nice -n 10 .local/research-tools/bin/python -u route_tools.py --smaller`. Each GPU evaluation waits for the matching standalone files. The existing dispatcher serializes GPU use.

## Which projections interfere with complete tool commands?

The early even-stop fit with relabeled tables solved 273 of 288 routes and failed every independent research decision. Test the behavior of its 12 edited attention projections one at a time. Keep the original 2.45B source and the fitted model frozen. At all positions in one projection, replace its output with the original matrix applied to the same current hidden state. This holds the input fixed at the intervention site. It leaves all downstream computation free to change.

Use the first 12 fictional gauge families for discovery and the first 16 device families for replication. Within each family change how much evidence is present and reverse the inequality. Score the log probability of the full required response, including arguments and the end token. Separate the first lookup, second lookup and final reading. Use the matching 12 and 16 sets of route prompts from the earlier rollback study for the route guard. Count the complete letter and end token on all four stops and all three starts. Neither the public MCP cases nor their answers enter this selection.

Rank the six query changes and six value changes separately. For each projection average the change in log probability of the two lookup commands. Subtract any decrease in reading log probability and any decrease in route log probability, in nats per response. This is a selection rule for a diagnostic test. Gains on one task cannot excuse losses for deployment. Restore one query and one value matrix at the highest score. Compare to the lowest scores and a random interior choice for each type with seed 391786. Break ties by increasing layer. Keep the choices fixed on replication. Compare the joint effect with the sum of the two effects measured separately.

Verify that restoring all 12 matrices recovers the original fingerprint. For each pair of matrices compare joint output replacement with the actual weight edit on the replication families, check rollback logits and both original fingerprints, and save a separate same-size student. Reload each export, verify the intervention and score unconstrained command generation on a third domain of 48 weather stations. Require the correct argument as well as the operation. Replay the original routes, the two last-table phrasings, public MCP calls and separate reasoning tasks. These are exploratory checks. The station records are fictional and the public cases use the same frozen evidence as the teacher.

After selection we added a storage audit to distinguish equal matrix sizes from equal edit magnitudes. Run `python3 route_restore_audit.py` in the local PyTorch environment after the replication marker exists. It reads the five saved BF16 tensor files on CPU. For each restored student, check every stored bit against the starting checkpoint at the two selected projections and against the fitted checkpoint everywhere else. Check that the two parents have identical weights outside the 12 edited sites. Report the number of changed entries and the norm of the change. Neither measure enters selection.

## Does a final-answer example interfere with an earlier lookup?

The relabeled route fit handled all 48 fictional lookup families but did not make a valid first request in the separate public research task. The first projection restoration also failed the public check. Hold each of the 24 public questions fixed, including its name, threshold and comparison. Replay the original system prompt and a compact explanation modeled on the fictional task. Cross both versions with presence or absence of the original final-answer example. For each condition ask once with no record and once with the correct archived card in the history. The first state calls for the exact catalog request and the second requires the exact month request.

Freeze all 192 prompts before comparing the original student, the relabeled fit, the highest-scoring restoration and the direct teacher. Use direct decoding and 24 tokens. Count a bare command separately from extra fields, wrong operands, cutoffs and other responses. Count both requests correct on a single question and all four requests correct for both comparisons about the same exhibit. Check effects of the added example within each instruction and of instruction wording with the example held fixed. These are conditional one-action checks. They neither execute the requested calls nor score independent research. Keep the archived names and all generated text out of the report. Do not use the public examples to fit weights.

## Can clearer instructions restore autonomous evidence use?

The conditional probe exposed a large wording effect before any action was executed. Freeze both instructions with and without the example for a complete interactive replay. Give each model exactly the same catalog and USGS evidence through the existing MCP host. No hints, repairs or injected commands. Each generated call must pass the original parser. Keep the same two calls, direct format, 24-token responses and strict citation check. Also replay with both records supplied. Verify checksums against the original snapshot and require matched question identifiers. Reuse the archive without sending any benchmark prompts outside the local machine.

Repeat the starting student, relabeled fit, highest-ranked restoration and direct teacher on all four conditions. Report both records retrieved, exact decisions, both inequalities correct, and individual gains and losses against each model's original interactive replay and the teacher under identical instructions. This test was motivated by the conditional result on these questions. Any gain needs independent replication before use as preservation evidence.

The native result motivated a follow-up using the two corresponding standalone Q4_K_M files, each 1,552,260,000 bytes. Keep all four conditions and both modes. Use the same 24-slot llama.cpp GPU configuration as the route replay. Check the model fingerprint before and after serving and verify the direct template. Compare each file to its native run and the direct teacher separately. The smaller files and native models use different runtimes.

The relabeled Q4 export lost 15 native decisions under the compact instructions with the example. Separate the effect of switching runtimes from the effect of lowering precision by serving the BF16 parent in the same llama.cpp GPU configuration, for both the starting student and relabeled fit. Require the exact BF16 fingerprint recorded by the Q4 converter. Repeat the four instruction conditions with frozen sources. Decompose gains and losses from native to BF16 GGUF, and from BF16 GGUF to Q4_K_M. This distinguishes the two deployment steps, but a runtime change can still involve multiple kernels and different numerical behavior.

## Where does the student lose the ability to finish an answer?

Compare the unedited Ministral 3B text backbone, the first 3.22B export, the 120B answer and search training checkpoints, the one-pass loop-trained parent, its 2.45B body, the attention transplant and the relabeled route fit. Replay both modes on identical pairs and games. For the first two checkpoints verify the tied vocabulary head and the exact named BF16 text parameters against their original files. For the earlier checkpoints verify tokenization on every legal history against the same pinned inputs used in the standalone comparison. The first export combines pruning and training. Differences there cannot identify the contribution of either alone.

The relabeled student often ends without a final answer. Test a specific hypothesis. After a completed calculation, does the model distinguish closing its working section from ending the reply? Use synthetic arithmetic statements written by the experiment, independent of the held-out reasoning questions. Compare a newline immediately after the opening marker with a closing marker in that position. Keep the remaining calculation and the position of its last token identical. Read the log odds of a closing marker versus an end token after the calculation in both states. Neither token is forced in any scored free response.

At each of 26 feed-forward blocks, substitute the unedited model's output on the current student's inputs. Score the mean reduction in absolute distance to the unedited model across both log odds. Rank on 24 additions. Freeze the top four, bottom four and a random four other blocks with seed 803317 before joint testing on 32 subtractions. Check both states separately. The model with the strongest response can still fail to reason or to finish an answer.

For a same-size weight edit, capture the student's gated features and the difference between the original and student feed-forward outputs on the same normalized inputs. Use only the final position of both states from the 24 discovery pairs. Fit a ridge correction to each selected output projection, with penalty 0.05 times the mean squared feature norm. A fourth control permutes the target rows within each state on the top blocks. Round to BF16 and measure the actual edit on the subtraction pairs. Require exact recovery of the starting outputs and weights after removing each edit. Reload each saved model independently and recheck its predictions before counting free route answers, tool calls, reasoning pairs and games. This edit uses no answer labels from the 120B teacher or from the evaluation panels. It tests repair of an existing distillation.

## Can higher precision at the edited projections protect tool use?

The BF16 GGUF controlled for the runtime switch and retained 18 independent decisions under the short instructions with the example. Q4_K_M retained three. Build four files with `./mix-gguf`. Copy the exact BF16 query and value tensors at layers 4–9 into the relabeled student's existing Q4_K_M file. At equal storage cost, repeat on layers 16–21. Also restore just the early queries and just the early values. Compare every stored tensor bit with its intended source after reopening the file. Only the selected tensors and the tensor directory offsets and encoding types may change. All four retain 2,447,539,200 parameters.

Replay all four interactive conditions with matching reading controls and the 288 routes on the GPU with 24 slots. Compare the reasoning pairs and games at 12 slots in the same direct mode as the reference Q4. Separately run the shorter instructions with the example on one CPU slot and four threads. This control excludes the GPU backend for those calls. Neither the ARM CPU nor the GB10 GPU measures Mac latency. Selection follows a failure observed on these same development cases. It cannot certify transfer to other tasks.

Run the CPU control with `CUDA_VISIBLE_DEVICES="" .local/research-tools/bin/python -u precision_cpu.py`. The GPU dispatcher runs `precision_trial.py` for each available verified file. The [interactive results](reports/policy.md) and the [independent tests](reports/cognition.md) are reported separately.

## Does the learned route update work before pruning?

The unedited 3.43B text backbone produced extractable answers in its first completed deliberation replies, while the 2.45B route fit often produced none. Try moving the learned attention change to that original backbone. Subtract the starting 2.45B transplant from the relabeled 2.45B route fit at the six query and six value matrices in layers 4–9. Add that difference in float32 to the original 3.43B weights, then round to BF16. This transfers a change learned from verified 120B answers. All other language weights remain original. Compare the untouched original and a control that rotates the output rows of each difference by one 128-channel head. This keeps the update norm before rounding.

Use `./build-route-parents` for CPU assembly. Check that all other tensors match, that the original text fingerprint matches the pinned checkpoint, and that the same inputs are used. Test the saved files independently on route following, unaided reasoning and autonomous public lookup with a reading control. The original text-only export is a wrapper check. The first real storage target for this wider line is a Q4_K_M standalone deployment. Larger files are acceptable as diagnostics, but cannot establish a reduction in deployment cost. This follow-up uses existing development tasks. A useful result must replicate on fresh questions.

## Does the final position explain the activation effect?

The leading four substitutions reduced the two-token gap on the subtractions. The stored matrix edit did not. The unedited model also favored the close marker over the end token in the already closed condition. Count how often either token actually wins against the entire vocabulary. At the same four blocks, replace the feed-forward response for the final calculation token only, for the preceding positions only and for every position. Test both the original wider blocks and the fitted narrow blocks on the student's current inputs. Require the all-position cases to recover the previously measured substitution and the actual weight edit. Score on the discovery additions, replication subtractions and 32 new multiplications, without refitting.

Also compare both donors on the same unchanged student inputs. For each region report the norm of the fitted error relative to the original discrepancy, pooling squared errors over tokens and sites. A value below one indicates a closer local output. This distinguishes fitting a few observed positions from changing the downstream answer.

## Can the same unfinished work support a final answer?

In the unedited reference, 151 of 224 questions exhausted the 768-token budget. In the route fit, 163 replies ended without an extracted answer. Use the next standalone Q4 deliberation runs to test an alternative ending. First score the untouched questions and games. Independently take up to the first 741 generated tokens of each question. Keep answers that have already closed their working section at that point, including failures. Otherwise stop at an earlier end token or at 741, insert the three native tokens that begin an answer and generate up to 24 more. Count even an early end token against the 768-token cap. Compare complete question pairs and report losses to the teacher. This offline intervention uses another prompt processing pass. It does not alter the model or its official score. Intermediate tokens remain in process memory and never enter the result records. Skip this supplemental calculation if a resumed job lacks the original prefixes.

## Can we reproduce the activation swap across all positions?

Replacing earlier positions accounted for most of the change in the first probe. The fit using just the last token left more than 99% of the earlier output discrepancy on the independent subtractions. Keep the same four blocks selected before this follow-up. Fit the output correction on all unpadded tokens from the same 24 pairs of additions. Use the same penalty of 0.05 times the mean squared feature norm, this time solving the primal ridge problem. For a control rotate the fitted correction by 128 residual coordinates before adding it to the same output weights. Verify rollback against the unchanged source and check the saved weights after reload.

On additions, subtractions and multiplications, measure the total variation distance between the entire next-token distribution of each model and that of the student with the temporary four-block replacement. Also test the previous last-position fit. The distribution target describes an intervention, with no assumption that matching it improves behavior. Test routes, original tool calls, reasoning and games independently. The arithmetic panels informed this design and remain development checks.

## Does request batching account for the deployment difference?

Repeat the shorter interactive test with its answer example, keeping the Q4 reference and both 12-matrix BF16 patches. Run one prompt at a time on the GPU using the same serial order as the CPU control. Compare individual successes with the 24-slot GPU and single-slot CPU runs. Record reported model, cache and compute buffers and the median time per model call, excluding startup and retrieval. Multiple kernel and cache changes can accompany either switch.

## Can a larger model teach the effect of changing a premise?

Use the 14B Ministral model as a dense donor for the 2.45B student before route training. Their hidden states have different dimensions, but the models share a tokenizer. We can compare the effects of an intervention in the space of possible answers. The experiment asks whether learning these effects improves independent decisions beyond learning the donor’s ordinary scores. The 120B model remains an independent behavioral reference.

Each group contains four questions. The same change to one digit must reverse the decision in one context and preserve it in another. Check the token change within each pair. Vary the names, thresholds, answer order and the letters for yes and no. We use addition with a threshold, a corrected measurement and a rule about entry. A fourth comparison involving the difference between two counts appears only at test time. We score exact, freely generated letters, allowing eight tokens. Every test group appears twice with identical wording and different option letters. Count it once when calculating uncertainty.

1. On 18 discovery groups, exchange the entire attention output between the two members of a pair at one layer. Sweep eight depths per model. At the first answer position, measure the logit of the first letter minus that of the second. Orient the change toward the donor’s answer in the reversing pair and use that same orientation on the stable pair. Select the largest mean difference between these effects. Freeze each model’s site separately. Repeat on 36 disjoint groups and check exact rollback. A positive score may indicate context sensitivity even if neither model can answer reliably.
2. On 144 other groups, record the larger model’s ordinary choice margin and the change under its selected swap. No answer key enters the training loss. Adjust the student's query and value weights at its selected layer and the two layers immediately before it. Use rank eight, two passes, sets of four groups, a peak learning rate of 0.00024 and a common seed. Merge into BF16 weights, undo the edit on the source, check its fingerprint and test the reloaded file.
3. Compare learning the top choice, the two ordinary scores at temperature two, and those scores plus half the smooth L1 loss on the intervention effect in logits. The control for the extra forward pass shifts entire groups of effects by one place within each training domain. It keeps the ordinary scores and the distribution of changes. The donor can be wrong. These are tests of what its internal responses teach.
4. On 128 fresh groups, test both decisions in each pair and require all four per group. Also require all eight responses across the two alphabets. Keep route following, tool decisions, unrelated reasoning and games separate. Measure the standalone Q4 file and compare it with an export of the starting student. No extra model runs during student inference.

These tasks test a narrow class of conditional judgments. The discovery, replication and training groups use one wording. The test changes the wording. This first run is exploratory. Neither a favorable change in the activation score nor a gain on this task establishes preservation of general intelligence.

### What happens if the student stops giving either answer?

After the ordinary score fit yielded only 306 valid responses, add three controls. Keep the original training schedule and add the negative log of the total first-token probability on A and B to the ordinary, swap and mispaired objectives. Use the full vocabulary in the denominator. Use neither an answer key nor a decoding constraint. Training only uses A and B. Keep the X and Y questions as a check on dependence on the training alphabet.

### Which early checkpoint deserves a smaller file?

Run the same 224 questions and 24 games on the 3.43B model that received the same training as the first 3.22B export. Match the training settings and selected scale. Compare both with the unedited model in direct and deliberating modes. Count losses and gains due to timeouts separately. Identify each backbone independently from the original serialized file, verify its relationship to the complete language model, and test the standalone Q4 versions. Track any fallback quantization that changes the real storage saving. Repeat the reserved answer comparison on both files.

### Does the donor add anything beyond the option letters?

After seeing an improvement with the option loss, add two controls at the same sites and budget. Train using only the probability of the two allowed letters taken together, then train using that loss and the frozen starting student's own relative scores. Compare with 14B scores, with and without the swap term. This is a follow-up on development problems. Report the number of groups where both alphabets succeed, including individual gains and losses.

The original entry question used “only” in the rule, leaving sufficiency implicit. Retain the score as provisional and test the same numbers under explicit necessary and sufficient conditions. Reverse the rule from below a threshold to at least the threshold. The answer must reverse on every question. Do not change any training data or labels on account of the follow-up.

## Does the model need different weights once it starts answering?

Branch directly from the 3.22B export that retained 41 complete reasoning pairs. Later edits to search actions and routes are absent. Compare narrow layers with 5,120 or 3,072 intermediate channels. Both widths can use the standard 256-value blocks of the Q4 converter. Within each size the only treatment difference is which token positions contribute to the activation statistics.

Use 128 training questions from a separate procedural split spanning arithmetic, rankings, coordinates and corrected evidence. Allow up to 96 new tokens. Stop collecting positions at the first end-of-work or end-of-reply marker. For each question compare the same number of positions at the end of the prompt with those generated by this model. Calibrate both treatments with the same additional 32 blocks of prose and chat. Keep generated prefixes in process memory only.

Compute the second moment of each feed-forward block’s input to its output projection. Keep three quarters of the desired width by energy. For the rest, estimate the error each channel can repair after conditioning on the retained channels. Fit surviving output columns to reproduce the original responses with the same ridge penalty in both conditions. This uses the earlier conditional selection method on a different checkpoint.

On 32 additional questions, replace the response of the first nine, middle nine, last eight or all 26 blocks with the proposed narrow computation. Measure total variation across the complete vocabulary at the end of the question and after the same generated prefix. Require the full intervention and the physical edit to agree, check the fingerprint after rollback and reload every candidate. A distribution match alone cannot show that a model can answer questions. Check the exported files separately on complete reasoning pairs, interactive games, search and reading with the original evidence.

After inspecting the first results, we added a mixed calibration at both widths. Regenerate the prefixes and reproduce both original 3,072-channel edits. Require an exact match to every saved feed-forward weight and to the original validation distances. Then average the two moment matrices at each layer. This keeps the shared calibration contribution unchanged and gives each additional position half weight. The follow-up uses more distinct positions and is exploratory.

## Does residual channel order affect a standalone Q4 model?

Use the 2.45B model trained with the 14B decision scores and option loss. The unpermuted model was selected after observing that 20 complete groups before export fell to 12 in Q4. That comparison also changed the runtime. Run all five orders again with the same GGUF engine in BF16 and Q4.

Use the 18 discovery groups from the digit intervention. At each normalized input to attention or the feed-forward network, take the last prompt position. For each channel, subtract the digit-induced change in the stable condition from that in the changing condition. Average its square over groups. Also measure mean squared activity without differencing. Divide each set of channel scores by the mean at that site and average across the 52 sites. Sort the 3,072 residual channels by either statistic, with stable ties. Compare with the original, a seeded shuffle and a permutation of intact 256-channel blocks.

Before changing weights, test the top 256 channels in each ranking, the lowest 256 by interaction and the first 256 of the random order. Exchange those normalized coordinates within pairs at both inputs in layers 13 to 15, the three layers that received 14B score training. Check the original margins after removing each intervention. These 36 groups were held out of ranking but were used in the earlier development study. An effect of the exchange and a benefit from keeping the channels together in a quantizer are separate hypotheses.

Apply the same order to the columns of tied embeddings and input projections, the rows of attention and feed-forward outputs and all normalization scales. Refuse unexpected parameter layouts. Keep every attention head and intermediate feed-forward channel in place. In exact arithmetic the permutation commutes with normalization and cancels at every projection. Require identical saved and reloaded probe margins, then undo the ordering on both in-memory and reloaded models and match the original parameter fingerprint. Measure finite-precision drift explicitly.

The new development panel uses 32 corrected crate weights and 32 seating calculations. Each group combines a relevant and an irrelevant digit change with two alphabets. Score a group only when all eight replies succeed, with the same eight-token limit. Compare each Q4 model with its own BF16 file, the original Q4 file and the random control. Keep the earlier 128 groups separate. Repeat the tool, reading, route, short reasoning and interactive game controls. Count lost teacher successes. Do not select an ordering based on the two fresh tasks and call it validated on those same tasks.

## Can we recover supervision from the relation between two questions?

This follow-up was motivated by zero successful reversals across both alphabets on the 64 fresh groups. These groups now count as development data for this method. Restrict all optimization to the previous 144 training groups. Each has four A/B questions. One pair must reverse its answer while the other must retain it.

Let a and b be the teacher's A-minus-B logit margins on the two questions in the first pair. If a exceeds b, assign A to the first and B to the second. Otherwise assign B then A. For the stable pair assign A to both if the sum of their margins is positive and B otherwise. Reject ties. This chooses the most likely allowed pair assuming independent teacher predictions. Only training uses the known relation. It supplies real supervision, and the paired scores alone do not identify its contribution.

Use four sources for target assignments. Compare this reconstruction using the 14B donor with independent decisions from the same model, reconstruction using the frozen 2.45B student's own scores and the answer key. Fix target margins at +4 or −4, temperature at 2, option loss weight at one, rank at eight and the same two passes over all examples. Keep the query and value projections in layers 13 to 15, optimizer, initialization and prompt order the same in each arm. The reference strategy using the answer key bounds label noise. It need not maximize generalization.

After merging and reloading, assess each prompt without supplying the corresponding question or the relationship. Compare answers on both development panels, routes, independent tool use, direct reasoning and interactive play. Recheck assigned and correct answers on the training prompts. On the same premises reverse which letter means yes without changing the order of the two statements. Separate failure to fit, failure to switch labels and failure to handle new problems. No claim of general intelligence conservation can rest on these panels.

## Do independent decisions follow the threshold?

The original tool test asked for comparisons against a magnitude of 7.0. After inspecting all four instruction variants we selected the original wording with an answer example and compact wording without the example. Reuse the same 12 catalog entries, observed months, frozen USGS records and read-only MCP tools. Check the original evidence digest before scoring either new cutoff. No benchmark prompt goes to an external service.

Ask both the at-least and less-than questions with cutoffs 6.5 and 7.5. Keep the three-action budget, 24 tokens per reply, evidence requirement and citation parser fixed. For each condition, independently repeat with both records supplied. Require all four decisions on an exhibit to be correct. Report changing and stable answers separately. A measured magnitude equal to the lower cutoff belongs to the changing cases. A value equal to the upper cutoff belongs to the stable cases. Treat this as a test of numerical sensitivity on familiar evidence.

## When does generated work change the answer?

For the matched 3.43B and 3.22B Q4 exports and six narrower Q4 files, keep the regular 768-token panel unchanged. After all questions and games finish, branch from the original long-mode prompt at 0, 96 and 384 generated tokens. Use the same three closing tokens and 24-token answer limit every time. A pair is eligible at a landmark only when both original generations have reached it without emitting a closing marker or end token. Include both directions of each pair. Compare points over the same eligible pairs and show the denominator. Use the longest common subset for a time comparison. Report the original timeouts separately. The selected questions can differ between files.

Keep the recipient prompt fixed. Compare its own work, the other member's work and work from the next eligible pair of the same skill in circular panel order, matching the side of the pair for this last control. Omit the third comparison for skills with fewer than two eligible pairs. Count exact recipient answers and exact answers to the other member. Record identical prefixes. The replacement can contradict the prompt or contain the answer in text. A change measures dependence on available text. It cannot locate a weight, demonstrate reasoning internally or establish that choosing a stopping time from the answer key would work in deployment.

Retain only outcome categories and counts locally after replay. Never save working prefixes. Bind results to the original panel and GGUF fingerprint. The additional forward passes occur outside the timed generation calls. An interrupted or resumed panel without all prefixes cannot supply this measurement. Exclude games from these branches. Use a new panel for any later test of a selected intervention.

## Can later layers compensate for earlier compression?

Begin with the 1.96B mixed edit and freeze all attention, embedding, normalization, gate and input weights. Its initial output projections were fitted on the 3.22B reference's inputs. In use, a narrower layer can receive a different state because the preceding layers have already changed. Measure this directly. Refit the output projection at each layer in order, passing the adjusted result forward before fitting the next layer.

Use two targets for the same procedure. In the local control, evaluate the full 3.22B feed-forward function on the smaller model's current normalized state. In the aligned edit, take the 3.22B feed-forward output on its own state at the same layer, example and token. Keep the mixed calibration's questions, first 96 generated positions, common documents and chat. Give the prompt and generated positions half weight each. Use a ridge penalty of 0.1 times each retained channel's mean square with a floor at 1% of the layer mean. Add half of the fitted correction to the existing output projection. No correct answer or evaluation score enters the fit.

Test on 32 new pairs split evenly across arithmetic, ordering, coordinates and corrections. Divide those into two panels from different seeds. Substitute the refitted function in early, middle and late layers separately and in the complete network. Measure distance to the reference prediction at the end of the question and after identical supplied work. After supplying the work, close the field and compare the log probabilities of the two complete candidate answers including the end token. Count a pair only when both questions favor their own answer. This diagnostic supplies the candidate strings during scoring. Autonomous generation, games, tools, reading and file size have separate controls.

Verify the full substitution against the physical edit and again after reload. Check the original parameters and predictions after removing the intervention. Retain local scalars and fingerprints without writing working text. Test each saved file in Q4 at fixed size against the unchanged 1.96B model, including the unassisted 768-token test. The 3.22B reference itself has major deficits relative to the 120B teacher. This study addresses one source of damage during compression.

## Would more time recover the missing teacher successes?

After separating the losses at 768 tokens, run all 224 questions again at 2,048 tokens per answer. Use the same 120B teacher, unedited 3.43B, trained 3.43B, first 3.22B and mixed 1.96B Q4 file. Keep tool access off and use the same prompt and ordering within each model. Exclude games from this follow-up. No early answer requests or replayed working text enter this comparison. The problem set has been examined before and these are exploratory diagnostics.

A longer run can diverge at the same nominal decoding settings. Compare the actual 768-token run with the new one. Also rescore each new run at 768, 1,024 and 1,536 tokens using its recorded finish positions, so each time comparison uses the same generation. Show losses as well as gains relative to the earlier run. For each student, count how many pairs solved by the teacher at 2,048 tokens remain missing. Measure separately whether original teacher successes lost only to timeouts are recovered. Do not assume an unfinished answer is correct.

For the paired working-text diagnostic, add a stricter analysis before inspecting the first Q4 replay. At each length restrict both controls to the same pairs with distinct working text under both treatments. A directional reversal requires correct answers to both original questions, then a change to the paired answer in both directions when their work is exchanged. Repeat with the unrelated work and report the overlap. Separately count identical-input repeats with different outcome categories, which would indicate sensitivity to batch execution. Break down results by skill because matching the other answer by accident can be easier with binary choices.

## Can an answer deadline work in a live deployment?

The first 3.22B Q4 offline replay gained 26 pairs, including 12 ordering and nine correction pairs. It reused the original work. Test a controller that must decide what to do without seeing a later token. Use fresh seeds for 112 pairs and new button sets for 24 games. Verify that no question repeats the original panel. Run independent full generations for the ordinary 768-token policy and the reserved policy on the same Q4 file. Compare the 3.22B source and the 1.96B mixed edit to the native 120B teacher at 768 tokens. Keep prompts and tool restrictions the same across student policies. No supplied work, candidate answers, answer checking or retries based on correctness.

The controller generates at most 741 tokens in its first call. If the model has already closed its working field, accept the completed reply or continue it naturally for up to 27 tokens. Otherwise append the three-token closing and response sequence, allowing up to 24 more tokens. Charge all fixed tokens and any early end token to the 768 limit. Apply this rule to each game move as well as to questions. Use separate server launches and measure total generation time including additional prompt processing. The controller uses no extra model weights. Report task-specific changes, gains and losses on the same pairs, outcomes on the teacher's successes and actual token use. These are new instances of familiar templates.

## Which layers carry a changed working prefix into the answer?

The 384-token Q4 exchange reversed both answers on 16 of 16 solved arithmetic pairs and 13 of 13 solved coordinate pairs. Those estimates condition on original success. Use new instances to study the mechanism in native models. On each of two seeds take the first 12 arithmetic and 12 coordinate pairs where both answers are positive and have identical leading digits and one changed final digit. Keep all pairs for which both 3.22B generations reach 384 tokens without an end or closing marker. Never select for correct predictions. Give the identical work to the reference and the starting, locally corrected and aligned 1.96B models.

Fix the question, add either its own work or work from the opposite question, then the response markers and the common leading digits. Measure the logit difference between the correct last digit and the alternate. As a length control use the same side of the next eligible pair of that skill in cyclic order. Report separately when the model has already printed the exact answer in the generated work, counting only complete numbers. The supplied digits make this a test of the final decision. It cannot establish autonomous solving or rule out copying.

In a matched forward pass replace only the attention output or feed-forward output at the three response markers and supplied digits with the corresponding output from the paired-work row. Keep every original work position untouched. Swap each region separately, then all regions together. Measure the shift toward the other digit relative to the untouched run and verify rollback. The first question to test on the second seed is which source-model region and component has the largest signed effect. For each subsequent file compare that same intervention on the same data. The edits were specified before seeing this map.

## Can a full-width model retain more intelligence at the same file size?

Use the equally trained 3.43B checkpoint with all 26 layers and all channels intact. Set the file budget to the 1,255,136,160 bytes of the 1.96B Q4 student. Its larger parameter count and possible extra computation are separate costs. Quantize the tied embedding with Q4_K and the 182 linear maps with Q2_K. Keep normalization in FP32. Spend the remaining bytes on exactly four feed-forward output projections at Q4_K. Check the actual file sizes before comparing the interventions.

Measure mean squared input activations on 16,384 calibration tokens plus 32 training questions and the first 96 tokens of their own generated work, stopping at closure. Never include evaluation prompts or continuations in this calibration. Supply the resulting importance vectors to the local quantizer. Keep two equal-size controls at the lower precision, one with aligned importance and one with each vector independently shuffled. The shuffle uses a fixed random seed. Preserve the tied embedding and all normalizations in common. Check that the original weights are intact at the end.

In the aligned low-bit model, temporarily replace one output projection at a time with the higher-precision version. Rank the shifts in favor of the correct choices on development problems with matched changes of premise. Carry the selection into a second set of problems and measure joint effects without reranking. Compare the four largest effects with four random sites and the four weakest by absolute effect. Save and independently load the three edits. Validate the file inventory, the encoding and all unchanged tensors. Recheck decisions against the shared higher-precision reference and the narrower file on the same tasks. Deployment measurements on the actual runtime have priority over dequantized intervention scores.

Use 32 training families whose 288 routes the deliberating teacher solved. Each family has the same six tables for three starting letters and three stopping depths. Hold all the tables and the depth fixed and change one letter at the start. On each question, subtract the mean score for the other two correct letters in its triple from the correct letter’s score. Average over complete triples to cancel any common preference for a particular letter. Measure full-vocabulary first-token accuracy and log probability separately.

Discover sites on the first 12 families with one triple each, cycling over depths two, four and six. Rank the 26 individual interventions by the change in the mean margin across those 36 questions. Freeze all three placements, including the random selection with seed 533901. Use all three depths on the other 20 families for replication. The weights are decoded to BF16 for these tests. Check the native layout against every original tensor, including the query and key row permutations. Compare temporary activation replacement and literal weight replacement on both splits. Require recovery of the low-precision and original model fingerprints. The [file comparison](reports/cognition.md#can-full-width-do-better-at-the-same-file-size) also includes the narrower student for context.

Apply both live answer policies to the unmodified 3.43B Q4 file and all five lower-precision files. Use the same 112 pairs and 24 games as the fresh 3.22B test. Both policies get 768 tokens per move. Compare each precision with its own Q4 reference on the same policy. These tasks are reused across files. Freeze placement using the development routes alone. Track whether a change recovers unfinished answers or costs previous successes. For games, distinguish an unfinished first or second test, an illegal move, an unfinished final answer and a finished but wrong answer.

## Does a changed clue matter to the answer?

In the live deadline run the 3.22B model finished all 32 logic questions. It got six individual answers right and never solved both sides of a change. We need to separate reacting to a word from reacting to its consequences.

Construct groups of four deduction problems. The holder of a key must make a specified number of statements true. Change one person named in one statement. Under one required count the correct answer changes from one person to another. Under a different count it stays on a third person. The four choices, statements, punctuation and response format stay fixed apart from those two independent token changes. Balance all six ordered combinations of the required counts one, two and three. Enumerate the candidates to verify unique solutions.

Group all related structures together, even when candidate labels and statement order differ. Link every pair of structures that can be connected by the intervention. Allocate entire connected components to training, discovery, replication or final testing. Use separate alphabets too. The four splits have 48, 12, 18 and 24 groups respectively. Each split has only six independent structural components, so report that uncertainty explicitly.

On the 3.22B and 1.96B students, swap the last prompt position’s attention or feed-forward output between the two versions of the clue. At each of 26 layers, measure the reduction in the correct letter’s logit advantage over its counterpart, averaged across both directions. Subtract the shift on those same two letters in the stable context. This controls for simply copying a changed name. Choose the four attention outputs with largest signed effect on the 3.22B discovery split and freeze them for both students. Compare with four disjoint low-effect sites and four seeded random sites. Check the intact responses and weights after rollback. Test the selected sites on the replication structures. Editing the corresponding output projections must be evaluated separately.

## Is the late attention effect just reading a printed answer?

In the two 384-token working-prefix panels, 64 of 68 selected prefixes already contained the complete answer. Use two further panels with the same generator, new seeds and identical eligibility checks. Focus on questions where the 3.22B model still has its work field open at 384 tokens and has already printed the correct number. These are selected cases. Count them against all 48 questions per panel. Never score them as unaided answers.

Keep the question and all other tokens fixed. Replace the last digit in every standalone occurrence of the answer with the last digit of the paired answer. Match a control where possible by changing the same digit at the ends of unrelated numbers the same number of times. Exclude the cutoff boundary. Check that decoding changed only the selected characters. Under each condition, require both the 3.22B and 1.96B readers to produce the entire answer with no leading digits supplied. Separately, measure the preference between the two final digits after the common leading digits. Repeat the attention exchange experiment with the altered text as donor at layers 18–25 and compare against layers 0–8. Keep text and activations local.

## Can a teacher’s decision changes survive a four-matrix edit?

Use the same logic structures and the choices of the 120B teacher at 768 tokens. Train only on complete groups of four legal responses. Keep teacher mistakes in the imitation targets. The answer-key control sees the same groups. Labels come from the training split alone. The inference path has no teacher, supplied solution, answer mask or external solver.

Fit the same four attention outputs on both student sizes. The original site selection failed to replicate on the 3.22B student. Keep the ranking frozen and compare all three placements. Train rank-eight updates with a learning rate of 0.00035 for three epochs, three groups per step. The ordinary objective predicts the teacher’s letter and end token. The paired objective adds the squared distance between the student’s change in probabilities over four candidates and the teacher’s change in one-hot decisions. Pairs where the teacher chooses the same person favor an unchanged distribution. Fit the paired objective on mapped, random and weak sites. Also fit the ordinary objective and the paired answer-key control on mapped sites.

Use the same learned update for two additional controls. At each edited matrix, record every input vector on eight unrelated reasoning prompts and four routing prompts. Use only training data. Take a reduced QR basis after eliminating exact duplicates. This basis may include extra directions when vectors are linearly dependent. Project the update’s input factors away from that basis and verify the suppression on the original vectors. For the size control, multiply the original update by a scalar to match the projected update’s norm separately at every layer before rounding. Report the actual norms and residual effects after BF16 rounding. Compare next-token drift on the twelve protected prompts and twelve separate ones.

Check output replacement against literal weight edits, restore the source weights and predictions and repeat the comparison on the reloaded file. Recompute the native fingerprint and reject a changed parameter count or weight-file size. Evaluate the Q4 exports at 24 tokens and at 768 with the live deadline. Measure bytes, generation seconds and runtime buffers separately. The 120B comparison has the same 768-token cap with its own decoding policy. Reuse the earlier short-answer reasoning, routing and interactive research controls to check for collateral losses. Preserve the count of original successes lost, even if an edit gains more on other questions.

### Where in a prompt does the edit act?

For each fitted edit, replay all 16 ways of turning it on or off at four disjoint sets of positions. The first is the letter that changes the evidence. The second is the number that specifies how many statements must be true. The third is the final prompt token from which the answer is predicted. The fourth contains the remaining positions. Infer the two changed positions by comparing token IDs across the four matched prompts. Reject ambiguous comparisons. Intervene at the same positions across all four edited attention outputs, recomputing each output on its current input so earlier changes can propagate.

Use the 18 replication groups for this diagnostic. Keep the separate test structures out of the analysis. For each group, contrast the change in preference between the two relevant answers under the two count conditions. Average marginal contributions over all 24 orders of adding the four sets of positions. Their sum must equal the measured change from the original model to the full intervention. Report first-token accuracy separately, across the full vocabulary. Check all final logits against a physical weight replacement, rollback and independent reload.

Run each exported edit through the same live deadline as its own unedited source on all 112 fresh pairs and 24 games. These cases are now a regression panel. Measure which original successes survived, which teacher successes were lost and which were recovered, separately by capability. Save further unseen tasks for confirmation of any promising variant.

### Does a precision edit change a deployed answer?

Run each exported GGUF on three GB10 CPU cores with one request at a time and GPU access disabled. Use identical pretokenized prompts, greedy decoding and a three-token cap including the end token. Run the aligned Q2 reference, the mapped placement, weak and seeded random placements, shuffled calibration and full Q4. Check the model digest before loading and after the last response. Verify each completed panel against its prompt and runtime identities before reporting.

First reuse the 20 replication families from the [precision map](reports/cognition.md#which-projections-should-get-four-bits), then use 20 new families from seed 72803166. Each family uses the same six tables for three starts and three requested step counts. Check first tokens, completed exact answers and sets of correct answers that require responding to a change in start or depth. The latter breakdown was added after seeing the first aligned Q2 run. Compare successes lost and gained on the same examples, resampling whole families for uncertainty. Do not infer GPU latency or teacher equivalence from this short CPU test.

## Can the smaller model respond to a premise while it works?

The 1.96B student could read most final digits from the 3.22B model’s supplied work. Test an earlier step. Does the smaller model change its next-token predictions when the question changes and both versions see the same unfinished work?

Use arithmetic, ordering, coordinates and corrected measurements. Generate up to 96 working tokens independently from each member of each pair with the 3.22B model. Stop before the first closing or end token. Present each prefix to both questions. One of those combinations can contradict the question. These mismatches are diagnostic. They never enter the autonomous tests. Keep the generated text, tokens and activations in process memory only.

At the prompt end and every four working tokens, compare the two distributions over the full vocabulary. Include a final shorter interval on early closure and count each position once. Subtract the two prediction vectors for each model. The error in the response to the premise is one quarter of the L1 distance between the two resulting differences. It ranges from zero to one. For each prefix, take up to four positions with the largest total variation between the 3.22B model’s two predictions. Also report the error over all positions and the mean total variation from the larger model on each individual input. Average over positions within each prefix, both prefix sources and then pairs.

On eight discovery pairs, substitute each original feed-forward block in the smaller model, letting the block act on the state it actually receives. Select four layers with the largest reduction in error at the high-sensitivity positions, four others with the smallest absolute effects and a seeded random four from the remainder. Test the three joint substitutions on the discovery pairs and on 16 pairs with different wording and seed. Each joint substitution must reproduce the logits from a temporary physical replacement. Replacing all blocks must exactly reproduce the original 3.22B predictions. Check both fingerprints after rollback. The larger blocks are diagnostic and would increase deployment size.

### Can a fixed-size update recover that response?

Use 48 other training pairs. Keep the same partial work and 3.22B predictions for all four fits. On each side of a pair, minimize the KL divergence from the larger model’s next-token distribution at every valid sampled position. For the paired objective add four times the expected KL divergence between the two models’ estimates of which premise generated a token. Give the premises equal prior probability and average over tokens using the larger model’s mixture distribution. This explicitly rewards learning the effect of the premise even when predictions are dominated by common language. No correct answers are supplied to the fit.

Fit rank-32 updates to the four selected output matrices, with gain two and learning rate 0.00035 for three epochs of 12 batches. Run the ordinary objective on the same sites and the paired objective on the weak and random sites with the same initialization procedure and batch order. Merge into BF16, verify the output intervention against the physical edit on 16 new pairs, roll back the source and reproduce the measurements after a separate reload. Reject any increase in native parameter count, native weight bytes or Q4 file bytes.

Compare reloaded Q4 exports with the 1.96B starting model on routing, supplied evidence, autonomous search and short reasoning. Then run the same 768-token deadline on the 112-pair and 24-game regression panel. Count previous successes lost, teacher successes missed and teacher successes recovered. The 3.22B model is an intermediate source. Matching it cannot by itself establish retention of the 120B teacher’s capabilities.

### Do the four restorations combine as expected?

The four individual scores did a poor job of predicting the joint result on the first eight pairs. Keep the positions selected above fixed. Test all three groups again on another 16 pairs from seed 976247. At the same input, add the four individual changes to the smaller model’s raw logits. Recompute probabilities and the full counterfactual score once on this prediction. Compare that result with adding the four improvements in the score itself and with the observed joint restoration. If the joint score departs from the logit prediction, the nonlinear scoring rule alone cannot explain the mismatch. Also report the total variation between their distributions, since they could have similar scores while favoring different answers.

Reverse the substitution. Replace only the same four blocks in the 3.22B model with the corresponding narrowed blocks, evaluated on the state they receive. Compare the change in response to the original 3.22B model. Check original predictions and both weight fingerprints after removing the hooks. This exploratory follow-up leaves the four training arms unchanged.

## Can sorting change what survives quantization?

Reorder the internal channels of each of the 26 gated feed-forward layers in the 3.43B student. This is a direct weight edit without Theta. A permutation preserves linear separability because it simply renames coordinates. The opportunity comes from a constraint of the deployed quantizer. Adjacent channels share limited precision. Changing which channels share a scale can change how well we represent the same computation.

Apply the same permutation to the 9,216 rows of the gate and up matrices, the columns of the down matrix and its calibration vector. The elementwise gate commutes with a permutation. Multiplication by the reindexed output projection cancels the permutation. Check the inverse on the source arrays and compare the original and reindexed feed-forward outputs on two seeded vectors per layer in double precision. Require relative error below 1e-10. The test uses decoded BF16 weights and does not establish exact behavior on the serving hardware.

Run `./run-ffn-order` after the aligned export. Reproduce the starting Q2_K down bytes in every layer using the same calibration values and local quantizer. Move the already compressed gate and up rows without re-encoding them. Regenerate the down projection from BF16. Reload each export, verify the three moved tensors in each layer and compare all other tensors with aligned Q2. Reject any change in file size.

| Ordering | What gets grouped together |
|---|---|
| Activation energy | Rank by mean squared activation at the input to the down projection, largest first. |
| Weight profiles | Recursively split on the most variable of 32 log RMS output bands until groups contain 16 channels. |
| Dispersed energy | Distribute successive ranks across blocks, giving each group of 16 one channel from each sixteenth of the energy ranking. This follow-up was added after inspecting the first five layers. |
| Random units | Use one fixed random permutation per layer. |
| Whole blocks | Move 256-channel blocks intact. Inverting the block order must recover the original compressed down bytes exactly. |

For diagnostics, average the percentage change in mean squared weight error across layers. Also weight each channel’s error by its observed mean squared activation. This diagonal approximation leaves out correlations between channels. A reduction can coexist with worse reasoning.

Run `CUDA_VISIBLE_DEVICES="" python3 bit_cpu.py --ordered` on the same tokenized questions as the earlier single-user test. Compare both the repeated and new families against the original Q2 order. The main queue separately scores tool use, reasoning and games against the same files and the 120B reference where available. A better score at fixed size can guide later compression. Sorting alone removes zero parameters.

### How often does the model respond to both instructions?

After noticing that correct replies clustered on six steps, add an exploratory check for all 3.43B orders and the 3.22B repacking tests. On each group of tables, take all three pairs of starts and all three pairs of depths. Each combination gives four questions with distinct answers. Each of its four subsets of three requires changing the start and the depth separately from a common question. Count exact successes on identical subsets before and after compression. Count complete sets of four as well. Verify that the three starting routes are consistent at every depth. The 720 trios and 180 sets of four come from 20 independent families and overlap heavily.

A fixed output from the last table succeeds once per family. Picking a fixed output from the requested table succeeds at each depth once. Neither shortcut can solve a trio. Passing a trio does not establish the computation that produced the answers. Check the same comparisons on independently exported files and keep longer reasoning tests separate.

### Should every layer use the same ordering?

Use `./torch-run ffn_response.py` after verifying the five uniform orders. Start with the same discovery triples used in the projection test. In the aligned Q2 model, capture inputs to every feed-forward down projection at the position that predicts the first answer token. Decode candidate weights to BF16 and undo each permutation. Verify that the gate and up rows match the reference and that the intact-block control recovers the aligned down projection exactly. Keep those checks separate from runtime rounding effects.

Measure each candidate’s difference from the BF16 down projection on the same input, including interactions between channels. Use three policies.

1. In each layer choose the smallest mean squared error after subtracting each starting-letter triple’s mean output error. This measures distortion of the response to a changed premise.
2. Choose the smallest error without centering, preserving the overall output.
3. Shuffle the first policy’s choices among layers with seed 145325. Keep the count of each ordering identical.

The original aligned order is an option in every layer and wins exact ties. Freeze all choices before measuring the other 20 families. These are replication families previously used to evaluate other methods. Test the three joint interventions and compare all first-token logits against applying the corresponding changes to the physical weights in the original channel order. Check both rollbacks. Copy all three linked tensors for each selected layer into the deployment, verify every tensor on reload and reject any change in total file size.

Use `CUDA_VISIBLE_DEVICES="" python3 bit_cpu.py --selected` for the independently exported files. Track individual successes lost and gained and how many groups handle all three starting letters. The separate tool, game and long-answer comparisons use the same settings as the uniform orders.

## Can spare channels correct compression error?

Start from the first 3.22B Q4 file. Its 8,352 channels per layer leave a remainder of 160 in groups of 256. Its output projections use Q8_0 in 13 layers and Q5_0 in 13. Decode the deployed projections and use Q3_K for those matrices alone. Extend the width to 8,448. Spend the 96 spare slots in each layer on duplicates of existing gated features by copying the corresponding compressed gate and up rows exactly. Only the new output columns carry a correction. Do not change attention, embeddings or normalization.

Run `./run-ffn-residual` on CPU. Trace the channel indices through the original Fisher selection. For a channel's score, multiply the squared residual in the corresponding projection column by its mean squared activation in the original dense ancestor. That calibration used 65,536 training positions before narrowing and tuning. It is a proxy for current activations. Use the same compressed main projection across four policies.

1. Duplicate the top 96 rows with zero output weights for a padding control.
2. Put each selected column’s original minus compressed weights into its duplicate.
3. Do the same for 96 random rows in each layer, using seed 1419728 plus the layer number.
4. Use the same top 96 features as in the second policy and fit a joint correction to the residual of all columns. Solve the normal equations using their historical second moments and a ridge penalty of 0.03 in feature-standardized coordinates.

Keep the last Q3_K block’s common scale fixed. For each of six spare groups of 16, search all signed scale codes and choose the nearest representable levels minimizing activity-weighted error. Verify the decoded correction and every shared column independently. Reload the four files, compare all 236 tensors against the intended values and recheck the original file digest.

Evaluate the fitted corrections on 32 new pairs in two panels from seeds 1289031 and 1289032. Decode the original Q4 file into BF16 and generate up to 96 working tokens for each question. Cross the prefixes and measure response errors as in the [earlier intervention](#can-the-smaller-model-respond-to-a-premise-while-it-works). Null the extra columns in each expanded model, then activate the corrections by replacing projection outputs. Compare all measured logits against actual weight replacement. Require both rollbacks and check that duplicate selection alone leaves the muted computation unchanged.

Run `CUDA_VISIBLE_DEVICES="" python3 bit_cpu.py --repair` on the short CPU panels, fresh first. The deployment queue scores short tools, reading and reasoning, then runs the 768-token deadline on 112 matched pairs and 24 games. Compare each file with the original and count missing teacher successes. The same number of slots need not have the same effect as the model’s original computation.

### Measure CPU memory and latency

Run `CUDA_VISIBLE_DEVICES="" python3 residual_bench.py` to measure the original and four repacked files in both orders. Start a fresh CPU server with three threads and one slot per run. Warm up once, disable prompt caching, then time a single fixed prompt with 16 generated tokens even if an end token appears. Reject any mismatch in input tokens, actual prefill count or generated length. Read the server’s peak resident memory from Linux before shutdown. The two passes characterize the local machine under load. They do not establish a portable latency advantage.

## Can unfinished teacher groups still supply useful pairs?

The first 120B deduction run finished 98 of 192 training questions in 768 tokens. Each completed answer was legal and correct. Only 12 groups had all four answers. The paired objective compares the change between two matched questions. Its loss does not compare different pairs with each other.

Keep the 12 complete groups and retrieve the six extra intact pairs in each condition from partially completed groups. For the salvage fit, put one extra changing pair and one extra stable pair into each additional group of four. Each pair keeps its own four answer options and both original decisions. Never infer a missing answer from its neighbor. This gives 72 distinct questions. For the repeat control, repeat six complete groups selected by a fixed shuffle. Both arms get the same 72 decisions per epoch, number of batches, optimizer and rank-eight update at the same four mapped sites. Verify that salience selection uses its original discovery split and that no test rows enter training.

This is a follow-up designed after seeing training completion rates. Report the untouched 96-question comparison by whole matched group, individual question, flip and stable pair. Run the original, paired, salvage and repeat comparisons at both widths. If all teacher responses in the original complete groups equal the answer key, the paired and key controls are identical. Check this equality before omitting the duplicate training and evaluation work.

## Can matched activation changes guide physical removal?

The 1.96B mixed cut lost 59 of 67 solved reasoning pairs. Test a smaller cut at the previously calibrated 2.45B width. Freeze the 3.22B teacher-trained student as the immediate reference. Rebuild the earlier mixed statistics from 8,192 common positions and 128 prompts with up to 96 generated tokens. Require exact reproduction of the existing 5,120-channel model's gate, input and output weights at every layer. Keep the generated text in memory and give no answer to the model.

Group two matched pairs from the same skill. Supply each of the four working prefixes after all four questions. At the end of the question and every fourth generated position through 96, including the last available position once, record the inputs to each feed-forward output projection. Compare two pairings on the identical states.

1. For Contrast, subtract the revised state from the initial state for each problem.
2. For Unrelated, subtract the two initial states from one another and the two revised states from one another.

For each layer, sum the outer products of those differences. Scale the result to a quarter of the trace of the original mixed second moment and add it to that moment. Retain 3,840 channels by output energy and 1,280 by the additional error they recover conditional on those 3,840. Refit the output projection with the same ridge penalty of 0.03 as the original mixed control. Physically remove 3,232 channels per layer and reload all edited weights. The 2.45B target removes about 24% of the source parameters, including the effects of unchanged attention and embeddings in the denominator.

Run `./torch-run contrast_width.py`. Check early, middle, late and joint activation substitutions on the existing 16 pairs. Require the joint intervention to reproduce the weight edit and verify rollback. On each of two fresh panels from seeds 4219901 and 4219902, test 16 pairs covering arithmetic, ordering, coordinates and corrections. Cross both generated prefixes with both questions. Require identical logits from the activation substitution and the reloaded child, then remove the intervention and check the original predictions and weights. The primary diagnostic compares error at the four most sensitive offsets per prefix for Contrast against Unrelated. Also report all positions and the distance for individual questions.

Test each standalone Q4 file on tool use and reading, then independently on the same 112 pairs and 24 games as the 120B teacher under the live deadline. These are development tests on known templates. Track teacher successes lost on each skill. A lower error on supplied work cannot establish preserved intelligence.

### How is independent retention checked after export?

On the 288 letter-routing requests, compare each model with the teacher and with the source within the same token budget. Separate two, four, five and six steps. Each family now has four depths and three starts. Score the 1,728 overlapping trios and 432 four-question sets as above. Also count families and the original trios retained, since adding different isolated successes could mask a failure of retention. These are exploratory comparisons on the existing development families. The 24-token test uses direct answers. The 768-token comparison uses native deliberation and is separate from the deadline-controlled general battery.

Run `CUDA_VISIBLE_DEVICES="" python3 contrast_bench.py` after the Q4 conversions. Time all five models on the same three CPU threads in forward and reverse order. Start a new server for each measurement and check the weight digest, input token digest and generated token count. Use the same prompt and timing method as the earlier repacking study. Compare times within a run because simultaneous workloads vary.

## Can an edit follow the activations of one skill?

The earlier relabeled route update solved 271 of 288 in Q4 and performed poorly on unrelated tasks. Test whether a single dense edit can retain the learned operation on route questions and reduce its effect on the rest of the model. Start from the original 3.22B reasoning checkpoint and the 2.45B Unrelated calibration, selected after the earlier deployment comparison. This makes results on the existing 288 routes exploratory.

Run `./torch-run selective_fit.py narrow` and repeat for `core`. Use the same 288 final letters from the 120B teacher with deliberation, one extra copy and one renamed copy, in 72 batches of 12. Require every target to agree with the existing verification and use the teacher responses themselves. Rank-eight updates change query and value projections in layers 4 through 9 with the same optimizer, schedule and seed as the early edit. Check the source fingerprint after removing the adapters.

Run `./torch-run selective_edit.py narrow` and repeat for `core`. Each layer measures three uncentered second moments of its original inputs to the query and value projections, excluding padding. T covers 72 training routes and 72 renamed versions. E covers 128 evidence requests. W covers 32 questions and their own first 96 working tokens up to closure. Each moment is divided by the number of valid positions in its category. Keep working text in memory only.

For a trained update 2BA, choose a replacement right factor U that minimizes the squared change from A on T plus the average squared response of U on E and W. Add a ridge penalty of 1% of the mean diagonal of T + (E + W)/2. Solve U[T + (E + W)/2 + ridge I] = AT by Cholesky decomposition. Preserve the left factor B and merge 2BU into the original weights. Compare against 2BA and a control that rescales each of the twelve original updates to the matching Frobenius norm before BF16 rounding. Rescaling can increase or decrease the norm.

On separate sets of 72 routes, 64 evidence requests and 16 questions with supplied working prefixes, check local effects on the fixed inputs and the next-token distribution with all layers changed. Require replacement of projection outputs, physical edits and reloaded checkpoints to yield identical final-position logits. Verify the original logits and parameter fingerprint after rollback. No transformation or adapter runs at inference.

Export the three updates at each width with identical Q4 settings. Compare against the same starting file on complete routes, reading, independent research, short pairs, the 768-token live reasoning pairs and interactive games. Track matched losses, including prior successes shared with the teacher. The same tests on independent inputs are necessary before drawing conclusions about generalization.

## When should a revised instruction change the answer?

Freeze the six edited files and two starting files. Use `route_revision.py` with seed 7102846 to generate 16 maps with seven tables and three different starts. Rotate the three destinations in table four without changing anything else. For each start, ask the same question before and after the rotation at both three and six steps. Step three is new to the training procedure. The seventh table is always irrelevant. There are no demonstrations or intermediate answers in the prompt.

Use fresh conversations and require the exact final letter. Count a stable pair only if both three-step answers are correct, a changed pair only if both six-step answers are correct, and a complete set only if all four are correct. Report all twelve answers correct for a map separately. Reusing the first answer after every change could score 144 of 192 even with zero complete sets. The 48 starts share 16 maps. Resampling must keep maps intact.

Pin the generated panel and student tokens by digest. Use the same 24-token direct and 768-token deliberation limits for the exported students and the local 120B teacher. Record the answer, completion status and length privately. Reject a run with altered prompts, model identity, order, token limits or incomplete records. Compare matched successes at each deadline separately.

## Can we organize a model after it learns the rule?

Take the full 3.22B update that solved 37 sets of four at the 24-token deadline. Freeze the deployed Q4 file. Run `./run-trained-order` to change only the feed-forward projections in the 26 layers. First require the deployed gate, up and down tensors to match the untrained Q4 parent exactly. This permits reuse of the parent's verified compressed projection for the original-order and whole-block controls. Preserve all trained attention tensors byte for byte.

Order channels by decreasing input energy at the down projection, using the diagonal of the earlier second moment from 65,536 calibration tokens. Select the right coordinates using each layer’s original channel IDs. This is an estimate from an ancestor, with no answers or activations from the evaluation maps. Apply the same permutation to gate and up rows and down columns. Check the inverse on all three projections before reducing precision.

Pad 8,352 channels to 8,448 so 256-channel groups fit. The 96 extra outputs have zero downstream weight. Store the down projections in Q3_K for all three files. In the whole-block control, randomly permute 32 intact groups in each layer and leave the last partial group in place. Require exact inverse recovery of every decoded weight in this control. Reopen all three files, verify each matrix and recheck the source.

Measure changes to complete sets of four, decisions with supplied evidence, independent search, unaided reasoning pairs and games. The first comparison on the 16 maps is conditional on choosing this parent after seeing its score. A new sample is needed for a generalization claim. Report parameters, bytes, runtime buffers and elapsed generation time separately. Padding increases parameter count even if the file shrinks.

### Moving the changed instruction

After freezing all three compressed files, use `moving_revision.py` with seed 7213395. Test 24 previously unused maps. The earlier question, changed table and later question occur at steps (1, 2, 5), (2, 3, 4), (2, 4, 6), (3, 5, 6), (4, 5, 5) and (2, 6, 6), four maps each. Keep the seventh table irrelevant in every case. Require 288 unique prompts, with no maps shared with the earlier evaluation or training panels. Independently verify the solutions from the rendered prompt in the test suite.

Compare the initial 3.22B student, the 2.45B and 3.22B full updates, all three compressed files and the 120B teacher. Use the direct 24-token deadline. Count matched losses throughout. Estimate uncertainty of the difference in complete sets by resampling 24 maps with replacement 2,000 times. Each map carries three starts with four answers each. These comparisons are exploratory.

### Holding the answer fixed as the edit moves

The six conditions above vary which step changes, where to stop and which maps are used. To disentangle these factors, freeze the files and generate 32 independent maps with seed 193781 using `matched_positions.py`. Request steps two and six of each map for all three starts. Make two equivalent changes to the original map. First rotate the destinations at step five. Then return to the original map and change only step six so that every start reaches exactly the same destination as under the first edit. With transitions F and G at steps five and six, the second edit uses G′ = G ∘ F′ ∘ F⁻¹.

Ask six separate questions for each of 96 starts, with the two original answers shared across the matched comparisons. Require all four answers for each changed location and all six for a complete set. Score the original trained Q4, the three compressed orders and the 120B teacher independently at 24 tokens. Track which complete sets the compressed versions lose by location. Reserve these 32 maps for measurement only.

### Equal time to deliberate

Repeat the 24 moving-correction maps with 768 tokens per reply for the teacher and all six students. Pin the longer student inputs separately. Compare each student to the teacher at the same deadline and track unfinished replies. The queued teacher process can reuse its loaded weights after the matched-position test. A separate job resumes the longer test if the shared process exits between panels.

## Can we change individual three-bit values to preserve a decision?

Start with the trained 3.22B Q4 file as the reference and its 1,858,489,248-byte version sorted by activation energy as the file to edit. Keep all scales, padding, ordering, attention and other weights fixed. Change only the three-bit signed levels of the feed-forward output projections. Run `./torch-run code_fit.py` locally. The new calibration and replication seeds are 9743512 and 9743513.

Reconstruct the trained Q4 weights in BF16 and capture the input to each output projection. The calibration panel has 96 route questions, 96 evidence requests and 32 unaided reasoning questions. Route pairs change one transition. Evidence pairs change the requested period without changing the report or remaining calls. For each pair of reasoning questions, generate up to 48 working tokens independently, then give the same partial work to both members. Capture each question at offsets 16 and 48 or at the last available position for a shorter prefix. Store no working text. This gives 128 observations of reasoning in progress. Evaluate the same design on disjoint inputs.

Within each layer and domain, divide the matrix X of observed inputs by its Frobenius norm. The ordinary objective sums the squared errors in the predicted projection outputs across the three domains. The paired objective adds an equal term for differences between the two inputs in each pair, with the differences normalized separately. The unrelated control uses the same inputs but shifts the second members across pairs within a domain. This compares the value of the pairing while keeping the file and search budget fixed. Edit counts can vary.

In the sorted channel order, let E be the difference between the current quantized weights and the decoded Q4 reference, and let X include the normalized inputs for one objective. For each output row compute the residual E Xᵀ. For each column consider one step in the direction opposite the derivative with respect to its integer level, restricted to −4 through 3. Compute the exact single-coordinate gain using the diagonal of XᵀX. Propose the best positive move in each 256-channel group. Accept the combined moves for a row only if recomputing its full squared residual shows improvement. This keeps interactions between proposed moves in the acceptance test. Repeat six times.

Require a byte-exact round trip before editing and exact agreement with the independent GGUF decoder afterward. Check the source hashes and every output file on reload. For the activation check, invert the channel permutation and omit the 96 unused slots. Replace all 26 projection outputs on their current inputs, then independently replace the physical matrices. Require identical last-position logits, recover the Q4 logits and verify the parameter fingerprints after restoring both Q4 and native weights. BF16 reconstruction and GPU execution of the packed file have different numerical behavior.

After export, repeat the matched-location test and the separate reasoning, evidence, search and play checks. Score what the sorted file loses or recovers relative to the larger trained parent. These repeated decisions measure retention on development panels. The independent replication tests internal responses only.

## Can the model identify which source is missing?

Use `evidence_choice.py` to give all models the same pinned MCP access to the local catalog and historical USGS records. Check every response against the earlier source snapshot. For each of 12 exhibits, ask two opposite comparisons under four starting conditions. Give no records, the observation alone, the exhibit card alone, or both records. The system describes the tools and the evidence needed. It supplies no lookup sequence or sample answer. An autonomous run has up to two calls followed by a decision. The next request includes the previous action and its actual result. A model may answer early. Execute only valid calls to the two tools with recognized arguments. Log the source and key privately.

Require both pieces of evidence before awarding a correct decision. Check the comparison, the catalog card identifier and the measured magnitude. For minimal success require exactly the missing calls in a justified order. This requires the exhibit card before choosing a month when both are missing. Pair the two comparisons, then require all four starting conditions for the strongest test. A well-formed answer submitted before obtaining the evidence fails even if the guess happens to be right. Compare the 24-token direct and 768-token deliberating modes separately for every turn.

These are new combinations of previously used records, prompts and histories. They measure selecting known sources from a fixed interface. They cannot establish open-ended research ability. The USGS endpoint uses a frozen snapshot for identical observations. This study does not send private benchmark questions to an external service.

## Which layers decide whether to request a missing observation?

Start from the trained 3.22B Q4 file. Within each feed-forward layer, sort the channels by their activation energy on the original calibration data. Apply the permutation to the gate and up rows and the matching down columns. Verify that undoing the permutation restores the weights before quantization. A permutation alone preserves the same linear decision boundaries. Grouping different channels together can change the rounding error when those channels share quantization scales.

Use the sorted Q3_K down projections as the reference. Prepare Q4_K and Q2_K alternatives for every layer from the trained Q4 file before rounding to three bits. Keep the original attention weights. Restore native channel order for the activation study. Check that spare inputs have zero down weights.

1. Pair each question with a version that supplies the missing observation. Keep the catalog card fixed. Use six alternating exhibits, two comparison directions and a threshold of 6.5 for selection. Reserve the other six at 7.5 for replication.
2. For each of the 52 alternatives, replace the output of one projection by applying the candidate weights to the same incoming activation. Measure the log probability of preferring the right kind of action, conditioned on the candidate first tokens for lookup and answer. Give equal weight to asking when evidence is missing and answering when present. A partial word can match this proxy.
3. Select three higher and four lower precision layers by maximizing the sum of the measured changes with disjoint assignments. Compare against minimizing activation-weighted projection error and a seeded random choice with identical storage. Remeasure all seven together. Check that actual weight replacement reproduces the intervened logits and rollback restores the previous logits. Check every tensor of each independent export.
4. Run the complete tool loop on the deployed files. Require the correct month, sufficient evidence, the right comparison, card and measurement, and no extra lookups. Score both directions together. Repeat with changed wording and thresholds of 6.75 and 7.25. These tests reuse twelve records. Check the independent six-answer rule task, the reasoning panel and interactive play for regressions.

For the [ordering comparison](reports/cognition.md#does-the-deployed-file-actually-call-the-right-tool), keep the precision of every layer and the file size fixed. Cross sorting the seven reassigned layers with sorting the nineteen unchanged layers. Re-encode each unsorted reassigned layer from the trained Q4 source. For each layer, move its three projections as a unit. The four files allow us to test whether the effect of sorting one group depends on sorting the other.

Repeat the same four sorting conditions with all down projections at Q3_K. These files use 202,752 more bytes than the mixed-precision files. Compare the effect of moving each group within each precision schedule. The second crossing was added after the first mixed-precision results. The twelve exhibits were already familiar, so this comparison is exploratory.
