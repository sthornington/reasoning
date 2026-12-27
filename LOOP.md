# Do extra layer visits help at one token?

[Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) was trained with three visits to its middle twelve layers. Thinking Machines also trained a separate research model with a variable pass count. [Ash’s Thinkingless adapter](https://huggingface.co/Ash-Eriga/Inkling-2-Mini-Thinkingless) edits five attention output projections of an already recurrent model. Those are distinct interventions. A shorter transcript can come from skipping work or from completing it internally. Correct decisions at a fixed output budget, elapsed time and deployment costs can distinguish the outcomes.

## Experiment specified before the first result

Use the dense 3.22B archive student trained with answer keys after the earlier teacher transfer. The test concerns reuse of weights in this existing student. It does not establish the effect of recurrence during pretraining.

Each puzzle is a random sixteen-station directed cycle. Two questions share a shuffled edge list, a number of moves and two candidate destinations. Change only the starting station. The two paths are disjoint and the correct destination flips. Give both models one unrestricted next token with a response prefix. Accept just the correct letter after trimming and case folding. An immediate end token is a failure. The primary score requires both questions correct. Always choosing the first option scores zero pairs. Independent uniform guesses between the two options would average 25%.

* Fix the window length at six blocks. Test zero-based starts 4, 10 and 16 on 48 calibration pairs, disjoint from training and scoring. At each start replay the six layers once, scaling each revisited residual update by 0.25. Select the smallest mean target-token negative log likelihood. Also measure an unscaled replay and amplification of the original updates by 1.25. Neither enters selection.
* Check the weights and initial predictions after restoring the graph. Keep a separate key/value cache per visit. Share every projection and its training update across visits. Recheck cache lengths and compare cached and full-prefix predictions.
* First screen the unchanged weights with each of the four layouts. Train single pass, gated replay and amplified single pass on exactly the same 1,280 routing questions at one to four steps, 320 previous problems and 320 archive actions. Use rank-eight query and value updates, two training seeds, batch 16 and one pass over the examples. Merge once per physical projection. Reload, check the fingerprint, restore the recorded execution plan and score again. Also remove replay after fitting and measure the same weights with one pass.
* Compare 320 new pairs, then 320 more with a new phrasing. Each split has 64 pairs at each of one, two, three, four and six moves. Report six moves separately because training stops at four. Compare successes and losses on identical pairs. Check 283 previous development problems and 120 archive tasks. Any loss matters.
* Replay raises decoder visits from 26 to 32, a 23% increase, with unchanged unique parameter count. A latency comparison must include the prompt. Time the 640-question batched run following warmup. This measures throughput on this GB10. The teacher uses a different runtime. A gain at one token can still cost more time.

The checkpoint contains the original dense architecture with merged projections and a separate local execution plan. Loading the weights alone omits the repeat. A positive result would motivate training shared blocks in a smaller model against the larger teacher and measuring matched wall time. Success requires transferable gains, including on independent reasoning and tool use.

## Reproduction

Run `./run-loop` for the scan, unchanged weights and both training seeds. Run `./run-loop-teacher` for the 120B comparisons. Both acquire the same GPU lock per process. The teacher uses the short-context runner with a memory fraction of 0.72 and the host-memory guard. The [aggregate results](reports/loop.md) include separate warm single-query timings and peak allocated Torch memory during student batches. Regenerate with `python3 inquiry_report.py` and `python3 publish.py`.

## Can the learned operation move without the loop?

The first routing runs changed both the map and the phrasing across splits. The next test uses exactly the same 320 new pairs under both phrasings. The teacher sees both with the same one-token budget. Each prompt can produce any token. A pair still requires both correct. The primary comparison uses the number of pairs correct under both phrasings, out of 320.

Use the replay-trained student with the extra visits switched off. On 48 separate calibration pairs of two to four moves, replace the query and value projection outputs of one block at a time with what the starting model would produce on the same hidden state. For every question measure the logit of the correct destination minus that of the other offered destination. Take the mean of both margins in a pair to cancel any constant preference for one destination. Rank blocks by how far this margin drops during intervention. Check that removing the hooks restores the original logits.

Freeze the six highest-ranked blocks for seed 1917. Check the ranking on new calibration maps and on the 7093 checkpoint. Use the same frozen choice for both seeds. Transplant only those six blocks’ query and value updates into the starting student. Compare with the six weakest, six random blocks, six largest updates by weight norm, the six repeatedly visited blocks, and all blocks except the selected six. Include the original student, all updates and the single-pass training control. Recheck the original weights after each edit. Measure earlier reasoning and independent archive decisions, including lost successes.

This is a test of where the training changes matter. The experiment leaves all original 3.22B parameters in place. A smaller update alone does not shrink the deployed model.
