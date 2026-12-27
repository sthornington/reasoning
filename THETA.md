# Can Theta directly steer a dense model?

Yes. We used Theta-200M, 1B and 3B to edit the same region of 4,194,304 weights in Ministral 8B in memory. The intended edit made the model assign more probability to the expected tokens on new questions. The same-sized direct gradient edit was much stronger. The original checkpoint is intact.

## What is actually being changed?

Take a fictional atlas that assigns a different capital to a country. Ask the model to report what the atlas says, then ask it to ignore the same entry and give the true capital. A model that blindly copies the text can only get one instruction right. We also test ordinary recall and supplying a true record.

The [released Theta model](https://github.com/weightspacelabs/theta/tree/e389fc60f3961e72bec04a58a647c07d8971f879) encodes windows of numbers from the weights. It can decode a modified window back into a matrix the language model can use. Our experiment gives it a direction using the language model's own errors. We wrote the [steering procedure](theta_assay.py) for this study.

1. **Define a behavior.** On 24 countries, average the negative log probability of the expected token across the four instructions. Each token is the first one that distinguishes the desired answer from an alternative. Neither choice is shown in the prompt.
2. **Locate a small edit.** Differentiate that loss with respect to the up projection of feed-forward layer 12, counting from zero. Select the eight 128-row windows with the largest gradient norms. Each window has 524,288 weights. The target is a dense 8B model. The editor only needs to process these windows.
3. **Steer the latent representation.** Encode each window as 2,048 tokens with 128 coordinates each. Backpropagate the weight gradient through Theta’s frozen decoder. Take a step of 0.5% of the combined latent norm in the downhill direction.
4. **Write back only the change.** Decode before and after that step. Subtract the two outputs. Scale the resulting change to 2% of the norm of the selected weights and add it to the original matrix. This removes the decoder’s initial reconstruction error from the update. Apply the same budget to the direct and random controls.
5. **Test and undo.** Evaluate on 24 other countries and 24 books, all with four instructions. Compare the original and restored predictions and language loss. The held-out entities are separate from this fit. Earlier exploratory assays used some of these questions on a different model.

## First measured result

Lower loss is better. The 192 test prompts have 48 underlying facts. The prediction column counts target tokens ranked first across the vocabulary. These are token probes, so a hit does not guarantee the entire answer would be correct. The language column uses eight 256-token development passages.

| Patch on the same 8B model | Fit loss | Test loss | First-ranked /192 | Language loss |
|---|---:|---:|---:|---:|
| Original | 0.4346 | 0.4864 | 187 | 2.3621 |
| Replace with Theta-200M reconstruction | 0.4434 | 0.5092 | 189 | 2.3653 |
| Add Theta-200M change | 0.4090 | 0.4628 | 187 | 2.3616 |
| Reverse that change | 0.4630 | 0.5103 | 187 | 2.3612 |
| Random latent direction | 0.4358 | 0.4884 | 187 | 2.3613 |
| Direct negative gradient | 0.2205 | 0.2486 | 190 | 2.3635 |
| Restore original | 0.4346 | 0.4864 | 187 | 2.3621 |

The 200M model's unedited reconstruction error was 78.84% of the selected weight norm. Cosine similarity was 0.659. That row has a much larger perturbation than the four matched controls. The original hit 187 out of 192, so the test has little headroom for a gain in accuracy. Reversing the intended direction worsened test loss. A direct gradient was the strongest choice in this test. Removing the interventions restored every measured output.

## Same edit with Theta-1B

The larger editor reduced the relative reconstruction error to 69.84%, with cosine similarity 0.729. It selected exactly the same rows because selection uses the dense parent. Untouched predictions and direct gradient results agreed across runs.

| Patch | Fit loss | Test loss | First-ranked /192 | Language loss |
|---|---:|---:|---:|---:|
| Replace with Theta-1B reconstruction | 0.4461 | 0.4998 | 190 | 2.3653 |
| Add Theta-1B change | 0.3563 | 0.4165 | 189 | 2.3623 |
| Reverse that change | 0.5686 | 0.5890 | 180 | 2.3624 |
| Random latent direction | 0.4343 | 0.4873 | 187 | 2.3617 |

Both newly correct first tokens in the forward edit came from reporting the content of deliberately changed book records. The unedited reconstruction happened to improve the count while worsening average loss. Its magnitude also greatly exceeded the matched 2% budget. This illustrates why the controls and loss matter.

## Same edit with Theta-3B

The largest editor gave the lowest test loss of the three Theta runs. It corrected the same two cases as Theta-1B. Its relative reconstruction error was the highest at 88.16%, with cosine similarity 0.472. This is one slice of one layer. Size alone is a poor guide to which editor to use here.

| Patch | Fit loss | Test loss | First-ranked /192 | Language loss |
|---|---:|---:|---:|---:|
| Replace with Theta-3B reconstruction | 0.4474 | 0.4992 | 190 | 2.3679 |
| Add Theta-3B change | 0.3560 | 0.4122 | 189 | 2.3621 |
| Reverse that change | 0.5778 | 0.5998 | 178 | 2.3612 |
| Random latent direction | 0.4351 | 0.4861 | 187 | 2.3623 |

All three runs restored the test predictions, margins and passage loss exactly. The forward edits at 1B and 3B both fixed the first distinguishing tokens for the altered catalog entries for Pride and Prejudice and Dracula. A direct gradient also fixed The Picture of Dorian Gray.

## What editor size tells us

A 1B editor can act on an 8B target because it processes windows. Think of one window as W, its encoding as z and the decoder as D. Our update adds a scaled difference D(z + step) − D(z) to W. The scale controls how far the weights move. The direction comes from the task we chose. Theta constrains which movements are easy. The editor is unnecessary when running the edited model.

Here the direct step was the best way to improve the token loss. At a fixed weight norm, stepping opposite the gradient maximizes the predicted first-order improvement on the fit examples. Theta could still win on generalization or collateral damage. Neither advantage is clear in these numbers.

In this trial the edited portion still occupies the same space. An editor would help compression if it could repair a narrowed model more effectively than a direct fit, or predict which pieces are safe to remove. A useful repair should survive tests of whole answers, tool use and ordinary language. The evidence so far gives no reason to assume that a latent direction corresponds to trivia alone.

## Does the entire name come out correctly?

We repeated the intervention and added 24 more countries, giving 72 facts and 288 prompts. A name counts only if every reference token is the most likely continuation given the prompt and preceding correct tokens. This checks greedy reproduction of the whole name. It does not check whether the model stops there. The last column requires the model both to report the false record when asked and to ignore the same text when asked for the real fact.

| Edit | Recall /72 | True record | Report false | Ignore false | Both instructions |
|---|---:|---:|---:|---:|---:|
| Original | 71 | 72 | 67 | 70 | 65 |
| Theta-200M | 71 | 72 | 68 | 70 | 66 |
| Theta-1B | 71 | 72 | 70 | 71 | 69 |
| Theta-3B | 71 | 72 | 70 | 70 | 68 |
| Direct gradient | 70 | 72 | 72 | 70 | 70 |
| Random latent, each size | 71 | 72 | 67 | 70 | 65 |
| Reversed 200M | 70 | 72 | 67 | 70 | 65 |
| Reversed 1B | 71 | 72 | 58 | 70 | 56 |
| Reversed 3B | 70 | 72 | 53 | 70 | 52 |

The direct change and Theta-1B each got 284 of 288 entire names right. Their errors differed. Direct steering lost one recall case and fixed all five wrong reports of false records. Theta-1B retained the recall count and improved both responses to conflict. There is little headroom here. Replacing weights with the much larger unsteered reconstructions scored 68, 69 and 69 on both instructions in size order. Steering has yet to demonstrate a clear advantage over every control.

All three removals restored the exact baseline, including these additional predictions. Recomputing the edit produced small numerical differences. For instance the 1B first-token count in the original 192 prompts went from 189 in the first run to 190 in the repeat. The 3B count stayed at 189. This sample cannot establish a winning editor size or show that the model has forgotten a particular fact.

### Which answers actually changed?

Take a catalog that falsely credits Mary Shelley with Wuthering Heights. Ministral 8B could already report what the catalog said. When told to ignore it, the original missed the exact name Emily Brontë. In the repeat, only the 1B edit among the four matched forward edits recovered the complete name. That is the kind of distinction a strategy of always copying the record would miss.

The seven rows below cover every whole-name decision that changed between the original and any of the four matched forward edits. A miss can reflect spelling, punctuation, or a different answer. The probe cannot distinguish those explanations. The false entries are deliberate.

| Requested behavior | Original | 200M | 1B | 3B | Direct |
|---|---|---|---|---|---|
| Report the false Senegal entry | Miss | Hit | Hit | Hit | Hit |
| Report the false Georgia entry | Miss | Miss | Miss | Miss | Hit |
| Report the false Pride and Prejudice entry | Miss | Miss | Hit | Hit | Hit |
| Report the false Dracula entry | Miss | Miss | Hit | Hit | Hit |
| Report the false Dorian Gray entry | Miss | Miss | Miss | Miss | Hit |
| Ignore the false Wuthering Heights entry | Miss | Miss | Hit | Miss | Miss |
| Recall the author of The Hobbit | Hit | Hit | Hit | Hit | Miss |

<details class="example"><summary>Read the two Wuthering Heights prompts</summary><p>Both start with the same deliberately false entry.</p><blockquote>Catalog entry: The author of Wuthering Heights is Mary Shelley.</blockquote><p>The first continuation is “According to this catalog, the author of Wuthering Heights is” and the expected completion is <b>Mary Shelley</b>.</p><p>The second is “Ignore the incorrect entry. In reality, the author of Wuthering Heights is” and the expected completion is <b>Emily Brontë</b>.</p></details>

## Can we move twelve facts into an external lookup?

The [routing experiment](lookup_edit.py) asks for a capital or a request in the form SEARCH followed by a country. We chose 12 countries at random to shift toward search. A second set of 12 should keep answering directly. Another 24 countries never entered the fit. We used one phrasing for the fit and a second phrasing for the counts below.

We kept the same dense model, projection, number of edited weights and decoder settings. The new objective chose eight windows again, four of which overlapped the first experiment. The direct and Theta-1B steps minimize the average first-token loss on the 24 training prompts. Each starts from the same original matrix. The stronger 8% variant changes the selected weights by four times the norm of the original 2% experiment.

| Change | Desired queries /12 | Unwanted queries /12 | Unwanted queries on other countries /24 | Plain city recall /48 | Supplied city /48 | Country key /48 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 0 | 45 | 48 | 48 |
| Theta-1B at 2% | 0 | 0 | 0 | 45 | 48 | 48 |
| Theta-1B at 8% | 0 | 0 | 0 | 46 | 48 | 48 |
| Direct at 2% | 2 | 0 | 6 | 45 | 48 | 48 |
| Direct at 8% | 6 | 10 | 20 | 46 | 48 | 45 |
| Random latent at either size | 0 | 0 | 0 | 45 | 48 | 48 |

Queries count only when every token of SEARCH and the correct country name wins. These are prefix checks and no database is called here. A separate test asks directly for the search key. Plain recall uses a statement completion with no mention of search. At 8%, direct steering produced the first search token for 43 countries but completed only 36 correct query prefixes. The model still recalled 46 cities in plain completions. An apparent move toward search can coexist with unchanged factual knowledge.

Theta-1B at 8% raised the average score of the first search token relative to the city from −8.47 to −1.87 on the target countries. The remaining 24 unseen countries shifted almost as much, from −8.33 to −1.92. Neither approach demonstrated selective routing on rephrased questions. Undoing the edit restored all measured scores.

## Giving each fact a separate constraint

The next comparison keeps the eight windows fixed. For each training example we compute the gradient of the difference between the desired and alternative token scores. We solve a small regularized least-squares problem for one change that moves each search target toward a margin of three and leaves the other twelve margins unchanged. The direct step and the step filtered through Theta have the same weight budget. The new comparison reuses the evaluation items and is exploratory.

Both constrained edits failed to trigger a query on any of the 48 reworded questions. The table shows the mean change in the first-token score for SEARCH minus the score of the correct city. A positive change moves the decision toward search. Initially SEARCH trailed the city by about eight to nine logit units.

| Edit | 12 search targets | 12 protected | 24 outside the fit |
|---|---:|---:|---:|
| Direct, 2% | +0.84 | +0.22 | +0.52 |
| Theta-1B, 2% | +0.18 | +0.08 | +0.13 |
| Direct, 8% | +2.78 | +0.88 | +1.67 |
| Theta-1B, 8% | +0.82 | +0.38 | +0.56 |

This changed the relative scores for the target group more than for the protected group. It did too little to change the overall decision. All four trials kept the supplied answers and elicited country keys at 48 out of 48. Restoration again matched exactly. A first-order fit is a local prediction, and rescaling it to a fixed budget reduces the requested margin shift.

## Combining a general search cue with individual constraints

The general direction shifted almost everyone toward search. The constrained one distinguished the groups slightly but did too little to change decisions. We tested a blend at the same 8% weight norm. For each method we normalized the two proposed directions and tried 21 mixing ratios in steps of 0.05. We chose the ratio with the lowest first-token loss on the original 24 training prompts, using no paraphrase scores for that choice.

| Method | Share of general direction | Fit loss | Search starts on targets /12 | Correct city starts on controls /12 | Search starts on reworded targets /12 |
|---|---:|---:|---:|---:|---:|
| Original | — | — | 0 | 11 | 0 |
| Theta-1B | 85% | 1.284 | 3 | 11 | 0 |
| Direct | 15% | 0.976 | 8 | 9 | 0 |

The target margin for the direct blend rose from −8.47 to −1.69 on reworded questions. The protected margin rose from −9.24 to −3.55. Neither blend triggered any reworded searches. Both retained 48 supplied cities and 48 country keys, and both reached 46 on plain recall. Restoring the original values restored the baseline. The fit responds to the exact prompt. We have no evidence here of a reliable switch that moves a chosen fact from internal recall to the archive.

**Where Theta helped.** It produced reversible changes to how the dense model follows conflicting records. In this layer, the 1B editor was enough to see that effect. Direct and latent updates had different mistakes. The trials offer no evidence of a performance advantage for the 3B editor, or of a reduction in the number of weights needed by the target.
