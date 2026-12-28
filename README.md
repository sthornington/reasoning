# Conserving intelligence in a local model

**[The objective is to conserve intelligence](MISSION.md).** Distill a huge open-weight teacher into a local dense model that reasons equally well, understands research, knows where to look and makes equally grounded decisions. Minimize deployment size while preserving these abilities. Factual recall is outside the objective.

The long-term target is a teacher with at least one trillion parameters and a student that runs on a MacBook or Mac Studio. [The 120B study](CONDENSE.md) tests an intermediate step. [Transfer results](reports/transfer.md) and the [portable launcher](MAC.md) document the 3.22B student's progress and limitations.

[The research note](RESEARCH.md) explains the hypotheses, Cale audit and proposed training experiments. See [results and kernel timings](RESULTS.md) for unmodified models, reversible tests of factual recall and physically compressed copies.

Start with the [24-hour research plan](PLAN.md) and the [weight-space analysis](WEIGHT_SPACE.md). The latter evaluates Theta, CrossGMN and five related approaches and describes the controls required before attributing a function to a weight.

The starting checkpoint for the 120B experiment is in `.local/core/p8352/model` on the GB10. Read the [distillation log](CORE.md), [fresh comparisons](reports/audit.md), [earlier held-out results](reports/validation.md) and [Theta experiments](THETA.md). The model and training data stay on the workstation.

```bash
./torch-run ask_core.py .local/core/p8352/model --demo
```

## Current experiments

The [compression report](reports/width.md) tracks the local queue, physical exports, matched restoration tests and per-capability losses. The [routing report](reports/loop.md) compares repeated computation with a single pass. See the [intervention protocol](ACTIVATIONS.md) for replication, rollback and local loading instructions. The research models and individual responses stay on the experiment machine.

## Pilot

The frozen development set uses 50 two-hop [MuSiQue](https://arxiv.org/abs/2108.00573) questions from the [answerable development split](https://huggingface.co/datasets/bdsaglam/musique/tree/22873a405dd809893b22ada0b499299fb612d2df), 50 generated two-record book and author questions, and 50 self-contained date arithmetic controls. The local SQLite FTS5 corpus contains 21,250 distinct passages, including distractors. Each generated book needs a catalog lookup and then an author lookup under a pen name. The comparison uses the same examples for both models.

| Condition | Input |
|---|---|
| closed | Question alone |
| supplied | Both supporting records |
| bm25 | Top four results for the original question |
| search | Up to two model-generated keyword queries with two results each |
| changed | Publication date shifted five years, other supplied facts unchanged |
| missing | Author record withheld, with no tools and an explicit option to abstain |
| staged | Separate follow-up forcing two model-generated keyword queries before the final answer |
| replay | Other model’s selected records without its answer |

Each main run has 550 scored outcomes. The controls use only the closed condition. Changed and missing apply only to the fictional set. Independent search can end early. The direct baseline uses greedy decoding, 48 generated tokens per call and a closed thinking block for both models. A separate `--think` run enables extended generation. These modes measure different behaviors. A direct answer baseline alone does not measure long-form reasoning capacity.

Scores use normalized exact match with MuSiQue aliases. An unfinished response fails even if it contains the answer. An abstention is correct only for the missing condition. The closed and single-query fictional scores measure access to facts, not whether guessing was preferable to abstention. Report the latter separately. Support counts refer to the designated records. Other passages can sometimes supply equivalent information. These template-based tasks are diagnostics and should stay out of training.

## Reproduce locally

The runner uses Python 3.12, curl, uv and Docker with NVIDIA GPU support. Model files live under `~/.cache/reasoning/models` at pinned revisions. Each download verifies file digests before making files available. Scripts use offline containers during inference. The student wrapper defaults to this workstation’s existing `galaxy:26.11` image with CUDA-enabled PyTorch. Set `TORCH_IMAGE` for another compatible environment. Extra Python packages are installed only under `.local/extra`. The teacher wrapper uses the vLLM image recommended on [NVIDIA’s model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4#vllm-on-dgx-spark).

```bash
python3 -m unittest -v
python3 tasks.py
uv pip install --target .local/extra --no-deps transformers==5.27.1 accelerate==1.16.0 huggingface-hub==2.8.0 kernels==0.19.3
python3 download.py student
./torch-run infer.py student
./torch-run pilot.py student --with-staged
python3 download.py teacher
./vllm-run infer.py teacher
./vllm-run pilot.py teacher --with-staged
python3 report.py
```

The optional `--staged` pass separates writing queries from deciding whether to search. It adds 100 scored outcomes and uses the same limits of two queries with two retrieved passages each. For a smaller diagnostic use `--n 5` for five problems per domain. Results append to `.local/results/` after each completed case and reruns skip existing cases. Use a new output directory when changing the protocol. For a paired comparison, run each model with `--replay` and the other model’s JSONL file. Only the retrieved passage IDs are read for replay. Run teacher and student sequentially on shared-memory hardware.

## GPU kernel comparison

The [inference optimization brief](OPTIMIZATION.md) analyzes padding, cache reuse and the next student and teacher benchmarks. The [CPU batch audit](batch_audit.py) replays the saved lengths and search trajectories.

The reference student uses PyTorch SDPA. The optional faster path adds three pinned kernels. Only the fetch step needs internet access. The inference containers run offline. Run the benchmarks while the GPU is idle. The first uses normal stopping, the second forces 48 generated tokens per prompt to isolate speed at a fixed workload. Both exclude loading time.

```bash
./fetch-kernels
./torch-run benchmark.py
./torch-run benchmark.py --fixed
./torch-run pilot.py student --kernels --with-staged
python3 report.py
```

The `--kernels` option writes distinct files and the report compares overlapping task IDs and conditions. Keep the same backend on both sides of a weight-edit comparison. NVIDIA's teacher uses vLLM with Marlin for its experts and has its own kernels in the vLLM image.

Use `./torch-run pilot.py student --think --n 10 --batch 24` for a longer reasoning diagnostic. This appends the model's bundled reasoning instructions to the task directive and allows up to 1,024 generated tokens per call. It changes both the prompt and the budget. Only final text and token counts are kept from generation. A smoke test checks two known answers before scoring.

The wrappers use Linux `flock` to run one inference container at a time on the shared GPU. Two follow-up checks use separate output files.

- `./torch-run pilot.py student --wording` pairs the original fictional search prompt with a version omitting only the integer-only instruction.
- `./torch-run pilot.py student --kernels --grouped` sorts the initial prompts by domain, condition and character count to reduce padding. It uses the same batch size of 16 and appends search follow-ups to the queue in arrival order.

## Search and representation learning

The [JEPA brief](JEPA.md) connects the pilot to training a model to predict the kind of evidence a proposed search will return. For a simple baseline, keep the second query's only new word copied from the first results when exactly one qualifies.

```bash
python3 retrieval_probe.py
./torch-run pilot.py student --refine .local/results/student-direct-48-staged.jsonl
./torch-run pilot.py student --kernels --refine .local/results/student-direct-48-staged-kernels.jsonl
python3 report.py
```

The CPU probe counts all 50 questions per domain. The answer replay compares the two sets of records in adjacent prompts with fixed queries, including only questions that produced two queries. It excludes one incomplete real query sequence in each student run. Replayed token counts cover the final answer only. Because batch composition can affect greedy decoding, compare the two variants within this paired run.

## Dense models and reversible interventions

The CLI roles `student`, `middle` and `dense` select the 3B, 8B and 14B Ministral Reasoning checkpoints. The separate `teacher` role runs Nemotron on vLLM.

```bash
python3 download.py middle
python3 download.py dense
python3 theta_check.py
./torch-run pilot.py student --kernels --grouped --with-staged
./torch-run pilot.py middle --kernels --grouped --with-staged
./torch-run pilot.py dense --kernels --grouped --with-staged
python3 scale_report.py
./torch-run surgery.py --role student --localize --export
./torch-run layer_probe.py --role student
./torch-run follow_records.py
```

The intervention run saves candidate channel IDs, held-out margins and the restored outputs in `.local/surgery/student/localization/`. It then measures ordinary compression controls on unchanged and physically narrowed copies of the text backbone. Each trial starts from the same frozen tensors. The original download stays read-only. The default study uses 1,024 calibration tokens, width cuts of 12.5% and 25%, and 16 generated tokens per probe. The final export is the refitted activity control at the last width, regardless of quality. Its purpose is to verify serialization. Use a new `--out` directory for other seeds and widths.

[The paired report](scale_report.py) checks that each dense baseline has 650 outcomes with the same domain, question and condition coverage. The final column compares 14B and 8B by resampling paired questions. These results describe the intact models. Descendants must still be compared at the same final size.

[The layer experiment](layer_probe.py) temporarily suppresses one feed-forward block at a time. For each prompt it measures the first token that differs between a correct continuation and a plausible alternative, without showing answer options. It ranks blocks on the discovery countries by the drop in the recall margin minus the mean absolute margin change on supplied records, changed records, name copying and addition. It saves the ranking in `.local/layer_probe/student/selection.json` before evaluating half and full suppression of the top block and three middle-ranked controls on the other countries. `heldout.json` records every test margin, whether the expected token won over the full vocabulary, how many shared answer tokens were provided and a restoration check. The two country sets are reused across exploratory assays.

[The evidence follow-up](follow_records.py) uses 24 further countries and 24 books. It contrasts reporting the content of a false record with ignoring that same record. The main comparison uses layer 6 of the 3B model, chosen on discovery data. Layers 9, 12 and 22 are exploratory comparisons. It also measures passage loss and verifies full restoration. Outputs are in `.local/follow_records/student/`.

## Results and local web access

[Distillation log](CORE.md) · [14B versus 3B](reports/dense-versus-small.md) · [14B versus 8B](reports/dense-comparison.md) · [Aggregate pilot data](reports/report.md)

Run `python3 publish.py` with Python-Markdown installed to build the HTML reports in `.local/site`. On this workstation `./serve-research` starts the read-only server once. Rebuild the pages after updating the reports. Use `docker stop reasoning-reports` to stop it.

Model files, calibration statistics, local result logs, generated pages and exports remain outside Git. Commit aggregate results in Markdown along with the code used for each experiment. The three tables under `reports/` can be rebuilt from the local runs with `python3 report.py`, `python3 scale_report.py --equations` and `python3 scale_report.py --equations --reference 3B`.

## Weight-space trials

[Theta experiment](THETA.md) describes latent versus direct updates and the unedited reconstruction control. The editor loads the published weight-space library at a specific revision. Use these commands with the earlier container dependencies installed.

```bash
uv pip install --target .local/theta-deps --no-deps diffusers==0.43.0 regex==2026.12.28 importlib_metadata==10.2.0 zipp==4.1.2
python3 get_theta.py 200M 1B 3B
./torch-run theta_assay.py --sizes 200M 1B 3B
./torch-run core_calibration.py
./torch-run importance.py
./torch-run core_fit.py
./torch-run core_eval.py --variants energy:8640:0.15 random:8640:0.15 fisher:8640:0.15 mix:8640:0.15 fisher:8064:0.15 mix:8064:0.15 fisher:6912:0.15 mix:6912:0.15 mix:7040:none mix:7040:1.0
```

All three editors share the same descriptor files, verified against each revision. The target tensors and editor checkpoint weights stay local. The experiment reloads the baseline weight rows between edits and tests for exact restoration. The separate 3B narrowing experiments use their own output sensitivity statistics.

## Self-distillation and transfer

The broader calibration and sensitivity runs above must finish first. For the global recovery control, the command below exports even rejected candidates to verify the file format. The transfer run uses 14B answers that matched generated reference values exactly with a completed response. It exports a candidate only after the development screen. Use a fresh directory for each run.

```bash
./torch-run distill.py --export
./torch-run demonstrations.py dense
./torch-run transfer.py --out .local/core/t8352 --export
```

The development comparison uses 32 examples per group. Global fitting matches hidden states and sampled token distributions. Transfer changes only attention queries and values, then merges the updates into ordinary dense matrices. Data, intermediate tensors, and all exported weights stay under the ignored .local directory.

The paired name follow-up is included in the current Theta assay. The lookup test changes the objective to encourage external retrieval for a specified subset. For held-out scores, compare fixed candidates in separate processes. Use one label per run.

```bash
./torch-run lookup_edit.py
./torch-run transfer.py --scales 0.25 0.5 0.75 1 --out .local/core/s8352 --export
./torch-run validation.py parent
./torch-run validation.py fisher --rule fisher
./torch-run validation.py random --rule random
```

If a candidate passes development screening, give the exported directory to validation.py with the --model option. The standalone runner accepts the same directory and an optional local archive with one record per line.

```bash
./torch-run validation.py selected --model .local/core/s8352/model
python3 paired.py .local/core/validation/parent.json .local/core/validation/{fisher,random,selected}.json
./torch-run ask_core.py .local/core/s8352/model 'A box holds 45 marbles. After removing 13 and adding 20, how many are there? Give the number.'
```

For the follow-up on individual lookup constraints and a separate comparison with reordered records, use the commands below. The second training command keeps the same data volume, masks, optimizer and seed. The validation script refuses to overwrite an existing label. The report lists only runs already scored.

```bash
./torch-run lookup_edit.py --constrained
./torch-run transfer.py --vary-order --scales 0.25 0.5 0.75 1 --out .local/core/o8352 --export
./torch-run validation.py augmented --model .local/core/o8352/model
python3 validation_report.py
python3 publish.py
```

## Test a separate archive

Use the local text model with its own tokenizer. The demonstration changes one year in a three-line archive and then removes the relevant fact. With your own file, put one complete record per line. The first lookup uses your question, and the second uses the name generated from the first hit. This is an experimental two-call tool. Always inspect the returned evidence.

```bash
./torch-run ask_core.py .local/core/s8352/model --demo
./torch-run ask_core.py .local/core/s8352/model 'Which gallery hosted the exhibition?' --archive .local/records.txt
```

## Follow-ups on selective retrieval and missing evidence

The blended lookup fit chooses a combination of two directions using the original training examples only. The paired repair adds synthetic counterfactual records to the teacher-verified curriculum. The first validation split is exploratory for this repair. The fresh audit checks another set of relation templates and scores four prompts per evidence case. Run commands involving an exported model only after its development screen and reload check pass.

```bash
./torch-run lookup_edit.py --blend
./torch-run transfer.py --vary-order --pairs 384 --out .local/core/p8352 --scales 0.5 0.75 1 --export
./torch-run validation.py paired --model .local/core/p8352/model
./torch-run audit.py parent
./torch-run audit.py o8352 --model .local/core/o8352/model
./torch-run audit.py p8352 --model .local/core/p8352/model
```

Rebuild the two result tables after validation and the fresh confirmation runs finish.

```bash
python3 validation_report.py
python3 audit_report.py
python3 publish.py
```

The final control uses identical training data at the full width. It takes the full merge regardless of development performance, reloads the model, and runs both checks.

```bash
./torch-run transfer.py --vary-order --pairs 384 --out .local/core/p9216 --width 9216 --full-control --export
./torch-run audit.py p9216 --model .local/core/p9216/model
./torch-run validation.py matched --model .local/core/p9216/model
python3 validation_report.py
python3 audit_report.py
python3 publish.py
```

## Large teacher to local student

See the [120B study](CONDENSE.md). With the previous 3.22B core and the pinned NVIDIA teacher installed, run `./run-transfer` once. This uses offline vLLM for the teacher and the PyTorch wrapper for matched small-model training and evaluation. The teacher and student keep distinct tokenizers. The protocol uses greedy short answers with no rationale in the training data.

Development screening of the preexisting models can be repeated with `./torch-run skills_probe.py core`, `./torch-run skills_probe.py dense` and `./torch-run skills_probe.py wide`. The files in .local/results/coach contain only local generations and scores. The new models and reload checks live in .local/core/teacher_transfer. All of these paths are ignored by Git.

## Convert and evaluate the portable model

See [the launcher guide](MAC.md) for local use. For reproduction on the GB10, use the same offline container as the native runs and a local build of [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/3bc92c8914db251f1eab3c01feddd2162ec3a71c). The architecture flag below is for this machine. Use fresh output directories if the training checkpoints change.

```bash
git clone https://github.com/ggml-org/llama.cpp .local/llama.cpp
git -C .local/llama.cpp checkout 3bc92c8914db251f1eab3c01feddd2162ec3a71c
cmake -S .local/llama.cpp -B .local/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF
cmake --build .local/llama.cpp/build --target llama-quantize llama-server -j 6
uv pip install --target .local/gguf-deps --python-version 3.12 --no-deps sentencepiece==0.2.3 protobuf==7.37.1
./export-mac
./export-mac .local/core/p8352/model .local/core/teacher_transfer/mac_base
./package-mac
```

Both GGUF evaluations check the token sequence of a fixed probe before scoring. The small model uses the same retrieval function in both inference runtimes. The portable directory has a hard link to the tested model to avoid another large copy. Copy the directory to a separate computer before changing the contents of the model file.

### Reproduce the variable-width study on the GB10

The [layer allocation experiment](ACTIVATIONS.md#can-selective-restoration-work-at-the-original-cuts-parameter-count) uses the existing trained Q3 layout, saved deletion plan, calibration prompts and local tool snapshots. These private inputs are excluded from Git. See [the deployment results](reports/cognition.md#can-we-protect-a-decision-by-moving-capacity-between-layers) for the scalar control and matched width arrays.

The pinned Mistral loader uses one feed-forward width to construct every layer. After the Unix Makefiles build above, `python3 layer_runtime.py` compiles a separate copy of the affected compilation unit using the local CMake flags. It links the existing objects into a private library in `.local/per-layer` and checks which library its launcher resolves. The stock executable and source tree remain unchanged. The variable-width files have only been exercised on the GB10.

`campaign.py` schedules the original activation intervention, exports, standalone checks and longer runs in dependency order. `./run-block-cut --allocation uniform` verifies that encoding all widths explicitly leaves the tensor payload identical. The remaining allocation keys come from `layer_allocation.ARMS`. For the four-layer adapter study, `./run-block-cut --layer-lora build` selects unchanged factors from the full rank-eight adapter using the saved intervention ranking. Both types of export stay under `.local`.

For the [768-token comparison](reports/cognition.md#which-layer-allocations-retain-reasoning-with-time-to-deliberate), the campaign runs `layer_reserve.py` with each physical edit and each adapter from `layer_reserve.ADAPTERS`. Adapter runs use the original cut and the stock runtime. Each checks the active adapter before and after generation, accounts for its GPU memory and reuses the same problem pairs and games as the physical edits.

### Reproduce the short calculation study

The [protocol](ACTIVATIONS.md#can-short-calculations-repair-deliberation) and [standalone comparisons](reports/cognition.md#can-short-calculations-help-after-the-first-cut) use the same causal cut and training-only records from the earlier 120B logic, rule and tool jobs. The dispatcher runs `./torch-run state_fit.py steps` and the `answers` control, followed by `layer_reserve.py` for reasoning and games and `state_tools.py` for offline MCP. The earlier `worked` and `brief` keys reproduce the output-label error. `state_transfer.py` freezes the fresh prompt tokens and checks whole groups including a distractor. All local outputs stay under the excluded results directory.

The [cross-width test](ACTIVATIONS.md#can-the-correction-travel-from-269b-to-171b) uses `./torch-run state_bridge.py` after the worked fit and protected narrow export. It transfers eight adapter coordinates to the existing 1.71B file and checks a layer intervention on the same matched diagnostic prompts. The campaign schedules the three exported adapters and their unmodified base through `layer_reserve.py` and `state_tools.py`.

## Teacher comparisons and harder checks

The [aggregate table](reports/transfer.md) includes two separate comparisons. The first fits a student to its own answers, the 120B answers and synthetic answer keys on 1,536 prompts. The second uses the 1,534 prompts where the 14B teacher also produced a complete answer. Run `./run-transfer` before `./teacher-pair`. The second command evaluates the additional students in memory. Then run the following after both GGUF exports exist.

```bash
./teacher-pair
./torch-run challenge.py
./torch-run challenge.py from_dense
flock .local/gpu.lock python3 challenge.py mac
flock .local/gpu.lock python3 challenge.py mac_base
python3 teacher_report.py
flock .local/gpu.lock python3 research_audit.py mac
flock .local/gpu.lock python3 research_audit.py mac_base
flock .local/gpu.lock python3 evidence_replay.py
python3 research_audit.py report
python3 publish.py
```

The [search audit](reports/research-audit.md) compares independent retrieval on the earlier pilot questions with the saved 120B teacher generations. It requires the original direct and staged teacher runs. The weight experiment transplants learned query and value matrices into the unmodified starting checkpoint, tests both members of each question pair and checks that restoring the original weights restores the original outputs. All model files and records with individual predictions remain local.

## Independent decision and reasoning experiments

See the [protocol](INQUIRY.md), [live measurements](reports/inquiry.md) and [project objective](MISSION.md). Run the direct teacher and inquiry series first, then the guided teacher follow-up. Both use the local GPU lock. They assume the previous 3.22B student in `.local/core/teacher_transfer/from_nemotron/model`. The first teacher run evaluates hard pairs and saves the demonstrations and held-out decisions in `.local/results/inquiry`. The scripts skip completed stages. Before resuming an interrupted training step, preserve its partial directory under a different name.

```bash
./run-inquiry
./run-guided
python3 inquiry_report.py
python3 publish.py
```

The portable comparison uses `./run-compact iq_program_1917`. It converts the chosen merged student on CPU and queues independent tests for Q6_K, Q4_K_M and Q3_K_M using the shared GPU lock. Each file must pass a template check before evaluation. The same weights are stored at different precisions, so only the file footprint changes in this comparison. File size excludes runtime memory and the search collection.

## Independent thinking and internet research

The [current protocol and scores](reports/cognition.md) separate puzzles from research. Install the public development data and the local MCP SDK once from the project directory. The MuSiQue reference corpus uses the pinned digest in `tasks.py`.

```bash
uv venv --python python3 .local/research-tools
uv pip install --python .local/research-tools/bin/python mcp==1.30.0
git clone https://github.com/arcprize/ARC-AGI-2.git .local/arc-agi-2
git -C .local/arc-agi-2 checkout --detach f3283f727488ad98fe575ea6a5ac981e4a188e49
python3 -c 'from tasks import dataset; dataset()'
.local/research-tools/bin/python mcp_client.py
```

The client uses stdio with `research_mcp.py`. It checks local SQLite retrieval, [Wikipedia search](https://www.mediawiki.org/wiki/API:Search), [Crossref metadata](https://www.crossref.org/documentation/retrieve-metadata/rest-api/) and the [USGS catalog](https://earthquake.usgs.gov/fdsnws/event/1/). Only the local index and the last source participate in the two-call test. The network reads populate a local cache. Model queries to the internet in that test can contain only an allowed public month. The model chooses requests through text commands. The host validates them and makes the MCP calls. The GPU containers have no network. The research server opens no listening port.

After the 120B transfer and the verified-actions student exist, run the relevant subsets. The wrappers use the common GPU lock. The guided teacher shares one model load across the public study, archive, puzzles, arithmetic and longer reasoning. Keep the same cache for all models. Separate a new study from old results before changing data or prompts.

```bash
flock .local/gpu.lock python3 cognition.py student_q6
./run-compact
./run-public
./run-guided
./run-wording
./run-depth
./run-plans
python3 inquiry_report.py
python3 publish.py
```

The aggregate pages are `cognition.html` and `retention.html`. For an active experiment, `./run-pages` watches for new results for at most 24 hours. The current study uses Python, SQLite FTS5, a local llama.cpp build and the existing offline training containers. No generated models, predictions, source snapshots or MCP caches belong in the published folder.

## Navigating the activations

Begin with [the matched-intervention protocol](ACTIVATIONS.md), the [live activation map](reports/activations.md) and the [review of refusal behavior in the teacher](GUARDRAILS.md). The first pass uses the verified-actions 3B student. The selected sites are locked before the fresh comparisons.

```bash
./torch-run activation_map.py
./torch-run activation_surgery.py
./torch-run activation_compare.py iq_varied_1917
python3 inquiry_report.py
python3 publish.py
```

The first command tests attention and feed-forward sites. The second uses exact head swaps, reversible edits, a value-space rotation and matched controls. The third reuses the same selected sites on the training variant from `run-wording`. These commands use existing local checkpoints and the offline Python containers. The teacher's paired wording test runs inside the guided teacher session. No safety weights are modified in that test.
