# Running the small core on a Mac

This is an experimental, text-only, short-answer model. It can use a local file as a second source of facts. The teacher and the training environment are unnecessary for inference. The GGUF file has been run with llama.cpp on Linux on the GB10. Speed, memory and output on Apple Silicon still need measurement.

## What to copy

The portable folder on the GB10 is `.local/core/teacher_transfer/portable`. Copy the whole folder privately. It contains the 2.81 GB GGUF, a checksum file, two Python files, a sample text archive and these notes. The weights stay off the research site and GitHub. A file's size is only part of the memory required to run it.

## Start locally

Use a recent Python 3, including SQLite FTS5, and [llama.cpp from Homebrew](https://formulae.brew.sh/formula/llama.cpp). From the copied folder run the following commands.

```bash
brew install llama.cpp
shasum -a 256 -c SHA256SUMS
python3 mac_core.py Core-3B-Q6_K.gguf 'A pack holds 6 labels. I have 7 packs and discard 5 labels. How many remain? Give only the integer.'
```

The correct arithmetic answer is 37. In a Linux CPU run the model returned 39. This is a reproducible error case to check on the Mac. The launcher starts a short-lived server on loopback. It supplies the model's training prompt and requests a direct answer. Server diagnostics go to standard error. The generic chat template can produce different behavior.

## Use a fact file

```bash
python3 mac_core.py Core-3B-Q6_K.gguf 'How many years elapsed between construction and winning the Pelora prize? Give just an integer or UNKNOWN.' --archive sample.txt
```

The sample has a boat built in 1953 that won in 1984. The correct answer is 31. Replace the construction date with 1963 and the answer becomes 21. With no construction record the model should report UNKNOWN. The Linux CPU run produced all three expected answers and searched for Mavino each time. Always inspect the listed evidence. It can still guess or make a calculation error.

The archive is a UTF-8 file with one short record per line. The launcher creates an in-memory SQLite index. It retrieves one record from the question, asks the model for a second search term, retrieves up to two records, and asks the model to answer from the evidence. This is a deliberately simple search procedure. The benchmark supplies the first record and a more specific search hint, so its scores need separate validation on real archives. No model, query or archive is sent to a remote service by this launcher.
