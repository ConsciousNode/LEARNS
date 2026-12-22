# LEARNS on GPU: PyTorch notebooks for Colab and Kaggle

The browser lab at the root of this repo is where LEARNS's ideas get tested. This folder trains them at scale, on free
Colab and Kaggle hardware, from one self-contained notebook (the full CNSW corpus is embedded).

| File | What |
|---|---|
| `LEARNS_v0.0018.ipynb` | **Current notebook.** Runs unchanged on Colab (CPU / T4 / A100) and Kaggle (2× T4 / P100). |
| `learns18.py` | The module the notebook writes and launches: model, data prep, autotune, DDP pre-training, clean SFT, chat. |
| `tests_learns18.py` | Tests (`python3 tests_learns18.py`); output in `tests_output.txt`. |
| `ref_v0017.py` | v0.0017's model, copied verbatim from the Kaggle notebook, as the equivalence reference. |
| `bench_cpu.py` | v0.0017 vs v0.0018 speed on CPU. |
| `build_nb.py`, `cnsw_cell.py` | Rebuild the notebook from the module (`python3 build_nb.py`). |
| `v0.0017/` | The two v0.0017 notebooks exactly as run, outputs included: Colab CPU (10.56M params, test BPB 3.0622) and Kaggle 2× T4 (125.66M params, resumed run, test BPB 3.4600). The baseline. |

## The tier family, by name

Named for lumber, by size (not by grade: a small tier isn't a lesser one). Kham's idea; the names can still change.

| Tier | Name | Params | Vocabulary | Width × layers | Packed (ternary) |
|---|---|---|---|---|---|
| `10m` | **Shim** | 10.5M | 8,192 (its own) | 320 × 8 | ~2 MB |
| `30m` | **Lath** | 30.0M | 16,384 (shared) | 448 × 12 | ~6 MB |
| `100m` | **Plank** | 100.5M | 16,384 (shared) | 768 × 16 | ~20–25 MB |
| `250m` | **Beam** | 252.5M | 16,384 (shared) | 1152 × 19 | ~50–60 MB |
| `500m` | **Timber** | 504.2M | 16,384 (shared) | 1536 × 22 | ~100 MB |
| 1B+ | **Log Cabin** | — | — | — | — (not built; only if the curve says it's worth it) |

**The living line (planned):** when LEARNS gets native senses (ElasticTOK for vision, SpikeVOX for audio, trained in from the start), that becomes a new lineage named for living trees by forestry growth stage, Kehai's pick: **Seedling** (10m), **Sapling** (30m), **Pole** (100m), **Crown** (250m), **Veteran** (500m), **Old Growth** (1B+). Lumber reads; the trees still standing see and hear.

On Hugging Face each tier is `ConsciousNode/LEARNS-<Name>` (e.g. `LEARNS-Plank`), and every model repo ships with its **tokenizer** (`tokenizer.json`), its **preset** (`preset.json`) and the model card. The shared 16k tokenizer is also published once on its own, so anything built on one tier works with the others.

## What v0.0017's runs showed
- **Data-starved:** one Kaggle run is about 3,072 tokens per step × 2,000 steps ≈ 6.1M tokens, against roughly 2.5B
  for a 126M model at 20 tokens per parameter (about 400× short). The CPU run is about 330× short. That's why the 10M model
  beat the 126M one (3.06 vs 3.46 bits per byte), and why chat output is English-shaped noise.
- **60% of the 126M were vocabulary:** embedding plus two untied 32,768-way output heads = 75.5M; the LEARNS blocks were 47.2M.
- **The recurrence never trained long memory:** state reset every batch with 64-token sequences, while evaluation
  carried state across about 2,000 tokens.
- **Chat generated every token with the suffix window reset:** one token per call restarts the window, so generation
  saw `sfx = 0` while training never did. Measured: 3.2 logits between a full pass and token-by-token
  (`test_v0017_generation_mismatch`).
- **Dead weights:** with `inner_fp=1`, `K` starts at zero, so half of each `W_A` always multiplies zeros (4.7M
  parameters with exactly zero gradient, confirmed in `test_gradients_match`).
- **Hardware use:** bf16 on T4s (no bf16 tensor cores; emulated), `DataParallel` running a per-token Python loop in
  threads under one GIL, tokenization on the training path, optimizer state not saved across sessions.
- **Tokenizer:** BPE trained without the 256-byte initial alphabet, so unseen bytes were dropped (the lossless check
  used plain ASCII). The Kaggle notebook also retrained the tokenizer on every run while resuming old weights.
- **SFT data:** UltraChat 200k is generated with OpenAI models, which conflicts with the studio's rule against training on
  outputs whose terms forbid it.

## Plank (100m) training log

| Session | Steps | Tokens seen | Val BPB (CNSW val slice) | Test BPB (Paper 129) | Notes |
|---|---|---|---|---|---|
| 1 (v0.0018.12) | 1–450 | 29.5M | — | — | NCCL timeout at the first validation (step 500); checkpoint at step 360 kept |
| 2 (v0.0018.13) | — | — | — | — | stopped by hand after 30+ min copying the compile cache (fixed in v0.0018.14) |
| 3 (v0.0018.14) | 361–6,160 | 403.7M | 2.248 (step 500) → 1.884 (2,000) → 1.771 (3,000) → 1.709 (4,000) → 1.660 (5,000) → **1.620** (6,000) | **2.132** | resumed exactly (steps 400 and 450 matched session 1 to 4 decimals); no loss spikes; ~10.3k tok/s on 2×T4 |

Test BPB is the whole of Paper 129, which the model never trains on and which is newer, denser material than the validation slice, so it runs higher than val. Learning rate is still at its 4e-4 plateau; the cosine decay comes later in the 2B-token run. Pre-training only, no SFT yet, so the end-of-session chat samples are not meaningful as chat: one is fluent but off-topic English, two are mixed-script noise (the chat-format tokens have never been trained).

## v0.0018.14 (2026-12-21): session 2 stalled copying the compile cache

Plank session 2 sat in Cell 1 for 30+ minutes and was stopped by hand. A CPU-only diagnostic notebook (`ready/diag_inputs_cpu.ipynb`, no GPU quota) timed the attached inputs: big files read at 125–195 MB/s (the 1.2 GB checkpoint in under 10 s, the 3.8 GB prep in about 20 s), but session 1's `inductor_cache` holds ~8,000 small files in 823 folders, and over Kaggle's network mount just *listing* it took ~45–53 s. Copying it file by file was the stall. That cache never helped anyway (the training ranks recompiled regardless, an open issue since v0.0018.12).

Fixes: inputs are found at fixed depths (no recursive `**` walk), the compile cache is neither copied in nor kept in the output, and Cell 1 prints a timestamp after each copy. Making the compile cache actually work stays an open hole.

## v0.0018.13 (2026-12-21): Plank session 1 stopped at step 500 — evaluation stalled the other GPU

The first Plank session trained cleanly for 450 steps (29.5M tokens, loss 9.91 → 6.91, ~10.1k tok/s across both T4s, checkpoint saved at step 360), then died at step 500, the first validation step. Rank 0 ran `eval_bpb` with a batch of 1, but the compiled recurrence is built for the training shape (`dynamic=False`), so torch.compile started over (~40 min on a T4). Rank 1 waited at the next all-reduce, hit NCCL's 10-minute timeout, and the session ended.

Fixes:
- `eval_bpb` now swaps in the plain (eager) recurrence while it evaluates and hands the compiled one back afterwards, even if evaluation fails. Same math; a few minutes for the 16 KB validation slice.
- The process group gets a 2-hour timeout, since rank 0 evaluates and saves checkpoints alone while the other ranks wait.
- New test: `test_eval_runs_eager`.

- The notebook now resumes from an attached checkpoint even when it also reuses a prep. Before, `LEARNS_DATA_FROM` turned resuming off, so session 2 would have quietly started a fresh model. It also looks for a finished prep (`data/progress.json`) rather than any `tokenizer.json`, since a training session's output has a tokenizer but no token files, and it stops if the checkpoint's tokenizer and the prep's differ. Dry-run tested against fake Kaggle inputs (resume + prep, tokenizer mismatch, prep missing).

The step-360 checkpoint is what the next session resumes from; steps 361–450 were lost (~5.9M tokens, about 10 minutes).

## v0.0018.12 (2026-12-21): first 2×T4 session — compile measured, then rank 0 ran out of memory

- **Measured on Kaggle 2×T4 (100m, batch 64 per GPU):** eager 1,518 tokens/s per GPU; with `torch.compile` 5,336 tokens/s per GPU (3.5×). Compiling the recurrence took ~38 min on a T4.
- **The failure:** autotune (and the optional v0.0017 comparison) ran inside the notebook's own process and kept ~14 GB of GPU 0 after finishing, so when `torchrun` started, rank 0 ran out of memory building the model. No training happened that session.
- **Fixed:** autotune now runs as its own process (`python learns18.py autotune`) and hands all GPU memory back when it ends; the v0.0017 comparison is opt-in (`LEARNS_BENCH_V0017=1`) and frees its memory.
- **Compile once, not every session:** `torch.compile`'s cache now lives in the run folder (`inductor_cache/`), so the training processes reuse what autotune compiled, and the next session reuses it from the saved output.
- **A reused prep is used as-is:** the training notebook no longer tops up the data (that cost ~20 min and, with no HF token in the training notebook, re-split the code share into Wikipedia and FineWeb-Edu).

## v0.0018.11 (2026-12-21): the training notebook couldn't find the prep

- The first 100m training session on Kaggle (2×T4) said "no prepared run was found" and started preparing its own data, on GPU time and without The Stack (that session has no token). Kaggle now mounts a notebook's output deeper than `/kaggle/input/<name>/`, and the notebook only looked one level down. Stopped after ~3 minutes.
- Fixed: the notebook searches the whole input tree for `learns18_run/`. And if `LEARNS_DATA_FROM` is set but nothing is found, it now **stops with an error** listing what the inputs hold, instead of quietly re-prepping.

## v0.0018.10 (2026-12-21): the critter set no longer re-reads Wikipedia

- Found while watching the first Kaggle prep: the "wiki" source and the "nature" (critter) source both stream the same English Wikipedia dump from its first row. So every critter article inside the stretch the wiki source took was read twice, once as Wikipedia and once as critter data: an extra, unplanned weighting on those articles.
- **Kept, not hidden:** the 16k prep made with v0.0018.9 (the first one, Dec 21 2026) has this overlap, and Kham decided to keep it (the critter emphasis was wanted anyway, and restarting would have cost an hour of prep). Models trained on that prep say so on their cards.
- **What the first 16k prep actually made** (Kaggle CPU, 4 cores, 84 min, finished cleanly): wiki 800.1M, FineWeb-Edu 800.1M, code 200.2M (all four The Stack folders worked), CNSW 0.5M + Vol 4 0.2M, and critters **74.1M**, not 200M. The critter filter read to the end of both Wikipedia dumps: that's every article in them that passes it. So critters are ~4% of the web data, not 10%, and the 100m's 2B training tokens are drawn from 1.87B prepared ones.
- **Fixed for every prep from now on:** the nature source skips the English rows the wiki source already took (`en_taken`). Simple English Wikipedia is untouched. New test `test_nature_skips_wiki_rows`, with a no-skip control. 14/14 + the ZeRO check.

## v0.0018.9 (2026-12-21): first Kaggle prep crashed, fixed

- The first prep session on Kaggle stopped 24 s in: `train_tokenizer` still unpacked the corpus into 3 parts, but since v0.0018.3 it has 4 (Vols 1-3, Vol 4, validation, test). No test caught it because every test handed prep a ready-made tokenizer. Fixed: the tokenizer trains on Vols 1-3 and Vol 4 (never on the validation or test text).
- New test `test_prep_from_scratch`: runs prep with no tokenizer yet, exactly like a first session (web sources faked), and checks the tokenizer size, that it's lossless, that all six token files exist and that Paper 129 is the test text. 13/13 + the ZeRO check.

## v0.0018.8 (2026-12-21): under Kaggle's 1 MB notebook limit

- Kaggle refused to commit the notebook ("kernel source must be less than 1 megabytes"): the embedded CNSW corpus alone was 1.18 MB. Cell 2 now downloads `cnsw_cell.py` from this repo at a pinned commit and checks its SHA-256 before running it, so the corpus is byte-for-byte the same and can't change underneath a run. The notebook is now 87 KB.
- `ready/make_ready.py` rebuilds the two ready-to-import notebooks.

## v0.0018.7 (2026-12-21): settings you can edit on Kaggle, a clean prep-only session

- **A SETTINGS block at the top of Cell 1.** Kaggle and Colab have nowhere to set environment variables, so the three that matter (`LEARNS_PRESET`, `LEARNS_PREP_ONLY`, `LEARNS_DATA_FROM`) are now edited right there.
- **Prep-only runs finish cleanly.** v0.0018.2 stopped a prep-only session by raising `SystemExit`, which a Kaggle "Save & Run All" counts as a failed run. Now every cell after prep checks the setting and prints "skipped" instead, so the version saves normally with its data.
- **Prep stops before the session limit.** Prep gets the same deadline as training (the session budget, counted from Cell 1, minus 15 minutes). If time runs out it saves its progress and says so; the next session continues with `LEARNS_DATA_FROM=auto`.
- Tests: 12/12 + the ZeRO check; prep's deadline exercised (stops after one batch, progress saved, message printed); every notebook cell parsed through IPython's own transformer (the guarded `!torchrun` line included).

## v0.0018.6 (2026-12-20): two tokenizers for the family, one shared prep

- **10m keeps its own 8,192-token vocabulary;** at that size a bigger vocabulary would eat a large share of the model.
- **30m, 100m, 250m and 500m now share one 16,384-token vocabulary** (250m and 500m were 32,768). One prep feeds all four, their scores can be compared directly, and a big checkpoint can later be distilled into a smaller one. The embedding parameters this freed went back into the model as layers: 250m is now 1152 wide × 19 layers (252.5M), 500m is 1536 × 22 (504.2M).
- **Reuse a prep without its checkpoint:** set `LEARNS_DATA_FROM=auto` (Kaggle: the newest input that has a prepared run) or a path to another run folder. Only the tokenizer and token files are copied, and the new run starts a fresh model. Build the prep once at the biggest tier you'll train in a group (its token budget covers the smaller tiers), ideally as a CPU-only `LEARNS_PREP_ONLY=1` session. On Colab, `LEARNS_RUN` names the run folder, so different tiers can live side by side on Drive.
- **Vocabulary guard:** Cell 3 stops with a clear message if a reused tokenizer doesn't match the tier (for example, the 10m prep handed to a 100m run).
- Tests: 13/13 plus the two-process ZeRO check; the tier test now also checks the vocabulary split. Cells 1 and 3 were run against a fake prepared run to check that reuse copies only tokenizer + data and that a mismatched vocabulary is refused.

## v0.0018.5 (2026-12-20): critters and plants

- **New pre-training source: nature.** Articles about animals, plants, fungi, ecology and pet breeds and care, filtered from **English Wikipedia** and **Simple English Wikipedia** (same CC BY-SA license). Simple English is written in plain short sentences, the register an educational tool for kids should speak in. One Simple English row is read for every two English ones.
- **10% of the web data** (Wikipedia 40%, FineWeb-Edu 40%, code 10%). It's mostly a heavier slice of material the model would see anyway, so it adds emphasis, not repetition.
- **The filter:** an article is kept when its opening uses at least four different nature terms (species, habitat, diet, breed, veterinary, pollination…) and it's long enough to say something (2,500 characters for English, 1,200 for Simple English). That skips the hundreds of thousands of "X is a species of moth in the family Y" stubs, so the model learns about animals rather than taxonomy boilerplate.
- Why: the PetFinder.my hackathon entry, and LEARNS as an offline educational model on small devices. Kids love critters. For anything that teaches, pair the model with retrieval (RAG Time) so facts come from source text, and have the app remind kids to check facts with an adult.
- Scanning Wikipedia for these articles takes a while on the first prep; `LEARNS_PREP_ONLY=1` in a CPU session keeps that off the GPU clock.
- Tests: 13/13 plus the two-process ZeRO check (new: the filter keeps a fox, an oak and a beagle and drops a species stub and a tax article; both new sources hold their 10% share).

## v0.0018.4 (2026-12-20): code and HTML from The Stack, kept clean

- **New pre-training source: code.** HTML, CSS, JavaScript and Python from BigCode's **The Stack (dedup v1.2)**: permissively licensed code only, with developers' opt-out requests honored upstream. It makes up **10% of the web data** (Wikipedia and FineWeb-Edu 45% each). Web sources are now sampled in proportion to their size, so that 10% holds at training time too.
- **Cleaned before it's kept.** Files are dropped if they are over 100 KB, minified (lines over 1,000 characters), mostly non-text, auto-generated, or contain a private key or API token (AWS, GitHub, Slack, OpenAI-style). E-mail and IP addresses are redacted to `<EMAIL>` / `<IP>`, because The Stack's card says its own PII redaction is unfinished.
- **Every kept file is attributed.** `data/code_provenance.jsonl` records the repository, path, licenses and file hash of each file, as The Stack's terms ask (the original licenses' attribution clauses still apply).
- **It's gated, so it needs your token.** Accept The Stack's terms on Hugging Face, then add your token as a secret named `HF_TOKEN` (Kaggle: Add-ons → Secrets; Colab: the key icon). Cell 1 picks it up and never prints it. Without a token, prep runs as before and Wikipedia and FineWeb-Edu take the code share.
- **Keep the run private.** The prepared token files are derived from The Stack, and its terms require anyone who shares the dataset to pass its terms along. Keep the Kaggle notebook and its output private; the exported model, tokenizer and logs are fine to publish. Each new run's prep streams the current version of The Stack, which honors later removal requests.
- Chat fine-tuning stays human-written only (oasst2, Dolly-15k). No model-generated data anywhere.
- Tests: 12/12 plus the two-process ZeRO check. The new test covers the filters, the redaction, the 10% share, and that prep resumes the code stream after the last row it read.

## v0.0018.3 (2026-12-20): capped passes over the CNSW corpus; the audits train

- **The corpus share no longer grows with the tier.** v0.0018.2 drew a fixed 15% of every batch (35% in the decay) from the CNSW corpus, which at the larger tiers meant reading it hundreds to thousands of times (~600 at 100m, ~3,000 at 500m): memorization, not learning. Now each run reads **Vols 1-3 at most 8 times and Vol 4 at most 32 times**, at every tier. The shares are worked out from the corpus size and the run's token target, and 40% of those reads still land in the final 20% (the decay) as before. Change the caps with `LEARNS_CNSW_PASSES="8,32"`.
- **Vol 4 is read four times as often on purpose.** It holds the errata (Papers 124-128) and the five audit appendices: the studio's habit of checking its own work and saying plainly where it was wrong. We want the model to learn that habit, so it gets the most repetition.
- **All of Vol 4 now trains.** The old split (kept from v0.0017 so BPB stayed comparable) held out the last 28% of Vol 4 for validation and testing, which was exactly where Paper 128 and the audit appendices sit. Validation is now every 40th paragraph of Vols 1-3, and the test set is Paper 129 alone, written under the Receipts Protocol and never trained on. BPB numbers are not comparable with v0.0017/v0.0018.2 runs.
- The first training session logs how many times this run will read each part (`[data] ...`), and the CSV records both shares per step. Prep rebuilds the CNSW token files once for the new split; the web data is untouched.
- Tests: 11/11 plus the two-process ZeRO check. The new test checks that all of Vol 4 is in training (Paper 128 and Appendix E included), that Paper 129 is the only test text, that validation doesn't overlap training, and that every tier reads 8 / 32 times.

## v0.0018.2 (2026-12-20): ternary all the way down, five tiers, ZeRO-1

- **The token embedding is ternary too** (`ternary_embed=True`, the default). The input lookup and the tied output head both use the ternary matrix, so every weight matrix LEARNS trains is balanced ternary. RMSNorm/LayerNorm gains, biases and the rotation angles stay as small float vectors (one number per channel, not matrices).
- **Five size tiers, 10M to 0.5B** (real counts, tied head): `10m` 10.5M, `30m` 30.0M, `100m` 100.5M, `250m` 259.5M, `500m` 508.2M. Each trains ~20 tokens per parameter (`train_tokens`). Data on disk (`prep_tokens`) is capped at 5B tokens (10 GB) to fit Kaggle's working disk, so the 500m tier sees its data about twice. Pick a tier with `LEARNS_PRESET`; the default by hardware is 10m (CPU), 30m (one GPU), 100m (two GPUs), 250m (A100).
- **ZeRO-1 on multi-GPU:** AdamW's state is split across the GPUs (PyTorch's built-in `ZeroRedundancyOptimizer`) instead of copied to each. Same math as plain AdamW; `LEARNS_ZERO=0` turns it off.
- **Session deadline:** the notebook counts the session from Cell 1, so data prep and autotune come out of the 11.5 h budget and training stops in time for Kaggle's 12 h limit.
- **`LEARNS_PREP_ONLY=1`:** builds the tokenizer and data and stops, so prep can run in a CPU session without spending GPU quota.
- **`tokenizers<1` pinned:** tokenizers 1.0.0 on PyPI drops the `trainers` module LEARNS needs.
- Tests: 10/10 plus a two-process ZeRO check (`test_zero_ddp.py`: ZeRO and plain AdamW give the same weights to 7e-7, control with doubled lr differs by 6e-2), and a two-process CPU train → checkpoint → resume run.

## v0.0018.1 (2026-12-20): balanced ternary, exclusively
LEARNS trains balanced ternary and nothing else. v0.0018 had ternary as a switch that defaulted to **off**, and no preset turned it on, so a GPU run would have trained in float. That was an oversight: converting a float-trained model to ternary afterwards failed badly ([Ternary Forge](https://github.com/ConsciousNode/Ternary-Forge), a published negative result).
- `Config` now defaults to `ternary_qat=True`, so every preset, autotune and fresh run is ternary.
- Training **refuses** a float config unless `LEARNS_ALLOW_FLOAT=1` is set on purpose, and the startup log prints `ternary=True`.
- Unchanged: which weights are ternary. Every matrix in the LEARNS blocks (`W_rel`, `W_A`, `W_B`, `W_px`, `W_g*`, `W_prog`, the recurrences) is ternary with one scale per matrix; the token embedding, which is also the tied output head, stays full precision, as in BitNet b1.58.
- Tests: 8/8 (`tests_output.txt`). The float equivalence tests now say `ternary_qat=False` explicitly, and the new `test_ternary_by_default` checks that a default model's block weights land on {−1, 0, +1} × scale.

## What v0.0018 changes
- **Same LEARNS cell, faster form.** Everything that depends only on the input tokens (suffix window, the `a` path, the
  B-gate, the embedding part of the program input) is computed for the whole chunk at once, and the per-token loop runs
  fused matmuls. **Proven equal to v0.0017** with the same weights: logits within 9e-15 (float64), also in ternary mode,
  and gradients within 3e-16. A 0.001 change to one weight is caught (positive control).
- Dead half of `W_A` removed (same function). In ternary mode, `W_B` and `W_px` are quantized as whole matrices, as in
  v0.0017; `W_A`'s scale now comes from its live weights only (a documented change).
- **Suffix window carried in the state:** one pass, chunks, or single tokens give identical results.
- **One tied output head** with 1/√D logit scale (initial loss ≈ ln V; without the scale it started near 4× that).
- **Truncated BPTT with real length:** 512-token sequences in 64-token chunks with state carried.
- **Hardware:** fp16 + GradScaler on T4/P100, bf16 only on compute capability ≥ 8; one process per GPU with `torchrun`
  + DDP, gradient sync only on the last chunk; batch size and `torch.compile` chosen by measured tokens/s, with a cap on
  tokens per step so a run still gets enough updates (a smoke run went from 16 to 375 steps and from 4.88 to 4.08 test
  BPB); pre-tokenized uint16 files; exact resume (weights, optimizer, scaler, step, tokens); warmup-stable-decay schedule
  over the planned token total, so sessions can stop anywhere; CSV log and plot.
- **Tokenizer:** full 256-byte alphabet (lossless on accents, CJK, emoji and control bytes); `<|eos|>` between
  documents, `<|end|>` for assistant turns.
- **Clean SFT:** OpenAssistant oasst2 (Apache-2.0; 5,125 English threads following the best-ranked reply) and Databricks
  Dolly-15k (CC BY-SA 3.0; 15,011 pairs), both human-written, with a manifest pinning each dataset revision and the
  sha256 of the built file. No model-generated data.

## Measured so far, and what isn't yet
- Tests: 7/7 at v0.0018, 8/8 at v0.0018.1 (`tests_output.txt`). Full notebook executed top to bottom on CPU with the `smoke` preset and real
  Hugging Face data, 0 cell errors; 2-process DDP (gloo) with kill and resume tested.
- **CPU speed:** v0.0018 is 0.8–1.3× v0.0017 (`bench_cpu.py`): roughly break-even. The refactor saves kernel launches,
  which matter on GPUs, not CPUs.
- **GPU speed: not measured yet.** Cell 5 of the notebook has an optional side-by-side (v0.0017 as it ran vs v0.0018) on
  the actual Colab/Kaggle GPU. The architecture-independent gains (fp16 on T4, DDP across both GPUs, tuned batch, no data
  stalls) should dominate, but until that cell has been run, that's an expectation, not a result.
- **v0.0018 has not been trained at full scale yet.** Its BPB is not comparable to v0.0017's until it has been.

## Running
- **Kaggle:** Accelerator **GPU T4 x2**, **Internet on**. For a long run, **Save Version → Save & Run All** (headless, up to 12 h,
  `/kaggle/working` kept). To continue, add that version's output as an input; Cell 1 finds the checkpoint.
- **Colab:** Runtime → T4 (or CPU). The run folder lives in Google Drive, so the next session resumes.
- Knobs in Cell 1: `SESSION_MINUTES`, `TOTAL_TOKENS`, `PRESET_OVERRIDE` (also `LEARNS_PRESET`, `LEARNS_MINUTES`,
  `LEARNS_SFT_STEPS` environment variables).
