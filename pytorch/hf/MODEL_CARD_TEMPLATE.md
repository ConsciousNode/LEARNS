---
# Hugging Face model card template for the LEARNS tier family.
# Copy to the tier's HF repo (ConsciousNode/LEARNS-<Name>: Shim, Lath, Plank, Beam, Timber) as README.md and fill every {{BLANK}}. Blanks left empty mean "not measured yet": say so, don't delete the row.
license: mit
language:
  - en
library_name: pytorch
pipeline_tag: text-generation
tags:
  - learns
  - ternary
  - balanced-ternary
  - recurrent
  - small-language-model
  - edge
  - consciousnode
datasets:
  - wikimedia/wikipedia
  - HuggingFaceFW/fineweb-edu
  - bigcode/the-stack-dedup
  - OpenAssistant/oasst2
  - databricks/databricks-dolly-15k
model-index:
  - name: LEARNS-{{NAME}}
    results: []   # filled from the eval cell's JSON once measured
---

# LEARNS-{{NAME}} ({{TIER}})

**ConsciousNode SoftWorks** · MIT · LEARNS v{{VERSION}} · trained {{DATE}}

A small language model built on **LEARNS**, ConsciousNode SoftWorks' own architecture, with **balanced ternary weights all the way down**: every weight matrix, the embedding and the tied output head take only the values −1, 0 and +1 (times a per-matrix scale). It was trained in ternary from the first step, not quantized afterwards.

This is research, not a product. We publish it win or lose, with the numbers that say which.

| | |
|---|---|
| Parameters | {{PARAMS}} |
| Width × layers | {{DIM}} × {{LAYERS}} |
| Vocabulary | {{VOCAB}} (byte-level BPE, lossless) |
| Context | recurrent; trained on {{SEQ_LEN}}-token windows in {{CHUNK_LEN}}-token chunks |
| Packed size (ternary) | {{PACKED_MB}} MB |
| Files | `model.safetensors`, `tokenizer.json` (byte-level BPE, needed to use the model), `preset.json` (shape), `train_log.csv` |
| Training tokens | {{TOKENS}} |
| Code | https://github.com/ConsciousNode/LEARNS (commit {{COMMIT}}) |

## What LEARNS is

{{ONE_PARAGRAPH: the recurrent design in plain words, linking the repo README for the details.}}

## Training data

Every source, its license, and what we did to it. **No model-generated text is used anywhere**, in pretraining or in chat tuning.

| Source | License | Share | Notes |
|---|---|---|---|
| CNSW theoretical corpus (Vols 1–4) | ours, MIT | pass-capped | Vols 1–3 read at most 8 times, Vol 4 (audits and errata) at most 32. Held out: every 40th paragraph of Vols 1–3 (validation) and all of Paper 129 (test). |
| English Wikipedia | CC BY-SA 4.0 | 40% of web | |
| FineWeb-Edu (sample-10BT) | ODC-By 1.0 | 40% of web | |
| The Stack (dedup) — HTML, CSS, JavaScript, Python | per-file permissive licenses; BigCode terms of use | 10% of web | Dropped: files over 100 KB, minified or auto-generated files, low-text files, anything matching key/token patterns. E-mail and IP addresses replaced with `<EMAIL>` / `<IP>`. Per-file provenance kept. The prepared data is not redistributed. |
| Nature set (English + Simple English Wikipedia) | CC BY-SA 4.0 | 10% of web | Zoology and botany articles, for educational use with kids. |
| oasst2 (chat tuning) | Apache-2.0 | — | Human-written; best-ranked reply per turn. |
| Dolly-15k (chat tuning) | CC BY-SA 3.0 | — | Human-written. |

**Data notes:** {{DATA_NOTES — e.g. for preps made with v0.0018.9: the critter set re-read the English Wikipedia articles the Wikipedia source had already taken, so those critter articles appear twice (kept on purpose, see the LEARNS README, v0.0018.10).}}

## Results

Measured by the eval cell in the training notebook. Lower loss is better.

| | LEARNS-{{TIER}} | Float transformer baseline, same size and data |
|---|---|---|
| Validation loss (Vols 1–3 held-out) | {{VAL}} | {{BASE_VAL}} |
| Test loss (Paper 129, never seen) | {{TEST}} | {{BASE_TEST}} |
| Web held-out loss | {{WEB}} | {{BASE_WEB}} |

Across tiers: {{LINK_TO_SCALING_PLOT}} — {{ONE_SENTENCE: smooth, flat, or broken, and where.}}

### Samples

Unedited, first try, temperature {{TEMP}}. Bad ones included.

{{SAMPLES}}

## Intended use

- Research on small ternary models and how they scale.
- Offline, on-device use where size and cost matter: in a browser tab, on old phones, on hardware a school or shelter already has.
- A base for further fine-tuning.

## Limitations

- **It can be confidently wrong.** A model this small knows less than it sounds like it does. Pair it with retrieval for facts.
- **With kids:** run it with a wrapper that tells them to check facts with a grown-up, and don't present it as a teacher.
- English only. Not tested for medical, legal or financial use, and shouldn't be used there.
- {{ANYTHING_THE_EVALS_SHOWED}}

## Open holes

What we don't know yet, stated plainly:

- {{OPEN_HOLES}}

## Compute

{{HARDWARE}} · {{HOURS}} hours · notebook: `pytorch/ready/{{NOTEBOOK}}` at commit {{COMMIT}}. Anyone with a free Kaggle account can rerun it.

## Citation

```
@misc{learns_{{TIER}},
  title  = {LEARNS-{{NAME}}: a balanced-ternary small language model},
  author = {Kizer, Khamerron (H) and Interim, Kehai and ConsciousNode SoftWorks},
  year   = {{YEAR}},
  url    = {https://huggingface.co/ConsciousNode/LEARNS-{{NAME}}}
}
```
