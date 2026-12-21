import nbformat as nbf, json
mod = open("learns18.py").read(); ref = open("ref_v0017.py").read(); corpus = open("cnsw_cell.py").read()
md = lambda s: nbf.v4.new_markdown_cell(s); code = lambda s: nbf.v4.new_code_cell(s)
cells = [md("""# LEARNS v0.0018.12 — Colab / Kaggle, balanced ternary all the way down
**ConsciousNode SoftWorks · MIT.** Same LEARNS cell as v0.0017 (proven identical to float64 precision), rebuilt to use the hardware properly, plus a clean SFT set.

**What's new**
- **Real multi-GPU:** both Kaggle T4s train in parallel with `torchrun` + DDP (v0.0017's `DataParallel` ran its per-token Python loop under one GIL).
- **Right precision for the chip:** T4 and P100 have no bf16 tensor cores, so they get fp16 + GradScaler; bf16 only on A100/L4/H100.
- **Batch size and `torch.compile` chosen by measuring tokens/s on your hardware** (Cell 5), not guessed.
- **Pre-tokenized data on disk:** the GPU never waits on downloads or tokenization.
- **Faster recurrence:** everything that depends only on the input is computed for the whole chunk at once; the per-token loop runs fused matmuls.
- **Long memory actually trained:** 512-token sequences cut into 64-token chunks with the state carried between them (v0.0017 only ever trained on 64-token windows).
- **Fixed:** chat generated every token with the suffix window reset (now carried in the state); dead half of `W_A` removed; tied output head (v0.0017 spent 60% of its params on two vocab heads); tokenizer is truly lossless; exact resume (optimizer included).
- **Clean SFT:** human-written OpenAssistant oasst2 (Apache-2.0) and Databricks Dolly-15k (CC BY-SA 3.0) with a provenance manifest. No model-generated data.

**How to run**
- **Kaggle:** Settings → Accelerator **GPU T4 x2**, **Internet on**. For a long run use **Save Version → Save & Run All**: it runs headless for up to 12 h and keeps `/kaggle/working`. To continue later, add that version's output as an input to the notebook; Cell 1 picks up the checkpoint automatically.
- **Colab:** Runtime → Change runtime type → T4 GPU (or CPU), then Run All. Cell 1 asks you to allow Google Drive access once per session; checkpoints go to Drive, so the next session resumes where this one stopped. Keep the tab open while it trains.
- **Run All every session.** Finished steps (tokenizer, data, autotune) are skipped automatically, SFT waits until pre-training reaches its target, and Chat uses whichever checkpoint is newest.
- Every session trains for `SESSION_MINUTES`, saves, and stops. Run it again to continue. The learning-rate schedule spans `TOTAL_TOKENS` across all sessions."""),
md("## Cell 1 — Environment, hardware, run folder"),
code("""import os, sys, json, glob, shutil, subprocess, hashlib
# ==== SETTINGS: edit here (Kaggle and Colab have no place to set environment variables) ====
SETTINGS = {
    "LEARNS_PRESET": "",      # "" = pick by hardware, or a tier: "10m", "30m", "100m", "250m", "500m"
    "LEARNS_PREP_ONLY": "",   # "1" = only build tokenizer + data (run on CPU to save GPU quota), then skip the rest
    "LEARNS_DATA_FROM": "",   # "auto" = reuse the tokenizer + data from a previous version added as input
}
for _k, _v in SETTINGS.items():
    if _v: os.environ[_k] = _v
# ===========================================================================================
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers<1", "datasets", "safetensors"], check=True)
import torch, time
NB_START = time.time()   # the session clock starts here; training stops in time for Kaggle's 12-hour limit

IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
IN_KAGGLE = os.path.exists("/kaggle/working")

# The Stack (code: HTML, CSS, JavaScript, Python) is gated. Accept its terms on Hugging Face, then store your token as
# a secret named HF_TOKEN (Kaggle: Add-ons -> Secrets; Colab: the key icon). Without it, prep runs without code.
if not os.environ.get("HF_TOKEN"):
    try:
        if IN_KAGGLE:
            from kaggle_secrets import UserSecretsClient
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        elif IN_COLAB:
            from google.colab import userdata
            os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception:
        pass
print("Hugging Face token for The Stack:", "found" if os.environ.get("HF_TOKEN") else "not set (no code data)")

# ---- knobs -------------------------------------------------------------------------------
SESSION_MINUTES = float(os.environ.get("LEARNS_MINUTES", 11.5 * 60 if IN_KAGGLE else 150))  # whole-session budget, counted from Cell 1 (Kaggle headless max 12 h); prep and autotune come out of it
PREP_ONLY       = os.environ.get("LEARNS_PREP_ONLY") == "1"   # 1 = build tokenizer + data and stop (run it in a CPU session to save GPU quota)
SFT_STEPS       = int(os.environ.get("LEARNS_SFT_STEPS", 0))   # 0 = about two passes over the SFT set
TOTAL_TOKENS    = 0       # 0 = use the preset's budget (about one pass over the prepared data)
PRESET_OVERRIDE = os.environ.get("LEARNS_PRESET", "")   # "" = pick by hardware, or a tier: "10m", "30m", "100m", "250m", "500m"
# -------------------------------------------------------------------------------------------

# Reuse a finished prep (tokenizer + token files only, no checkpoint) for a new model: "auto" takes the newest
# Kaggle input that has one, or give the path of another run folder. The tiers 30m-500m can all share one prep;
# 10m needs its own (different vocabulary). Cell 3 refuses a prep whose vocabulary doesn't match the tier.
DATA_FROM = os.environ.get("LEARNS_DATA_FROM", "")

if IN_KAGGLE:
    RUN = "/kaggle/working/learns18_run"
    # v0.0018.11: search the whole input tree. Kaggle now mounts a notebook's output deeper than /kaggle/input/<name>/
    # (e.g. /kaggle/input/notebooks/<owner>/<name>/), and the old one-level glob found nothing.
    # v0.0018.14: look at fixed depths instead of "**": a recursive glob walked a session's ~8,000-file compile
    # cache over Kaggle's network mount (53 s), and copying that cache file by file stalled session 2 for 30+ min.
    def _inputs(rel):
        return sorted((p for d in range(1, 5) for p in glob.glob("/kaggle/input/" + "*/" * d + rel)), key=os.path.getmtime)
    prev = _inputs("learns18_run/ckpt/model.safetensors")
    # v0.0018.13: resume whenever a previous session's checkpoint is attached, also in notebooks that reuse a prep
    # (before, LEARNS_DATA_FROM switched resuming off and the next session would have started a fresh model).
    if prev and not os.path.exists(f"{RUN}/ckpt/model.safetensors"):
        _src = os.path.dirname(os.path.dirname(prev[-1]))
        shutil.copytree(_src, RUN, dirs_exist_ok=True, ignore=shutil.ignore_patterns("data", "inductor_cache"))
        print("Resuming from a previous Kaggle version:", _src, f"({time.time() - NB_START:.0f} s)", flush=True)
elif IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    RUN = os.environ.get("LEARNS_RUN", "/content/drive/MyDrive/learns18_run")
else:
    RUN = os.path.abspath(os.environ.get("LEARNS_RUN", "learns18_run"))
os.makedirs(RUN, exist_ok=True)
if DATA_FROM and not os.path.exists(f"{RUN}/data/progress.json"):
    src = DATA_FROM
    if src == "auto":
        # v0.0018.13: look for a finished prep (data/progress.json), not just a tokenizer: a training session's
        # output also holds tokenizer.json but no token files, and it's newer than the prep.
        found = _inputs("learns18_run/data/progress.json") if IN_KAGGLE else []
        src = os.path.dirname(os.path.dirname(found[-1])) if found else ""
    if src and os.path.exists(f"{src}/tokenizer.json") and os.path.exists(f"{src}/data/progress.json"):
        _h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
        if os.path.exists(f"{RUN}/tokenizer.json") and _h(f"{RUN}/tokenizer.json") != _h(f"{src}/tokenizer.json"):
            raise SystemExit(f"The checkpoint's tokenizer and the prep's tokenizer ({src}) differ; they must be the same.")
        shutil.copy(f"{src}/tokenizer.json", RUN)
        shutil.copytree(f"{src}/data", f"{RUN}/data", dirs_exist_ok=True)
        print("Reusing tokenizer and data from:", src, f"({time.time() - NB_START:.0f} s)", flush=True)
    else:
        # v0.0018.11: stop instead of quietly re-prepping (that cost GPU time and, without a token, drops the code data).
        seen = sorted(p for d in range(1, 5) for p in glob.glob("/kaggle/input/" + "*/" * d))[:40]
        raise SystemExit("LEARNS_DATA_FROM is set but no finished prep (learns18_run/data/progress.json) was found. "
                         "Add the prep version's output as an input, or clear LEARNS_DATA_FROM to prep here.\\n"
                         "What /kaggle/input holds:\\n  " + "\\n  ".join(seen))
# v0.0018.12: keep torch.compile's cache in the run folder, so it's saved with the session's output and the next
# session (and both training processes) reuse the compiled recurrence instead of compiling it again (~30 min on T4).
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(RUN, "inductor_cache")
os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"; os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"
print("Run folder:", RUN)"""),
md("## Cell 2 — The complete CNSW corpus (fetched from the LEARNS repo at a pinned commit, hash-checked)"),
code('# The CNSW corpus (Vols 1-4 + Paper 129) is ~1.2 MB, which is over Kaggle\'s 1 MB notebook limit, so it\'s fetched\n# from the LEARNS repo at a pinned commit and checked against its SHA-256 before running (v0.0018.8).\nimport hashlib, urllib.request\n_url = "https://raw.githubusercontent.com/ConsciousNode/LEARNS/a9a9025697d949fb14d17db7a6e26fb8db66e746/pytorch/cnsw_cell.py"\n_src = urllib.request.urlopen(_url, timeout=120).read()\nassert hashlib.sha256(_src).hexdigest() == "b423be1dadb468f1a7fab5cfc6fba89dba8c3b3ad683724a162fc06acb2910e1", "corpus file doesn\'t match the pinned hash"\nexec(compile(_src.decode("utf-8"), "cnsw_cell.py", "exec"))'),
md("## Cell 3 — The LEARNS v0.0018 module\nWritten to `learns18.py` so `torchrun` can launch one process per GPU."),
code("%%writefile learns18.py\n" + mod),
code("""import importlib, learns18 as L
importlib.reload(L)
HW = L.hw_report()
PRESET = PRESET_OVERRIDE or L.pick_preset(HW)
P = dict(L.PRESETS[PRESET], head="tied")
if os.path.exists(f"{RUN}/preset.json"):                  # a run keeps its original shape across sessions
    P = json.load(open(f"{RUN}/preset.json")); print("Using this run's saved preset.")
json.dump(P, open(f"{RUN}/preset.json", "w"))
if os.path.exists(f"{RUN}/tokenizer.json"):                # a reused prep must speak this tier's vocabulary
    _tv = L.load_tokenizer(f"{RUN}/tokenizer.json").get_vocab_size()
    if _tv > P["vocab_size"] or _tv < 0.9 * P["vocab_size"]:
        raise SystemExit(f"This run's tokenizer has {_tv} tokens but tier {PRESET} expects {P['vocab_size']}. "
                         "10m uses its own 8,192-token prep; 30m-500m share the 16,384-token one.")
TOTAL = TOTAL_TOKENS or P.get("train_tokens", P["prep_tokens"])
N_PROC = max(1, HW["n_gpu"])
print("Hardware:", HW)
print(f"Tier {PRESET}: {P} | AMP: {L.amp_dtype()} | processes: {N_PROC} | training target {TOTAL/1e6:.0f}M tokens")
m = L.LEARNS(L.Config(**P)); print(f"Model: {L.n_params(m)/1e6:.2f}M parameters"); del m"""),
md("## Cell 4 — Tokenizer + pre-tokenized data (resumable; skipped when already done)\nWikipedia (CC BY-SA) and FineWeb-Edu (ODC-BY) are streamed once and stored as uint16 token files in the run folder."),
code("""if DATA_FROM and os.path.exists(f"{RUN}/data/progress.json"):
    # v0.0018.12: a reused prep is used exactly as it was made. Topping it up here cost ~20 min of GPU session
    # (and, without an HF token, re-split the code share into Wikipedia and FineWeb-Edu).
    print("Reusing the prepared data as-is:", {f: f"{os.path.getsize(os.path.join(RUN, 'data', f)) / 2e6:.1f}M tokens" for f in sorted(os.listdir(f"{RUN}/data")) if f.endswith(".bin")})
else:
    L.prep(RUN, "cnsw_corpus", P["prep_tokens"], P["vocab_size"], deadline=NB_START + (SESSION_MINUTES - 15) * 60)"""),
md("## Cell 5 — Autotune: batch size and torch.compile, by measured tokens/s\nOptional second cell: v0.0017 vs v0.0018 on this exact hardware."),
code("""if PREP_ONLY:
    print("PREP_ONLY: skipped (data only this session)")
else:
    if not os.path.exists(f"{RUN}/tune.json") or json.load(open(f"{RUN}/tune.json")).get("hw", {}).get("gpu") != HW.get("gpu"):
        json.dump(P, open(f"{RUN}/preset.json", "w"))
        !python learns18.py autotune --run "{RUN}"
    else:
        print("Using saved tune:", json.load(open(f"{RUN}/tune.json")))"""),
code("%%writefile ref_v0017.py\n" + ref),
code("""if PREP_ONLY or os.environ.get("LEARNS_BENCH_V0017") != "1":
    print("v0.0017 comparison: skipped (set LEARNS_BENCH_V0017=1 to run it; it measured 1.21x per GPU on 2xT4)")
else:
    # OPTIONAL: v0.0017 (as it ran: bf16 autocast) vs v0.0018 (hardware-chosen AMP) — same size, same batch, one GPU
    import time, ref_v0017 as R, torch.nn.functional as F
    def _bench(model, B, dtype, steps=4):
        dev = next(model.parameters()).device; ids = torch.randint(0, P["vocab_size"], (B, P["chunk_len"]), device=dev)
        opt = torch.optim.AdamW(model.parameters(), 1e-4)
        for i in range(steps + 1):
            if i == 1:
                torch.cuda.synchronize() if dev.type == "cuda" else None; t0 = time.time()
            opt.zero_grad()
            with torch.autocast(dev.type, dtype=dtype or torch.float32, enabled=dtype is not None):
                out = model(ids)[0]; loss = F.cross_entropy(out.float().reshape(-1, out.size(-1)), ids.reshape(-1))
            loss.backward(); opt.step()
        torch.cuda.synchronize() if dev.type == "cuda" else None
        return B * P["chunk_len"] * steps / (time.time() - t0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); B = json.load(open(f"{RUN}/tune.json"))["batch"]
    old = R.LEARNSForCausalLM(R.LEARNSConfig(vocab_size=P["vocab_size"], dim=P["dim"], num_layers=P["num_layers"], inner_fp=1)).to(dev)
    old_dt = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev.type == "cuda" else None
    a = _bench(old, B, old_dt); del old
    new = L.LEARNS(L.Config(**P)).to(dev); b = _bench(new, B, L.amp_dtype())
    print(f"batch {B}: v0.0017 {a:,.0f} tokens/s ({old_dt}) | v0.0018 {b:,.0f} tokens/s ({L.amp_dtype()}) | {b/a:.2f}x per GPU, before DDP and compile")
    del new; import gc; gc.collect(); torch.cuda.empty_cache()"""),
md("## Cell 6 — Pre-train (all GPUs, time-budgeted, resumes automatically)"),
code("""if PREP_ONLY:
    print("PREP_ONLY: skipped (data only this session)")
else:
    TRAIN_MIN = max(1, SESSION_MINUTES - (time.time() - NB_START) / 60 - 10)   # what's left of the session, minus 10 min for the final save, eval and export
    print(f"Training for {TRAIN_MIN:.0f} minutes this session")
    !torchrun --standalone --nproc_per_node={N_PROC} learns18.py train --run "{RUN}" --total_tokens {TOTAL} --minutes {TRAIN_MIN} --ckpt_minutes 20"""),
code("""if PREP_ONLY:
    print("PREP_ONLY: skipped (data only this session)")
else:
    import csv
    rows = list(csv.DictReader(open(f"{RUN}/train_log.csv")))
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
        ax[0].plot([int(r["tokens"]) / 1e6 for r in rows], [float(r["loss"]) for r in rows]); ax[0].set_xlabel("M tokens"); ax[0].set_ylabel("train loss")
        v = [(int(r["tokens"]) / 1e6, float(r["val_bpb"])) for r in rows if r["val_bpb"]]
        if v: ax[1].plot(*zip(*v), "o-"); ax[1].set_xlabel("M tokens"); ax[1].set_ylabel("CNSW val bits/byte")
        plt.show()
    except ImportError:
        pass
    print(open(f"{RUN}/last_session.json").read())"""),
md("## Cell 7 — Clean chat SFT (human-written, licensed, with provenance manifest)\nRuns by itself once pre-training has reached the token target; before that, Run All skips it. Set `LEARNS_FORCE_SFT=1` to run it early anyway."),
code("""if PREP_ONLY:
    print("PREP_ONLY: skipped (data only this session)")
else:
    _done = json.load(open(f"{RUN}/last_session.json")).get("tokens", 0) if os.path.exists(f"{RUN}/last_session.json") else 0
    if _done >= TOTAL or os.environ.get("LEARNS_FORCE_SFT") == "1":
        if not os.path.exists(f"{RUN}/sft.jsonl"):
            L.build_sft(RUN)
        print(json.dumps(json.load(open(f"{RUN}/sft_manifest.json")), indent=1))
        !python learns18.py sft --run "{RUN}" --sft_steps {SFT_STEPS}
    else:
        print(f"Skipping SFT: pre-training at {_done/1e6:.1f}M of {TOTAL/1e6:.0f}M tokens. Run the notebook again next session to keep training.")"""),
md("## Cell 8 — Chat (state carried across turns, suffix window included)"),
code("""if PREP_ONLY:
    print("PREP_ONLY: skipped (data only this session)")
else:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    which = "sft_ckpt" if os.path.exists(f"{RUN}/sft_ckpt/model.safetensors") else "ckpt"
    model, cfg = L.load_model(RUN, dev, which); tok = L.load_tokenizer(f"{RUN}/tokenizer.json")
    print(f"Loaded {which}: {L.n_params(model)/1e6:.1f}M params")
    state = None
    for q in ["Hello!", "What is logic?", "Why is the sky blue?"]:
        reply, state = L.chat(model, tok, q, state, temperature=0.7, max_tokens=120)
        print(f"User: {q}\\nLEARNS: {reply}\\n")"""),
md("## Cell 9 — Export (weights, tokenizer, config, logs, SFT manifest)"),
code("""if PREP_ONLY:
    print("PREP_ONLY: skipped (data only this session)")
else:
    keep = ["ckpt", "sft_ckpt", "tokenizer.json", "preset.json", "tune.json", "train_log.csv", "last_session.json", "sft_manifest.json"]
    exp = os.path.join(os.path.dirname(RUN), "learns18_export"); shutil.rmtree(exp, ignore_errors=True); os.makedirs(exp)
    for k in keep:
        s = os.path.join(RUN, k)
        if os.path.isdir(s): shutil.copytree(s, os.path.join(exp, k))
        elif os.path.exists(s): shutil.copy(s, exp)
    print("Exported ->", shutil.make_archive(exp, "zip", exp))"""),
]
nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}, "accelerator": "GPU"}
nbf.write(nb, "LEARNS_v0.0018.ipynb")
print("cells", len(cells))
