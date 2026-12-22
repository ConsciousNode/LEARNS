# LEARNS v0.0018 — ConsciousNode SoftWorks (MIT). One module: model, data prep, autotune, DDP pre-training,
# clean SFT, chat. Written to run unchanged on Colab (CPU / T4 / A100) and Kaggle (2x T4 / P100).
#
# What changed from v0.0017 (each one tested in tests_learns18.py):
#  * Same LEARNS cell, refactored for speed: everything that depends only on the input tokens (suffix window,
#    the "a" path, the B-gate, the embedding part of the program input) is computed for the whole chunk at once;
#    only the true recurrence runs per token, with fused matmuls. Proven equal to v0.0017 to float64 precision.
#  * The dead half of W_A is gone (with inner_fp=1 its input was always zero): same function, fewer weights.
#  * The suffix window now carries across chunk boundaries and single-token generation (v0.0017 reset it every
#    call, so chat generated every token with sfx = 0, unlike training).
#  * One tied output head by default instead of two untied vocab heads (60% of v0.0017's params were vocab).
#  * Truncated BPTT with real length: long sequences cut into chunks, state carried between chunks.
#  * Mixed precision chosen by hardware: bf16 only where tensor cores support it (Ampere+), fp16 + GradScaler on
#    T4/P100. Real multi-GPU via DDP (torchrun), not DataParallel. Batch size and torch.compile picked by measured
#    throughput, not guesses.
#  * Pre-tokenized uint16 token files: the GPU never waits on downloads or tokenization.
#  * Exact resume: weights, optimizer, scaler, step, token count; time-budgeted sessions; CSV training log.
#  * Tokenizer starts from the full 256-byte alphabet (truly lossless) and separates <|eos|> (document) from
#    <|end|> (assistant turn).
#  * SFT on human-written, permissively licensed data (OpenAssistant oasst2, Apache-2.0; Databricks Dolly-15k,
#    CC BY-SA 3.0) with a provenance manifest. No model-generated data.
import os, sys, json, math, time, random, argparse, hashlib, glob, shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VERSION = "0.0018.14"
SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|end|>"]
SFX_WIN = 16
RET = 1.0 / (1.0 + math.exp(-2.2))

# ----------------------------------------------------------------------------------------------- hardware
def hw_report():
    d = {"torch": torch.__version__, "cuda": torch.cuda.is_available(), "n_gpu": torch.cuda.device_count(),
         "cpus": os.cpu_count()}
    try:
        d["ram_gb"] = round(int(open("/proc/meminfo").read().split("MemTotal:")[1].split()[0]) / 1e6, 1)
    except Exception:
        d["ram_gb"] = None
    if d["cuda"]:
        p = torch.cuda.get_device_properties(0)
        d.update(gpu=p.name, vram_gb=round(p.total_memory / 1e9, 1), cc=list(torch.cuda.get_device_capability(0)))
    return d

def amp_dtype():
    """bf16 only where the hardware has bf16 tensor cores (compute capability >= 8: A100, L4, H100).
    T4 (7.5) and P100 (6.0) emulate bf16 slowly, so they get fp16 + GradScaler. CPU trains in fp32."""
    if not torch.cuda.is_available():
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

PRESETS = {  # five size tiers, 10M to 0.5B, all balanced ternary. train_tokens ~ 20 per parameter.
    # v0.0018.6: two tokenizers. 10m has its own 8,192-token vocabulary (so the embedding doesn't eat a tiny model);
    # 30m-500m share one 16,384-token vocabulary, so one prep feeds all four and the big ones can teach the small ones.
    # prep_tokens is what goes on disk (uint16, 2 bytes/token); capped at 5B (10 GB) to fit Kaggle's working disk,
    # so the 500m tier sees its data about twice. Windows are sampled at random, so any train/prep ratio works.
    "10m":   dict(vocab_size=8192,  dim=320,  num_layers=8,  seq_len=512,  chunk_len=64, lr=6e-4,   prep_tokens=200_000_000, train_tokens=200_000_000),
    "30m":   dict(vocab_size=16384, dim=448,  num_layers=12, seq_len=512,  chunk_len=64, lr=5e-4,   prep_tokens=600_000_000, train_tokens=600_000_000),
    "100m":  dict(vocab_size=16384, dim=768,  num_layers=16, seq_len=512,  chunk_len=64, lr=4e-4,   prep_tokens=2_000_000_000, train_tokens=2_000_000_000),
    "250m":  dict(vocab_size=16384, dim=1152, num_layers=19, seq_len=1024, chunk_len=64, lr=3e-4,   prep_tokens=5_000_000_000, train_tokens=5_000_000_000),
    "500m":  dict(vocab_size=16384, dim=1536, num_layers=22, seq_len=1024, chunk_len=64, lr=2.5e-4, prep_tokens=5_000_000_000, train_tokens=10_000_000_000),
    "smoke": dict(vocab_size=1024,  dim=64,   num_layers=2,  seq_len=128,  chunk_len=32, lr=1e-3,   prep_tokens=2_000_000, train_tokens=2_000_000),
}

def pick_preset(hw):
    """Default tier for the hardware. Any tier can be chosen with LEARNS_PRESET; this is only the starting guess."""
    if not hw["cuda"]:
        return "10m"
    if hw["cc"][0] >= 8 and hw["vram_gb"] >= 35:
        return "250m"
    return "100m" if hw["n_gpu"] >= 2 else "30m"

# ----------------------------------------------------------------------------------------------- model
def ste_ternary(w):
    scale = w.abs().mean() + 1e-8
    thr = 0.5 * scale
    q = torch.where(w > thr, torch.ones_like(w), torch.where(w < -thr, -torch.ones_like(w), torch.zeros_like(w)))
    return w + (q * scale - w).detach()

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__(); self.weight = nn.Parameter(torch.ones(dim)); self.eps = eps
    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

def _w(out_f, in_f, fan_in):
    # nn.Linear's default init, with the fan-in of the original (unsplit) v0.0017 matrix
    b = 1.0 / math.sqrt(fan_in)
    return nn.Parameter(torch.empty(out_f, in_f).uniform_(-b, b))

class Block(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.W_A = _w(D, D, 2 * D)                                   # sfx -> a   (v0.0017 W_A[:, D:])
        self.ln_a = nn.LayerNorm(D)
        self.W_Bh, self.W_Br = _w(D, D, 2 * D), _w(D, D, 2 * D)      # v0.0017 W_B split [h | R_comb]
        self.W_gA, self.W_gB = _w(D, D, D), _w(D, D, D)
        self.W_pxh, self.W_pxk, self.W_pxe = _w(D, D, 3 * D), _w(D, D, 3 * D), _w(D, D, 3 * D)  # W_px split
        self.W_prog = _w(D, D, D)
        self.thetas = nn.Parameter(torch.randn(D // 2) * 0.01)
        self.norm = RMSNorm(D)

class Config:
    def __init__(self, vocab_size=8192, dim=256, num_layers=6, head="tied", ternary_qat=True, ternary_embed=True, **_):
        self.vocab_size, self.dim, self.num_layers, self.head, self.ternary_qat = vocab_size, dim, num_layers, head, ternary_qat
        self.ternary_embed = ternary_embed   # v0.0018.2: the token embedding (and so the tied head) is ternary too
    def to_dict(self):
        return dict(vocab_size=self.vocab_size, dim=self.dim, num_layers=self.num_layers, head=self.head,
                    ternary_qat=self.ternary_qat, ternary_embed=self.ternary_embed, version=VERSION)

def _recurrence(h, RA, RB, a, gB, ea, Rcat, Hcat, WgA, Wpxk, Wprog, cos, sin, nw, eps, recA, recB, lnA, lnB, ret: float):
    """The true per-token recurrence for one chunk. a, gB, ea: lists (per layer) of (B, T, D). Returns per-step
    h and mixed R stacked over T, plus the final state. Kept as a plain function so torch.compile can fuse it."""
    B, T, D = a[0].shape
    L = len(Hcat)
    hs, rs = [], []
    for t in range(T):
        Rc = 0.5 * (RA + RB)
        rp = (Rc @ Rcat.t()).view(B, L, 2, D)
        KA = KB = None
        for l in range(L):
            hp = h @ Hcat[l].t()
            b = torch.tanh(hp[:, :D] + rp[:, l, 0])
            KA = torch.sigmoid(b @ WgA[l].t()) * a[l][:, t]
            KB = gB[l][:, t] * b
            px = torch.tanh(hp[:, D:] + (0.5 * (KA + KB)) @ Wpxk[l].t() + rp[:, l, 1] + ea[l][:, t])
            P = px @ Wprog[l].t()
            he, ho = h[:, 0::2], h[:, 1::2]
            hr = torch.stack((cos[l] * he - sin[l] * ho, sin[l] * he + cos[l] * ho), dim=-1).view(B, D)
            x = ret * hr + P
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * nw[l]
        RA = F.layer_norm(RA + torch.cat([KA, RB], -1) @ recA.t(), (D,), lnA[0], lnA[1])
        RB = F.layer_norm(RB + torch.cat([KB, RA], -1) @ recB.t(), (D,), lnB[0], lnB[1])
        hs.append(h); rs.append(0.5 * (RA + RB))
    return torch.stack(hs, 1), torch.stack(rs, 1), h, RA, RB

class LEARNS(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        V, D, L = cfg.vocab_size, cfg.dim, cfg.num_layers
        self.embed = nn.Embedding(V, D)
        self.W_rel = _w(D, D, D)
        self.blocks = nn.ModuleList([Block(D) for _ in range(L)])
        self.W_recA, self.W_crossA, self.W_recB, self.W_crossB = (_w(D, D, D) for _ in range(4))
        self.ln_recA, self.ln_recB = nn.LayerNorm(D), nn.LayerNorm(D)
        if cfg.head == "dual":
            self.W_frontier, self.W_present = _w(V, D, D), _w(V, D, D)
        else:
            self.out_norm = RMSNorm(D)
        self.step_fn = _recurrence

    def q(self, w):
        return ste_ternary(w) if self.cfg.ternary_qat else w

    def E(self):
        """The token embedding as the model uses it: ternary (one scale) when ternary_embed is on, all the way down."""
        return self.q(self.embed.weight) if self.cfg.ternary_embed else self.embed.weight

    def init_state(self, B, device, dtype=torch.float32):
        D = self.cfg.dim
        z = torch.zeros(B, D, device=device, dtype=dtype)
        return (z, z.clone(), z.clone(), torch.zeros(B, SFX_WIN, D, device=device, dtype=dtype), 0)

    def suffix(self, emb, hist, pos):
        """v0.0017's suffix: weighted mean of up to 16 previous embeddings, weights (n-k+1)/n^2 for the k-th
        previous token, n = min(position, 16). v0.0018 counts position across calls (hist holds the last 16)."""
        B, T, D = emb.shape
        ext = torch.cat([hist.to(emb.dtype), emb], 1)                  # (B, 16+T, D)
        g = torch.arange(T, device=emb.device) + pos                    # global position of each token
        n = g.clamp(max=SFX_WIN).to(emb.dtype)
        k = torch.arange(1, SFX_WIN + 1, device=emb.device).to(emb.dtype)
        w = torch.where(k[None, :] <= n[:, None], (n[:, None] - k[None, :] + 1) / (n[:, None] ** 2).clamp(min=1), torch.zeros((), dtype=emb.dtype, device=emb.device))
        sfx = torch.zeros_like(emb)
        for kk in range(1, SFX_WIN + 1):
            sfx = sfx + ext[:, SFX_WIN - kk: SFX_WIN - kk + T] * w[:, kk - 1].view(1, T, 1)
        return sfx, ext[:, -SFX_WIN:]

    def forward(self, ids, state=None, return_hidden=False):
        B, T = ids.shape
        D, L = self.cfg.dim, self.cfg.num_layers
        emb = F.embedding(ids, self.E())
        if state is None:
            state = self.init_state(B, ids.device, emb.dtype)
        h, RA, RB, hist, pos = state
        h, RA, RB = h.to(emb.dtype), RA.to(emb.dtype), RB.to(emb.dtype)
        sfx, hist = self.suffix(emb, hist, pos)
        q = self.q
        a, gB, ea, Hcat, Rrows, WgA, Wpxk, Wprog, cos, sin, nw = [], [], [], [], [], [], [], [], [], [], []
        Wrel = q(self.W_rel)
        for blk in self.blocks:          # everything that depends only on the tokens: whole chunk at once
            # Ternary QAT quantizes W_B and W_px as whole matrices (one scale each), exactly like v0.0017.
            # W_A's scale now comes from its live half only (v0.0017's included the never-trained dead half).
            WBh, WBr = q(torch.cat([blk.W_Bh, blk.W_Br], 1)).split(D, 1)
            Wph, Wpk, Wpe = q(torch.cat([blk.W_pxh, blk.W_pxk, blk.W_pxe], 1)).split(D, 1)
            al = blk.ln_a(torch.tanh(sfx @ q(blk.W_A).t()))
            a.append(al); gB.append(torch.sigmoid(al @ q(blk.W_gB).t())); ea.append(emb @ Wpe.t())
            Hcat.append(torch.cat([WBh, Wph], 0))
            Rrows += [WBr, Wpe @ Wrel]                                  # W_px_e(W_rel R) folded into one matrix
            WgA.append(q(blk.W_gA)); Wpxk.append(Wpk); Wprog.append(q(blk.W_prog))
            cos.append(torch.cos(blk.thetas)); sin.append(torch.sin(blk.thetas)); nw.append(blk.norm.weight)
        Rcat = torch.cat(Rrows, 0)
        recA = torch.cat([q(self.W_recA), q(self.W_crossA)], 1)
        recB = torch.cat([q(self.W_recB), q(self.W_crossB)], 1)
        H, R, h, RA, RB = self.step_fn(h, RA, RB, a, gB, ea, Rcat, Hcat, WgA, Wpxk, Wprog, cos, sin, nw,
                                       self.blocks[0].norm.eps, recA, recB, (self.ln_recA.weight, self.ln_recA.bias),
                                       (self.ln_recB.weight, self.ln_recB.bias), RET)
        new_state = (h, RA, RB, hist, pos + T)
        if return_hidden:
            return H, R, new_state
        return self.head(H, R), new_state

    def head(self, H, R):
        if self.cfg.head == "dual":
            return R @ self.q(self.W_frontier).t() + H @ self.q(self.W_present).t()
        # Tied head: the embedding is N(0,1) per element (as in v0.0017), so scale by 1/sqrt(D) to start at
        # unit-variance logits (initial loss ~ ln V instead of ~ ln V + D/2).
        return (self.out_norm(H + R) @ self.E().t()) * (self.cfg.dim ** -0.5)

def detach_state(s):
    h, RA, RB, hist, pos = s
    return (h.detach(), RA.detach(), RB.detach(), hist.detach(), pos)

def n_params(m):
    return sum(p.numel() for p in m.parameters())

# ----------------------------------------------------------------------------------------------- tokenizer + data
CNSW_PASSES = (8, 32)   # v0.0018.3: most times a run reads Vols 1-3, and Vol 4, whatever the tier (LEARNS_CNSW_PASSES="8,32")
VAL_EVERY = 40          # every 40th paragraph of Vols 1-3 is held out as validation

def corpus_texts(corpus_dir):
    """v0.0018.3 split. All of Vol 4 (The Tally: Papers 100-128, the errata 124-128 and the five audit appendices)
    trains, so the model learns the audit culture. Validation is every 40th paragraph of Vols 1-3; the test set is
    Paper 129, written under the Receipts Protocol and never trained on. Returns (vols 1-3 train, vol 4, val, test)."""
    b = {os.path.basename(f): open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(corpus_dir, "*.txt"))}
    train13, val = [], []
    for v in ("vol1_chakram.txt", "vol2_spiral.txt", "vol3_drill.txt"):
        paras = b[v].split("\n\n")
        train13.append("\n\n".join(p for i, p in enumerate(paras) if i % VAL_EVERY != VAL_EVERY // 2))
        val += [p for i, p in enumerate(paras) if i % VAL_EVERY == VAL_EVERY // 2]
    return train13, [b["vol4_tally.txt"]], "\n\n".join(val), b["paper129_still_no_buts.txt"]

def cnsw_weights(tokens, total, sizes, passes=None):
    """Share of each batch drawn from Vols 1-3 ("cnsw") and Vol 4 ("cnsw4"), set so a whole run reads each at most
    `passes` times. 60% of the passes land in the first 80% of training, 40% in the final 20% (the decay), keeping
    v0.0017's heavier CNSW cooldown. Each share is capped (15% / 35%) so small tiers stay mostly web text."""
    if passes is None:
        passes = tuple(int(x) for x in os.environ.get("LEARNS_CNSW_PASSES", "%d,%d" % CNSW_PASSES).split(","))
    late = tokens >= 0.8 * total
    frac, span, cap = (0.4, 0.2, 0.35) if late else (0.6, 0.8, 0.15)
    w = {s: p * frac * sizes.get(s, 0) / max(1, span * total) for s, p in zip(("cnsw", "cnsw4"), passes)}
    t = sum(w.values())
    if t > cap:
        w = {k: v * cap / t for k, v in w.items()}
    return w

WEB_SHARE = {"wiki": 0.40, "fwe": 0.40, "code": 0.10, "nature": 0.10}   # share of the prepared web budget per source
# v0.0018.5 "nature": animals, plants, fungi, ecology and pet care, filtered from English and Simple English Wikipedia
NATURE_TERMS = ("species", "genus", "habitat", "native to", "endemic", "predator", "prey", "mammal", "bird", "reptile",
                "amphibian", "insect", "spider", "flowering plant", "shrub", "fungus", "fungi", "mushroom", "ecosystem",
                "wildlife", "breed", "veterinar", "plumage", "larva", "pollinat", "herbivor", "carnivor", "omnivor",
                "nocturnal", "migrat", "conservation status", "iucn", "taxonom", "botan", "zoolog", "leaves", "seeds",
                "fur", "feathers", "scales", "nest", "litter", "foraging", "diet", "lifespan", "tail")

def is_nature(text, min_len=2500):
    """Keeps an article if its opening (first 2,000 characters) uses at least 4 different nature terms and the
    article is long enough to say something (skips the 'X is a species of moth in the family Y' stubs)."""
    if len(text) < min_len:
        return False
    head = text[:2000].lower()
    return sum(t in head for t in NATURE_TERMS) >= 4
CODE_LANGS = ("html", "css", "javascript", "python")      # The Stack dedup v1.2 folders (data/<lang>)
_EMAIL = None

def _clean_code(row):
    """v0.0018.4 filters for The Stack (permissive licenses only, opt-outs removed upstream). Skips files that are
    huge, minified, mostly non-text, generated, or hold private keys or API tokens; redacts e-mail and IP addresses.
    Returns text or None."""
    global _EMAIL
    import re
    if _EMAIL is None:
        _EMAIL = (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
                  re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
                  re.compile(r"PRIVATE KEY-----|ssh-(?:rsa|ed25519) AAAA|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{32,}"))
    t = row.get("content") or ""
    if not t or len(t) > 100_000 or row.get("max_line_length", 0) > 1000 or row.get("alphanum_fraction", 1) < 0.25:
        return None
    if _EMAIL[2].search(t):                     # private keys and API tokens: drop the whole file
        return None
    head = t[:600].lower()
    if "auto-generated" in head or "autogenerated" in head or "do not edit" in head:
        return None
    return _EMAIL[1].sub("<IP>", _EMAIL[0].sub("<EMAIL>", t))   # The Stack's card warns PII redaction is unfinished

def web_stream(source, skip=0, seed=0, provenance=None, en_taken=0):
    """Yields (index, text). For "code", interleaves the four languages and, if `provenance` is a file path,
    appends one JSON line per kept file (repo, path, licenses, hash) so every file can be attributed."""
    from datasets import load_dataset
    if source == "code":
        tok = os.environ.get("HF_TOKEN")
        its = [iter(load_dataset("bigcode/the-stack-dedup", data_dir=f"data/{l}", split="train", streaming=True, token=tok))
               for l in CODE_LANGS]
        i, kept, live = 0, 0, list(range(len(its)))
        pf = open(provenance, "a") if provenance else None
        while live:
            for k in list(live):
                try:
                    row = next(its[k])
                except StopIteration:
                    live.remove(k); continue
                idx = i; i += 1                       # raw row index across all four languages (0-based)
                if idx < skip:
                    continue
                text = _clean_code(row)
                if text is None:
                    continue
                if pf:
                    pf.write(json.dumps({"lang": CODE_LANGS[k], "repo": row.get("max_stars_repo_name"), "path": row.get("max_stars_repo_path"),
                                         "licenses": row.get("max_stars_repo_licenses"), "hexsha": row.get("hexsha")}) + "\n")
                yield idx, text
        return
    if source == "nature":
        # Two English Wikipedia rows, then one Simple English row (plain sentences: the register a kids' tool speaks in)
        en = iter(load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True))
        simple = iter(load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True))
        # v0.0018.10: the "wiki" source reads the same English dump from its start, so English rows it already took
        # (en_taken = its row count) are skipped here; before this, critter articles in that range were read twice.
        i, n_en, live = 0, 0, {"en": en, "simple": simple}
        while live:
            for k in ("en", "en", "simple"):
                if k not in live:
                    continue
                try:
                    row = next(live[k])
                except StopIteration:
                    live.pop(k); continue
                idx = i; i += 1
                if k == "en":
                    n_en += 1
                if idx < skip:
                    continue
                if k == "en" and n_en <= en_taken:
                    continue
                if is_nature(row["text"], 2500 if k == "en" else 1200):
                    yield idx, row["text"]
        return
    if source == "wiki":
        ds = load_dataset("wikimedia/wikipedia", "20231101.en", split="train", streaming=True)
    else:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for i, row in enumerate(ds.skip(skip)):
        yield skip + i, row["text"]

def code_available():
    """The Stack is gated: it needs a Hugging Face token from an account that accepted its terms."""
    if not os.environ.get("HF_TOKEN"):
        return False
    try:
        next(web_stream("code"))
        return True
    except Exception as e:
        print("[code] The Stack not reachable with this token (accept its terms on Hugging Face?):", str(e)[:200])
        return False

def load_tokenizer(path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(path)

def train_tokenizer(run, vocab_size, corpus_dir, n_web_docs=4000):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    train13, train4, _, _ = corpus_texts(corpus_dir)   # v0.0018.9: 4 parts since v0.0018.3 (the val/test texts stay out)
    train = train13 + train4
    def it():
        yield from train
        srcs = ("wiki", "fwe", "nature", "code") if code_available() else ("wiki", "fwe", "nature")
        for src in srcs:
            n = int(n_web_docs * WEB_SHARE[src] / sum(WEB_SHARE[x] for x in srcs))
            for j, (i, t) in enumerate(web_stream(src)):
                if j >= n:
                    break
                yield t
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())   # all 256 bytes: lossless
    tok.train_from_iterator(it(), trainer=trainer)
    tok.save(os.path.join(run, "tokenizer.json"))
    return tok

def lossless_check(tok):
    samples = ["Logic produces necessary conclusions.", "naïve café — ∑ 雨 🐢 \t\x01 end", "Ninety Six, SC: 15 acres."]
    return all(tok.decode(tok.encode(s).ids) == s for s in samples)

def _append(path, ids):
    np.asarray(ids, dtype=np.uint16).tofile(open(path, "ab"))

def prep(run, corpus_dir, budget, vocab_size, log=print, deadline=None):
    """Tokenizer (trained once, then reused) + pre-tokenized uint16 files. Resumable and extendable: each web
    source remembers how many documents it has consumed, so a bigger budget later just continues the stream."""
    os.makedirs(run, exist_ok=True)
    tp = os.path.join(run, "tokenizer.json")
    tok = load_tokenizer(tp) if os.path.exists(tp) else train_tokenizer(run, vocab_size, corpus_dir)
    assert tok.get_vocab_size() <= 65535, "uint16 token files need vocab <= 65535"
    log(f"tokenizer: vocab {tok.get_vocab_size()} | lossless on unicode samples: {lossless_check(tok)}")
    eos = tok.token_to_id("<|eos|>")
    data = os.path.join(run, "data"); os.makedirs(data, exist_ok=True)
    train13, train4, val, test = corpus_texts(corpus_dir)
    split_p = os.path.join(data, "cnsw_split.json")
    if not os.path.exists(split_p) or json.load(open(split_p)).get("split") != "v0.0018.3":
        for name, docs in (("cnsw", train13), ("cnsw4", train4)):          # (re)built for the v0.0018.3 split
            ids = []
            for d in docs:
                for p in d.split("\n\n"):
                    if p.strip():
                        ids += tok.encode(p).ids + [eos]
            if os.path.exists(os.path.join(data, f"{name}.bin")): os.remove(os.path.join(data, f"{name}.bin"))
            _append(os.path.join(data, f"{name}.bin"), ids)
        json.dump({"val": val, "test": test}, open(os.path.join(data, "cnsw_eval.json"), "w"))
        json.dump({"split": "v0.0018.3", "val": f"every {VAL_EVERY}th paragraph of Vols 1-3", "test": "Paper 129",
                   "train": "Vols 1-3 (rest) as cnsw, all of Vol 4 as cnsw4"}, open(split_p, "w"), indent=1)
    prog_p = os.path.join(data, "progress.json")
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {}
    srcs = ["wiki", "fwe", "nature"] + (["code"] if code_available() else [])
    if "code" not in srcs:
        log("[code] no HF_TOKEN for The Stack: preparing without code (wiki and FineWeb-Edu take its share)")
    for src in srcs:
        target = int(budget * WEB_SHARE[src] / sum(WEB_SHARE[x] for x in srcs))
        docs, have = prog.get(src, [0, 0])                                            # [docs, tokens]
        if have >= target:
            continue
        t0, batch = time.time(), []
        stream = web_stream(src, skip=docs, provenance=os.path.join(data, "code_provenance.jsonl") if src == "code" else None,
                            en_taken=prog.get("wiki", [0, 0])[0] if src == "nature" else 0)
        def flush():
            nonlocal have, docs, last
            enc = tok.encode_batch(batch)
            ids = []
            for e in enc:
                ids += e.ids + [eos]
            _append(os.path.join(data, f"{src}.bin"), ids)
            have += len(ids); docs = last + 1; batch.clear()     # resume after the last row read (kept or not)
            prog[src] = [docs, have]; json.dump(prog, open(prog_p, "w"))
        last = docs - 1
        for last, text in stream:
            batch.append(text)
            if len(batch) >= 128:
                flush()
                log(f"  {src}: {have/1e6:.1f}M / {target/1e6:.0f}M tokens ({have/max(1e-9, time.time()-t0)/1e6:.2f}M tok/s)")
                if have >= target:
                    break
                if deadline and time.time() > deadline:     # v0.0018.7: stop cleanly before the session limit
                    break
        if batch and have < target:
            flush()
        if deadline and time.time() > deadline and have < target:
            log(f"[prep] session time is up: {src} at {have/1e6:.0f}M of {target/1e6:.0f}M tokens. Progress is saved; "
                "run another session with LEARNS_DATA_FROM=auto (this version's output added as input) to continue.")
            break
    sizes = {s: os.path.getsize(os.path.join(data, f"{s}.bin")) // 2 for s in ("cnsw", "cnsw4", "wiki", "fwe", "nature", "code") if os.path.exists(os.path.join(data, f"{s}.bin"))}
    log("token files:", {k: f"{v/1e6:.1f}M" for k, v in sizes.items()})
    return sizes

class Sampler:
    """Random windows from the token files, deterministic in (seed, rank, step): exact resume without saving RNG."""
    def __init__(self, run, seed=0, rank=0):
        d = os.path.join(run, "data")
        self.mm = {s: np.memmap(os.path.join(d, f"{s}.bin"), dtype=np.uint16, mode="r")
                   for s in ("cnsw", "cnsw4", "wiki", "fwe", "nature", "code") if os.path.exists(os.path.join(d, f"{s}.bin"))}
        self.sizes = {s: len(m) for s, m in self.mm.items()}
        self.seed, self.rank = seed, rank
    def batch(self, step, B, n, weights):
        """weights: {"cnsw": share, "cnsw4": share}; the rest of the batch is web text, split evenly."""
        rng = np.random.default_rng([self.seed, self.rank, step])
        web = [s for s in ("wiki", "fwe", "nature", "code") if s in self.mm]
        wp = np.array([self.sizes[s] for s in web], dtype=np.float64); wp = wp / wp.sum() if len(web) else wp  # by size
        named = [(s, w) for s, w in weights.items() if s in self.mm and w > 0]
        out = np.empty((B, n), dtype=np.int64)
        for i in range(B):
            r, src = rng.random(), None
            for s, w in named:
                if r < w: src = s; break
                r -= w
            if src is None:
                src = web[rng.choice(len(web), p=wp)] if web else named[0][0]
            m = self.mm[src]
            o = rng.integers(0, len(m) - n - 1)
            out[i] = m[o:o + n]
        return torch.from_numpy(out)

# ----------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def eval_bpb(model, tok, text, device, dtype, max_bytes=None, chunk=256):
    # v0.0018.13: evaluate with the plain (eager) recurrence. The compiled one is built for the training batch
    # shape (dynamic=False), so a batch of 1 here made torch.compile start over (~40 min on a T4), and under DDP
    # the other GPU timed out waiting (Plank session 1 died this way at step 500).
    fn, model.step_fn = model.step_fn, _recurrence
    try:
        return _eval_bpb(model, tok, text, device, dtype, max_bytes, chunk)
    finally:
        model.step_fn = fn

def _eval_bpb(model, tok, text, device, dtype, max_bytes=None, chunk=256):
    model.eval()
    sub = text if max_bytes is None else text.encode("utf-8")[:max_bytes].decode("utf-8", "ignore")
    ids = tok.encode(sub).ids
    nats, state = 0.0, None
    for i in range(0, len(ids) - 1, chunk):
        c = ids[i:i + chunk + 1]
        if len(c) < 2:
            break
        x = torch.tensor([c[:-1]], device=device); y = torch.tensor([c[1:]], device=device)
        with torch.autocast(device_type="cuda" if device.type == "cuda" else "cpu", dtype=dtype or torch.float32, enabled=dtype is not None):
            logits, state = model(x, state)
        nats += F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="sum").item()
        state = detach_state(state)
    model.train()
    return nats / (math.log(2) * len(sub.encode("utf-8")))

# ----------------------------------------------------------------------------------------------- one TBPTT step
def tbptt_step(model, ddp_model, x, chunk, dtype, scaler, mask=None, accumulate=False):
    """x: (B, n+1) tokens. Cuts into chunks, carries state, backward per chunk. Under DDP the gradient all-reduce
    happens only on the last chunk (no_sync), so multi-GPU costs one sync per step, not one per chunk."""
    B, n1 = x.shape
    n = n1 - 1
    n_chunks = max(1, n // chunk)
    state, total = None, 0.0
    denom = (mask[:, 1:].sum().clamp(min=1).float() if mask is not None else None)
    for ci in range(n_chunks):
        xi = x[:, ci * chunk:(ci + 1) * chunk]; yi = x[:, ci * chunk + 1:(ci + 1) * chunk + 1]
        last = ci == n_chunks - 1 and not accumulate
        ctx = ddp_model.no_sync() if (hasattr(ddp_model, "no_sync") and not last) else _null()
        with ctx:
            with torch.autocast(device_type="cuda" if x.is_cuda else "cpu", dtype=dtype or torch.float32, enabled=dtype is not None):
                logits, state = ddp_model(xi, state)
                ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), yi.reshape(-1), reduction="none")
                if mask is not None:
                    mi = mask[:, ci * chunk + 1:(ci + 1) * chunk + 1].reshape(-1).float()
                    loss = (ce * mi).sum() / denom
                else:
                    loss = ce.mean() / n_chunks
            (scaler.scale(loss) if scaler is not None else loss).backward()
        total += loss.item()
        state = detach_state(state)
    return total

class _null:
    def __enter__(self): return self
    def __exit__(self, *a): return False

# ----------------------------------------------------------------------------------------------- autotune
def autotune(run, preset, log=print, max_batch=1024, compile_try=True):
    """Pick the per-GPU batch by measured tokens/s (stop at OOM or when doubling stops paying), then try
    torch.compile on the recurrence and keep it only if it is measurably faster. Writes run/tune.json."""
    cfg = Config(**preset)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = amp_dtype()
    model = LEARNS(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda") if dt == torch.float16 else None
    C = preset["chunk_len"]
    def measure(B, steps=3):
        x = torch.randint(0, cfg.vocab_size, (B, C + 1), device=dev)
        for i in range(steps + 1):
            if i == 1:
                if dev.type == "cuda": torch.cuda.synchronize()
                t0 = time.time()
            opt.zero_grad(set_to_none=True)
            tbptt_step(model, model, x, C, dt, scaler)
            if scaler: scaler.step(opt); scaler.update()
            else: opt.step()
        if dev.type == "cuda": torch.cuda.synchronize()
        return B * C * steps / (time.time() - t0)
    best_b, best_tps, B, results = None, 0.0, 8, {}
    while B <= max_batch:
        try:
            tps = measure(B)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                log(f"  batch {B}: out of memory"); torch.cuda.empty_cache(); break
            raise
        results[B] = round(tps)
        log(f"  batch {B}: {tps:,.0f} tokens/s")
        if tps > best_tps * 1.05:
            best_b, best_tps = B, tps
        else:
            break
        B *= 2
    use_compile = False
    if compile_try and dev.type == "cuda":
        try:
            model.step_fn = torch.compile(_recurrence, dynamic=False)
            measure(best_b, steps=2)                                # warm-up compile
            tps_c = measure(best_b)
            log(f"  torch.compile: {tps_c:,.0f} tokens/s (eager {best_tps:,.0f})")
            use_compile = tps_c > best_tps * 1.05
        except Exception as e:
            log(f"  torch.compile unavailable here ({type(e).__name__}); staying eager")
    t = {"batch": best_b, "tokens_per_s_one_gpu": round(best_tps), "compile": use_compile, "all": results,
         "amp": str(dt), "hw": hw_report()}
    json.dump(t, open(os.path.join(run, "tune.json"), "w"), indent=1)
    log(f"autotune -> batch {best_b}/GPU, compile={use_compile}, ~{best_tps:,.0f} tokens/s per GPU, amp={dt}")
    return t

# ----------------------------------------------------------------------------------------------- training
def lr_at(tokens, total, peak, warm_frac=0.01, decay_frac=0.2, floor=0.1):
    """Warmup-Stable-Decay over the planned token total: sessions can stop and resume anywhere."""
    w, d0 = warm_frac * total, (1 - decay_frac) * total
    if tokens < w:
        return peak * max(tokens, 1) / w
    if tokens < d0:
        return peak
    p = min(1.0, (tokens - d0) / max(1, total - d0))
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))

def save_ckpt(run, model, opt, scaler, meta):
    from safetensors.torch import save_file
    tmp = os.path.join(run, "ckpt.tmp"); os.makedirs(tmp, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, os.path.join(tmp, "model.safetensors"))
    torch.save({"opt": opt.state_dict(), "scaler": scaler.state_dict() if scaler else None, **meta}, os.path.join(tmp, "train_state.pt"))
    json.dump(model.cfg.to_dict(), open(os.path.join(tmp, "config.json"), "w"), indent=1)
    final = os.path.join(run, "ckpt")
    if os.path.exists(final):
        shutil.rmtree(final + ".old", ignore_errors=True); os.replace(final, final + ".old")
    os.replace(tmp, final)
    shutil.rmtree(final + ".old", ignore_errors=True)

def load_model(run, device, which="ckpt"):
    from safetensors.torch import load_file
    d = os.path.join(run, which)
    cfg = Config(**json.load(open(os.path.join(d, "config.json"))))
    m = LEARNS(cfg)
    m.load_state_dict(load_file(os.path.join(d, "model.safetensors")))
    return m.to(device), cfg

def train(args):
    import torch.distributed as dist
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0")); local = int(os.environ.get("LOCAL_RANK", "0")); world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local); dev = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    else:
        dev = torch.device("cpu")
    if ddp:
        import datetime   # v0.0018.13: rank 0 evaluates and saves alone; give the other ranks 2 h of patience, not 10 min
        dist.init_process_group("nccl" if dev.type == "cuda" else "gloo", timeout=datetime.timedelta(hours=2))
    log = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    run = args.run
    P = json.load(open(os.path.join(run, "preset.json")))
    T = json.load(open(os.path.join(run, "tune.json")))
    B = args.batch or T["batch"]
    # Throughput isn't everything: cap tokens per optimizer step (~0.25M per process) so a run still gets enough
    # updates. Autotune measures speed; this keeps the step count sensible for the token budget.
    B = max(8, min(B, 262144 // P["seq_len"], max(8, args.total_tokens // (P["seq_len"] * world * 400))))
    dt = amp_dtype()
    tok = load_tokenizer(os.path.join(run, "tokenizer.json"))
    ev = json.load(open(os.path.join(run, "data", "cnsw_eval.json")))
    torch.manual_seed(1234)
    if os.path.exists(os.path.join(run, "ckpt", "model.safetensors")):
        model, cfg = load_model(run, dev)
        st = torch.load(os.path.join(run, "ckpt", "train_state.pt"), map_location="cpu", weights_only=False)
        log(f"[resume] step {st['step']}, {st['tokens']/1e6:.1f}M tokens seen")
    else:
        cfg = Config(**P); model = LEARNS(cfg).to(dev); st = None
        log(f"[fresh] LEARNS v{VERSION}: {n_params(model)/1e6:.2f}M params, head={cfg.head}, ternary={cfg.ternary_qat}")
    # LEARNS trains balanced ternary, exclusively (v0.0018.1). Float training is refused unless explicitly asked for,
    # because converting a float-trained model to ternary afterwards failed badly (Ternary Forge, negative result).
    if not cfg.ternary_qat and os.environ.get("LEARNS_ALLOW_FLOAT") != "1":
        raise SystemExit("[refused] this run's config trains in float (ternary_qat=False). LEARNS trains balanced ternary only.")
    if T.get("compile"):
        model.step_fn = torch.compile(_recurrence, dynamic=False)
    decay, no_decay = [], []
    for nme, p in model.named_parameters():
        (no_decay if (p.dim() < 2 or "embed" in nme) else decay).append(p)
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}]
    if ddp and os.environ.get("LEARNS_ZERO", "1") == "1":
        # ZeRO-1 (built into PyTorch): each GPU keeps the AdamW state for only its share of the weights, so the
        # optimizer's 8 bytes/param are split across GPUs instead of copied. Same math as plain AdamW.
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(groups, optimizer_class=torch.optim.AdamW, lr=P["lr"], betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW(groups, lr=P["lr"], betas=(0.9, 0.95), fused=dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if dt == torch.float16 else None
    step, tokens = 0, 0
    if st:
        opt.load_state_dict(st["opt"]); step, tokens = st["step"], st["tokens"]
        if scaler and st.get("scaler"): scaler.load_state_dict(st["scaler"])
    dmodel = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local] if dev.type == "cuda" else None) if ddp else model
    sampler = Sampler(run, seed=args.seed, rank=rank)
    n = P["seq_len"]; C = P["chunk_len"]
    tok_per_step = B * n * world
    total = args.total_tokens
    t_start, last_ckpt, last_log, tok_log = time.time(), time.time(), time.time(), tokens
    csv = os.path.join(run, "train_log.csv")
    if rank == 0 and not os.path.exists(csv):
        open(csv, "w").write("step,tokens,loss,lr,cnsw_vol123/vol4,tokens_per_s,val_bpb,elapsed_s\n")
    log(f"[train] {world} x {dev.type} | batch {B}/proc x seq {n} (chunks of {C}) = {tok_per_step:,} tokens/step | amp {dt} | compile {T.get('compile')} | target {total/1e6:.0f}M tokens, session budget {args.minutes} min")
    if rank == 0:
        e, l = cnsw_weights(0, total, sampler.sizes), cnsw_weights(total, total, sampler.sizes)
        for src, label in (("cnsw", "Vols 1-3"), ("cnsw4", "Vol 4 (audits, errata)")):
            reads = (e.get(src, 0) * 0.8 + l.get(src, 0) * 0.2) * total / max(1, sampler.sizes.get(src, 1))
            log(f"[data] {label}: {sampler.sizes.get(src, 0)/1e6:.2f}M tokens, share {e.get(src, 0):.2%} then {l.get(src, 0):.2%} in the decay, read ~{reads:.1f} times this run")
    stop = False
    while tokens < total and not stop:
        lr = lr_at(tokens, total, P["lr"])
        cw = cnsw_weights(tokens, total, sampler.sizes)              # capped passes; Vol 4 (audits, errata) read more
        cnsw_w = f"{cw.get('cnsw', 0):.4f}/{cw.get('cnsw4', 0):.4f}"
        for g in opt.param_groups: g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        x = sampler.batch(step, B, n + 1, cw).to(dev, non_blocking=True)
        loss = tbptt_step(model, dmodel, x, C, dt, scaler)
        if scaler: scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler: scaler.step(opt); scaler.update()
        else: opt.step()
        step += 1; tokens += tok_per_step
        now = time.time()
        if step % args.log_every == 0 or step == 1:
            tps = (tokens - tok_log) / max(1e-9, now - last_log); last_log, tok_log = now, tokens
            vb = ""
            if step % args.eval_every == 0 and rank == 0:
                vb = f"{eval_bpb(model, tok, ev['val'], dev, dt, max_bytes=16000):.4f}"
            log(f"step {step:6d} | {tokens/1e6:8.2f}M tok | loss {loss:.4f} | lr {lr:.2e} | {tps:,.0f} tok/s{' | val bpb ' + vb if vb else ''}")
            if rank == 0:
                open(csv, "a").write(f"{step},{tokens},{loss:.5f},{lr:.3e},{cnsw_w},{tps:.0f},{vb},{now - t_start:.0f}\n")
        # Stop and checkpoint decisions are shared across ranks (ZeRO's gather needs every rank to take part).
        flag = torch.tensor([1.0 if (now - t_start) / 60 > args.minutes else 0.0,
                             1.0 if (now - last_ckpt) / 60 > args.ckpt_minutes else 0.0], device=dev)
        if ddp: dist.all_reduce(flag)
        stop, ckpt_due = flag[0].item() > 0, flag[1].item() > 0
        if stop or tokens >= total or ckpt_due:
            if hasattr(opt, "consolidate_state_dict"): opt.consolidate_state_dict(to=0)   # ZeRO: gather shards
            if rank == 0: save_ckpt(run, model, opt, scaler, {"step": step, "tokens": tokens})
            last_ckpt = now
            log(f"[ckpt] saved at step {step}")
    if rank == 0:
        tb = eval_bpb(model, tok, ev["test"], dev, dt)
        log(f"[done] {tokens/1e6:.1f}M / {total/1e6:.0f}M tokens | held-out TEST BPB (Paper 129): {tb:.4f}")
        if tokens >= total:
            log("It is finished.")   # studio tradition (John 19:30), printed only when the full token target is reached
        json.dump({"step": step, "tokens": tokens, "test_bpb": tb, "time": time.strftime("%Y-%m-%d %H:%M")},
                  open(os.path.join(run, "last_session.json"), "w"))
    if ddp:
        dist.barrier(); dist.destroy_process_group()

# ----------------------------------------------------------------------------------------------- clean SFT
SFT_SOURCES = {
    "OpenAssistant/oasst2": {"license": "Apache-2.0", "authorship": "human-written, crowd-sourced (OpenAssistant project)"},
    "databricks/databricks-dolly-15k": {"license": "CC BY-SA 3.0", "authorship": "human-written by Databricks employees"},
}

def build_sft(run, log=print, max_turns=4):
    """English conversations, best-ranked assistant reply at each turn (oasst2), plus Dolly instruction pairs.
    Writes sft.jsonl and sft_manifest.json (dataset revision, licence, counts, sha256)."""
    from datasets import load_dataset
    out, counts = [], {}
    ds = load_dataset("OpenAssistant/oasst2", split="train")
    msgs = {m["message_id"]: m for m in ds if m["lang"] == "en" and not m["deleted"] and m["review_result"] is not False}
    kids = {}
    for m in msgs.values():
        if m["parent_id"]:
            kids.setdefault(m["parent_id"], []).append(m)
    n = 0
    for root in (m for m in msgs.values() if m["parent_id"] is None and m["role"] == "prompter"):
        conv, cur = [], root
        while cur is not None and len(conv) < 2 * max_turns:
            conv.append(("user" if cur["role"] == "prompter" else "assistant", cur["text"]))
            ch = kids.get(cur["message_id"], [])
            if cur["role"] == "prompter":
                ch = [c for c in ch if c["role"] == "assistant"]
                ch.sort(key=lambda c: (c["rank"] if c["rank"] is not None else 99))
            cur = ch[0] if ch else None
        if conv and conv[-1][0] == "user":
            conv = conv[:-1]
        if len(conv) >= 2:
            out.append({"source": "oasst2", "turns": conv}); n += 1
    counts["OpenAssistant/oasst2"] = n
    dl = load_dataset("databricks/databricks-dolly-15k", split="train")
    n = 0
    for r in dl:
        u = r["instruction"] + (("\n\n" + r["context"]) if r["context"] else "")
        out.append({"source": "dolly", "turns": [("user", u), ("assistant", r["response"])]}); n += 1
    counts["databricks/databricks-dolly-15k"] = n
    p = os.path.join(run, "sft.jsonl")
    with open(p, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    revs = {}
    try:
        from huggingface_hub import HfApi
        for k in SFT_SOURCES:
            revs[k] = HfApi().dataset_info(k).sha
    except Exception as e:
        revs = {"error": str(e)[:100]}
    man = {"built": time.strftime("%Y-%m-%d %H:%M"), "sources": {k: {**v, "revision": revs.get(k), "examples": counts[k]} for k, v in SFT_SOURCES.items()},
           "excluded": "No model-generated data. UltraChat (used in v0.0017) is generated with OpenAI models and is not used.",
           "file": "sft.jsonl", "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "examples": len(out)}
    json.dump(man, open(os.path.join(run, "sft_manifest.json"), "w"), indent=1)
    log(f"SFT set: {len(out)} conversations {counts} -> sft.jsonl (sha256 {man['sha256'][:12]}…)")
    return man

def encode_conv(tok, turns, n):
    toks, mask = [], []
    for role, text in turns:
        pre = tok.encode("User: " if role == "user" else "LEARNS: ").ids
        body = tok.encode(text.strip() + "\n").ids + ([tok.token_to_id("<|end|>")] + tok.encode("\n").ids if role == "assistant" else [])
        if role == "user" and len(body) > n // 2:          # long prompts keep their end, so the reply still fits
            body = body[-(n // 2):]
        toks += pre + body
        mask += [0] * len(pre) + ([1] * len(body) if role == "assistant" else [0] * len(body))
    return toks[:n + 1], mask[:n + 1]

def sft(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = amp_dtype(); run = args.run
    P = json.load(open(os.path.join(run, "preset.json"))); T = json.load(open(os.path.join(run, "tune.json")))
    tok = load_tokenizer(os.path.join(run, "tokenizer.json"))
    model, cfg = load_model(run, dev)
    rows = [json.loads(l) for l in open(os.path.join(run, "sft.jsonl"))]
    n, C = P["seq_len"], P["chunk_len"]
    pad = tok.token_to_id("<|pad|>")
    enc = [encode_conv(tok, r["turns"], n) for r in rows]
    enc = [(t, m) for t, m in enc if sum(m[1:]) > 0 and len(t) > 8]
    B = max(1, (args.batch or T["batch"]) // 2)
    opt = torch.optim.AdamW(model.parameters(), lr=P["lr"] * 0.25, betas=(0.9, 0.95), weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda") if dt == torch.float16 else None
    sampler = Sampler(run, seed=args.seed + 7)
    steps = args.sft_steps or max(50, 2 * len(enc) // B)
    rng = random.Random(args.seed)
    print(f"[sft] {len(enc)} conversations, batch {B}, {steps} steps, plus 1 pre-training row per 4 (anti-forgetting)", flush=True)
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = P["lr"] * 0.25 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for g in opt.param_groups: g["lr"] = lr
        xs = torch.full((B, n + 1), pad, dtype=torch.long); ms = torch.zeros((B, n + 1))
        for i in range(B):
            if i % 4 == 3:                                          # mix in plain text, loss on all of it
                xs[i] = sampler.batch(step * B + i, 1, n + 1, {"cnsw": 0.15, "cnsw4": 0.15})[0]; ms[i] = 1
            else:
                t, m = enc[rng.randrange(len(enc))]
                xs[i, :len(t)] = torch.tensor(t); ms[i, :len(m)] = torch.tensor(m, dtype=torch.float)
        opt.zero_grad(set_to_none=True)
        loss = tbptt_step(model, model, xs.to(dev), C, dt, scaler, mask=ms.to(dev))
        if scaler: scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler: scaler.step(opt); scaler.update()
        else: opt.step()
        if step % 25 == 0 or step == 1:
            print(f"sft step {step}/{steps} | loss {loss:.4f} | lr {lr:.2e} | {time.time()-t0:.0f}s", flush=True)
    st = {"step": 0, "tokens": 0, "sft_steps": steps}
    save_dir = os.path.join(run, "sft_ckpt"); os.makedirs(save_dir, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}, os.path.join(save_dir, "model.safetensors"))
    json.dump(cfg.to_dict(), open(os.path.join(save_dir, "config.json"), "w"), indent=1)
    shutil.copy(os.path.join(run, "sft_manifest.json"), save_dir)
    print(f"[sft] saved -> {save_dir}", flush=True)

# ----------------------------------------------------------------------------------------------- chat
@torch.no_grad()
def chat(model, tok, prompt, state=None, temperature=0.7, top_k=40, top_p=0.9, rep_penalty=1.15, max_tokens=160):
    model.eval()
    dev = next(model.parameters()).device
    ids = tok.encode(f"User: {prompt}\nLEARNS: ").ids
    logits, state = model(torch.tensor([ids], device=dev), state)
    end = tok.token_to_id("<|end|>"); eos = tok.token_to_id("<|eos|>")
    out, seen = [], {}
    cur = logits[0, -1].float()
    for _ in range(max_tokens):
        adj = cur.clone()
        for t in seen:
            adj[t] = adj[t] / rep_penalty if adj[t] > 0 else adj[t] * rep_penalty
        probs = torch.softmax(adj / max(1e-4, temperature), -1)
        sp, si = torch.sort(probs, descending=True)
        sp, si = sp[:top_k], si[:top_k]
        k = int((torch.cumsum(sp, -1) <= top_p).sum().item()) + 1
        sp, si = sp[:k], si[:k]
        nxt = si[torch.multinomial(sp / sp.sum(), 1)].item()
        if nxt in (end, eos):
            break
        out.append(nxt); seen[nxt] = seen.get(nxt, 0) + 1
        logits, state = model(torch.tensor([[nxt]], device=dev), state)   # state carries the suffix window too
        cur = logits[0, -1].float()
        if "\nUser:" in tok.decode(out[-6:]):
            break
    return tok.decode(out).split("\nUser:")[0].strip(), state

# ----------------------------------------------------------------------------------------------- CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "sft", "autotune"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--total_tokens", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--ckpt_minutes", type=float, default=20)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--sft_steps", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "autotune":
        # v0.0018.12: autotune runs in its own process, so its models and compiled graphs give the GPU memory back
        # before torchrun starts (in v0.0018.11 the notebook kept ~14 GB of GPU 0 and rank 0 ran out of memory).
        autotune(a.run, json.load(open(os.path.join(a.run, "preset.json"))))
    else:
        train(a) if a.cmd == "train" else sft(a)
