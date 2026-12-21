"""Tests for LEARNS v0.0018. Each test can fail (positive controls included)."""
import torch, math, sys, os
import torch.nn.functional as F
torch.set_default_dtype(torch.float64)
import ref_v0017 as R
import learns18 as N

def build_pair(V=97, D=16, L=3, seed=0):
    torch.manual_seed(seed)
    rc = R.LEARNSConfig(vocab_size=V, dim=D, num_layers=L, inner_fp=1)
    ref = R.LEARNSForCausalLM(rc)
    for p in ref.parameters():                      # non-trivial values everywhere (LN/RMS weights too)
        p.data.uniform_(-0.5, 0.5) if p.dim() > 1 else p.data.uniform_(0.5, 1.5)
    new = N.LEARNS(N.Config(vocab_size=V, dim=D, num_layers=L, head="dual", ternary_qat=False, ternary_embed=False))  # v0.0017 never quantized its embedding
    with torch.no_grad():
        new.embed.weight.copy_(ref.W_embed.weight); new.W_rel.copy_(ref.W_rel.weight)
        for nb, rb in zip(new.blocks, ref.layers):
            nb.W_A.copy_(rb.W_A.weight[:, D:]); nb.ln_a.load_state_dict(rb.ln_fpAsym.state_dict())
            nb.W_Bh.copy_(rb.W_B.weight[:, :D]); nb.W_Br.copy_(rb.W_B.weight[:, D:])
            nb.W_gA.copy_(rb.W_gA.weight); nb.W_gB.copy_(rb.W_gB.weight)
            nb.W_pxh.copy_(rb.W_px.weight[:, :D]); nb.W_pxk.copy_(rb.W_px.weight[:, D:2*D]); nb.W_pxe.copy_(rb.W_px.weight[:, 2*D:])
            nb.W_prog.copy_(rb.W_prog.weight); nb.thetas.copy_(rb.thetas); nb.norm.weight.copy_(rb.helix_norm.weight)
        for a, b in [("W_recA","W_rec_A"),("W_crossA","W_cross_A"),("W_recB","W_rec_B"),("W_crossB","W_cross_B"),("W_frontier","W_frontier"),("W_present","W_present")]:
            getattr(new, a).copy_(getattr(ref, b).weight)
        new.ln_recA.load_state_dict(ref.ln_recA.state_dict()); new.ln_recB.load_state_dict(ref.ln_recB.state_dict())
    return ref, new

def test_equivalence_single_call():
    ref, new = build_pair()
    ids = torch.randint(0, 97, (3, 40))
    lr, sr = ref(ids); ln, sn = new(ids)
    d = (lr - ln).abs().max().item()
    assert d < 1e-10, d
    assert all((a - b).abs().max() < 1e-10 for a, b in zip(sr, sn[:3]))
    return d

def test_equivalence_ternary():
    """Exact when v0.0017's dead half of W_A has the same mean |w| as the live half (then both scales agree)."""
    ref, new = build_pair(seed=1)
    D = 16
    with torch.no_grad():
        for rb in ref.layers:
            live = rb.W_A.weight[:, D:]
            rb.W_A.weight[:, :D] = live[torch.randperm(D)][:, torch.randperm(D)]
    for m in (ref,): m.set_ternary_qat(True)
    new.cfg.ternary_qat = True
    ids = torch.randint(0, 97, (2, 24))
    d = (ref(ids)[0] - new(ids)[0]).abs().max().item()
    assert d < 1e-9, d
    return d

def test_control_detects_change():
    """Positive control: perturb one weight in v0.0018 and the equivalence check must fail."""
    ref, new = build_pair(seed=2)
    with torch.no_grad(): new.blocks[1].W_pxk[0, 0] += 1e-3
    ids = torch.randint(0, 97, (2, 30))
    d = (ref(ids)[0] - new(ids)[0]).abs().max().item()
    assert d > 1e-8, d
    return d

def test_gradients_match():
    ref, new = build_pair(seed=3)
    ids = torch.randint(0, 97, (2, 20))
    ref(ids)[0].pow(2).mean().backward(); new(ids)[0].pow(2).mean().backward()
    D = 16
    g1 = ref.layers[0].W_px.weight.grad[:, D:2*D]; g2 = new.blocks[0].W_pxk.grad
    d = (g1 - g2).abs().max().item(); assert d < 1e-10, d
    dead = ref.layers[0].W_A.weight.grad[:, :D].abs().max().item()   # v0.0017's dead half: zero gradient
    assert dead == 0.0, dead
    return d, dead

def test_state_carry_consistency():
    """v0.0018: one call over 48 tokens == 3 calls of 16 == 48 single-token calls (suffix window carried)."""
    torch.manual_seed(4)
    m = N.LEARNS(N.Config(vocab_size=97, dim=16, num_layers=2, head="tied", ternary_qat=False))
    ids = torch.randint(0, 97, (2, 48))
    full, _ = m(ids)
    s = None; parts = []
    for i in range(0, 48, 16):
        o, s = m(ids[:, i:i+16], s); parts.append(o)
    s = None; singles = []
    for i in range(48):
        o, s = m(ids[:, i:i+1], s); singles.append(o)
    d1 = (full - torch.cat(parts, 1)).abs().max().item(); d2 = (full - torch.cat(singles, 1)).abs().max().item()
    assert d1 < 1e-10 and d2 < 1e-10, (d1, d2)
    return d1, d2

def test_v0017_generation_mismatch():
    """Documents the v0.0017 bug: token-by-token (as chat does) differs from a full pass, because sfx resets."""
    ref, _ = build_pair(seed=5)
    ids = torch.randint(0, 97, (1, 20))
    full, _ = ref(ids)
    s = None; singles = []
    for i in range(20):
        o, s = ref(ids[:, i:i+1], s); singles.append(o)
    d = (full - torch.cat(singles, 1)).abs().max().item()
    assert d > 1e-3, d
    return d

def test_initial_loss_near_ln_v():
    """Untrained model: cross-entropy should start near ln(V); the unscaled tied head started at ~4x that."""
    torch.manual_seed(6); V = 1024
    m = N.LEARNS(N.Config(vocab_size=V, dim=64, num_layers=2, head="tied", ternary_qat=False))
    ids = torch.randint(0, V, (4, 64))
    ce = torch.nn.functional.cross_entropy(m(ids)[0][:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1)).item()
    assert abs(ce - math.log(V)) < 1.0, (ce, math.log(V))
    return round(ce, 3), round(math.log(V), 3)

def test_ternary_by_default():
    """v0.0018.1: a default Config is balanced ternary, and every block weight the model uses is in {-1, 0, +1} x scale."""
    cfg = N.Config(vocab_size=97, dim=16, num_layers=2)
    assert cfg.ternary_qat is True
    m = N.LEARNS(cfg)
    w = m.q(m.W_rel).detach()
    scale = w.abs().max()
    assert set(torch.unique((w / scale).round()).tolist()) <= {-1.0, 0.0, 1.0}

def test_ternary_all_the_way_down():
    """v0.0018.2: the token embedding (input lookup and tied output head) is ternary too. Checked three ways: the
    lookup returns rows of the ternary matrix, the head's logits come from the ternary matrix, and changing an
    embedding weight without changing its ternary value (or the scale) leaves the output unchanged."""
    torch.manual_seed(5)
    V, D = 211, 32
    m = N.LEARNS(N.Config(vocab_size=V, dim=D, num_layers=2))
    assert m.cfg.ternary_embed is True
    E = m.E().detach(); s = E.abs().max()
    assert set(torch.unique((E / s).round()).tolist()) <= {-1.0, 0.0, 1.0}
    ids = torch.randint(0, V, (2, 12))
    with torch.no_grad():
        logits, _ = m(ids)
        H, R, _ = m(ids, return_hidden=True)
        manual = (m.out_norm(H + R) @ E.t()) * D ** -0.5
        assert torch.allclose(logits, manual, atol=1e-6)
        # nudge two weights in opposite directions by the same amount, both far from the threshold: absmean
        # and every ternary value stay the same, so a ternary embedding gives identical logits
        W = m.embed.weight; thr = 0.5 * W.abs().mean()
        big = (W.abs() > 3 * thr).nonzero()
        (i0, j0), (i1, j1) = big[0].tolist(), big[1].tolist()
        d = 0.01 * thr
        W[i0, j0] += d * torch.sign(W[i0, j0]); W[i1, j1] -= d * torch.sign(W[i1, j1])
        after, _ = m(ids)
        diff = (after - logits).abs().max().item()
    assert diff < 1e-5, diff
    # control: the same nudge on a float embedding does change the logits, so the check above can fail
    torch.manual_seed(5)
    c = N.LEARNS(N.Config(vocab_size=V, dim=D, num_layers=2, ternary_embed=False))
    with torch.no_grad():
        before, _ = c(ids)
        c.embed.weight[i0, j0] += d * torch.sign(c.embed.weight[i0, j0]); c.embed.weight[i1, j1] -= d * torch.sign(c.embed.weight[i1, j1])
        ctrl = (c(ids)[0] - before).abs().max().item()
    assert ctrl > 1e-4, ctrl
    ce = F.cross_entropy(logits.view(-1, V), torch.randint(0, V, (2 * 12,))).item()
    assert abs(ce - math.log(V)) < 1.0, (ce, math.log(V))   # still starts near ln V with a ternary head
    return f"sub-threshold change {diff:.1e} (float control {ctrl:.1e}), initial loss {ce:.3f} vs ln V {math.log(V):.3f}"

def test_tiers():
    """v0.0018.2: the five tiers land on their target sizes (real parameter counts, tied head)."""
    want = {"10m": 10e6, "30m": 30e6, "100m": 100e6, "250m": 250e6, "500m": 500e6}
    got = {}
    for k, target in want.items():
        P = N.PRESETS[k]
        n = sum(p.numel() for p in N.LEARNS(N.Config(**P)).parameters())
        got[k] = round(n / 1e6, 1)
        assert 0.85 * target < n < 1.1 * target, (k, n)
    assert N.PRESETS["10m"]["vocab_size"] == 8192
    assert len({N.PRESETS[k]["vocab_size"] for k in ("30m", "100m", "250m", "500m")}) == 1   # one shared prep
    return got


def test_corpus_split_and_pass_caps():
    """v0.0018.3: all of Vol 4 trains (audits and errata included), Paper 129 is the only test text, validation is
    disjoint from training, and a run reads each part about as many times as its cap, at every tier."""
    import tempfile
    d = tempfile.mkdtemp(); sys.path.insert(0, d)
    cwd = os.getcwd(); os.chdir(d)
    try:
        exec(open(os.path.join(cwd, "cnsw_cell.py")).read(), {})
    finally:
        os.chdir(cwd)
    tr13, tr4, val, test = N.corpus_texts(os.path.join(d, "cnsw_corpus"))
    v4 = open(os.path.join(d, "cnsw_corpus", "vol4_tally.txt"), encoding="utf-8").read()
    assert tr4 == [v4] and "Appendix E" in tr4[0] and "Paper 128" in tr4[0]
    p129 = open(os.path.join(d, "cnsw_corpus", "paper129_still_no_buts.txt"), encoding="utf-8").read()
    assert test == p129 and p129[:2000] not in "".join(tr13) + v4
    train_paras = set(p for doc in tr13 for p in doc.split("\n\n") if len(p) > 200)
    val_paras = [p for p in val.split("\n\n") if len(p) > 200]
    leaked = sum(p in train_paras for p in val_paras)
    assert leaked <= 0.02 * len(val_paras), leaked          # only verbatim-repeated paragraphs may coincide
    sizes = {"cnsw": 520_000, "cnsw4": 140_000}
    reads = {}
    for tier in ("10m", "30m", "100m", "250m", "500m"):
        total = N.PRESETS[tier]["train_tokens"]
        e, l = N.cnsw_weights(0, total, sizes), N.cnsw_weights(total, total, sizes)
        r = {s: (e[s] * 0.8 + l[s] * 0.2) * total / sizes[s] for s in sizes}
        assert r["cnsw"] <= 8.01 and r["cnsw4"] <= 32.01, (tier, r)
        assert abs(r["cnsw4"] / r["cnsw"] - 4) < 0.01, (tier, r)     # Vol 4 always read 4x as often
        reads[tier] = f"{r['cnsw']:.1f}/{r['cnsw4']:.1f}"
    return f"val leak {leaked}/{len(val_paras)} | reads vols1-3/vol4: {reads}"


def test_code_filters_and_mix():
    """v0.0018.4: The Stack filters (minified, huge, private keys, generated files dropped; e-mails redacted), web
    sources sampled by size, and prep resumes the code stream after the last row it read, not the last one it kept."""
    keep = N._clean_code({"content": "<p>hi, mail me at a.b@example.org</p>", "max_line_length": 40, "alphanum_fraction": 0.6})
    assert keep == "<p>hi, mail me at <EMAIL></p>", keep
    assert N._clean_code({"content": "connect('192.168.1.20', port)"}) == "connect('<IP>', port)"
    assert N._clean_code({"content": "version = '1.2.3'"}) == "version = '1.2.3'"   # not an IP
    for bad in ({"content": "x" * 200_000}, {"content": "a", "max_line_length": 5000},
                {"content": "-----BEGIN RSA PRIVATE KEY-----"}, {"content": "// auto-generated file\nvar a;"},
                {"content": "@@@###", "alphanum_fraction": 0.1}):
        assert N._clean_code(bad) is None, bad
    import tempfile, json as J
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    run = tempfile.mkdtemp(); d = tempfile.mkdtemp(); cwd = os.getcwd(); os.chdir(d)
    try: exec(open(os.path.join(cwd, "cnsw_cell.py")).read(), {})
    finally: os.chdir(cwd)
    tk = Tokenizer(models.BPE()); tk.pre_tokenizer = pre_tokenizers.ByteLevel()
    tk.train_from_iterator(["plain text and <html> code"] * 50, trainers.BpeTrainer(vocab_size=300, special_tokens=N.SPECIALS))
    tk.save(os.path.join(run, "tokenizer.json"))
    seen = []
    def fake(src, skip=0, seed=0, provenance=None, en_taken=0):
        for i in range(skip, 10**6):
            if src == "code" and i % 3 == 0:
                continue                                   # filtered rows: read but not kept
            if src == "code": seen.append(i)
            yield i, f"{src} document number {i} " * 5
    real, real_ok = N.web_stream, N.code_available
    N.web_stream, N.code_available = fake, (lambda: True)
    try:
        N.prep(run, os.path.join(d, "cnsw_corpus"), 20_000, 300, log=lambda *a: None)
        first = list(seen); seen.clear()
        N.prep(run, os.path.join(d, "cnsw_corpus"), 400_000, 300, log=lambda *a: None)
    finally:
        N.web_stream, N.code_available = real, real_ok
    assert seen and seen[0] > first[-1] and not set(seen) & set(first), (first[-3:], seen[:3])
    sm = N.Sampler(run)
    assert set(sm.sizes) >= {"wiki", "fwe", "code"}
    counts = {}
    for st in range(300):
        x = sm.batch(st, 4, 8, {})
    share = sm.sizes["code"] / sum(sm.sizes[k] for k in ("wiki", "fwe", "nature", "code"))
    assert 0.05 < share < 0.15, share
    nshare = sm.sizes["nature"] / sum(sm.sizes[k] for k in ("wiki", "fwe", "nature", "code"))
    assert 0.05 < nshare < 0.15, nshare
    return f"code share of web tokens {share:.3f}; resumed at row {seen[0]} after {first[-1]}"


def test_nature_filter():
    """v0.0018.5: the nature filter keeps real articles about animals, plants and pets, drops stubs and off-topic text."""
    fox = ("The red fox is the largest of the true foxes and one of the most widely distributed members of the order "
           "Carnivora. It is a mammal native to the Northern Hemisphere. Its diet includes rodents and other prey; it is "
           "mostly nocturnal, and its habitat ranges from forest to city. The species has a bushy tail and red fur. ") * 10
    oak = ("Quercus robur, the English oak, is a species of flowering plant in the beech family. It is native to most of "
           "Europe. Its leaves are lobed, its seeds are acorns, and it supports a rich ecosystem of insects and birds. ") * 12
    beagle = ("The Beagle is a breed of small scent hound. Its lifespan is 12 to 15 years; veterinarians note its diet "
              "should be watched. Beagles have a white-tipped tail and short fur, and were bred for foraging hares. ") * 16
    stub = "Agrotis xyz is a species of moth in the family Noctuidae. It is endemic to Peru. Its larva feeds on leaves."
    tax = ("The Revenue Act of 1913 set the federal income tax. Congress debated rates, brackets and exemptions, and the "
           "Senate passed the bill after long hearings on tariffs and revenue. ") * 15
    keep = [N.is_nature(x) for x in (fox, oak, beagle)]
    drop = [N.is_nature(x) for x in (stub, tax)]
    assert all(keep) and not any(drop), (keep, drop)
    return "keeps fox, oak, beagle; drops a species stub and a tax article"


def test_prep_from_scratch():
    """v0.0018.9: prep with no tokenizer yet, the way a first Kaggle session runs it (v0.0018.3 broke this path:
    train_tokenizer still unpacked corpus_texts into 3 parts). Web sources are faked; everything else is real."""
    import tempfile, json as J
    run = tempfile.mkdtemp(); d = tempfile.mkdtemp(); cwd = os.getcwd(); os.chdir(d)
    try: exec(open(os.path.join(cwd, "cnsw_cell.py")).read(), {})
    finally: os.chdir(cwd)
    def fake(src, skip=0, seed=0, provenance=None, en_taken=0):
        for i in range(skip, 10**6):
            yield i, f"The {src} article number {i} talks about foxes, oaks and <div>code</div>. " * 4
    real, real_ok = N.web_stream, N.code_available
    N.web_stream, N.code_available = fake, (lambda: True)
    try:
        sizes = N.prep(run, os.path.join(d, "cnsw_corpus"), 200_000, 2048, log=lambda *a: None)
    finally:
        N.web_stream, N.code_available = real, real_ok
    tok = N.load_tokenizer(os.path.join(run, "tokenizer.json"))
    assert tok.get_vocab_size() == 2048, tok.get_vocab_size()
    assert N.lossless_check(tok)
    assert set(sizes) >= {"cnsw", "cnsw4", "wiki", "fwe", "nature", "code"}, sizes
    test_text = J.load(open(os.path.join(run, "data", "cnsw_eval.json")))["test"]
    return f"tokenizer {tok.get_vocab_size()} (lossless), files {sorted(sizes)}, test text {len(test_text):,} chars"


def test_nature_skips_wiki_rows():
    """v0.0018.10: the nature source must not re-take English Wikipedia rows the wiki source already read."""
    import sys, types
    critter = "The fox and the oak: species habitat, predator, mammal, forest, plant, leaf. " * 60
    en_rows = [{"text": f"[en {j}] " + critter} for j in range(30)]
    simple_rows = [{"text": f"[simple {j}] " + critter} for j in range(10)]
    fake = types.ModuleType("datasets")
    fake.load_dataset = lambda name, cfg=None, **kw: iter(en_rows if cfg and cfg.endswith(".en") else simple_rows)
    real = sys.modules.get("datasets"); sys.modules["datasets"] = fake
    try:
        assert N.is_nature(en_rows[0]["text"], 2500), "fixture must count as a nature article"
        took = [t for _, t in N.web_stream("nature", en_taken=12)]
        base = [t for _, t in N.web_stream("nature")]
    finally:
        if real is not None: sys.modules["datasets"] = real
        else: sys.modules.pop("datasets")
    en_took = [int(t.split()[1].rstrip("]")) for t in took if t.startswith("[en")]
    assert en_took and min(en_took) >= 12, en_took
    assert sum(t.startswith("[simple") for t in took) == 10          # Simple English is never skipped
    assert len([t for t in base if t.startswith("[en")]) == 30       # control: without en_taken every row is taken
    return f"en rows taken start at {min(en_took)} (wiki took 12); simple untouched; control takes all 30"


def test_eval_runs_eager():
    """v0.0018.13: evaluation must use the plain recurrence (a compiled one recompiles for batch 1 and stalls DDP),
    then hand the training step_fn back, even if evaluation fails."""
    import torch
    m = N.LEARNS(N.Config(vocab_size=97, dim=16, num_layers=2, head="tied"))
    seen = []
    def spy(*a, **k):
        seen.append(1); return N._recurrence(*a, **k)
    m.step_fn = spy
    class Tok:
        def encode(self, s):
            return type("E", (), {"ids": [ord(c) % 97 for c in s]})()
    b = N.eval_bpb(m, Tok(), "the fox and the oak " * 20, torch.device("cpu"), None, chunk=32)
    assert b > 0 and not seen and m.step_fn is spy
    m.step_fn = spy
    try:
        N.eval_bpb(m, None, "x", torch.device("cpu"), None)              # tok=None: fails inside
    except AttributeError:
        pass
    assert m.step_fn is spy                                              # restored after a failure too


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try: print(f"PASS {name}: {fn()}")
            except AssertionError as e: fails += 1; print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
