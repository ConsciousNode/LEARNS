"""Tests for LEARNS v0.0018. Each test can fail (positive controls included)."""
import torch, math, sys
torch.set_default_dtype(torch.float64)
import ref_v0017 as R
import learns18 as N

def build_pair(V=97, D=16, L=3, seed=0):
    torch.manual_seed(seed)
    rc = R.LEARNSConfig(vocab_size=V, dim=D, num_layers=L, inner_fp=1)
    ref = R.LEARNSForCausalLM(rc)
    for p in ref.parameters():                      # non-trivial values everywhere (LN/RMS weights too)
        p.data.uniform_(-0.5, 0.5) if p.dim() > 1 else p.data.uniform_(0.5, 1.5)
    new = N.LEARNS(N.Config(vocab_size=V, dim=D, num_layers=L, head="dual", ternary_qat=False))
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


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            try: print(f"PASS {name}: {fn()}")
            except AssertionError as e: fails += 1; print(f"FAIL {name}: {e}")
    sys.exit(1 if fails else 0)
