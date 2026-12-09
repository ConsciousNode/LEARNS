import torch, time, ref_v0017 as R, learns18 as N
torch.manual_seed(0); torch.set_num_threads(2)
def bench(m, B, T, reps=3):
    ids = torch.randint(0, 8192, (B, T))
    out = m(ids)[0]; out.float().pow(2).mean().backward()
    t0 = time.time()
    for _ in range(reps):
        m.zero_grad(); out = m(ids)[0]; out.float().pow(2).mean().backward()
    return B * T * reps / (time.time() - t0)
for D, L in [(256, 6), (512, 8)]:
    r = R.LEARNSForCausalLM(R.LEARNSConfig(vocab_size=8192, dim=D, num_layers=L, inner_fp=1))
    n_dual = N.LEARNS(N.Config(vocab_size=8192, dim=D, num_layers=L, head="dual"))
    n_tied = N.LEARNS(N.Config(vocab_size=8192, dim=D, num_layers=L, head="tied"))
    for B in (8, 32):
        a, b, c = bench(r, B, 64), bench(n_dual, B, 64), bench(n_tied, B, 64)
        print(f"D={D} L={L} batch {B:3d}: v0.0017 {a:7.0f} tok/s | v0.0018 same heads {b:7.0f} ({b/a:.2f}x) | v0.0018 tied head {c:7.0f} ({c/a:.2f}x)")
