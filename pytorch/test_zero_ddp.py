# LEARNS v0.0018.2: ZeRO-1 check. Two processes (gloo, CPU) train 3 steps with DDP + ZeroRedundancyOptimizer;
# one process trains the same 3 steps with plain AdamW on the combined batch. The weights must match, and the
# consolidated optimizer state must reload. Control: a third run with a different lr must NOT match.
import os, sys, tempfile, torch, torch.distributed as dist, torch.multiprocessing as mp
import torch.nn.functional as F
import learns18 as N

V, D, L, STEPS, B, T = 97, 16, 2, 3, 4, 16

def data(step):
    g = torch.Generator().manual_seed(100 + step)
    return torch.randint(0, V, (2 * B, T + 1), generator=g)

def groups(m):
    dec, nod = [], []
    for n, p in m.named_parameters(): (nod if (p.dim() < 2 or "embed" in n) else dec).append(p)
    return [{"params": dec, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}]

def loss_of(m, x):
    logits, _ = m(x[:, :-1])
    return F.cross_entropy(logits.reshape(-1, V), x[:, 1:].reshape(-1))

def fresh():
    torch.manual_seed(7); return N.LEARNS(N.Config(vocab_size=V, dim=D, num_layers=L))

def worker(rank, path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29531")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    from torch.distributed.optim import ZeroRedundancyOptimizer
    m = fresh(); dm = torch.nn.parallel.DistributedDataParallel(m)
    opt = ZeroRedundancyOptimizer(groups(m), optimizer_class=torch.optim.AdamW, lr=1e-2, betas=(0.9, 0.95))
    for s in range(STEPS):
        x = data(s)[rank * B:(rank + 1) * B]
        opt.zero_grad(); loss_of(dm, x).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    opt.consolidate_state_dict(to=0)
    if rank == 0:
        torch.save({"model": m.state_dict(), "opt": opt.state_dict()}, path)
    dist.barrier(); dist.destroy_process_group()

def single(lr):
    m = fresh(); opt = torch.optim.AdamW(groups(m), lr=lr, betas=(0.9, 0.95))
    for s in range(STEPS):
        opt.zero_grad(); loss_of(m, data(s)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    return m, opt

if __name__ == "__main__":
    path = os.path.join(tempfile.mkdtemp(), "zero.pt")
    mp.spawn(worker, args=(path,), nprocs=2, join=True)
    z = torch.load(path, weights_only=False)
    ref, ref_opt = single(1e-2)
    diff = max((z["model"][k] - v).abs().max().item() for k, v in ref.state_dict().items())
    ctrl_m, _ = single(2e-2)
    ctrl = max((z["model"][k] - v).abs().max().item() for k, v in ctrl_m.state_dict().items())
    # the gathered optimizer state loads into a plain AdamW and matches the single-process state
    o = torch.optim.AdamW(groups(fresh()), lr=1e-2, betas=(0.9, 0.95)); o.load_state_dict(z["opt"])
    sdiff = max((o.state_dict()["state"][i]["exp_avg_sq"] - ref_opt.state_dict()["state"][i]["exp_avg_sq"]).abs().max().item()
                for i in ref_opt.state_dict()["state"])
    print(f"ZeRO vs plain AdamW weights: {diff:.2e} | optimizer state: {sdiff:.2e} | control (lr x2): {ctrl:.2e}")
    ok = diff < 1e-5 and sdiff < 1e-8 and ctrl > 1e-4
    print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
