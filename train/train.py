#!/usr/bin/env python3
"""Train the word LM on wikitext, then fine-tune on personal writing."""
import argparse, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import WordLM, n_params

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def load_stream(path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def batches(tokens, ctx_len, batch, steps, rng, device):
    n = len(tokens) - ctx_len - 1
    for _ in range(steps):
        starts = rng.integers(0, n, size=batch)
        ctx = np.stack([tokens[s : s + ctx_len] for s in starts])
        tgt = np.stack([tokens[s + ctx_len] for s in starts])
        yield torch.from_numpy(ctx.astype(np.int64)).to(device), torch.from_numpy(tgt.astype(np.int64)).to(device)


@torch.no_grad()
def evaluate(model, tokens, ctx_len, device, batches_n=400, batch=2048, seed=0):
    model.eval()
    rng = np.random.default_rng(seed)
    tot, top1, top3, nll = 0, 0, 0, 0.0
    for ctx, tgt in batches(tokens, ctx_len, batch, batches_n, rng, device):
        logits = model(ctx)
        nll += F.cross_entropy(logits, tgt, reduction="sum").item()
        top = logits.topk(3, dim=1).indices
        top1 += (top[:, 0] == tgt).sum().item()
        top3 += (top == tgt[:, None]).any(dim=1).sum().item()
        tot += tgt.numel()
    model.train()
    return {"nll": nll / tot, "ppl": float(np.exp(nll / tot)), "top1": top1 / tot, "top3": top3 / tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=2)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--bott", type=int, default=96)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--finetune-steps", type=int, default=0)
    ap.add_argument("--personal", default=None, help="token stream to fine-tune on")
    ap.add_argument("--train-stream", default=os.path.join(DATA, "train.bin"))
    ap.add_argument("--out", default=os.path.join(DATA, "model.pt"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.load(open(os.path.join(DATA, "vocab.json")))
    train = load_stream(args.train_stream)
    val = load_stream(os.path.join(DATA, "val.bin"))
    print(f"train {len(train)/1e6:.1f}M tokens, val {len(val)/1e6:.2f}M tokens, vocab {len(vocab)}")

    model = WordLM(len(vocab), args.emb, args.hid, args.bott, args.ctx).to(device)
    print(f"parameters: {n_params(model):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    rng = np.random.default_rng(0)
    t0 = time.time()
    step = 0
    for ctx, tgt in batches(train, args.ctx, args.batch, args.steps, rng, device):
        logits = model(ctx)
        loss = F.cross_entropy(logits, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 2000 == 0:
            el = time.time() - t0
            print(f"step {step:6d} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {step/el:.0f} it/s")
            m = evaluate(model, val, args.ctx, device, batches_n=100)
            print(f"   val ppl {m['ppl']:.1f} top1 {m['top1']*100:.1f}% top3 {m['top3']*100:.1f}%")

    if args.finetune_steps and args.personal:
        base = args.out.replace(".pt", "_base.pt")
        torch.save({"state": model.state_dict(), "cfg": vars(args), "vocab": vocab}, base)
        print(f"saved base checkpoint {base}")
        print("fine-tuning on personal corpus")
        personal = load_stream(args.personal)
        opt2 = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.15, weight_decay=0.01)
        rng2 = np.random.default_rng(1)
        for i, (ctx, tgt) in enumerate(batches(personal, args.ctx, args.batch // 2, args.finetune_steps, rng2, device)):
            logits = model(ctx)
            loss = F.cross_entropy(logits, tgt)
            opt2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            if (i + 1) % 2000 == 0:
                print(f"  ft step {i+1} loss {loss.item():.4f}")

    m = evaluate(model, val, args.ctx, device, batches_n=400)
    print(f"final: ppl {m['ppl']:.1f} top1 {m['top1']*100:.1f}% top3 {m['top3']*100:.1f}%")
    torch.save({"state": model.state_dict(), "cfg": vars(args), "vocab": vocab}, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
