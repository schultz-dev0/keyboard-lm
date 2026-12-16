#!/usr/bin/env python3
"""A small word-level LM: 2-word context -> next word.

Architecture is chosen for an RP2040 (Cortex-M0+, no FPU):
  - two int8 embedding tables (lookup, no matmul)
  - 128 -> 256 -> 96 (bottleneck) -> 4096 (output)
The bottleneck keeps the expensive output projection at 96x4096 MACs instead of
256x4096, which is what makes ~1M parameters run in ~10 ms on 133 MHz.
"""
import torch
import torch.nn as nn


class WordLM(nn.Module):
    def __init__(self, vocab_size=4096, emb=64, hid=256, bott=96, ctx=2):
        super().__init__()
        self.vocab_size = vocab_size
        self.ctx = ctx
        self.emb = nn.Embedding(vocab_size, emb)
        self.fc1 = nn.Linear(ctx * emb, hid)
        self.fc2 = nn.Linear(hid, bott)
        self.fc3 = nn.Linear(bott, vocab_size)

    def forward(self, ctx):  # ctx: (B, CTX) long
        e = self.emb(ctx).flatten(1)          # (B, CTX*emb)
        h = torch.relu(self.fc1(e))
        b = torch.relu(self.fc2(h))
        return self.fc3(b)                    # logits (B, vocab)


def n_params(model):
    return sum(p.numel() for p in model.parameters())
