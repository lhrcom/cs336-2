
import cs336_basics
from cs336_basics.model.optim_adamw import AdamW
from cs336_basics.model.config import build_model, get_device
import torch
import torch.nn as nn
import numpy as np
from cs336_basics.paths import require
from cs336_basics.model.loaddata import data_loading
from dataclasses import dataclass, fields
import argparse
from cs336_basics.model.loss_func import cross_entropy
import timeit
import torch.cuda.nvtx as nvtx
from cs336_basics.model.model_component import Linear,multihead_self_attention,RMSNorm,positionwise_feedforward,transformer_block,Embedding


torch.manual_seed(337)
device = get_device()

@dataclass
class Config:
 
    vocab_size: int = 10000
    context_length: int = 512

    d_model: int = 768
    d_ff: int = 3072
    num_layers: int = 12
    num_heads: int = 12         
    
    theta: float = 10000.0
    max_iters: int = 10000
    batch_size: int = 4
    max_l2_norm: float = 1.0
    lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    weight_decay: float = 0.1
    
    # profile
    w: int = 5
    n: int = 10
    
    


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        arg_type = f.type if f.type in (int, float, str) else str
        parser.add_argument(f"--{f.name}", type=arg_type, default=f.default)
    cfg = Config(**vars(parser.parse_args()))
    return cfg

cfg = parse_args()

'''
Generate a random batch of data
'''

x = torch.randint(0,cfg.vocab_size, (cfg.batch_size,cfg.context_length), device=device,dtype=torch.long)
y = torch.randint(0,cfg.vocab_size, (cfg.batch_size,cfg.context_length), device=device,dtype=torch.long)

@nvtx.range("transformer_lm")
class ann_transformer_lm(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff, theta, device=None, dtype=None):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList(
            transformer_block(d_model, num_heads, d_ff, theta, context_length, device=device, dtype=dtype)
            for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, x, token_positions=None):
        h = self.token_embeddings(x)
        # x.shape:(b,seq,d_model)
        for i, layer in enumerate(self.layers):
            with torch.cuda.nvtx.range(f"TransformerBlock_{i}"):
                h = layer(h, token_positions)
        # x.shape:(b,seq,d_model)
        return self.lm_head(self.ln_final(h))

cs336_basics.model.model_component.transformer_lm = ann_transformer_lm

model = build_model(cfg, device).to(device)
optimizer = AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)


if cfg.mode == "forward_backward_optim":

    for _ in range(cfg.w):
        optimizer.zero_grad()
        loss = cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()    
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("measure"):
        with torch.autograd.profiler.emit_nvtx():     
            with nvtx.range("forward"):
                optimizer.zero_grad()
                logits = model(x)
                loss = cross_entropy(logits, y)
            with nvtx.range("backward"):
                loss.backward()
            optimizer.step() 
        torch.cuda.synchronize()

   
    


