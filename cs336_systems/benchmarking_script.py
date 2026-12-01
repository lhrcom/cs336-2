
from cs336_basics.model.optim_adamw import AdamW
from cs336_basics.model.config import build_model, get_device
import torch
import numpy as np
from cs336_basics.paths import require
from cs336_basics.model.loaddata import data_loading
from dataclasses import dataclass, fields
import argparse
from cs336_basics.model.loss_func import cross_entropy
import timeit
from contextlib import nullcontext

torch.manual_seed(337)
device = get_device()

@dataclass
class Config:
 
    vocab_size: int = 10000
    context_length: int = 128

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
    mode: str = "forward_backward"
    use_bf16: str = "true"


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
ctx = (
    torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if cfg.use_bf16 == "true"
    else nullcontext()
)
x = torch.randint(0,cfg.vocab_size, (cfg.batch_size,cfg.context_length), device=device,dtype=torch.long)
y = torch.randint(0,cfg.vocab_size, (cfg.batch_size,cfg.context_length), device=device,dtype=torch.long)

model = build_model(cfg, device).to(device)
optimizer = AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)

if cfg.mode == "forward_backward":

    for _ in range(cfg.w):
        model.zero_grad(set_to_none=True)
        with ctx:
            logits = model(x)
            loss = cross_entropy(logits, y)
  
    torch.cuda.synchronize()

    torch.cuda.memory._record_memory_history(max_entries=1000000)

    model.zero_grad(set_to_none=True)
    
    with ctx:
        logits = model(x)
        loss = cross_entropy(logits, y)
   

    torch.cuda.synchronize()
    torch.cuda.memory._dump_snapshot("forward_memory.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)

    

if cfg.mode == "forward_backward_optim":

    for _ in range(cfg.w):
        loss = cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()    
    torch.cuda.synchronize()
            

    torch.cuda.memory._record_memory_history(max_entries=1000000)

    loss = cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step() 
    torch.cuda.synchronize()
    torch.cuda.memory._dump_snapshot("for_back_optim_memory.pickle")
    torch.cuda.memory._record_memory_history(enabled=None)
   
    


