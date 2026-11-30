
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

torch.manual_seed(337)
device = get_device()

@dataclass
class Config:
 
    vocab_size: int = 10000
    context_length: int = 512
    d_model: int = 512
    num_layers: int = 4
    num_heads: int = 16         
    d_ff: int = 1344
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
    mode: str = "only_forward"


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
x = torch.randint(0,cfg.vocab_size, (cfg.batch_size,cfg.context_length), device=device)
y = torch.randint(0,cfg.vocab_size, (cfg.batch_size,cfg.context_length), device=device)

model = build_model(cfg, device).to(device)
optimizer = AdamW(model.parameters(), lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), weight_decay=cfg.weight_decay)

if cfg.mode == "only_forward":
    standtime = []
    for _ in range(cfg.w):
        model(x)
    torch.cuda.synchronize()
    for step in range(cfg.n):
        start = timeit.default_timer()
        model(x)
        torch.cuda.synchronize()
        end = timeit.default_timer()
        standtime.append(end - start)

    mean_f = np.mean(standtime)
    dev_f = np.std(standtime, ddof=1)
    print(f'mean_f: {mean_f:.6f} | std_f: {dev_f:.6f}')

if cfg.mode == "forward_backward":
    standtime_fb = []
    for _ in range(cfg.w):
        loss = cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()        
        torch.cuda.synchronize()

    for step in range(cfg.n):
        start = timeit.default_timer()
        loss = cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        torch.cuda.synchronize()
        end = timeit.default_timer()
        standtime_fb.append(end - start)

    mean_fb = np.mean(standtime_fb)
    dev_fb = np.std(standtime_fb, ddof=1)
    print(f'mean_fb: {mean_fb:.6f} | std_fb: {dev_fb:.6f}')
    

if cfg.mode == "forward_backward_optim":
    standtime_fb_optim = []
    for _ in range(cfg.w):
        loss = cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()    
        torch.cuda.synchronize()
            
    for step in range(cfg.n):
        start = timeit.default_timer()
        loss = cross_entropy(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() 
        torch.cuda.synchronize()
        end = timeit.default_timer()
        standtime_fb_optim.append(end - start)

    mean_fb_optim = np.mean(standtime_fb_optim)
    dev_fb_optim = np.std(standtime_fb_optim, ddof=1)
    print(f'mean_fb_optim: {mean_fb_optim:.6f} | dev_fb_optim: {dev_fb_optim:.6f}')


