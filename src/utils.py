import math
import torch
from torch.optim.lr_scheduler import _LRScheduler

def subsequent_mask(size: int, device=None):
    mask = torch.triu(torch.ones(size, size, device=device), diagonal=1).bool()
    return mask

def make_padding_mask(lengths, max_len=None, device=None):
    B = lengths.size(0)
    max_len = max_len or int(lengths.max().item())
    rng = torch.arange(max_len, device=device).unsqueeze(0).expand(B, -1)
    mask = rng < lengths.unsqueeze(1)
    return mask

class WarmupCosine(_LRScheduler):
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr=0.0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = max(0, self.last_epoch)
        lrs = []
        for base_lr in self.base_lrs:
            if step < self.warmup_steps:
                lr = base_lr * (step + 1) / float(self.warmup_steps)
            else:
                progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            lrs.append(lr)
        return lrs
