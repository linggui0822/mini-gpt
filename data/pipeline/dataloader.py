import torch
from torch.utils.data import DataLoader
from .config import CONTEXT, FILES, OUTPUT
from .dataset import GPTDataset


def make_loader(split, *, root=OUTPUT, context_length=CONTEXT, batch_size=16, num_workers=0,
                pin_memory=False, persistent_workers=False, shuffle=None, seed=42, drop_last=False):
    ds = GPTDataset(root/(FILES[split]+".bin"),context_length)
    if shuffle is None:
        shuffle = split in ("Pilot","Small","Base")
    return DataLoader(ds,batch_size=batch_size,shuffle=shuffle and len(ds)>0,
                      num_workers=num_workers,pin_memory=pin_memory,
                      persistent_workers=persistent_workers and num_workers>0,
                      generator=torch.Generator().manual_seed(seed),drop_last=drop_last)
