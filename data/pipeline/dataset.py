from pathlib import Path
import operator
import os
import numpy as np
import torch
from torch.utils.data import Dataset
from .config import CONTEXT, DTYPE


class GPTDataset(Dataset):
    def __init__(self, path, context_length=CONTEXT):
        self.path = Path(path).resolve()
        self.context_length = operator.index(context_length)
        if self.context_length <= 0:
            raise ValueError("context_length must be positive")
        size = self.path.stat().st_size
        if size % 2:
            raise ValueError("Truncated uint16 file")
        self.tokens = size // 2
        self._mapping = self._pid = None

    def __len__(self):
        return max(0,self.tokens-1)//self.context_length

    @property
    def unused_targets(self):
        return max(0,self.tokens-1)%self.context_length

    def __getstate__(self):
        return dict(self.__dict__, _mapping=None, _pid=None)

    def __getitem__(self, index):
        index = operator.index(index)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self._pid != os.getpid():
            self._mapping = np.memmap(self.path,dtype=DTYPE,mode="r")
            self._pid = os.getpid()
        start = index*self.context_length
        window = torch.from_numpy(self._mapping[start:start+self.context_length+1].astype(np.int64))
        return window[:-1],window[1:]
