import pickle
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from ..config import checked_tokenizer
from ..dataset import GPTDataset
from ..dataloader import make_loader
from ..encode import write_stream


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root/"train").mkdir()
        self.file = self.root/"train/base.bin"
        np.arange(1,1101,dtype="<u2").tofile(self.file)

    def test_stream_roundtrip_and_separate_splits(self):
        tok = checked_tokenizer()
        for name,texts in [("a", ["A🙂","", "literal <|endoftext|>\n"]),
                           ("b", ["x", "long word "*2000])]:
            src, dest = self.root/(name+".parquet"), self.root/(name+".bin")
            pq.write_table(pa.table({"text":texts}),src)
            write_stream(src,dest,tok,batch_size=1)
            raw = np.fromfile(dest,dtype="<u2").tolist()
            ref = []
            for text in texts:
                ids = tok.encode(text,add_special_tokens=False).ids
                self.assertNotIn(0,ids)
                self.assertEqual(tok.decode(ids),text)
                ref.extend(ids+[0])
            self.assertEqual(raw,ref)
            self.assertEqual(raw.count(0),len(texts))

    def test_windows_boundaries_and_tail(self):
        np.array([7,8,0,9,10,0,3,4],dtype="<u2").tofile(self.file)
        ds = GPTDataset(self.file,3)
        self.assertEqual((len(ds),ds.unused_targets),(2,1))
        for i,(xs,ys) in enumerate([([7,8,0],[8,0,9]),([9,10,0],[10,0,3])]):
            x,y = ds[i]
            self.assertEqual((x.tolist(),y.tolist()),(xs,ys))
            self.assertEqual((x.dtype,y.dtype),(torch.long,torch.long))
        self.assertFalse(ds._mapping.flags.writeable)
        self.assertIsNone(pickle.loads(pickle.dumps(ds))._mapping)
        self.assertEqual(len(GPTDataset(self.file,1)),7)
        for index in [-1,2]:
            with self.assertRaises(IndexError):
                ds[index]

    def test_empty_short_and_invalid(self):
        for count in (0,1,512):
            np.zeros(count,dtype="<u2").tofile(self.file)
            ds = GPTDataset(self.file)
            self.assertEqual(len(ds),0)
            with self.assertRaises(IndexError):
                ds[0]
        with self.assertRaises(ValueError):
            GPTDataset(self.file,0)
        self.file.write_bytes(b"x")
        with self.assertRaises(ValueError):
            GPTDataset(self.file)

    def test_batch_shape_tail_and_eval_order(self):
        for split in ("Validation","Test"):
            path = self.root/(split.lower()+".bin")
            np.arange(17*512+1,dtype="<u2").__mod__(8192).tofile(path)
            loader = make_loader(split,root=self.root,persistent_workers=True)
            (x,y),(last,_) = list(loader)
            self.assertEqual(x.shape,(16,512))
            self.assertEqual(y.shape,x.shape)
            self.assertEqual((x.dtype,y.dtype),(torch.long,torch.long))
            self.assertEqual(last.shape,(1,512))
            self.assertEqual(x[:,0].tolist(),list(range(0,8192,512)))
            self.assertTrue(torch.equal(x[:,1:],y[:,:-1]))
            self.assertEqual(len(make_loader(split,root=self.root,drop_last=True)),1)

    def test_workers_reproducibility_and_epochs(self):
        def epochs(workers):
            loader = make_loader("Base",root=self.root,num_workers=workers,context_length=32)
            return [torch.cat([x[:,0] for x,_ in loader]).tolist() for _ in range(2)]
        serial = epochs(0)
        self.assertNotEqual(*serial)
        self.assertEqual(serial,epochs(0))
        self.assertEqual(serial,epochs(2))
        self.assertEqual(sorted(serial[0]),list(range(1,34*32,32)))
