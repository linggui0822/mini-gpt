import tempfile
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from model import MiniGPT
from model.inspect_model import describe


class ModelTests(unittest.TestCase):
    metrics = {}

    @classmethod
    def setUpClass(cls):
        cls.model = MiniGPT().eval()

    @torch.no_grad()
    def test_shape(self):
        for b,t in ((1,1),(3,9),(1,512)):
            logits,loss = self.model(torch.zeros(b,t,dtype=torch.long))
            self.assertEqual(tuple(logits.shape),(b,t,8192))
            self.assertIsNone(loss)

    def test_parameter_count(self):
        report = describe(self.model)
        self.assertEqual(report["unique_parameters"],29676544)
        self.assertEqual(len(self.model.blocks),8)
        self.assertEqual(len({id(b.attention.qkv.weight) for b in self.model.blocks}),8)
        for block in report["groups"]["blocks"]:
            self.assertEqual(sum(block.values()),3152384)

    @torch.no_grad()
    def test_causality(self):
        a = torch.arange(32).reshape(2,16)
        b = a.clone()
        b[:,8:] += 123
        for backend in ("sdpa","reference"):
            u,_ = self.model(a,backend=backend)
            v,_ = self.model(b,backend=backend)
            delta = (u-v).abs()
            self.metrics["causal_"+backend] = dict(prefix_max_abs=delta[:,:8].max().item(),
                                                   suffix_max_abs=delta[:,8:].max().item())
            torch.testing.assert_close(u[:,:8],v[:,:8],atol=2e-6,rtol=1e-5)
            self.assertGreater(delta[:,8:].max().item(),0.1)

    @torch.no_grad()
    def test_attention_equivalence(self):
        x = torch.randn(2,17,512,generator=torch.Generator().manual_seed(42))
        att = self.model.blocks[0].attention
        ref,fast = att(x,"reference"),att(x,"sdpa")
        delta = (ref-fast).abs()
        self.metrics["attention_cpu_fp32"] = dict(max_abs=delta.max().item(),mean_abs=delta.mean().item(),
                                                  atol=2e-6,rtol=1e-5)
        torch.testing.assert_close(fast,ref,atol=2e-6,rtol=1e-5)

    def test_weight_tying(self):
        self.assertIs(self.model.lm_head.weight,self.model.token_embedding.weight)
        self.assertIsNone(self.model.lm_head.bias)

    def test_loss(self):
        x = torch.tensor([[1,2,3],[4,5,6]])
        y = torch.tensor([[2,3,0],[5,6,1]])
        logits,loss = self.model(x,y)
        self.assertEqual(loss.shape,torch.Size([]))
        self.assertTrue(torch.isfinite(loss) and loss>=0)
        reference = -F.log_softmax(logits,dim=-1).gather(-1,y.unsqueeze(-1)).mean()
        torch.testing.assert_close(loss,reference)

    def test_gradients(self):
        self.model.zero_grad(set_to_none=True)
        x = torch.tensor([[20,21,22,23]])
        _,loss = self.model(x,torch.tensor([[21,22,23,0]]))
        loss.backward()
        for name,p in self.model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(p.grad)
                self.assertEqual(p.shape,p.grad.shape)
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(torch.count_nonzero(p.grad).item(),0)
        self.model.zero_grad(set_to_none=True)

    @torch.no_grad()
    def test_serialization(self):
        x = torch.arange(7).reshape(1,7)
        before,_ = self.model(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.pt"
            torch.save(self.model.state_dict(),path)
            fresh = MiniGPT().eval()
            fresh.token_embedding.weight.zero_()
            fresh.load_state_dict(torch.load(path,weights_only=True))
            after,_ = fresh(x)
        torch.testing.assert_close(after,before,atol=0,rtol=0)
        self.assertIs(fresh.lm_head.weight,fresh.token_embedding.weight)

    def test_input_boundaries(self):
        for x in (torch.tensor([1]),torch.zeros(1,1,1,dtype=torch.long),torch.tensor([[-1]]),
                  torch.tensor([[8192]]),torch.empty(2,0,dtype=torch.long),torch.zeros(1,513,dtype=torch.long)):
            with self.assertRaises(ValueError):
                self.model(x)
        with self.assertRaises(TypeError):
            self.model(torch.zeros(1,2))
        x = torch.zeros(1,2,dtype=torch.long)
        for y in (x[:,1:],torch.full_like(x,-100)):
            with self.assertRaises(ValueError):
                self.model(x,y)
