import tempfile,unittest
from pathlib import Path
import torch
from model import MiniGPT,GPTConfig
from data.pipeline.dataloader import make_loader
from training.trainer import update
from training.checkpoint import write,restore
from training.optimizer import make_optimizer
from training.scheduler import rate

class TrainingTests(unittest.TestCase):
    def make(self):
        m=MiniGPT(GPTConfig(n_layers=1,d_model=64,n_heads=1,head_dim=64,d_ff=128,vocab_size=128)).cuda()
        return m,make_optimizer(m)

    def test_accumulated_tail_and_adam(self):
        m,opt=self.make()
        ref,o=self.make()
        x=torch.arange(30).reshape(3,10)
        y=x+1
        initial=m.token_embedding.weight.detach().clone()
        precision=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        row=update(m,opt,[(x[:2],y[:2]),(x[2:],y[2:])],.0003,precision)
        update(ref,o,[(x,y)],.0003,precision)
        self.assertEqual(row["tokens"],30)
        self.assertIs(m.token_embedding.weight,m.lm_head.weight)
        self.assertFalse(torch.equal(initial,m.token_embedding.weight))
        largest=max((a.grad-b.grad).abs().max().item() for a,b in zip(m.parameters(),ref.parameters()))
        self.assertLess(largest,.0015)
        self.assertLessEqual(torch.stack([p.grad.norm()**2 for p in m.parameters()]).sum().sqrt().item(),1.00001)
        self.assertGreater(row["grad_norm"],1)
        for group in opt.param_groups:
            self.assertTrue(all((p.ndim>=2)==(group["weight_decay"]>0) for p in group["params"]))

    def test_schedule(self):
        rates=[rate(i,360) for i in range(1,361)]
        self.assertEqual(rates[:7],sorted(rates[:7]))
        self.assertAlmostEqual(rates[6],.0003)
        self.assertEqual(rates[6:],sorted(rates[6:],reverse=True))
        self.assertAlmostEqual(rates[-1],.00003)

    def test_checkpoint_continuation(self):
        m,o=self.make()
        loader=make_loader("Pilot",batch_size=2)
        g=loader.generator.get_state()
        it=iter(loader)
        def batch(it):
            x,y=next(it)
            return [(x[:,:10]%128,y[:,:10]%128)]
        update(m,o,batch(it),rate(1,360),torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"resume.pt"
            write(p,m,o,None,dict(step=1,micro_batches=1,epoch_generator=g))
            data=batch(it)
            update(m,o,data,rate(2,360),torch.bfloat16)
            m2,o2=self.make()
            s=restore(p,m2,o2,None)
            loader.generator.set_state(s["epoch_generator"])
            it=iter(loader)
            next(it)
            again=batch(it)
            self.assertTrue(torch.equal(data[0][0],again[0][0]))
            update(m2,o2,again,rate(s["step"]+1,360),torch.bfloat16)
            for a,b in zip(m.parameters(),m2.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
