import torch
from data.pipeline.dataloader import make_loader
from tokenizer.config import load

@torch.inference_mode()
def evaluate(model,dtype,batch,split="Validation"):
    prev=model.training
    model.eval()
    loss_sum=0.
    count=0
    try:
        for x,y in make_loader(split,batch_size=batch):
            with torch.autocast("cuda",dtype=dtype):
                logits,loss=model(x.cuda(),y.cuda())
            del logits
            loss_sum+=loss.item()*y.numel()
            count+=y.numel()
        return loss_sum/count
    finally:
        model.train(prev)

PROMPTS=["The future of artificial intelligence is","Once upon a time, there was",
         "The main purpose of education is","In computer science, an algorithm is","The Earth revolves around"]

@torch.inference_mode()
def generate(model,dtype):
    tok=load()
    was_training=model.training
    model.eval()
    results=[]
    try:
        for prompt in PROMPTS:
            ids=torch.tensor([tok.encode(prompt).ids],device="cuda")
            gen=torch.Generator(device="cuda").manual_seed(42)
            new=[]
            for _ in range(128):
                with torch.autocast("cuda",dtype=dtype):
                    logits,_=model(ids[:,-512:])
                vals,idx=logits[0,-1].float().topk(50)
                choice=idx[torch.multinomial((vals/.8).softmax(-1),1,generator=gen)]
                new.append(choice.item())
                if new[-1]==0: break
                ids=torch.cat([ids,choice.view(1,1)],dim=1)
            results.append(dict(prompt=prompt,completion=tok.decode(new),ids=new))
        return results
    finally:
        model.train(was_training)
