import json
from pathlib import Path
import tempfile
import unittest

from .rl_reward import score


def answer(k, n, correct=True, finished=True, readable=True, tags=1, q=11):
    return dict(question_id=q, sample=k, domain="math", tokens=n, thinking_tokens=1,
                token_ids=[2]*tags+[7]*(n-tags), correct=correct, readable=readable, finished=finished)


class TestRank(unittest.TestCase):
    def test_qwen3_generated_open(self):
        group=[answer(i,i+5) for i in range(8)]
        for r in group:
            r["token_ids"]=[1]+[7]*(r["tokens"]-3)+[2,9]
        group[4]["token_ids"][1]=1
        group[5]["token_ids"][-1]=1
        group[6]["token_ids"][-1]=2
        group[7]["token_ids"][0:2]=[7,1]
        control=score(group,1,2,0.)
        self.assertEqual([r["reward"] for r in control],[1.]*8)
        self.assertEqual([r["advantage"] for r in control],[0.]*8)
        ranked=score(group,1,2,.05)
        self.assertEqual([r["rank"] for r in ranked],[1.,2/3,1/3,0.,None,None,None,None])
        self.assertEqual([r["bonus"] for r in ranked[4:]],[0.]*4)
        self.assertAlmostEqual(sum(r["advantage"] for r in ranked),0)

    def test_inactive(self):
        for count in (0,3,4,8):
            group=[answer(i, 8 if count>=4 else i+2, i<count) for i in range(8)]
            self.assertEqual(score(group,1,2,0),score(group,1,2,.05))
            self.assertTrue(all(x["rank"] is None for x in score(group,1,2,.05)))

    def test_ties_and_rejections(self):
        g=[answer(i,n) for i,n in enumerate([8,3,8,3])]
        g.extend([answer(4,1,False),answer(5,2,tags=2),answer(6,10,finished=False),
                  answer(7,4,False,readable=False)])
        rows=score(g,1,2,.05)
        self.assertEqual([x["rank"] for x in rows], [1/6,5/6,1/6,5/6,None,None,None,None])
        self.assertEqual([x["reward"] for x in rows[4:]],[-.5,1.,-.5,-1.])
        self.assertAlmostEqual(sum(x["advantage"] for x in rows),0)
        g[4]=answer(4,3)
        g[4]["token_ids"][1]=1
        self.assertFalse(score(g,1,2,.05)[4]["eligible"])

    def test_control_and_gradient(self):
        import torch
        group=[answer(i,n,i<5) for i,n in enumerate([3,5,4,8,9,1,2,4])]
        group[5]["readable"]=False
        group[6].update(finished=False,readable=False)
        group+= [answer(i,i+2,q=12) for i in range(8)]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"samples.json"
            path.write_text(json.dumps(group))
            group=json.loads(path.read_text())
        ref=[1.]*5+[-1.,-.5,-.5]+[1.]*8
        baseline=score(group,1,2,0.)
        ranked=score(group,1,2,.05)
        self.assertEqual([x["reward"] for x in baseline],ref)
        self.assertEqual([x["rank"] for x in ranked[:5]],[1.,.5,.75,.25,0.])
        self.assertEqual([x["advantage"] for x in baseline],
                         [v-sum(ref[:8])/8 for v in ref[:8]]+[0.]*8)
        torch.manual_seed(0)
        logits=torch.randn(16,10,3,dtype=torch.float64,requires_grad=True)
        logp=logits.log_softmax(-1)[:,:,1]
        for rows, rewards in [(baseline,ref),(ranked,[1+.05*r for r in [1,.5,.75,.25,0]]+
                                            ref[5:8]+[1+.05*(7-i)/7 for i in range(8)])]:
            adv=torch.tensor(rewards,dtype=torch.float64).view(2,8)
            adv=(adv-adv.mean(1,keepdim=True)).flatten()
            mask=(torch.arange(10)[None,:]<torch.tensor([x["tokens"] for x in rows])[:,None]) & (adv.abs()>1e-6)[:,None]
            loss=-(logp*adv[:,None]*mask).sum()/mask.sum()
            active=[i for i,x in enumerate(rows) if abs(x["advantage"])>1e-6]
            total=sum(rows[i]["tokens"] for i in active)
            self.assertEqual(total,mask.sum().item())
            loop=sum(-rows[i]["advantage"]/total*logp[i,:rows[i]["tokens"]].sum() for i in active)
            torch.testing.assert_close(torch.autograd.grad(loss,logits,retain_graph=True)[0],
                                       torch.autograd.grad(loop,logits,retain_graph=True)[0])


if __name__=="__main__":
    unittest.main()
