import unittest
import torch
from torch.nn import functional as F
from .weighted import audit, coefficient, chunk_loss
from stopping.train_long import LOSS_CHUNK, head_backward


class WeightedTest(unittest.TestCase):
    def test_coefficients(self):
        rows = [[1,2,3],[2]*LOSS_CHUNK+[3,3,2],[1,1,1,1]]
        ex = [dict(ids=[3,3]+r,prompt_length=2,stops=None) for r in rows]
        stats = audit(ex,3)
        self.assertEqual((stats["multiple"],stats["zero"],stats["event_count"]),(1,1,2))
        self.assertAlmostEqual(2*stats["w"],1/3+1/(LOSS_CHUNK+3))

    def test_chunk_boundary_and_scaling(self):
        torch.manual_seed(0)
        w = coefficient([3, LOSS_CHUNK+3])
        for n,places,weight in [(3,[1],w),(LOSS_CHUNK+3,[LOSS_CHUNK,LOSS_CHUNK+1],w),
                                (12,[],w),(10,[0],coefficient([10,10]))]:
            y = torch.zeros(n,dtype=torch.long)
            y[places] = 3
            x = torch.randn(n,5,requires_grad=True)
            first = places[0] if places else None
            def part(logits,start):
                return chunk_loss(logits,y,start,first,weight)
            part_model = torch.nn.Module()
            part_model.lm_head = torch.nn.Identity()
            loss = head_backward(part_model,x,part,1/16)
            per = F.cross_entropy(x,y,reduction='none')
            coef = torch.full((n,),1/n)
            if places:
                coef[first] = weight
            expected = (per*coef).sum()
            ref = torch.autograd.grad(expected/16,x,retain_graph=True)[0]
            default = torch.autograd.grad(per.mean()/16,x)[0]
            torch.testing.assert_close(x.grad,ref,rtol=1e-5,atol=1e-8)
            mask = coef==1/n
            torch.testing.assert_close(x.grad[mask],default[mask])
            self.assertAlmostEqual(loss,expected.item(),places=5)
            self.assertTrue(torch.isfinite(x.grad).all())
