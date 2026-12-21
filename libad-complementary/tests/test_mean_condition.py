"""Server regression: constant conditioning must permit head backward."""
import unittest
from unittest.mock import patch
import torch
from libad_complementary import conditional

class MeanConditionContract(unittest.TestCase):
    def test_constant_condition_allows_backward(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA server required')
        def fake_batch(arr,ids,stats):return len(ids)
        def fake_inputs(n):return torch.ones(n,384,10,8,device='cuda'),None
        with patch.object(conditional,'batch',fake_batch), patch.object(conditional,'inputs',fake_inputs):
            constant=conditional.mean_condition({'vis_a':range(3)},{})
        self.assertFalse(torch.is_inference(constant))
        self.assertFalse(constant.requires_grad)
        self.assertTrue(torch.equal(constant,torch.ones_like(constant)))
        head=torch.nn.Conv2d(384,2,1).cuda()
        head(constant.expand(2,384,10,8)).square().mean().backward()
        self.assertIsNotNone(head.weight.grad)
        self.assertTrue(torch.isfinite(head.weight.grad).all().item())
