import unittest
import torch
from .cost_sensitive import make_losses

class GainWeightTests(unittest.TestCase):
    def test_measured_large_bd_mistake_has_larger_supervised_gradient(self):
        class Scorer(torch.nn.Module):
            def __init__(self):super().__init__();self.z=torch.nn.Parameter(torch.zeros(2))
            def forward(self,*args):return self.z
        def gradient(gain):
            loss_function=make_losses()
            def measured(base,rows):return dict(d1=rows[0]['metric'],d2=rows[0]['metric'],j_bd=rows[0]['metric'])
            loss_function.__globals__['measured']=measured
            scorer=Scorer();points=[({'metric':0.},[({'id':'one','features':{},'x':[]},{'metric':-gain})])]
            h,r,a=loss_function(scorer,[],[{'metric':0.}],points)
            return torch.autograd.grad(.15*h+.04*r,scorer.z)[0]
        bad=gradient(-.1);good=gradient(.001)
        self.assertTrue(bool((bad>0).all()));self.assertTrue(bool((good<0).all()))
        self.assertGreater(float(bad.abs().sum()),50*float(good.abs().sum()))

if __name__=='__main__':unittest.main()
