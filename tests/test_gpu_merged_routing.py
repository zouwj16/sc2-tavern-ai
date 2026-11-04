import unittest
import torch
from sc2shop.gpu.merged_distillation import select_teachers


class RoutingTests(unittest.TestCase):
    def test_specialists_lock_boundary_and_new_episode(self):
        values=torch.tensor([[1.,2.,3.,4.]]*4)
        scales=torch.tensor([1.,1.,2.,1.])
        selected,locked=select_teachers(values,scales,torch.tensor([7,8,9,1]),
            torch.tensor([49,2,3,4]),torch.tensor([-1,-1,0,1]),{49:9})
        self.assertEqual(selected.tolist(),[9,2,0,2])
        self.assertEqual(locked.tolist(),[-1,2,0,-1])

    def test_all_six_specialists_override_values(self):
        heroes=torch.tensor([35,25,10,16,17,49])
        mapping=dict(zip(heroes.tolist(),range(4,10)))
        selected,_=select_teachers(torch.ones(6,4),torch.ones(4),torch.full((6,),15),
            heroes,torch.zeros(6,dtype=torch.long),mapping)
        self.assertEqual(selected.tolist(),list(range(4,10)))
