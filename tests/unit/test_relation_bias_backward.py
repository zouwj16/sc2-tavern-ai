"""One-hot relation-bias backward equals the embedding gradient."""
import unittest

import torch
from torch import nn

from sc2shop.rl.models.policy import RelationBlock, small_table_lookup


class RelationBiasBackwardTests(unittest.TestCase):
    def test_matches_embedding_including_padding_row(self):
        torch.manual_seed(0)
        for padding_idx in (None, 0):
            table = nn.Embedding(5, 4, padding_idx=padding_idx)
            nn.init.normal_(table.weight)
            indices = torch.randint(0, 5, (3, 7, 7))
            gradient = torch.randn(3, 7, 7, 4, dtype=torch.float64)
            weight = table.weight.detach().double().requires_grad_()
            expected = nn.functional.embedding(indices, weight, padding_idx=padding_idx)
            expected.backward(gradient)
            reference = weight.grad.clone(); weight.grad = None
            table.weight = nn.Parameter(weight.detach().clone())
            actual = small_table_lookup(table, indices)
            self.assertTrue(torch.equal(actual, expected.detach()))
            actual.backward(gradient)
            torch.testing.assert_close(table.weight.grad, reference)
            if padding_idx is not None:
                self.assertFalse(table.weight.grad[padding_idx].any())

    def test_block_forward_is_unchanged(self):
        torch.manual_seed(1)
        block = RelationBlock(16, same_template=True)
        nn.init.normal_(block.relation.weight)
        nn.init.normal_(block.template_relation.weight)
        x = torch.randn(2, 6, 16)
        relations = torch.randint(0, 15, (2, 6, 6))
        same = torch.rand(2, 6, 6) > .5
        present = torch.ones(2, 6, dtype=torch.bool)
        actual = block(x, relations, present, same)
        h = block.norm1(x)
        q, k, v = block.qkv(h).reshape(2, 6, 3, 4, 4).permute(2, 0, 3, 1, 4).unbind(0)
        bias = block.relation(relations).permute(0, 3, 1, 2) + block.template_relation(same.long()).permute(0, 3, 1, 2)
        h = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(2, 6, 16)
        expected = x + block.proj(h)
        expected = expected + block.ff(block.norm2(expected))
        self.assertTrue(torch.equal(actual, expected))


if __name__ == '__main__':
    unittest.main()
