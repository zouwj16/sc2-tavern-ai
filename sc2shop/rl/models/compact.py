"""Low-rank unit embedding used by the compact (571k) students."""
import torch
from torch import nn

ADAPTER_VERSION = 1


class FactorizedEmbedding(nn.Module):
    """Restore saved factors directly; inference does not recompute their SVD."""
    def __init__(self, rows, columns, rank):
        super().__init__()
        self.num_embeddings, self.embedding_dim, self.padding_idx = rows, columns, 0
        self.left = nn.Parameter(torch.empty(rows, rank))
        self.right = nn.Parameter(torch.empty(rank, columns))

    @property
    def weight(self):
        return self.left @ self.right

    def forward(self, indices):
        return nn.functional.embedding(indices, self.weight, padding_idx=0)


def compress(model, compression, initialize=False):
    """Swap ``model.unit`` for its rank-limited factorization.

    With ``initialize`` the factors start from the truncated SVD of the current
    embedding (row 0 stays the zero padding row); otherwise they are left for
    ``load_state_dict``.
    """
    if compression.get('adapter_version') != ADAPTER_VERSION:
        raise ValueError('Unsupported capacity adapter version')
    rank = compression['unit_embedding_rank']
    if type(rank) is not int or not 0 < rank <= min(model.unit.weight.shape):
        raise ValueError('Invalid embedding rank')
    dense = model.unit.weight.detach()
    unit = FactorizedEmbedding(model.unit.num_embeddings, model.unit.embedding_dim, rank).to(dense)
    if initialize:
        u, s, vh = torch.linalg.svd(dense, full_matrices=False)
        root = s[:rank].sqrt()
        with torch.no_grad():
            unit.left.copy_(u[:, :rank]*root); unit.left[0].zero_()
            unit.right.copy_(root[:, None]*vh[:rank])
    model.unit = unit
    return model
