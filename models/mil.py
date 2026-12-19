import torch
import torch.nn as nn


class ABMIL(nn.Module):
    """
    Gated attention-based MIL pooling (Ilse et al., 2018).

    Gated attention formulation:
        a_i = softmax_i( w^T ( tanh(V h_i) ⊙ sigmoid(U h_i) ) )

    Args:
        x: Input features of shape [N, D] or [B, N, D], where N is the number of instances and D is the feature dim.
    Returns:
        bag_embedding: Bag-level embedding of shape [1, D] or [B, D].
        attn_weights: Instance attention weights of shape [N] or [B, N].
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.V = nn.Linear(input_dim, hidden_dim)
        self.U = nn.Linear(input_dim, hidden_dim)
        self.w = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            # [N, D]
            H = x  # instance-level features
            Vx = torch.tanh(self.V(H))          # [N, H]
            Ux = torch.sigmoid(self.U(H))       # [N, H]
            A = self.w(Vx * Ux).squeeze(-1)     # [N]
            A = torch.softmax(A, dim=0)         # [N]
            M = torch.sum(A.unsqueeze(-1) * H, dim=0, keepdim=True)  # [1, D]
            return M, A
        elif x.dim() == 3:
            # [B, N, D]
            H = x
            Vx = torch.tanh(self.V(H))          # [B, N, H]
            Ux = torch.sigmoid(self.U(H))       # [B, N, H]
            A = self.w(Vx * Ux).squeeze(-1)     # [B, N]
            A = torch.softmax(A, dim=1)         # [B, N]
            M = torch.sum(A.unsqueeze(-1) * H, dim=1)    # [B, D]
            return M, A
        else:
            raise ValueError(f"ABMIL expects input of shape [N, D] or [B, N, D], got {x.shape}")
