import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.mlp import MLP


class AlignModel(nn.Module):
    def __init__(self, input_dim_img, input_dim_st, hidden_dim=256, out_dim=128, dropout: float = 0.5):
        super().__init__()

        self.encoder_img = nn.Sequential(
                    nn.Linear(input_dim_img, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout)
                )
        self.encoder_st = nn.Sequential(
                    nn.Linear(input_dim_st, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout)
                )

        self.projector_img = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )

        self.projector_st = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, batch_img, batch_st):
        encoded_img = self.encoding_img(batch_img)
        proj_feat_img = self.projector_img(encoded_img)

        encoded_st = self.encoding_st(batch_st)
        proj_feat_st = self.projector_st(encoded_st)
        return proj_feat_img, proj_feat_st

    def encoding_img(self, batch_img):
        final_feat_img = self.encoder_img(batch_img)
        return final_feat_img

    def encoding_st(self, batch_st):
        final_feat_st = self.encoder_st(batch_st)
        return final_feat_st

