import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from models.CLAM import CLAM_SB, CLAM_MB

class MoEFusion(nn.Module):
    def __init__(self, embed_dim, num_experts, num_classes, mil_model, task='subtyping'):
        super().__init__()

        self.embed_dim = embed_dim
        self.fusion_dim = embed_dim *2

        self.num_experts = num_experts
        self.task = task

        self.st_encoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )
        self.img_encoder = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
        )

        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, embed_dim//2),
                nn.ReLU(),
                nn.Dropout(0.5)
            ), nn.Sequential(
                nn.Linear(self.embed_dim, embed_dim//2),
                nn.ReLU(),
                nn.Dropout(0.5)
            )
        ])
        self.experts.append(nn.Sequential(
            nn.Linear(self.fusion_dim, embed_dim//2),
            nn.ReLU(),
            nn.Dropout(0.5)))

        self.router = nn.Linear(self.fusion_dim, self.num_experts)
        self.mil_model = mil_model

        last_in_dim = embed_dim // 2 if 'roi' in task else 512
        if task in ['subtyping', 'roisubtyping', 'survival']:
            self.last_layer = nn.Linear(last_in_dim, num_classes)
        else:
            raise NotImplementedError

    def forward(self, x_img, x_gene, patch_label, label):
        x_img = self.img_encoder(x_img)
        x_gene = self.st_encoder(x_gene)


        h_joint = torch.cat([x_img, x_gene], dim=1)  # [B, 512+256]
        out_visual = self.experts[0](x_img)
        out_gene = self.experts[1](x_gene)
        out_joint = self.experts[2](h_joint)

        expert_outputs = torch.stack([out_visual, out_gene, out_joint], dim=1)

        router_logits = self.router(h_joint)  # [B, 3]
        gate_weights = F.softmax(router_logits, dim=1)  # [B, 3]

        fusion_embedding = torch.sum(gate_weights.unsqueeze(-1) * expert_outputs, dim=1)

        if 'roi' in self.task:
            instance_loss ,attn_weights= 0,0
            bag_embedding = fusion_embedding

        else:
            attn_weights, bag_embedding, results_dict = self.mil_model(fusion_embedding, patch_label, label=label,
                                                                       instance_eval=True)
            instance_loss = results_dict['instance_loss']

        logits = self.last_layer(bag_embedding)
        if self.task in ['subtyping', 'roisubtyping']:
            logits = logits.view(1, -1) if self.task == 'subtyping' else logits.squeeze()
            output = {'logits':logits}
        elif self.task=='survival':
            logits = logits.view(1, -1)
            Y_hat = torch.topk(logits, 1, dim=1)[1]
            hazards = torch.sigmoid(logits)
            S = torch.cumprod(1 - hazards, dim=1)
            output = {'hazards':hazards, 'S':S, 'Y_hat':Y_hat}
        else:
            raise NotImplementedError

        # print(torch.mean(gate_weights, dim=0))
        return output, fusion_embedding, gate_weights, bag_embedding, instance_loss, attn_weights
