import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import MSELoss


def get_loss_function(args):
    if args.task in ['subtyping', 'roisubtyping']:
        return torch.nn.CrossEntropyLoss()
    elif args.task == 'survival':
        return NLLSurvLoss()#CrossEntropySurvLoss()
    else:
        raise NotImplementedError


def nll_loss(hazards, S, Y, c, alpha=0.4, eps=1e-7):
    batch_size = len(Y)
    Y = Y.view(batch_size, 1)  # ground truth bin, 1,2,...,k
    c = c.view(batch_size, 1).float()  #censorship status, 0 or 1
    if S is None:
        S = torch.cumprod(1 - hazards, dim=1)  # surival is cumulative product of 1 - hazards
    # without padding, S(0) = S[0], h(0) = h[0]
    S_padded = torch.cat([torch.ones_like(c), S], 1)  #S(-1) = 0, all patients are alive from (-inf, 0) by definition
    # after padding, S(0) = S[1], S(1) = S[2], etc, h(0) = h[0]
    #h[y] = h(1)
    #S[1] = S(1)
    uncensored_loss = -(1 - c) * (torch.log(torch.gather(S_padded, 1, Y).clamp(min=eps)) + torch.log(
        torch.gather(hazards, 1, Y).clamp(min=eps)))
    censored_loss = - c * torch.log(torch.gather(S_padded, 1, Y + 1).clamp(min=eps))
    neg_l = censored_loss + uncensored_loss
    loss = (1 - alpha) * neg_l + alpha * uncensored_loss
    loss = loss.mean()
    return loss

# loss_fn(hazards=hazards, S=S, Y=Y_hat, c=c, alpha=0)
class NLLSurvLoss(object):
    def __init__(self, alpha=0.15):
        self.alpha = alpha

    def __call__(self, hazards, S, Y, c, alpha=None):
        if alpha is None:
            return nll_loss(hazards, S, Y, c, alpha=self.alpha)
        else:
            return nll_loss(hazards, S, Y, c, alpha=alpha)
    # h_padded = torch.cat([torch.zeros_like(c), hazards], 1)
    #reg = - (1 - c) * (torch.log(torch.gather(hazards, 1, Y)) + torch.gather(torch.cumsum(torch.log(1-h_padded), dim=1), 1, Y))

class SupConLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features_a, features_b, patch_labels, labels):
        """
        Args:
            features_a: Features from modality A, shape [batch_size, dim] (e.g., WSI bag features).
            features_b: Features from modality B, shape [batch_size, dim] (e.g., omics features).
            patch_labels: Patch-level class labels, shape [batch_size].
        """
        device = features_a.device
        batch_size = features_a.shape[0]

        features = torch.cat([features_a, features_b], dim=0)  # [2*N, dim]

        if not isinstance(patch_labels, torch.Tensor):
            patch_labels = torch.tensor(patch_labels).to(device)


        combined_labels = labels*10+patch_labels
        combined_labels = torch.cat([combined_labels, combined_labels], dim=0)  # [2*N]

        features = F.normalize(features, dim=1)

        # [2*N, 2*N]
        similarity_matrix = (torch.matmul(features, features.T))/ self.temperature

        combined_labels = combined_labels.contiguous().view(-1, 1)
        if combined_labels.shape[0] != batch_size * 2:
            raise ValueError('Num of labels does not match num of features')
        mask = torch.eq(combined_labels, combined_labels.T).float().to(device)

        # Zero out diagonal (self-contrast)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * 2).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # Subtract row max for numerical stability
        logits_max, _ = torch.max(similarity_matrix, dim=1, keepdim=True)
        logits = similarity_matrix - logits_max.detach()

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1)+1e-6)

        loss = - mean_log_prob_pos
        loss = loss.mean()

        return loss

class CLIPLoss(nn.Module):
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features_a, features_b,patch_labels, labels=None):
        device = features_a.device

        # Cosine similarity scaled by temperature
        logits = torch.matmul(features_a, features_b.T) / self.temperature

        # Labels are simply the diagonal indices
        batch_size = features_a.shape[0]
        labels = torch.arange(batch_size).to(device)

        # Symmetric loss
        loss_a = F.cross_entropy(logits, labels)
        loss_b = F.cross_entropy(logits.T, labels)

        return (loss_a + loss_b) / 2

