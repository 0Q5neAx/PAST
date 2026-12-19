import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, dropout=0.5):
        super(MLP, self).__init__()
        self.mlp_layers = nn.Sequential()
        if len(hidden_dim)>=1:
            self.mlp_layers.append(nn.Linear(input_dim, hidden_dim[0]))
            self.mlp_layers.append(nn.GELU())
            self.mlp_layers.append(nn.Dropout(p=dropout))

            for i in range(len(hidden_dim) - 1):
                self.mlp_layers.append(nn.Linear(hidden_dim[i], hidden_dim[i + 1]))
                self.mlp_layers.append(nn.GELU())
                self.mlp_layers.append(nn.Dropout(p=dropout))

            self.mlp_layers.append(nn.Linear(hidden_dim[-1], output_dim))
        else:
            self.mlp_layers.append(nn.Linear(input_dim, output_dim))
            self.mlp_layers.append(nn.GELU())
            self.mlp_layers.append(nn.Dropout(p=dropout))

    def forward(self, x):
        for layer in self.mlp_layers:
            x = layer(x)
        return x
