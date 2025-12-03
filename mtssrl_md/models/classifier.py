import torch
from torch import nn
import math


class MTSSLMD_classifier(nn.Module):
    def __init__(self, encoder, input_channels, num_classes):
        super(MTSSLMD_classifier, self).__init__()
        self.encoder = encoder
        self.input_channels = input_channels
        self.classifier = nn.Sequential(
            AttentionPooling(input_dim=input_channels),
            AdaptiveMLPClassifier(input_dim=input_channels, hidden_dim=64, output_dim=num_classes)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x

class AttentionPooling(nn.Module):
    def __init__(self, input_dim):
        super(AttentionPooling, self).__init__()
        self.attention_weights = nn.Parameter(torch.randn(input_dim))

    def forward(self, x):
        weights = torch.matmul(x, self.attention_weights)  # (batch_size, seq_len)
        weights = torch.softmax(weights, dim=1)
        out = torch.matmul(weights.unsqueeze(1), x)  # (batch_size, 1, input_dim)
        return out.squeeze(1)  # (batch_size, input_dim)

class AdaptiveMLPClassifier(nn.Module):

    def __init__(self, input_dim=128, hidden_dim=64, output_dim=5):
        super(AdaptiveMLPClassifier, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.linears = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropout = nn.Dropout(0.5)
        
        num_layers = int(math.log2(input_dim / self.hidden_dim))
        if num_layers > 0:
            for i in range(num_layers):
                in_dim = input_dim if i == 0 else max(input_dim // (2 ** i), self.hidden_dim)
                out_dim = max(input_dim // (2 ** (i + 1)), self.hidden_dim) if i != (num_layers-1) else self.hidden_dim
                self.linears.append(nn.Linear(in_dim, out_dim, bias=True))
                self.batch_norms.append(nn.BatchNorm1d(out_dim))
        else:
            if input_dim > self.hidden_dim:
                self.linears.append(nn.Linear(input_dim, self.hidden_dim, bias=True))
                self.batch_norms.append(nn.BatchNorm1d(self.hidden_dim))

        self.final_layer = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(self, x):
        if len(x.shape) == 3:
            x = x.reshape(x.size(0), -1)

        for linear, batch_norm in zip(self.linears, self.batch_norms):
            x = linear(x)
            x = nn.ReLU(inplace=True)(x)
            x = batch_norm(x)

        x = self.dropout(x)
        x = self.final_layer(x)
        return x
