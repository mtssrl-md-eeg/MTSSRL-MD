
import torch
from torch import nn


class MTSSRLMD_Encoder(nn.Module):

    def __init__(self, input_dims, channel_axis=2):
        super(MTSSRLMD_Encoder, self).__init__()
        self.features_s = nn.Sequential(
            nn.Conv1d(input_dims, 64, 50, 6, padding=24),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=8, stride=8, padding=4),
            nn.Dropout(),
            nn.Conv1d(64, 128, 6, padding=3),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, 6, padding=3),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, 6, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )
        self.features_l = nn.Sequential(
            nn.Conv1d(input_dims, 64, 400, 50, padding=200),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2),
            nn.Dropout(),
            nn.Conv1d(64, 128, 8, padding=3),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, 8, padding=3),
            nn.BatchNorm1d(128),
            nn.Conv1d(128, 128, 8, padding=3),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )

        self.multihead_attn = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.layer_norm1 = nn.LayerNorm(128)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(128, 128)  # Linear layer to reduce dimensionality
        self.layer_norm2 = nn.LayerNorm(128)
        self.channel_axis = channel_axis

    def forward(self, x):

        if self.channel_axis == 2:
            x = x.permute(0, 2, 1) # -> (B, C, T)

        x_s = self.features_s(x) # (B, 128, Ls)
        x_l = self.features_l(x) # (B, 128, Ll)

        x = torch.cat((x_s, x_l), 2)
        x = x.permute(0, 2, 1) 

        # Attention mechanism
        attn_output, _ = self.multihead_attn(x, x, x)
        x = self.layer_norm1(x + attn_output)
        
        # Additional layers
        x = self.dropout(x)
        x = self.fc(x)
        x = self.layer_norm2(x)
        
        return x

