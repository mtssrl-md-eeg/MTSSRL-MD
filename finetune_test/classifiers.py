import torch
from torch import nn
import torch.nn.functional as F
import math



class MTSSRLMD_classifier(nn.Module):
    """
    MTSSRLMD_classifier
    ==================
    用途
    ----
    將上游 Encoder 產生的時序嵌入 (B, L, D) 先經注意力池化匯整成 (B, D)，
    再以自適應寬度的 MLP 完成最終分類。

    參數
    ----
    encoder : nn.Module
        任何回傳 (B, L, D) 的編碼器，例如 MTSSRLMD_Encoder。
    input_channels : int
        編碼器輸出維度 D（注意：是 attention 前每個時間步的維度）。
    num_classes : int
        分類類別數。

    輸入
    ----
    x : torch.Tensor
        形狀通常為 (B, T, C) 或 (B, C, T)，依 encoder 規格而定。

    輸出
    ----
    torch.Tensor
        形狀 (B, num_classes) 的未正規化分類 logits。
    """
    def __init__(self, encoder, input_channels, num_classes):
        super(MTSSRLMD_classifier, self).__init__()
        self.encoder = encoder
        self.input_channels = input_channels
        self.classifier = nn.Sequential(
            AttentionPooling(input_dim=input_channels),
            AdaptiveMLP(input_dim=input_channels, hidden_dim=64, output_dim=num_classes)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x

class AttentionPooling(nn.Module):
    """
    AttentionPooling
    ================
    用途
    ----
    對序列特徵 (B, L, D) 做單向量注意力加權平均，學習一組長度為 D 的參數向量，
    與每個時間步 (D 維) 做點積取得權重，再對時間維做 softmax。

    參數
    ----
    input_dim : int
        D，單一時間步的特徵維度。

    輸入
    ----
    x : torch.Tensor
        形狀 (B, L, D) 的時序嵌入。

    輸出
    ----
    torch.Tensor
        形狀 (B, D) 的聚合特徵。
    """
    def __init__(self, input_dim):
        super(AttentionPooling, self).__init__()
        self.attention_weights = nn.Parameter(torch.randn(input_dim))

    def forward(self, x):
        # x: (batch_size, seq_len, input_dim)
        # x: (B, L, D)
        # 與每個時間步做點積 => (B, L)
        weights = torch.matmul(x, self.attention_weights)  # (batch_size, seq_len)
        weights = torch.softmax(weights, dim=1)  #  對時間維 softmax (batch_size, seq_len)
        # 加權平均： [B,1,L] @ [B,L,D] -> [B,1,D] -> squeeze -> [B,D]
        out = torch.matmul(weights.unsqueeze(1), x)  # (batch_size, 1, input_dim)
        return out.squeeze(1)  # (batch_size, input_dim)

class AdaptiveMLP(nn.Module):
    """
    AdaptiveMLP
    =====================
    用途
    ----
    依據 input_dim 與 hidden_dim 自動推導中間層層數與寬度（以 2 的次方遞減至 hidden_dim），
    每層為 Linear -> ReLU -> BatchNorm。最後接 Linear 輸出 logits。

    參數
    ----
    input_dim : int, default=128
        輸入維度 D（通常等於 encoder 輸出維度）。
    hidden_dim : int, default=64
        隱藏層最終寬度（自動遞減的下限）。
    output_dim : int, default=5
        分類類別數。

    輸入
    ----
    x : torch.Tensor
        若形狀為 (B, L, D) 會先展平成 (B, L*D)；若為 (B, D) 則直接接線性層。

    輸出
    ----
    torch.Tensor
        形狀 (B, output_dim) 的 logits。
    """
    def __init__(self, input_dim=128, hidden_dim=64, output_dim=5):
        super(AdaptiveMLP, self).__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.linears = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        self.dropout = nn.Dropout(0.5)
        
        # **提前初始化 linears 和 batch_norms**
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

        # 最終輸出至類別數
        self.final_layer = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(self, x):
        # Flatten input if needed
        if len(x.shape) == 3:
            x = x.reshape(x.size(0), -1)

        # 逐層：Linear -> ReLU -> BN
        for linear, batch_norm in zip(self.linears, self.batch_norms):
            x = linear(x)
            x = nn.ReLU(inplace=True)(x)
            x = batch_norm(x)

        x = self.dropout(x)
        x = self.final_layer(x)
        return x
