import torch
import torch.nn as nn
import torch.nn.functional as F

from mtssrl_md.losses import SimSiam, Projector_SimSiam



class FBMTaskHead(nn.Module):

    def __init__(self, input_dim, num_bands=6):
        super(FBMTaskHead, self).__init__()
        self.squeeze = nn.Sequential(
            nn.AdaptiveAvgPool1d(output_size=1),   # (B, 128, 1)
            nn.Flatten(),                          # (B, 128, 1) -> (B, 128)
        )
        self.classifier = nn.Linear(input_dim, num_bands)  
    def forward(self, x_embedded):
        if x_embedded.ndim == 3:
            x_embedded = x_embedded.permute(0, 2, 1) # => (B, 128, 41)
            x_embedded = self.squeeze(x_embedded)    # (B, num_bands)
        logits = self.classifier(x_embedded)    # (B, num_bands)
        return logits

class TSTaskHead(nn.Module):

    def __init__(self, embed_dim=5248, hidden_dim=100):
        super(TSTaskHead, self).__init__()
        # Flatten + MLP
        self.seq = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(embed_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, hidden_dim), 
            nn.LayerNorm(hidden_dim)
        )

        self.final_linear = nn.Linear(2 * hidden_dim, 1)

    def forward(self, x1_embedded, x2_embedded, x3_embedded):
        x1_emb = self.seq(x1_embedded)
        x2_emb = self.seq(x2_embedded)
        x3_emb = self.seq(x3_embedded)

        out = self.final_linear(torch.cat((torch.abs(x1_emb - x2_emb),
                                           torch.abs(x2_emb - x3_emb)), dim=-1))
        return out

class AugmentationTaskHead(nn.Module):

    def __init__(self, projector):
        super(AugmentationTaskHead, self).__init__()
        self.projector = projector
    def forward(self, features_aug1, features_aug2):
        out_1 = self.projector(features_aug1)
        out_2 = self.projector(features_aug2)
        return out_1, out_2

class MultiTaskModel(nn.Module):

    def __init__(self, device, encoder, enocder_out_dim, proj_output_dim, enocder_out_flat_dim):
        super(MultiTaskModel, self).__init__()
        self.device = device
        self.encoder = encoder
        self.projector = Projector_SimSiam(input_dim=enocder_out_dim, hid_dim=enocder_out_dim, output_dim=proj_output_dim)

        self.aug_task_head = AugmentationTaskHead(projector=self.projector).to(self.device)
        self.ts_task_head = TSTaskHead(embed_dim=enocder_out_flat_dim).to(self.device)
        self.fstp_task_head = FBMTaskHead(input_dim=enocder_out_dim, num_bands=6).to(self.device)

        self.contrastive_loss = SimSiam(projection_dim=proj_output_dim, hidden_dim_pred=proj_output_dim//2).to(device)
        self.ts_loss_method = nn.SoftMarginLoss(reduction='sum').to(device)
        self.fstp_loss_method = nn.CrossEntropyLoss().to(device)
        self.simsiam_offset = 1.0
        

        # -------------------------
        # 1) Augmentation Contrastive（SimSiam）
        # -------------------------

        aug_emb_1, aug_emb_2 = self.encoder(aug1), self.encoder(aug2)
        aug_out_1, aug_out_2 = self.aug_task_head(aug_emb_1, aug_emb_2)
        aug_cont_loss = self.contrastive_loss(aug_out_1, aug_out_2)
        aug_cont_loss = aug_cont_loss + self.simsiam_offset
        aug_cont_loss = aug_cont_loss.clamp(min=1e-6)

        # -------------------------
        # 2) Temporal Shuffling
        # -------------------------
        origin_x_emb, tprime_emb, anchor2_emb = self.encoder(origin_x), self.encoder(tprime), self.encoder(anchor2)
        ts_out = self.ts_task_head(origin_x_emb, tprime_emb, anchor2_emb)
        ts_out = ts_out.squeeze(dim=1)
        ts_loss = self.ts_loss_method(ts_out, ts_label)
            
        # -------------------------
        # 3) Frequency Band Classification
        # -------------------------
        band_signal_emb = self.encoder(band_signal)
        fstp_out = self.fstp_task_head(band_signal_emb)
        fstp_loss = self.fstp_loss_method(fstp_out, band_label)

        return aug_cont_loss, ts_loss, fstp_loss


######################################################################################################################


class AUG_Task(nn.Module):
    def __init__(self, encoder, projector):
        super(AUG_Task, self).__init__()
        self.encoder = encoder
        self.projector = projector
    def forward(self, aug1, aug2):
        features_aug1 = self.encoder(aug1)
        features_aug2 = self.encoder(aug2)
        out_1 = self.projector(features_aug1)
        out_2 = self.projector(features_aug2)
        return out_1, out_2


class TS_Task(nn.Module):
    def __init__(self, encoder, embed_dim=5248, hidden_dim=100):
        super(TS_Task, self).__init__()
        self.encoder = encoder
        # Flatten + MLP
        self.seq = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(embed_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(2048, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, hidden_dim), 
            nn.LayerNorm(hidden_dim)
        )

        self.final_linear = nn.Linear(2 * hidden_dim, 1)

    def forward(self, x1, x2, x3):
        x1_emb = self.encoder(x1) 
        x2_emb = self.encoder(x2)
        x3_emb = self.encoder(x3)

        x1_emb = self.seq(x1_emb)
        x2_emb = self.seq(x2_emb)
        x3_emb = self.seq(x3_emb)
        out = self.final_linear(torch.cat((torch.abs(x1_emb - x2_emb),
                                           torch.abs(x2_emb - x3_emb)), dim=-1))
        return out


class FBM_Task(nn.Module):
    def __init__(self, encoder, input_dim, num_bands=6):
        super(FBM_Task, self).__init__()
        self.encoder = encoder
        self.squeeze = nn.Sequential(
            nn.AdaptiveAvgPool1d(output_size=1),   # => (B, 128, 1)
            nn.Flatten(),                          # (B, 128, 1) -> (B, 128)
        )
        self.classifier = nn.Linear(input_dim, num_bands)  
    def forward(self, x):
        x_embedded = self.encoder(x)  # => (B, 41, 128)
        if x_embedded.ndim == 3:
            x_embedded = x_embedded.permute(0, 2, 1) # => (B, 128, 41)
            x_embedded = self.squeeze(x_embedded)    # (B, num_bands)
        logits = self.classifier(x_embedded)    # (B, num_bands)
        return logits

