# Copyright (C) 2023. All rights reserved.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import torch
from torch import nn
import torch.nn.functional as F 
import torchvision.transforms as T


__all__ = ['SimSiam']


class SimSiam(nn.Module):
    """ 
    SimSiam: Exploring Simple Siamese Representation Learning
    Link: https://arxiv.org/abs/2011.10566
    Implementation: https://github.com/facebookresearch/simsiam
    """
    def __init__(self, projection_dim=2048, hidden_dim_pred=512):
        super().__init__()
        self.predictor = Predictor_SimSiam(in_dim=projection_dim, hid_dim=hidden_dim_pred, output_dim=projection_dim)

    def forward(self, z1, z2):
        p1, p2 = self.predictor(z1), self.predictor(z2)
        loss = negative_cosine_similarity(p1, z2) / 2 + negative_cosine_similarity(p2, z1) / 2
        return loss

    def predictor_parameters(self):
        return self.predictor.parameters() if self.predictor else []


def negative_cosine_similarity(p, z):
    """ Negative Cosine Similarity """
    z = z.detach()
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return -(p*z).sum(dim=1).mean()
    

class Projector_SimSiam(nn.Module):
    """ Projection Head for SimSiam """
    def __init__(self, input_dim, hid_dim=2048, output_dim=2048):
        super().__init__()

        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Linear(hid_dim, output_dim),
            nn.BatchNorm1d(output_dim)
        )

    def forward(self, x):
        if x.ndim == 3:
            batch_size, seq_length, feature_dim = x.size()
            x = x.reshape(-1, feature_dim)  # [batch_size * time_length, feature_dim]

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x
    
    
    
class Predictor_SimSiam(nn.Module):
    """ Predictor for SimSiam """
    def __init__(self, in_dim=2048, hid_dim=512, output_dim=2048):
        super().__init__()
        
        self.layer1 = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Linear(hid_dim, output_dim)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        return x 
    

class Projector_SimSiam(nn.Module):
    """ Projection Head for SimSiam """
    def __init__(self, input_dim, hid_dim=2048, output_dim=2048):
        super().__init__()

        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.BatchNorm1d(hid_dim),
            nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Linear(hid_dim, output_dim),
            nn.BatchNorm1d(output_dim)
        )

    def forward(self, x):
        if x.ndim == 3:
            batch_size, seq_length, feature_dim = x.size()
            reshape_x = x.reshape(-1, feature_dim)  # [batch_size * time_length, feature_dim]
        else:
            reshape_x = x
        reshape_x = self.layer1(reshape_x)
        reshape_x = self.layer2(reshape_x)
        reshape_x = self.layer3(reshape_x)

        return reshape_x
    
if __name__ == '__main__':
    import torchvision
    backbone = torchvision.models.resnet50(pretrained=False)
    feature_size = backbone.fc.in_features
    backbone.fc = torch.nn.Identity()
    
    model = SimSiam(backbone, feature_size)
    
    x = torch.rand(4, 3, 224, 224)
    with torch.no_grad():
        loss = model.forward(x)
        print(f'loss = {loss}')
