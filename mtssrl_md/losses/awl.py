import torch
import torch.nn as nn
import torch.nn.functional as F

class AutomaticWeightedLoss(nn.Module):
    """automatically weighted multi-task loss
    Params：
        num: int，the number of loss
        x: multi-task loss
    Examples：
        loss1=1
        loss2=2
        awl = AutomaticWeightedLoss(2)
        loss_sum = awl(loss1, loss2)
    """
    def __init__(self, num):
        super(AutomaticWeightedLoss, self).__init__()
        params = torch.ones(num, requires_grad=True)
        self.params = torch.nn.Parameter(params)
        self.eps = 1e-8

    def forward(self, *losses):
        losses = torch.stack(losses)           # shape (N,)
        weights = 0.5 / (self.params**2 + self.eps)
        loss_sum = (weights * losses).sum() + torch.log(self.params).sum()

        return loss_sum