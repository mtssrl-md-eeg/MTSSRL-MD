import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


import os
import math
from tqdm import tqdm
import wandb
import numpy as np
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, cohen_kappa_score
import json
from copy import deepcopy

from finetune_test.finetune_scheduler import get_unfreeze_schedule, unfreeze_layer_by_name
from finetune_test.utils import profile_inference

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience.
    From https://github.com/Bjarten/early-stopping-pytorch """
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
            path (str): Path for the checkpoint to be saved to.
                            Default: 'checkpoint.pt'
            trace_func (function): trace print function.
                            Default: print            
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
    def __call__(self, val_loss, model):

        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss


def finetune( 
            baseline, 
            model,
            dataloader,
            val_dataloader,
            epochs,
            optimizer,
            weights,
            device, 
            channel_merger = None,
            test_loader = None, 
            lr_patience = 60,
            finetune_percentage = 100, 
            early_stopping_criterion = None,
            early_patience = 7,
            backup_path = None):

    
    model.to(device)
    if channel_merger is not None:
        channel_merger.to(device)
    
    loss = nn.CrossEntropyLoss(weight=weights)
    scaler = GradScaler()
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=lr_patience, verbose=True)

    early_stopping = None
    if early_stopping_criterion is not None:
        early_stopping = EarlyStopping(patience=early_patience, verbose=True, path = f'{backup_path}/finetuned_model.pt')

    # Initial freezing of the encoder layers
    for param in model.encoder.parameters():
        param.requires_grad = False

    unfreeze_schedule = get_unfreeze_schedule(model, finetune_percentage)

    for epoch in range(epochs):
        
        if epoch in unfreeze_schedule:
            layers_to_unfreeze = unfreeze_schedule[epoch]
            if layers_to_unfreeze == 'all':
                for param in model.encoder.parameters():
                    param.requires_grad = True
            else:
                if isinstance(layers_to_unfreeze, list):
                    for layer_name in layers_to_unfreeze:
                        unfreeze_layer_by_name(model, layer_name)
                else:
                    unfreeze_layer_by_name(model, layers_to_unfreeze)
        
        optimizer_params = sum(p.numel() for param_group in optimizer.param_groups for p in param_group['params'] if p.requires_grad)

        epoch_loss = 0
        batch_num = len(dataloader)
        train_collect_y = []
        train_collect_pred = []
        train_collect_prob = []
        model.train()
        if channel_merger is not None:
            channel_merger.eval() 
        
        train_pbar = tqdm(dataloader, desc=f"Train epoch={epoch}", position=0, leave=True)

        for i, data in enumerate(train_pbar):
            x = data[0].to(device).float()
            y = data[1].to(device)
            optimizer.zero_grad()

            if channel_merger is not None:
                positions = data[2].to(device)
                x, _, _ = channel_merger(x, positions)
            
            x = x.permute(0, 2, 1)

            
            with autocast():
                out = model.forward(x)
                loss_ = loss(out, y)
            scaler.scale(loss_).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss_.item()
            train_collect_y.append(y.detach().cpu().numpy())
            train_collect_pred.append(out.argmax(dim=1).detach().cpu().numpy())
            train_collect_prob.append(torch.softmax(out, dim=1).detach().cpu().numpy())

            train_pbar.set_postfix({"loss": f"{loss_.item():.4f}"})


        train_loss = epoch_loss/batch_num
        train_collect_y = np.concatenate(train_collect_y)
        train_collect_pred = np.concatenate(train_collect_pred)
        train_collect_prob = np.concatenate(train_collect_prob)


        train_acc = balanced_accuracy_score(train_collect_y, train_collect_pred)
        train_prec, train_rec, train_f, _ = precision_recall_fscore_support(train_collect_y, train_collect_pred, zero_division=0)
        train_kappa = cohen_kappa_score(train_collect_y, train_collect_pred)
        try:
            train_auroc = roc_auc_score(train_collect_y, train_collect_prob, multi_class='ovr')
        except ValueError:
            train_auroc = np.nan  # 當某些 class 沒出現時，roc_auc_score 會報錯

        val_loss = 0
        val_batch_num = len(val_dataloader)
        val_collect_y = []
        val_collect_pred = []
        val_collect_prob = []

        model.eval()
        if channel_merger != None:
            channel_merger.eval()

        val_pbar = tqdm(val_dataloader, desc=f"Val epoch={epoch}", position=0, leave=True)

        
        with torch.no_grad():
            for i, data in enumerate(val_pbar):
                x = data[0].to(device).float()
                y = data[1].to(device)
                
                if channel_merger is not None:
                    positions = data[2].to(device)
                    x, _, _ = channel_merger(x, positions)
                    del positions

                x = x.permute(0, 2, 1)
                out = model.forward(x)
                loss_ = loss(out, y)
                val_loss += loss_.item()
                val_pbar.set_postfix({"val_loss": f"{loss_.item():.4f}"})
                val_collect_y.append(y.detach().cpu().numpy())
                val_collect_pred.append(out.argmax(dim=1).detach().cpu().numpy())
                val_collect_prob.append(torch.softmax(out, dim=1).detach().cpu().numpy())

        val_total_loss = val_loss/val_batch_num
        scheduler.step(val_total_loss)  # 根據驗證損失調整學習率

        val_collect_y = np.concatenate(val_collect_y)
        val_collect_pred = np.concatenate(val_collect_pred)
        val_collect_prob = np.concatenate(val_collect_prob)

        val_acc = balanced_accuracy_score(val_collect_y, val_collect_pred)
        val_prec, val_rec, val_f, _ = precision_recall_fscore_support(val_collect_y, val_collect_pred, zero_division=0)
        val_kappa = cohen_kappa_score(val_collect_y, val_collect_pred)
        try:
            val_auroc = roc_auc_score(val_collect_y, val_collect_prob, multi_class='ovr')
        except ValueError:
            val_auroc = np.nan

        current_lr = optimizer.param_groups[0]['lr']  # 獲取當前學習率
        wandb.log({ 'train_class_loss': train_loss, 
                    'val_class_loss': val_total_loss,
                    'train_accuracy': train_acc, 
                    'train_precision': np.mean(train_prec), 
                    'train_recall': np.mean(train_rec), 
                    'train_f1': np.mean(train_f),
                    'train_kappa': train_kappa,
                    'train_auroc': train_auroc,
                    'val_accuracy': val_acc, 
                    'val_precision': np.mean(val_prec), 
                    'val_recall': np.mean(val_rec), 
                    'val_f1': np.mean(val_f),
                    'val_kappa': val_kappa,
                    'val_auroc': val_auroc,
                    'learning_rate': current_lr,
                    'optimizer_params': optimizer_params
                })

        if early_stopping_criterion is not None:
            if early_stopping_criterion == 'loss':
                early_stopping(val_total_loss, model)
            elif early_stopping_criterion == 'acc':
                early_stopping(-val_acc, model)
            if early_stopping.early_stop:
                print("Early stopping")
                break

    ckpt = os.path.join(backup_path, 'finetuned_model.pt')
    model.load_state_dict(torch.load(ckpt, map_location=device), strict=False)
    test_acc, test_prec, test_rec, test_f, test_auroc, test_kappa, test_probs, test_labels, test_preds = evaluate_classifier(model, channel_merger, test_loader, device)

    wandb.summary.update({
        'test/accuracy': test_acc,
        'test/precision_macro': float(np.mean(test_prec)),
        'test/recall_macro': float(np.mean(test_rec)),
        'test/f1_macro': float(np.mean(test_f)),
        'test/auroc_ovr': test_auroc,
        'test/kappa': test_kappa,
    })
    for i, v in enumerate(test_f):
        wandb.summary[f"test/F1_class_{i}"] = v

    np.savez_compressed(os.path.join(backup_path, f'final_test_outputs.npz'),
                        probs=test_probs, labels=test_labels, preds=test_preds)


    if baseline == 'MTSSRL-MD':
        xb, _, pos, *_ = next(iter(test_loader))
        xb, pos = xb.to(device).float(), pos.to(device).float()
        metrics = profile_inference(model, xb, pos, channel_merger=channel_merger, warmup=30, reps=100, use_amp=True, need_classify_flag=False) 
  
    wandb.summary.update(metrics)
    print('[Inference-profile]', metrics)

    return (
        test_acc,
        float(np.mean(test_f)),
        test_auroc,
        test_kappa,
        test_f
    )



def evaluate_classifier(model,
                        channel_merger,
                        test_loader,
                        device):
    model.eval()
    if channel_merger is not None:
        channel_merger.eval()
    collect_y = []
    collect_pred = []
    collect_prob = []
    test_batch_num = len(test_loader)
    
    test_pbar = tqdm(test_loader, desc=f"Testing", position=0, leave=True)
    
    with torch.no_grad():
        for i, data in enumerate(test_pbar):
            x = data[0].to(device).float()
            y = data[1].to(device)
                            
            if channel_merger is not None:
                positions = data[2].to(device)
                x, _, _ = channel_merger(x, positions)

            x = x.permute(0, 2, 1)
            out = model.forward(x)
            collect_y.append(y.detach().cpu().numpy())
            collect_pred.append(out.argmax(dim=1).detach().cpu().numpy())
            collect_prob.append(torch.softmax(out, dim=1).detach().cpu().numpy())
    collect_y = np.concatenate(collect_y)
    collect_pred = np.concatenate(collect_pred)
    collect_prob = np.concatenate(collect_prob)

    acc = balanced_accuracy_score(collect_y, collect_pred)
    prec, rec, f, _ = precision_recall_fscore_support(collect_y, collect_pred, zero_division=0)
    kappa = cohen_kappa_score(collect_y, collect_pred)
    try:
        auroc = roc_auc_score(collect_y, collect_prob, multi_class='ovr')
    except ValueError:
        auroc = np.nan

    return acc, prec, rec, f, auroc, kappa, collect_prob, collect_y, collect_pred


