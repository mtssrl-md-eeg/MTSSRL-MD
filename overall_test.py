from finetune_test.dataset import load_pretrain_channel, load_finetune_datasets, get_finetune_dataloaders
from finetune_test.trainer import finetune
from finetune_test.utils import set_seed, finetune_output_path, build_model, class_names

import torch
from torch.optim import AdamW
import torch.multiprocessing as mp

import argparse
import os
import wandb
import shutil
import logging
import numpy as np
from datetime import datetime

def finetune_stage(args, device, finetune_loader, finetune_val_loader, test_loader, pre_channels, channels, time_length, num_classes): 
    
    output_path = finetune_output_path(args)

    project_name = 'Finetune'
    wandb_name = output_path.split('/')[-1]
    wandb.init(project=project_name, group=f'{args.baseline}', name=f"{wandb_name}", config=args)

    train_samples, val_samples = len(finetune_loader.sampler), len(finetune_val_loader.sampler)
    wandb.config.update({
        'Finetune samples': train_samples,
        'Finetune validation samples': val_samples,
        'Test samples': len(test_loader.dataset)
    })

    ft_output_path = os.path.join(output_path, f'{train_samples}_samples')
    os.makedirs(ft_output_path, exist_ok=True)

    model, merger = build_model(args, device, pre_channels, channels, num_classes)

    if args.optimize_encoder:        
        optimizer = AdamW(model.parameters(), lr=args.ft_learning_rate, weight_decay=args.weight_decay)
    else:
        optimizer = AdamW(model.classifier.parameters(), lr=args.ft_learning_rate, weight_decay=args.weight_decay)

    weights = None

    test_acc, test_f1, test_auroc, test_kappa, test_per_class_f1 = finetune(
        args.baseline,
        model,
        finetune_loader,
        finetune_val_loader,
        args.finetune_epochs,
        optimizer,
        weights,
        device,
        channel_merger=merger,
        test_loader=test_loader,
        lr_patience=args.ft_lr_patience,
        finetune_percentage=args.finetune_percentage, 
        early_stopping_criterion=args.early_stopping_criterion,
        early_patience=args.early_patience,
        backup_path=ft_output_path,
    )

    test_per_class_dict = {}
    for i, v in enumerate(test_per_class_f1):
        name = class_names[i] if i < len(class_names) else f'class_{i}'
        test_per_class_dict[f"best_test_F1_{name}"] = float(v)

    wandb.log({
        "test_acc":   float(test_acc),
        "test_f1":    float(test_f1),
        "test_auroc": float(test_auroc) if not np.isnan(test_auroc) else float('nan'),
        "test_kappa": float(test_kappa),
        **test_per_class_dict,
    })

    wandb.finish()
    print("finetune Complete >>>>>")

    return test_acc, test_f1, test_auroc, test_kappa, test_per_class_f1

def stability_test(args, device,
                   finetune_train_dset, finetune_val_dset, test_dset,
                   pre_channels, channels, time_length, num_classes):

    base = args.seed
    seeds = [base + i*31 for i in range(5)]
    results = []

    for s in seeds:
        print(f"\n=== stability run with seed={s} ===")
        set_seed(s)
        args.seed = s 

        args.suffix = f"{args.suffix}_seed{s}"

        finetune_loader, finetune_val_loader, test_loader = \
            get_finetune_dataloaders(
                finetune_train_dset, finetune_val_dset, test_dset,
                batchsize=args.target_batchsize,
                num_workers=args.num_workers,
                seed=s
            )

        acc, f1_overall, auroc, kappa, f_per_class = finetune_stage(
            args, device,
            finetune_loader, finetune_val_loader, test_loader,
            pre_channels, channels, time_length, num_classes
        )
        results.append((s, acc, f1_overall, auroc, kappa, f_per_class))

    seed_list, acc_list, f1_list, auroc_list, kappa_list, per_class_list = zip(*results)

    mean_acc,  std_acc  = float(np.mean(acc_list)),  float(np.std(acc_list))
    mean_f1,   std_f1   = float(np.mean(f1_list)),   float(np.std(f1_list))
    mean_auroc, std_auroc = float(np.nanmean(auroc_list)), float(np.nanstd(auroc_list))
    mean_kappa, std_kappa = float(np.mean(kappa_list)),    float(np.std(kappa_list))

    per_class_arr = np.stack(per_class_list, axis=0)  # shape (n_seeds, n_classes)
    per_class_mean = per_class_arr.mean(axis=0)
    per_class_std  = per_class_arr.std(axis=0)

    args.output_path = finetune_output_path(args)
    project_name = 'Overall_Stability_Test'
    wandb_name = args.output_path.split('/')[-1]
    summary_run = wandb.init(project=project_name, group=f'{args.baseline}_stability_test', name=f"{wandb_name}", config=args)


    per_class_mean_dict = {f'mean_F1_{name}': float(per_class_mean[i])  for i,name in enumerate(class_names)}
    per_class_std_dict  = {f'std_F1_{name}':  float(per_class_std[i])  for i,name in enumerate(class_names)}

    summary_dict = {
        "mean_test_acc":   mean_acc,   "std_test_acc":   std_acc,
        "mean_test_f1":    mean_f1,    "std_test_f1":    std_f1,
        "mean_test_auroc": mean_auroc, "std_test_auroc": std_auroc,
        "mean_test_kappa": mean_kappa, "std_test_kappa": std_kappa,
        **per_class_mean_dict,
        **per_class_std_dict,
    }

    summary_run.config.update({
        "stability_seeds":  seed_list,
        "stability_acc":    acc_list,
        "stability_f1":     f1_list,
        "stability_auroc":  auroc_list,
        "stability_kappa":  kappa_list,
        **summary_dict,
    })

    summary_run.summary.update(summary_dict)
    summary_run.log(summary_dict)
    summary_run.finish()


def main(args):
 
    print(f"\nargs : {args}\n")
    set_seed(args.seed)

    print("Process Data >>>>>")

    pre_channels = load_pretrain_channel(**vars(args)) if args.baseline == 'SSL' else None
    finetune_train_dset, finetune_val_dset, test_dset, (channels, time_length, num_classes) = load_finetune_datasets(**vars(args))

    print("(pre_channels, channels, time_length, num_classes):", pre_channels, channels, time_length, num_classes)
    print("Process Data Complete >>>>>")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.stability_test:
        stability_test(
            args, device,
            finetune_train_dset, finetune_val_dset, test_dset,
            pre_channels, channels, time_length, num_classes
        )
    else:
        finetune_loader, finetune_val_loader, test_loader = get_finetune_dataloaders(
            finetune_train_dset, finetune_val_dset, test_dset,
            batchsize=args.target_batchsize,
            num_workers=args.num_workers,
            seed=args.seed
        )
        finetune_stage(
            args, device,
            finetune_loader, finetune_val_loader, test_loader,
            pre_channels, channels, time_length, num_classes
        )

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    # training arguments
    parser.add_argument('--load_model', type = eval, default = False)
    parser.add_argument('--optimize_encoder', type = eval, default = True)
    parser.add_argument('--stability_test', type = eval, default = False)
    parser.add_argument('--pretrained_model_path', type = str, default = None)
    parser.add_argument('--load_epoch_num', type = int, default = 1)
    parser.add_argument('--finetune_model_path', type = str, default = None)
    parser.add_argument('--suffix', type = str, default = '')
    parser.add_argument('--output_path', type = str, default = '')
    parser.add_argument('--seed', type = int, default = 42)
    parser.add_argument('--transfer', type = eval, default = False)

    # data arguments
    parser.add_argument('--hdf5_data_path', type=str, required=True)      
    parser.add_argument('--pretrain_dataset', type=str, nargs='+', required=True)  
    parser.add_argument('--multi_dataset', type=eval, default=True)   
    parser.add_argument('--finetune_dataset', type=str, default='None')           

    # model arguments
    parser.add_argument('--baseline', type = str, required=True)
    parser.add_argument('--cm_channels', type = int, default = 16)
    parser.add_argument('--cm_dropout', type = float, default = 0.0)
    parser.add_argument('--pos_dim', type = int, default = 72)
    parser.add_argument('--pt_lr_patience', type = int, default = 10)
    parser.add_argument('--ft_lr_patience', type = int, default = 60)
    parser.add_argument('--early_stopping_criterion', type = str, default = 'loss')
    parser.add_argument('--early_patience', type = int, default = 15)
    parser.add_argument('--ssl_task', type = str, default = '')


    # ST-Combined 相關參數
    parser.add_argument('--st_combined', type = eval, default = False)
    parser.add_argument('--stc_ckpt_aug', type=str, default=None)
    parser.add_argument('--stc_ckpt_ts',  type=str, default=None)
    parser.add_argument('--stc_ckpt_fbm',type=str, default=None)


    # optimizer arguments
    parser.add_argument('--ft_learning_rate', type = float, default = 1e-4)
    parser.add_argument('--weight_decay', type = float, default = 1e-4)
    parser.add_argument('--finetune_epochs', type = int, default = 100)
    parser.add_argument('--finetune_percentage', type = int, default = 100)
    parser.add_argument('--target_batchsize', type = int, default = 64)
    parser.add_argument('--num_workers', type = int, default = 4)
    args = parser.parse_args()
    main(args)

    # python overall_test.py --baseline 'MTSSRL-MD' --stability_test True \
    # --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
    # --finetune_dataset sleepedf_100Hz_new \
    # --load_model True --load_epoch_num 399 --pretrained_model_path "" \
    # --finetune_epochs 400 --target_batchsize 64 --ft_learning_rate 0.001 \
    # --weight_decay 0.0001 --early_patience 100 --finetune_percentage 10
    