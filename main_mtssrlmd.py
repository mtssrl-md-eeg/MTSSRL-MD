
from mtssrl_md.utils import (
    load_pretrain_datasets, get_pretrain_dataloaders, set_seed, pretrain_output_path,
    configure_mtl_optimizer, load_model_components
)
from mtssrl_md.models import MTSSRLMD_Encoder, ChannelMerger, ChannelDropout, MultiTaskModel, AUG_Task, TS_Task, FBM_Task
from mtssrl_md.losses import AutomaticWeightedLoss, SimSiam, Projector_SimSiam
from mtssrl_md.experiment import pretrain_multi_task, pretrain_single_task

import torch
import torch.nn as nn
from torch.optim import AdamW
import argparse
import os
import numpy as np
import wandb

def pretrain_stage(args, device, pretrain_loader, pretrain_val_loader, channel_num):
    """
    Main workflow of the Pretraining phase.

    Purpose
    -------
    Build the Encoder + Projector + Multi-task architecture, combined with
    ChannelMerger / ChannelDropout modules, and perform self-supervised
    multi-dataset pretraining using AutomaticWeightedLoss (AWL).

    Parameters
    ----------
    args : argparse.Namespace
        A collection of command-line arguments, including:
        - pretrain_dataset (List[str]): a list of HDF5 paths for pretraining datasets (multi-dataset).
        - cm_channels, pos_dim, cm_dropout, pt_lr_patience, pretrain_epochs, output_path, etc.
        - load_model / pretrained_model_path: optional, used to load existing weights.
    device : torch.device
        Execution device (cuda or cpu).
    pretrain_loader : torch.utils.data.DataLoader
        Dataloader for the pretraining training split (mixed batches from multiple datasets).
    pretrain_val_loader : torch.utils.data.DataLoader
        Dataloader for the pretraining validation split.

    Workflow
    --------
    1) Generate the output directory (pretrain_output_path) based on `args`.
    2) Instantiate the Encoder (input dimension determined by `cm_channels`),
    the SimSiam-style Projector, and the MultiTaskModel (which encapsulates
    multi-task forward passes and loss outputs).
    3) Create a ChannelMerger for each pretraining dataset; if specified, also
    construct the ChannelDropout module.
    4) Construct AutomaticWeightedLoss (AWL) and prepare the optimizer via
    `configure_mtl_optimizer`.
    5) If `args.load_model` is True, load previously saved weights for the
    encoder, mergers, and AWL parameters using `load_model_components`.
    6) Call `pretrain(...)`: perform dataset-wise merging/alignment, forward
    propagation, compute losses for the three self-supervised tasks, and update
    the model using AWL-based dynamic weighting.

    Returns
    -------
    None
        Training outputs and checkpoints are saved internally according to
        `pretrain(...)` and `args.output_path`.
    """

    args.output_path = pretrain_output_path(args)
    project_name = 'MTSSRLMD_Pretrain'
    wandb_name = args.output_path.split('/')[-1]
    wandb.init(project=project_name, group=f'{args.task}', name=f"{wandb_name}", config=args)

    enocder_out_dim = 128
    enocder_out_flat_dim = 5248 #5248=41*128
    hid_dim = 128
    proj_output_dim = 64

    # Create Encoder / ChannelMerger / ChannelDropout
    input_dims = args.cm_channels if args.multi_dataset else channel_num
    encoder = MTSSRLMD_Encoder(input_dims=input_dims, channel_axis=1) # 輸入: (B, C, T) [100, 128, 41]；channel_axis=1
    channel_mergers, channel_dropout = None, None
    if args.multi_dataset == True:
        channel_mergers = [ChannelMerger(chout=args.cm_channels, pos_dim=args.pos_dim, dropout=args.cm_dropout) for e in args.pretrain_dataset]
        channel_dropout = ChannelDropout(dropout=args.cm_dropout, rescale=True) if args.cm_dropout!=0.0 else None

    model, loss_fn = None, None
    if args.task == 'MULTI':
        model = MultiTaskModel(device, encoder=encoder,
                            enocder_out_dim=enocder_out_dim,
                            proj_output_dim=proj_output_dim,
                            enocder_out_flat_dim=enocder_out_flat_dim).to(device)
        if args.loss_mode == 'uncertainty':
            loss_num = 3
            loss_fn = AutomaticWeightedLoss(num=loss_num).to(device)
        elif args.loss_mode == 'equal':
            loss_fn = nn.Identity() 
        else:
            raise ValueError('Error Loss Model!')
    elif args.task == 'AUG':
        projector = Projector_SimSiam(input_dim=enocder_out_dim, hid_dim=hid_dim, output_dim=proj_output_dim)
        model = AUG_Task(encoder=encoder, projector=projector).to(device)
        loss_fn = SimSiam(projection_dim=proj_output_dim, hidden_dim_pred=proj_output_dim//2).to(device)
    elif args.task == 'TS':
        model = TS_Task(embed_dim=enocder_out_flat_dim, encoder=encoder).to(device)
        loss_fn = torch.nn.SoftMarginLoss(reduction='sum').to(device)
    elif args.task == 'FBM':
        model = FBM_Task(encoder=encoder, input_dim=enocder_out_dim, num_bands=6).to(device)
        loss_fn = nn.CrossEntropyLoss().to(device)
    else:
        raise ValueError('Error Task!')

    if args.load_model:
        load_model_components(args, device, model, channel_mergers)

    optimizer = configure_mtl_optimizer(args, model, channel_mergers, loss_fn)

    print("Pretrain Start >>>>>")
    if args.task == 'MULTI':
        pretrain_multi_task(model,
                args.pretrain_dataset,
                pretrain_loader,
                pretrain_val_loader,
                args.pretrain_epochs,
                optimizer,
                device,
                loss_mode = args.loss_mode,
                loss_fn = loss_fn,
                multi_dataset = args.multi_dataset,
                channel_mergers = channel_mergers,
                channel_dropout = channel_dropout, 
                lr_patience = args.pt_lr_patience,
                backup_path = args.output_path)
    else:
        pretrain_single_task(model,
                args.pretrain_dataset,
                pretrain_loader,
                pretrain_val_loader,
                args.pretrain_epochs,
                optimizer,
                device,
                task = args.task, 
                loss_fn = loss_fn,
                channel_mergers = channel_mergers,
                channel_dropout = channel_dropout, 
                lr_patience = args.pt_lr_patience,
                backup_path = args.output_path)

    wandb.finish()
    print("Pretrain Complete >>>>>")
  

def main(args):
    """
    Execution entry point: handles random seed initialization, dataset loading,
    path validation, and invocation of overall().

    Workflow
    --------
    1) Print `args` and set all random seeds.
    2) Load datasets via:
        load_pretrain_datasets(**vars(args))
    3) If `--load_model` is specified and `--pretrained_model_path` is provided,
    verify that the checkpoint path exists.
    4) Run the pretraining process.
    """

    print(f"\nargs : {args}\n")
    set_seed(args.seed)

    print("Process Data >>>>>")
    pretrain_dset, pretrain_val_dset, channel_num = load_pretrain_datasets(**vars(args))
    print("Process Data Complete >>>>>")

    if args.load_model and args.pretrained_model_path is not None:
        # check if pretrained model path exists and throw an error if it doesn't
        if not os.path.exists(args.pretrained_model_path):
            raise ValueError(f'Pretrained model path {args.pretrained_model_path} does not exist.')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 預訓練
    pretrain_loader, pretrain_val_loader = get_pretrain_dataloaders(pretrain_dset, pretrain_val_dset, batchsize=(args.batchsize), num_workers=args.num_workers)
    pretrain_stage(args, device, pretrain_loader, pretrain_val_loader, channel_num)

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # ==========================
    # Training / I/O arguments
    # ==========================
    parser.add_argument('--load_model', type=eval, default=False)         # Whether to load pretrained weights (encoder / merger / AWL)
    parser.add_argument('--pretrained_model_path', type=str, default=None)# Root directory of the pretrained model (for loading)
    parser.add_argument('--load_epoch_num', type=int, default=1)          # Epoch number to load (if supported by the loading function)
    parser.add_argument('--suffix', type=str, default='')                 # Suffix appended to the output directory
    parser.add_argument('--output_path', type=str, default='')            # Root directory for outputs
    parser.add_argument('--seed', type=int, default=42)                   # Random seed

    # ==========================
    # Data arguments
    # ==========================
    parser.add_argument('--hdf5_data_path', type=str, required=True)               # Path to multi-dataset HDF5 files (for pretraining)
    parser.add_argument('--pretrain_dataset', type=str, nargs='+', required=True)  # Names of datasets used for pretraining
    parser.add_argument('--multi_dataset', type=eval, default=True)                # Whether to enable multi-dataset mode

    # ==========================
    # Model arguments 
    # ==========================
    parser.add_argument('--task', type=str, default='MULTI')            # Pretraining task type (MULTI / AUG / TS / FBM)
    parser.add_argument('--loss_mode', type=str, default='uncertainty') # Loss weighting strategy (uncertainty / equal)
    parser.add_argument('--cm_channels', type=int, default=16)          # Output channels of ChannelMerger (aligned channel dimension C*)
    parser.add_argument('--cm_dropout', type=float, default=0.03)       # Dropout probability for ChannelDropout (used during pretraining)
    parser.add_argument('--pos_dim', type=int, default=72)              # Fourier / positional embedding dimension (for Merger)
    parser.add_argument('--pt_lr_patience', type=int, default=10)       # LR plateau patience for pretraining

    # ==========================
    # Optimizer / training loops
    # ==========================
    parser.add_argument('--learning_rate', type=float, default=1e-4)    # Learning rate for multi-task pretraining
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--pretrain_epochs', type=int, default=400)
    parser.add_argument('--batchsize', type=int, default=64)
    parser.add_argument('--num_workers', type=int, default=4)

    args = parser.parse_args()
    main(args)

    # (MULTI-TASK-Uncertainty)
    # python main_mtssrlmd.py --task 'MULTI' --loss_mode 'uncertainty' \
    #   --hdf5_data_path "" \
    #   --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4

    # python main_mtssrlmd.py --task 'MULTI' --loss_mode 'uncertainty' \
    #   --hdf5_data_path "" \
    #   --multi_dataset False \
    #   --pretrain_dataset sleepedf_100Hz_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4
    
    # python main_mtssrlmd.py --task 'MULTI' --loss_mode 'uncertainty' \
    #   --hdf5_data_path "" \
    #   --multi_dataset False \
    #   --pretrain_dataset isruc_s1_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4

    # python main_mtssrlmd.py --task 'MULTI' --loss_mode 'uncertainty' \
    #   --hdf5_data_path "" \
    #   --multi_dataset False \
    #   --pretrain_dataset anphy_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4
    
    # (MULTI-TASK-Equal Weighted)
    # python main_mtssrlmd.py --task 'MULTI' --loss_mode 'equal' \
    #   --hdf5_data_path "" \
    #   --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4

    # (AUG-TASK)
    # python main_mtssrlmd.py --task 'AUG' \
    #   --hdf5_data_path "" \
    #   --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4
    
    # (TS-TASK)
    # python main_mtssrlmd.py --task 'TS' \
    #   --hdf5_data_path "" \
    #   --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4
    
    # (FBM-TASK)
    # python main_mtssrlmd.py --task 'FBM' \
    #   --hdf5_data_path "" \
    #   --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
    #   --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4