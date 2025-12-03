import torch
import torch.nn as nn
from torch.optim import AdamW
import os
import numpy as np
import random
from datetime import datetime

def set_seed(seed):

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def check_output_path(output_path):

    if not os.path.exists(output_path):
        os.makedirs(output_path)
    else:
        i = 1
        while os.path.exists(output_path + f'_v_{i}'):
            i+=1
        output_path = output_path + f'_v_{i}'
        os.makedirs(output_path, exist_ok=True)
    return output_path

def pretrain_output_path(args):

    pretrain_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    pretrain_data_str = "_".join([e for e in args.pretrain_dataset])
    output_path = f'{args.output_path}/{pretrain_data_str}/pretrain/epoch{args.pretrain_epochs}_bs{args.batchsize}_lr{args.learning_rate}-{pretrain_time}'
    
    if args.suffix != '':
        output_path += f'_{args.suffix}'
    output_path = check_output_path(output_path)
    print('Saving outputs in', output_path)
    return output_path




def finetune_output_path(args):
 
    finetune_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    pretrain_data_str = "_".join([data_name[e.split('/')[-1]] for e in args.pretrain_hdf5_path]) if args.load_model else ""
    finetune_data_str = data_name[args.finetune_hdf5_path.split('/')[-1]]
    output_path = f'{args.output_path}/{pretrain_data_str}_to_{finetune_data_str}/finetune/epoch{args.finetune_epochs}_bs{args.target_batchsize}_lr{args.ft_learning_rate}-{finetune_time}'
    
    if args.suffix != '':
        output_path += f'_{args.suffix}'
    output_path = check_output_path(output_path)
    args.data_str = f'{pretrain_data_str}_to_{finetune_data_str}'

    print('Saving outputs in', output_path)
    return output_path

def configure_mtl_optimizer(args, model, channel_mergers, loss_fn):

    params = []
    params += list(model.parameters()) 
    params += list(loss_fn.parameters())
    if args.multi_dataset == True:
        for c in range(len(channel_mergers)):
            params += list(channel_mergers[c].parameters())
    return AdamW(params, lr=args.learning_rate, weight_decay=args.weight_decay)

def load_model_components(args, device, model, channel_mergers=None):

    model_load_result = model.load_state_dict(torch.load(f'{args.pretrained_model_path}/model_{args.load_epoch_num}.pt', map_location=device), strict=True)

    if args.multi_dataset == True:
        for i, merger in enumerate(channel_mergers):
            data_str = data_name[args.pretrain_hdf5_path[i].split('/')[-1]]
            merger_load_result = merger.load_state_dict(torch.load(f'{args.pretrained_model_path}/merger_{data_str}_{args.load_epoch_num}.pt', map_location=device), strict=True)


def load_pretrained_components(args, device, encoder, merger):

    pretrained_state_dict = torch.load(f'{args.pretrained_model_path}/model_{args.load_epoch_num}.pt', map_location=device)
    shared_encoder_state_dict = {k.replace('encoder.', ''): v for k, v in pretrained_state_dict.items() if k.startswith('encoder.')}
    encoder_load_result = encoder.load_state_dict(shared_encoder_state_dict)

    finetune_data_str = data_name[args.finetune_hdf5_path.split('/')[-1]]
    if args.multi_dataset == True:
        merger_load_result = merger.load_state_dict(torch.load(f'{args.pretrained_model_path}/merger_{finetune_data_str}_{args.load_epoch_num}.pt', map_location=device))

    return encoder, merger



