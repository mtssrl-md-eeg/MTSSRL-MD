import torch
import torch.nn as nn
from torch.optim import AdamW
import os
import numpy as np
import random
from datetime import datetime
from typing import Optional

from mtssrl_md.models import MTSSRLMD_Encoder, ChannelMerger
from finetune_test.classifiers import MTSSRLMD_classifier


class_names = ['W','N1','N2','N3','REM']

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


def finetune_output_path(args):

    finetune_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    pretrain_data_str = "_".join([e for e in args.pretrain_dataset]) if args.load_model else ""
    finetune_data_str = args.finetune_dataset
    output_path = f'{args.output_path}/{pretrain_data_str}_to_{finetune_data_str}/finetune/{args.baseline}/epoch{args.finetune_epochs}_bs{args.target_batchsize}_lr{args.ft_learning_rate}-{finetune_time}'
    
    if args.suffix != '':
        output_path += f'_{args.suffix}'
    output_path = check_output_path(output_path)
    args.data_str = f'{pretrain_data_str}_to_{finetune_data_str}'

    print('Saving outputs in', output_path)
    return output_path



def build_model(args, device, pre_channels, channels, num_classes):
    if args.transfer:
        return build_model_transfer(args, device, pre_channels, channels, num_classes)
    else:
        return build_model_finetune(args, device, channels, num_classes)

def build_model_finetune(args, device, channels, num_classes):
    encoder, model = None, None
    channels = args.cm_channels if (args.baseline == 'MTSSRL-MD' and args.multi_dataset == True) else channels
    merger = ChannelMerger(chout=args.cm_channels, pos_dim=args.pos_dim, dropout=0.0) if (args.baseline == 'MTSSRL-MD' and args.multi_dataset == True) else None

    classifier_in_dim = None
    if args.baseline == 'MTSSRL-MD':
        encoder = MTSSRLMD_Encoder(input_dims=channels, channel_axis=2) 
        classifier_in_dim = 128
        model = MTSSRLMD_classifier(encoder = encoder, input_channels = classifier_in_dim, num_classes = num_classes)

    if args.load_model:
        if args.st_combined:
            encoder, merger = load_pretrained_components_stc(
                args, encoder, merger, device, classifier_in_dim
            )
            classifier_in_dim = classifier_in_dim * 3
        else:
            encoder, merger = load_pretrained_components(
                args, encoder, merger, device, classifier_in_dim
            )
        
    if args.baseline == 'MTSSRL-MD':
        model = MTSSRLMD_classifier(encoder = encoder, input_channels = classifier_in_dim, num_classes = num_classes)

    return model, merger

def load_and_verify_state_dict(load_result):
    if load_result.missing_keys:
        raise ValueError(f"{load_result.missing_keys}")
    if load_result.unexpected_keys:
        raise ValueError(f"{load_result.unexpected_keys}")
    if not load_result.missing_keys and not load_result.unexpected_keys:
        print("Successful")

def load_pretrained_components(args, encoder, merger, device, classifier_in_dim):
    
    if args.baseline == 'MTSSRL-MD':
        pretrained_state_dict = torch.load(f'{args.pretrained_model_path}/model_{args.load_epoch_num}.pt', map_location=device)
        encoder_state_dict = {k.replace('encoder.', ''): v for k, v in pretrained_state_dict.items() if k.startswith('encoder.')}
        encoder_load_result = encoder.load_state_dict(encoder_state_dict)
        load_and_verify_state_dict(encoder_load_result)
        encoder = encoder.to(device)
        finetune_data_str = args.finetune_dataset
        if args.multi_dataset == True:
            merger_load_result = merger.load_state_dict(torch.load(f'{args.pretrained_model_path}/merger_{finetune_data_str}_{args.load_epoch_num}.pt', map_location=device))
            load_and_verify_state_dict(merger_load_result)

    return encoder, merger

def load_pretrained_components_stc(args, encoder, merger, device, classifier_in_dim):
    assert args.baseline == 'MTSSRL-MD'
    ckpts = [args.stc_ckpt_aug, args.stc_ckpt_ts, args.stc_ckpt_fbm]
    encoders = []
    for i, ck in enumerate(ckpts):
        if ck is None:
            raise ValueError(f"[STC] encoder[{i}] ckpt is None.")
        enc = encoder_ctor()
        state = torch.load(ck, map_location=device)
        state = {k.replace('encoder.', ''): v for k, v in state.items() if k.startswith('encoder.')}
        load_and_verify_state_dict(enc.load_state_dict(state, strict=False))
        enc.to(device)
        encoders.append(enc)
    
    if args.multi_dataset == True:
        finetune_data_str = args.finetune_dataset
        merger_load_result = merger.load_state_dict(torch.load(f'{args.pretrained_model_path}/merger_{finetune_data_str}_{args.load_epoch_num}.pt', map_location=device))
        load_and_verify_state_dict(merger_load_result)

    stc_enc = STCombinedEncoder(encoders=encoders, out_dim=classifier_in_dim).to(device)
    return stc_enc, merger


import time, gc, torch, torch.nn as nn
from contextlib import nullcontext
from ptflops import get_model_complexity_info 

# ------------------------------------------------------------------
def count_params_in_M(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6

# ------------------------------------------------------------------
class InferenceWrapper(nn.Module):
    def __init__(self,
                 backbone: nn.Module,
                 channel_merger: nn.Module | None = None,
                 need_classify_flag: bool = False):
        super().__init__()
        self.backbone = backbone
        self.channel_merger = channel_merger
        self.need_classify_flag = need_classify_flag 
        self.sample_positions = None

    def forward(self, x):
        dtype_orig = x.dtype 
        if self.channel_merger is not None:
            if self.sample_positions is None:
                raise ValueError("sample_positions not setting")
            with torch.cuda.amp.autocast(enabled=False):
                x32  = x.float()
                pos32 = self.sample_positions.float()
                x32, *_ = self.channel_merger(x32, pos32)
            x = x32.to(dtype_orig)
        x = x.permute(0, 2, 1)
        if self.need_classify_flag:
            return self.backbone(x, classify=True)
        return self.backbone(x)

# ------------------------------------------------------------------
@torch.inference_mode()
def profile_inference(backbone          : nn.Module,
                      sample_input      : torch.Tensor,
                      sample_positions  : Optional[torch.Tensor] = None,
                      channel_merger    : nn.Module | None = None,
                      warmup            : int = 30,
                      reps              : int = 100,
                      use_amp           : bool = False,
                      need_classify_flag: bool = False):

    device = sample_input.device
    model = InferenceWrapper(backbone,
                             channel_merger,
                             need_classify_flag).to(device).eval()

    model.sample_positions = sample_positions
    # ---------------- FLOPs & Params ----------------
    C, T = sample_input.shape[1:]              # (B, C, T)
    
    try:
        macs, params = get_model_complexity_info(model,
                                                (C, T),
                                                as_strings=False,
                                                print_per_layer_stat=False,
                                                verbose=False)
        gflops  = macs   / 1e9
        mparams = params / 1e6
    except Exception as e:
        print(f"[ptflops] FLOPs fail: {e}")
        gflops  = float("nan")
        mparams = count_params_in_M(model) 

    # ---------------- Latency & Peak RAM ----------------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    autocast_ctx = torch.cuda.amp.autocast if use_amp else nullcontext

    for _ in range(warmup):
        with autocast_ctx():
            _ = model(sample_input)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(reps):
        with autocast_ctx():
            _ = model(sample_input)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    latency_ms = elapsed / reps * 1000 

    peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2

    return dict(GFLOPs      = round(gflops, 3),
                MParams     = round(mparams, 3),
                latency_ms  = round(latency_ms, 2),
                peak_ram_MB = round(peak_mb, 1))


# -------------------------------SeqCLR-----------------------------------
@torch.inference_mode()
def seqclr_profile_inference(model          : nn.Module,
                      sample_input      : torch.Tensor,
                      warmup            : int = 30,
                      reps              : int = 100,
                      use_amp           : bool = False,
                      need_classify_flag: bool = False):

    device = sample_input.device
    # ---------------- FLOPs & Params ----------------
    C, T = sample_input.shape[1:]              # (B, C, T)
    print('C, T', C, T)
    
    try:
        macs, params = get_model_complexity_info(model,
                                                (T, C),
                                                as_strings=False,
                                                print_per_layer_stat=False,
                                                verbose=False)
        gflops  = macs   / 1e9
        mparams = params / 1e6
    except Exception as e:
        print(f"[ptflops] FLOPs fail: {e}")
        gflops  = float("nan")
        mparams = count_params_in_M(model) 

    # ---------------- Latency & Peak RAM ----------------
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    autocast_ctx = torch.cuda.amp.autocast if use_amp else nullcontext
    # 預熱
    for _ in range(warmup):
        with autocast_ctx():
            _ = model(sample_input)
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(reps):
        with autocast_ctx():
            _ = model(sample_input)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    latency_ms = elapsed / reps * 1000

    peak_mb = torch.cuda.max_memory_allocated(device) / 1024**2

    del model
    gc.collect(); torch.cuda.empty_cache()

    return dict(GFLOPs      = round(gflops, 3),
                MParams     = round(mparams, 3),
                latency_ms  = round(latency_ms, 2),
                peak_ram_MB = round(peak_mb, 1))
