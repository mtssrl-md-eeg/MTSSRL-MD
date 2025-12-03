import torch
from torch import nn

from mtssrl_md.models import MTSSRLMD_Encoder

def get_unfreeze_schedule(model, finetune_percentage=100):
    print("get_unfreeze_schedule: ", finetune_percentage, "%")
    if isinstance(model.encoder, MTSSRLMD_Encoder):
        if finetune_percentage <= 1:
            unfreeze_schedule = {
                30: ['encoder.features_s.12', 'encoder.features_l.12'],
                120: ['encoder.multihead_attn'],
                240: 'all'
            }
        elif finetune_percentage <= 5:
            unfreeze_schedule = {
                20: ['encoder.features_s.12', 'encoder.features_l.12'],
                50: ['encoder.features_s.10', 'encoder.features_l.10'],
                90: ['encoder.multihead_attn'],
                140: 'all'
            }
        elif finetune_percentage <= 10:
            unfreeze_schedule = {
                20: ['encoder.features_s.12', 'encoder.features_l.12'],
                40: ['encoder.features_s.10', 'encoder.features_l.10'],
                60: ['encoder.features_s.8', 'encoder.features_l.8'],
                80: ['encoder.features_s.6', 'encoder.features_l.6'],
                100: ['encoder.multihead_attn'],
                120: 'all'
            }
        else:
            unfreeze_schedule = {
                10: ['encoder.features_s.12', 'encoder.features_l.12'],
                20: ['encoder.features_s.10', 'encoder.features_l.10'],
                40: ['encoder.features_s.8', 'encoder.features_l.8'],
                60: ['encoder.features_s.6', 'encoder.features_l.6'],
                80: ['encoder.features_s.4', 'encoder.features_l.4'],
                100: ['encoder.features_s.0', 'encoder.features_l.0'],
                120: ['encoder.multihead_attn'],
                140: 'all'
            }
    elif isinstance(model.encoder, STCombinedEncoder):
        base_sched = get_unfreeze_schedule_for_MTSSRLMD(finetune_percentage)
        unfreeze_schedule = {}
        for epoch, layers in base_sched.items():
            if layers == 'all':
                unfreeze_schedule[epoch] = 'all'
            else:
                merged = []
                for i in range(3):
                    if isinstance(layers, list):
                        merged += [f"encoder.encs.{i}.{l}" for l in layers]
                    else:  # str
                        merged.append(f"encoder.encs.{i}.{layers}")
                unfreeze_schedule[epoch] = merged

    return unfreeze_schedule

def get_unfreeze_schedule_for_MTSSRLMD(finetune_percentage=100):
    if finetune_percentage <= 1:
        unfreeze_schedule = {
            30: ['features_s.12', 'features_l.12'],
            120: ['multihead_attn'],
            240: 'all'
        }
    elif finetune_percentage <= 5:
        unfreeze_schedule = {
            20: ['features_s.12', 'features_l.12'],
            50: ['features_s.10', 'features_l.10'],
            90: ['multihead_attn'],
            140: 'all'
        }
    elif finetune_percentage <= 10:
        unfreeze_schedule = {
            20: ['features_s.12', 'features_l.12'],
            40: ['features_s.10', 'features_l.10'],
            60: ['features_s.8',  'features_l.8' ],
            80: ['features_s.6',  'features_l.6' ],
            100:['multihead_attn'],
            120:'all'
        }
    else:
        unfreeze_schedule = {
            10: ['features_s.12', 'features_l.12'],
            20: ['features_s.10', 'features_l.10'],
            40: ['features_s.8',  'features_l.8' ],
            60: ['features_s.6',  'features_l.6' ],
            80: ['features_s.4',  'features_l.4' ],
            100:['features_s.0',  'features_l.0' ],
            120:['multihead_attn'],
            140:'all'
        }
    return unfreeze_schedule


def check_unfreeze_schedule(model, unfreeze_schedule):
    # unfreeze_schedule is dict
    for key, value in unfreeze_schedule.items():
        if isinstance(value, str):
            if value == 'all':
                continue
            find = find_layer_by_name(model, value)
            if find == False:
                raise ValueError(f"Model does not have {value} attribute")
        elif isinstance(value, list):
            for v in value:
                if v == 'all':
                    continue
                find = find_layer_by_name(model, v)
                if find == False:
                    raise ValueError(f"Model does not have {v} attribute")


def unfreeze_layer_by_name(model, layer_name):
    layers = layer_name.split('.')
    sub_model = model
    for layer in layers:
        if layer.isdigit():
            layer = int(layer)
            if isinstance(sub_model, nn.Sequential) and layer < len(sub_model):
                sub_model = sub_model[layer]
            else:
                return
        else:
            if hasattr(sub_model, layer):
                sub_model = getattr(sub_model, layer)
            else:
                return
    for param in sub_model.parameters():
        param.requires_grad = True

