import torch
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import h5py

def load_pretrain_datasets(hdf5_data_path, multi_dataset, pretrain_dataset, **kwargs):


    print("----------------------------load_pretrain_datasets-----------------------------------")

    if multi_dataset == True:
        pretrain_dsets, pretrain_val_dsets = [], []

        for i, data_name in enumerate(pretrain_dataset):
            # 使用 HDF5 文件分別處理 train 和 val 數據
            f_train = h5py.File(f'{hdf5_data_path}/{data_name}/pretrain/train.hdf5', 'r')
            pretrain_dset = HDF5Dataset(f_train, dataset_id=i)
            f_val = h5py.File(f'{hdf5_data_path}/{data_name}/pretrain/val.hdf5', 'r')
            pretrain_val_dset = HDF5Dataset(f_val, dataset_id=i)

            if pretrain_dset!= None and pretrain_val_dset != None:
                pretrain_dsets.append(pretrain_dset)
                pretrain_val_dsets.append(pretrain_val_dset)
                
        final_pretrain_dset = CombinedDataset(pretrain_dsets)
        final_pretrain_val_dset = CombinedDataset(pretrain_val_dsets)
        return final_pretrain_dset, final_pretrain_val_dset, None
    else:
        data_name = pretrain_dataset[0]
        f_train = h5py.File(f'{hdf5_data_path}/{data_name}/pretrain/train.hdf5', 'r')
        chs = f_train['signal_1'].shape[1]
        pretrain_dset = HDF5Dataset(f_train, dataset_id=0)
        f_val = h5py.File(f'{hdf5_data_path}/{data_name}/pretrain/val.hdf5', 'r')
        pretrain_val_dset = HDF5Dataset(f_val, dataset_id=0)
        return pretrain_dset, pretrain_val_dset, chs


def get_pretrain_dataloaders(train_dataset, val_dataset, batchsize=100, num_workers=4):

    print("---------------------------get_pretrain_dataloaders----------------------------------")

    train_sampler, val_sampler = None, None

    def create_loader(dataset, batch_size, shuffle, sampler):
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle if sampler is None else False, sampler=sampler, num_workers=num_workers, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)

    train_loader = create_loader(train_dataset, batchsize, True, train_sampler)
    val_loader = create_loader(val_dataset, batchsize, False, val_sampler)
    train_loader.collate_fn = val_loader.collate_fn = custom_collate_fn
    return train_loader, val_loader

def _to_tensor(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x)

def _maybe_stack(tensors):
    tensors = [_to_tensor(t) for t in tensors]
    shapes = {t.shape for t in tensors}
    return torch.stack(tensors) if len(shapes) == 1 else tensors

def custom_collate_fn(batch):

    elems = list(zip(*batch))

    positions      = _maybe_stack(elems[0]) 
    dataset_id     = torch.as_tensor(elems[1]) 

    signal_1       = _maybe_stack(elems[2])
    signal_2       = _maybe_stack(elems[3])
    signal_tprime  = _maybe_stack(elems[4])
    signal_anchor2 = _maybe_stack(elems[5])

    ts_label       = torch.as_tensor(elems[6], dtype=torch.long)

    band_signal    = _maybe_stack(elems[7])
    band_label     = torch.as_tensor(elems[8], dtype=torch.long)

    windowed_signal = _maybe_stack(elems[9])
    return (positions, dataset_id,
            signal_1, signal_2,
            signal_tprime, signal_anchor2, ts_label,
            band_signal, band_label,
            windowed_signal)

class HDF5Dataset(TorchDataset):
    def __init__(self, 
                 dset, 
                 dataset_id):

        super().__init__()
        self.dset = dset
        self.dataset_id = dataset_id

        # === pretrain ===
        self.signal_1 = dset['signal_1']
        self.signal_2 = dset['signal_2']
        self.signal_tprime = dset['signal_tprime']
        self.signal_anchor2 = dset['signal_anchor2']
        self.ts_label = dset['ts_label']
        self.band_signal = dset['band_signal']
        self.band_label = dset['band_label']
        self.windowed_signal = dset['windowed_signal']
        self.positions = dset['positions']

    def __len__(self):
        return self.positions.shape[0]

    def __getitem__(self, idx):
        pos  = torch.from_numpy(self.positions[idx]).float()          # (C,2)
        s1   = torch.from_numpy(self.signal_1[idx]).float()           # (C,T)
        s2   = torch.from_numpy(self.signal_2[idx]).float()
        stp  = torch.from_numpy(self.signal_tprime[idx]).float()
        sa2  = torch.from_numpy(self.signal_anchor2[idx]).float()
        ts   = int(self.ts_label[idx])                                # scalar int
        bsg  = torch.from_numpy(self.band_signal[idx]).float()
        blb  = int(self.band_label[idx])

        win = torch.from_numpy(self.windowed_signal[idx]).float()
        return (pos, self.dataset_id,
                s1, s2, stp, sa2, ts,
                bsg, blb,
                win)


class CombinedDataset(TorchDataset):

    def __init__(self, datasets):
        super().__init__()
        self.datasets = datasets
        self.lengths = [len(dataset) for dataset in datasets]
        self.cumulative_lengths = [sum(self.lengths[:i+1]) for i in range(len(self.lengths))]

    def __len__(self):
        return sum(self.lengths)

    def __getitem__(self, index):
        dataset_idx = 0
        while index >= self.cumulative_lengths[dataset_idx]:
            dataset_idx += 1
        if dataset_idx > 0:
            index = index - self.cumulative_lengths[dataset_idx - 1]
        return self.datasets[dataset_idx][index]

