import torch
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler

import os
import glob
import json
import mne 
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
import h5py

def load_pretrain_channel(hdf5_data_path, pretrain_dataset, **kwargs):

    dataset = pretrain_dataset[0]
    f_train = h5py.File(os.path.join(hdf5_data_path, dataset, 'pretrain', 'train.hdf5'), 'r')
    chs = f_train['signal_1'].shape[1]

    return chs

def load_finetune_datasets(hdf5_data_path,
                           finetune_dataset,
                           baseline,
                           seed,
                           finetune_percentage = 100,
                           **kwargs):
    print("----------------------------load_finetune_datasets-----------------------------------")
    f_train = h5py.File(os.path.join(hdf5_data_path, finetune_dataset, 'finetune', 'train.hdf5'), 'r')
    f_val = h5py.File(os.path.join(hdf5_data_path, finetune_dataset, 'finetune', 'val.hdf5'), 'r')
    f_test = h5py.File(os.path.join(hdf5_data_path, finetune_dataset, 'finetune', 'test.hdf5'), 'r')
    
    channels = f_test['signal'].shape[1]
    time_length = f_test['signal'].shape[2]
    labels_test = f_test['labels']

    valid_labels = [0, 1, 2, 3, 4]

    if not (0 <= finetune_percentage <= 100):
        raise ValueError(f"finetune_percentage must 0–100：{finetune_percentage}")

    labels_train = f_train["labels"][:]
    train_valid_mask = np.isin(labels_train, valid_labels)
    if finetune_percentage < 100:
        sampled_idx = stratified_sample_indices(
            labels=labels_train,
            valid_mask=train_valid_mask,
            percentage=finetune_percentage,
            seed=seed
        )
        finetune_train_dset = HDF5DatasetSubset(f_train, sampled_idx)
    else:
        all_valid_idx = np.where(train_valid_mask)[0]
        finetune_train_dset = HDF5DatasetSubset(f_train, all_valid_idx)

    labels_val = f_val["labels"][:]
    val_valid_idx = np.where(np.isin(labels_val, valid_labels))[0]
    finetune_val_dset = HDF5DatasetSubset(f_val, val_valid_idx)

    labels_test_all = f_test["labels"][:]
    test_valid_idx = np.where(np.isin(labels_test_all, valid_labels))[0]
    test_dset = HDF5DatasetSubset(f_test, test_valid_idx)

    unique_labels, class_counts = np.unique(labels_test_all[test_valid_idx], return_counts=True)
    num_classes = len(unique_labels)
    print(f"num_classes: {num_classes}")
    print(f"class counts: {class_counts.tolist()}")

    return finetune_train_dset, finetune_val_dset, test_dset, (channels, time_length, num_classes) 


def stratified_sample_indices(labels,           # e.g. f_train['labels'][:]
                              valid_mask,       # e.g. np.isin(labels, valid_labels)
                              percentage,       # finetune_percentage，0–100
                              seed):            # args.seed

    all_idx = np.where(valid_mask)[0]
    filtered_labels = labels[valid_mask]

    sss = StratifiedShuffleSplit(
        n_splits=1,
        train_size=percentage / 100.0,
        random_state=seed
    )
    train_pos, _ = next(sss.split(all_idx, filtered_labels))
    sampled_indices = np.sort(all_idx[train_pos])
    return sampled_indices

def get_finetune_dataloaders(train_dataset, val_dataset, test_dataset, batchsize=64, num_workers=4, seed = 42):
    print("----------------------------get_finetune_dataloaders-----------------------------------")
    
    sample_weights_train, length_train = get_label_balance(train_dataset)
    sample_weights_val, length_val = get_label_balance(val_dataset)

    finetune_sampler = WeightedRandomSampler(sample_weights_train, int(length_train), replacement=False)
    finetune_val_sampler = WeightedRandomSampler(sample_weights_val, int(length_val), replacement=False)

    finetune_loader = DataLoader(train_dataset, batch_size=batchsize, sampler=finetune_sampler, num_workers=num_workers, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)
    finetune_val_loader = DataLoader(val_dataset, batch_size=batchsize, sampler=finetune_val_sampler, num_workers=num_workers, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=batchsize, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)

    return finetune_loader, finetune_val_loader, test_loader

def get_label_balance(dataset):
    """
    Given a dataset, return the proportion of each target class and the counts of each class type
    Parameters
    ----------
    dataset
    Returns
    -------
    sample_weights, counts
    """
    labels = np.array(dataset.labels.astype(int))
    labels_filtered = labels[labels >= 0]
    counts = np.bincount(labels_filtered) 
    train_weights = 1. / torch.tensor(counts, dtype=torch.float)
    sample_weights = np.zeros(len(labels))
    sample_weights[labels >= 0] = train_weights[labels_filtered]
    class_freq = counts/counts.sum()
    return torch.tensor(sample_weights, dtype=torch.float), len(counts) * int(counts.min())

class HDF5Dataset(TorchDataset):
    def __init__(self, dset):
        super().__init__()
        self.dset = dset
        self.signal = dset['signal']
        self.labels = dset['labels']
        self.positions = dset['positions']
        self.channel_names = dset.get('channel_names', None)

    def __len__(self):
        return self.positions.shape[0]

    def __getitem__(self, idx):
        sig  = torch.from_numpy(self.signal[idx]).float()
        lbl_val = int(np.asarray(self.labels[idx]))
        lbl = torch.tensor(lbl_val, dtype=torch.long) 
        pos  = torch.from_numpy(self.positions[idx]).float()
        return sig, lbl, pos, self.channel_names[idx]

class SeqCLR_HDF5Dataset(TorchDataset):
    def __init__(self, dset):
        super().__init__()
        self.dset = dset

        self.signal = dset['signal']
        self.labels = dset['labels']

    def __len__(self):
        return self.signal.shape[0]

    def __getitem__(self, idx):
        sig  = torch.from_numpy(self.signal[idx]).float()
        lbl_val = int(np.asarray(self.labels[idx])) 
        lbl = torch.tensor(lbl_val, dtype=torch.long)
        return sig, lbl

class HDF5DatasetSubset(TorchDataset):
    def __init__(self, dset, indices):
        super().__init__()
        self.dset = dset
        self.indices = indices
        self.labels = dset['labels'][indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        index = self.indices[idx]
        signal = torch.tensor(self.dset['signal'][index])
        if 'positions' in self.dset:
            positions = torch.tensor(self.dset['positions'][index])
        if 'channel_names' in self.dset:
            channel_names = self.dset['channel_names'][index]
        label = torch.tensor(self.labels[idx]).long()
        return signal, label, positions, channel_names
