import torch
from torch.utils.data import Dataset as TorchDataset
from torch.utils.data import DataLoader
import os
import numpy as np
import h5py


def load_test_datasets(hdf5_data_path,
                           finetune_dataset,
                           **kwargs):
                           
    f_test = h5py.File(f'{hdf5_data_path}/{finetune_dataset}/finetune/test.hdf5', 'r')
    
    channels = f_test['signal'].shape[1]
    time_length = f_test['signal'].shape[2]
    labels_test = f_test['labels']

    valid_labels = [0, 1, 2, 3, 4]
    labels_test_all = f_test["labels"][:]
    test_valid_idx = np.where(np.isin(labels_test_all, valid_labels))[0]
    test_dset = HDF5DatasetSubset(f_test, test_valid_idx)

    return test_dset 


def get_test_dataloaders(test_dataset, batchsize=64, num_workers=4, seed = 42):
    
    return DataLoader(test_dataset, batch_size=batchsize, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=True, prefetch_factor=2, persistent_workers=True)

    return finetune_loader, finetune_val_loader, test_loader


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
        positions = torch.tensor(self.dset['positions'][index])
        channel_names = self.dset['channel_names'][index]
        label = torch.tensor(self.labels[idx]).long()
        return signal, label, positions, channel_names

