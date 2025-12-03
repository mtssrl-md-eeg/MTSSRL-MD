
from dn3.configuratron import ExperimentConfig
from dn3.data.dataset import EpochTorchRecording, Thinker, Dataset, DatasetInfo
from src.utils import data_name, augmentation_multichannel, aug_map

import torch
from torch.utils.data import Dataset as TorchDataset
import argparse
import os
import glob
import json
import mne 
import numpy as np
import random
from sklearn.model_selection import train_test_split
from joblib import Parallel, delayed
import gc
import h5py

def save_data_to_hdf5(dset, save_path, mode, stage=None):
    full_save_path = f'{save_path}/{mode}.hdf5'
    with h5py.File(full_save_path, 'w') as f:
        if stage == 'pretrain':
            (positions_0, dataset_id_0,
                sig1_0, sig2_0,
                sigT_0, sigA_0, ts_label_0,
                band_signal_0, band_label_0,
                windowed_signal_0) = dset[0]

            channels, window_length = sig1_0.shape
            pos_shape = positions_0.shape
            
            sig1_ds = f.create_dataset('signal_1', shape=(len(dset), channels, window_length), dtype='float32')
            sig2_ds = f.create_dataset('signal_2', shape=(len(dset), channels, window_length), dtype='float32')
            sigT_ds = f.create_dataset('signal_tprime', shape=(len(dset), channels, window_length), dtype='float32')
            sigA_ds = f.create_dataset('signal_anchor2', shape=(len(dset), channels, window_length), dtype='float32')
            band_sig_ds = f.create_dataset('band_signal', shape=(len(dset), channels, window_length), dtype='float32')
            band_lbl_ds = f.create_dataset('band_label', shape=(len(dset),), dtype='int32')
            ts_lbl_ds = f.create_dataset('ts_label', shape=(len(dset),), dtype='int32')
            windowed_ds = f.create_dataset('windowed_signal', shape=(len(dset), channels, window_length), dtype='float32')
            positions_ds = f.create_dataset('positions', shape=(len(dset), *pos_shape), dtype='float32')
            dataset_id_ds = f.create_dataset('dataset_id', shape=(len(dset),), dtype='int32')
            
            for idx in range(len(dset)):
                data_i = dset[idx]
                (positions_i, dataset_id_i,
                    sig1_i, sig2_i,
                    sigT_i, sigA_i, ts_label_i,
                    band_sig_i, band_lbl_i,
                    windowed_i) = data_i

                sig1_ds[idx] = sig1_i.numpy()
                sig2_ds[idx] = sig2_i.numpy()
                sigT_ds[idx] = sigT_i.numpy()
                sigA_ds[idx] = sigA_i.numpy()
                band_sig_ds[idx] = band_sig_i.numpy()
                windowed_ds[idx] = windowed_i.numpy()
                positions_ds[idx] = positions_i.numpy()
                band_lbl_ds[idx] = band_lbl_i
                ts_lbl_ds[idx] = ts_label_i
                dataset_id_ds[idx] = dataset_id_i  # or convert to int
            

        elif stage == 'finetune':

            signal_0, label_0, positions_0, channel_names_0 = dset[0]

            channels, window_length = signal_0.shape
            pos_shape = positions_0.shape


            signal_ds = f.create_dataset('signal', shape=(len(dset), channels, window_length), dtype='float32')
            labels_ds = f.create_dataset('labels', shape=(len(dset),), dtype='int32')
            positions_ds = f.create_dataset('positions', shape=(len(dset), *pos_shape), dtype='float32')
            channel_names_ds = f.create_dataset('channel_names', shape=(len(dset),), dtype=h5py.special_dtype(vlen=str))

            for idx in range(len(dset)):
                data_i = dset[idx]
                signal_i, label_i, positions_i, channel_names_i = data_i
                channel_names_str = ','.join(channel_names_i)
                channel_names_ds[idx] = channel_names_str

                signal_ds[idx] = signal_i.numpy()
                labels_ds[idx] = label_i.item() if isinstance(label_i, torch.Tensor) else label_i
                positions_ds[idx] = positions_i.numpy()
        else:
            raise ValueError('Error Stage!')

class UnifiedDataset(TorchDataset):
    def __init__(
        self, 
        dn3_dset,
        seed, 
        dataset_id, 
        fine_tune_mode=False,
        window_length=30,
        sample_rate=200,  
        tpos=30, 
        tneg=120, 
    ):
        super().__init__()
        self.dn3_dset = dn3_dset
        self.seed = seed
        self.dataset_id = dataset_id
        self.fine_tune_mode = fine_tune_mode
        self.window_length = window_length*sample_rate
        self.sample_rate = sample_rate
        
        self.tpos = tpos
        self.tneg = tneg
        self.total_windows = len(dn3_dset)
        self.start_times = [self.window_length * i for i in range(self.total_windows)]

    def __len__(self):
        return len(self.dn3_dset)
    
    def __getitem__(self, index):

        (signal, label), positions, channel_names = self.dn3_dset.__getitem__(index)

        seed_val = (self.seed + index) % (2**32 - 1)
        np.random.seed(seed_val)

        signal = signal * 10**6
        signal = self.standardize(signal)

        if self.fine_tune_mode:
            return signal, label, positions, channel_names

        channels, length = signal.shape
        padding = (length - self.window_length) // 2 

        aug1, aug2 = np.random.choice(np.arange(len(aug_map)), 2, replace=False)
        signal_1 = augmentation_multichannel(signal, aug1, window_length=self.window_length, sample_rate=self.sample_rate)
        signal_2 = augmentation_multichannel(signal, aug2, window_length=self.window_length, sample_rate=self.sample_rate)

        tprime_val, anchor2_val, ts_label = self.sample_TS_indices(index)
        ts_label = float(ts_label) 

        (signal_tprime, _), _, _ = self.dn3_dset.__getitem__(tprime_val)
        (signal_anchor2, _), _, _ = self.dn3_dset.__getitem__(anchor2_val)
        signal_tprime = self.standardize(signal_tprime)
        signal_anchor2 = self.standardize(signal_anchor2)

        windowed_signal = signal[:, padding: padding + self.window_length]
        signal_tprime = signal_tprime[:, padding: padding + self.window_length]
        signal_anchor2 = signal_anchor2[:, padding: padding + self.window_length]

        band_signal, band_label = self.remove_random_band_single(windowed_signal)

        return (positions, self.dataset_id, signal_1, signal_2,
                signal_tprime, signal_anchor2, ts_label,
                band_signal, band_label, windowed_signal)

    def sample_TS_indices(self, anchor1_val):

        label = 1 if random.random() < 0.5 else -1
        if label == 1:
            anchor2_val = self.return_pos_index(anchor1_val)
        else:
            anchor2_val = self.return_neg_index(anchor1_val)

        if anchor2_val > anchor1_val + 1:
            tprime_val = np.random.randint(anchor1_val + 1, anchor2_val)
        else:
            tprime_val = anchor1_val

        return tprime_val, anchor2_val, label

    def return_pos_index(self, anchor1_val):
        max_offset = int(self.tpos // self.window_length)
        high_idx = min(self.total_windows-1, anchor1_val + max_offset)
        if high_idx <= anchor1_val:
            # fallback
            return anchor1_val
        return np.random.randint(anchor1_val, high_idx+1)

    def return_neg_index(self, anchor1_val):
        max_offset = int(self.tneg // self.window_length)

        left_min = 0
        left_max = anchor1_val - max_offset
        right_min = anchor1_val + max_offset
        right_max = self.total_windows-1

        candidates = []
        if left_max > left_min:
            candidates += list(range(left_min, left_max+1))
        if right_min <= right_max:
            candidates += list(range(right_min, right_max+1))

        if len(candidates) == 0:
            return anchor1_val
        return random.choice(candidates)


    def remove_random_band_single(self, eeg_data):
        freq_bands = [
            (0.5, 4.0),    # delta
            (4.0, 8.0),    # theta
            (8.0, 12.0),   # alpha
            (12.0, 16.0),  # sigma
            (16.0, 30.0),  # beta
            (30.0, 50.0)   # gamma
        ]

        num_channels, time_length = eeg_data.shape

        removed_band_idx = np.random.randint(0, len(freq_bands))
        f_low, f_high = freq_bands[removed_band_idx]

        freq_bins = torch.fft.rfftfreq(n=time_length, d=1.0/self.sample_rate).to(eeg_data.device)

        processed_data = torch.zeros_like(eeg_data)

        for c in range(num_channels):
            freq_data = torch.fft.rfft(eeg_data[c, :])

            band_mask = (freq_bins >= f_low) & (freq_bins < f_high)
            freq_data[band_mask] = 0.0

            processed_signal = torch.fft.irfft(freq_data, n=time_length)

            processed_data[c, :] = processed_signal

        return processed_data, removed_band_idx
    
    def standardize(self, signal):
        mean = torch.mean(signal, dim=1, keepdim=True)
        std = torch.std(signal, dim=1, keepdim=True)
        std = torch.where(std < 1e-9, torch.tensor(1e-9, device=std.device, dtype=std.dtype), std)
        signal = (signal - mean) / std

        return signal


def construct_pretrain_datasets(data_path,
                                chunk_duration = 30,
                                sample_rate = 100,
                                data_output_path = '',
                                **kwargs):


    print("----------------------------construct_pretrain_datasets-----------------------------------")

    experiment = ExperimentConfig(data_path)
    dset = data_path.split('/')[-1].split('.')[0]
    config = experiment.datasets[dset]
    config.normalize = False
    config.tlen = chunk_duration + 2
    config.chunk_duration = config.tlen


    print('Loading Pretrain Subjects')
    split_path = data_path.removesuffix('.yml') + '_splits.txt'
    with open(split_path, 'r') as split_file:
        splits = json.load(split_file)
    pretrain_subjects = splits['pretrain']

    info = DatasetInfo(config.name, config.data_max, config.data_min, config._excluded_people,
                            targets=config._targets if config._targets is not None else len(config._unique_events))

    pretrain_thinkers = load_thinkers(config, sample_subjects = False, subjects = pretrain_subjects)
    pretrain_train_thinkers, pretrain_val_thinkers = divide_thinkers(pretrain_thinkers)
    pretrain_dset, pretrain_val_dset = Dataset(pretrain_train_thinkers, dataset_info=info), Dataset(pretrain_val_thinkers, dataset_info=info)

    save_path = os.path.join(data_output_path, data_name[data_path.removesuffix('.yml')], f'pretrain')
    save_path = check_save_path(save_path)
    
    tpos_val = 30
    tneg_val = 120
    pretrain_dset = UnifiedDataset(pretrain_dset, seed, dataset_id=0, window_length=chunk_duration, sample_rate=sample_rate, tpos=tpos_val, tneg=tneg_val)
    pretrain_val_dset = UnifiedDataset(pretrain_val_dset, seed, dataset_id=0, window_length=chunk_duration, sample_rate=sample_rate, tpos=tpos_val, tneg=tneg_val)

    print('Saving to hdf5')
    save_data_to_hdf5(pretrain_dset, save_path, mode='train', stage='pretrain')
    save_data_to_hdf5(pretrain_val_dset, save_path, mode='val', stage='pretrain')


def construct_finetune_datasets(data_path,
                                seed = None,
                                chunk_duration = 30, 
                                sample_rate=100,
                                data_output_path = '',
                                **kwargs):

    print("----------------------------construct_finetune_datasets-----------------------------------")

    path = data_path 
    experiment = ExperimentConfig(path)
    dset = path.split('/')[-1].removesuffix('.yml')
    config = experiment.datasets[dset]
    config.normalize = False
    config.tlen = chunk_duration
    config.chunk_duration = config.tlen

    split_path = path.removesuffix('.yml') + '_splits.txt'
    with open(split_path, 'r') as split_file:
        splits = json.load(split_file)
    finetunesubjects = splits['finetune']
    test_subjects = splits['test']

    info = DatasetInfo(config.name, config.data_max, config.data_min, config._excluded_people,
                        targets=config._targets if config._targets is not None else len(config._unique_events))

    print('Loading finetuning data')
    train_subjs, val_subjs = divide_subjects(config, sample_train = False, sample_val = False, subjects = finetunesubjects, test_size=config.val_size)
    finetune_train_thinkers = load_thinkers(config, sample_subjects = False, subjects = train_subjs)
    finetune_val_thinkers = load_thinkers(config, sample_subjects = False, subjects = val_subjs)
    finetune_train_dset, finetune_val_dset = Dataset(finetune_train_thinkers, dataset_info=info), Dataset(finetune_val_thinkers, dataset_info=info)
    print('Loading test data')
    test_thinkers = load_thinkers(config, sample_subjects = False, subjects = test_subjects)
    test_dset = Dataset(test_thinkers, dataset_info=info)
    channels = len(config.picks)
    time_length = config.tlen*sample_rate
    labels, counts = np.unique(test_dset.get_targets(), return_counts=True)
    num_classes = len(labels)
    
    save_path = os.path.join(data_output_path, data_name[path.removesuffix('.yml')], f'finetune')
    save_path = check_save_path(save_path)

    finetune_train_dset = UnifiedDataset(finetune_train_dset, seed, dataset_id=0, fine_tune_mode=True, window_length=config.chunk_duration, sample_rate=sample_rate)
    finetune_val_dset = UnifiedDataset(finetune_val_dset, seed, dataset_id=0, fine_tune_mode=True, window_length=config.chunk_duration, sample_rate=sample_rate)
    test_dset = UnifiedDataset(test_dset, seed, dataset_id=0, fine_tune_mode=True, window_length=config.chunk_duration, sample_rate=sample_rate)

    save_data_to_hdf5(finetune_train_dset, save_path, mode='train', stage='finetune')
    save_data_to_hdf5(finetune_val_dset, save_path, mode='val', stage='finetune')
    save_data_to_hdf5(test_dset, save_path, mode='test', stage='finetune')

    return channels, time_length, num_classes

def divide_thinkers(thinkers):

    train, val = train_test_split(list(thinkers.keys()), test_size = 0.2, random_state=0)
    train_thinkers = dict()
    for subj in train:
        train_thinkers[subj] = thinkers[subj]
    val_thinkers = dict()
    for subj in val:
        val_thinkers[subj] = thinkers[subj]

    return train_thinkers, val_thinkers

def divide_subjects(config, sample_train, sample_val, test_size = 0.2, subjects = None):

    if subjects is None:
        subjects = os.listdir(config.toplevel)
    train, val = train_test_split(subjects, test_size = test_size, random_state=0)
    if sample_train:
        if sample_train < len(train):
            np.random.seed(0)
            train = np.random.choice(train, sample_train, replace=False)
    if sample_val:
        if sample_val < len(val):
            np.random.seed(0)
            val = np.random.choice(val, sample_val, replace=False)
    return train, val

def load_single_thinker(subject, config):
    subj_path = os.path.join(config.toplevel, subject)
    files = glob.glob(f'{subj_path}/*.fif')
    sessions = dict()
    for file in files:
        sess = file.split('/')[-1].strip('.fif')
        recording = construct_epoch_dset(file, config)
        sessions[sess] = recording
    if len(sessions.keys()) > 0:
        return subject, Thinker(sessions)
    return subject, None

def load_thinkers(config, sample_subjects=False, subjects=None):
    if subjects is None:
        subjects = os.listdir(config.toplevel)
    subjects = [subject for subject in subjects if subject not in config.exclude_people]
    if sample_subjects:
        np.random.seed(0)
        subjects = np.random.choice(subjects, sample_subjects, replace=False)

    results = Parallel(n_jobs=4)(delayed(load_single_thinker)(subject, config) for subject in subjects)
    thinkers = {subject: thinker for subject, thinker in results if thinker is not None}
    return thinkers

def construct_epoch_dset(file, config):

    raw = mne.io.read_raw_fif(file, preload = config.preload)
    new_picks = None

    if config.rename_channels:
        picks = config.picks
        renaming_map = dict()
        new_picks = []
        for idx in [idx for idx in range(len(raw.ch_names)) if raw.ch_names[idx] in picks]:
            for new_ch in config.rename_channels.keys():
                if config.rename_channels[new_ch] == raw.ch_names[idx]:
                    renaming_map[raw.ch_names[idx]] = new_ch
                    new_picks.append(idx)
        raw = raw.rename_channels(renaming_map)

    if config.normalize and config.preload:
        raw.apply_function(lambda x: (x-np.mean(x))/np.std(x))

    sfreq = raw.info['sfreq']
    event_map = {v: v for v in config.events.values()}

    events = mne.events_from_annotations(raw, event_id=config.events, chunk_duration=config.chunk_duration)[0]
    events = np.array(events)
    labels, counts = np.unique(events[:, 2], return_counts=True)

    epochs = mne.Epochs(raw, events, tmin=config.tmin, tmax=config.tmin + config.tlen - 1 / sfreq, preload=config.preload, decim=1,
                        baseline=config.baseline, reject_by_annotation=config.drop_bad)
    new_picks = range(len(config.picks)) if new_picks is None else new_picks
    recording = EpochTorchRecording(epochs, ch_ind_picks=new_picks, event_mapping=event_map,
                                    force_label=True)

    return recording


def main(args):
    print(f"\nargs : {args}\n")
    set_seed(args.seed)
    print("Process Data >>>>>")
    construct_pretrain_datasets(**vars(args))
    channels, time_length, num_classes = construct_finetune_datasets(**vars(args))
    print("Process Data Complete >>>>>")


if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type = int, default = 42)
    parser.add_argument('--data_path', type = str, required=True)
    parser.add_argument('--chunk_duration', type = int, default = 30) 
    parser.add_argument('--sample_rate', type = int, default = 100)
    parser.add_argument('--data_output_path', type = str, default = '')

    args = parser.parse_args()
    main(args)


    '''
        # python generate_hdf5_data.py --data_path sleepedf_100Hz_new.yml
        # python generate_hdf5_data.py --data_path isruc_s1_new.yml 
        # python generate_hdf5_data.py --data_path anphy_new.yml
    '''