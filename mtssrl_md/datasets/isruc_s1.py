import mne
import os
import argparse
import numpy as np
import scipy.io as scio
from scipy import signal


def preprocess_EEG(psg, label, sub_id, out_folder):

    # Convert data to shape (n_channels, n_samples)
    n_epochs, n_channels, n_samples_per_epoch = psg.shape
    # psg_reshaped = psg.transpose(1, 0, 2).reshape(n_channels, -1)  # (6, 850*3000)
    psg_reshaped = (psg.transpose(1, 0, 2).reshape(n_channels, -1)) / 1e6  # Convert units to volts (V)

    print('Subject', sub_id, ' reshaped :', label.shape, psg_reshaped.shape)

    # Create an MNE RawArray
    ch_names = ['C3_A2', 'C4_A1', 'F3_A2', 'F4_A1', 'O1_A2', 'O2_A1']
    sfreq = 100  # Sampling rate
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types='eeg')
    raw = mne.io.RawArray(psg_reshaped, info)

    # Set the standard montage
    montage = mne.channels.make_standard_montage('standard_1020')
    print("Montage channel names:", montage.ch_names)

    # Map dataset channel names to 10-20 system names
    mapping = {
        'C3_A2': 'C3', 'C4_A1': 'C4',
        'F3_A2': 'F3', 'F4_A1': 'F4',
        'O1_A2': 'O1', 'O2_A1': 'O2'
    }
    # Rename non-matching channel names
    raw.rename_channels(mapping)

    # Apply montage (ignore missing channels)
    raw.set_montage(montage, on_missing='ignore')

    # Find spatial layout
    layout = mne.find_layout(raw.info)

    # Apply a 5th-order band-pass filter (0.3–40 Hz)
    raw.filter(l_freq=0.3, h_freq=40, method='iir',
               iir_params={'order': 5, 'ftype': 'butter', 'btype': 'band'})
    print("Applied band-pass filter (0.3–40 Hz)")

    # Create sleep stage annotations — mark only when the stage changes
    onsets = [0]
    descriptions = [str(label[0])]
    for i in range(1, len(label)):
        if label[i] != label[i - 1]:
            onsets.append(i * 30)  # Each epoch represents 30 seconds
            descriptions.append(str(label[i]))

    duration = np.diff(onsets + [len(label) * 30])  # Compute duration of each annotation
    annotations = mne.Annotations(onset=onsets, duration=duration, description=descriptions)
    raw.set_annotations(annotations)


channels = ['C3_A2', 'C4_A1', 'F3_A2', 'F4_A1', 'O1_A2', 'O2_A1']

def read_psg(path_Extracted, sub_id, resample=3000):  # 100 Hz * window_size = 30 s
    psg = scio.loadmat(os.path.join(path_Extracted, 'subject%d.mat' % (sub_id)))
    psg_use = []
    for c in channels:
        psg_use.append(
            np.expand_dims(signal.resample(psg[c], resample, axis=-1), 1))
    psg_use = np.concatenate(psg_use, axis=1)
    return psg_use

def read_label(path_RawData, sub_id, ignore=30):
    label = []
    with open(os.path.join(path_RawData, '%d/%d_1.txt' % (sub_id, sub_id))) as f:
        s = f.readline()
        while True:
            a = s.replace('\n', '')
            label.append(int(a))
            s = f.readline()
            if s == '' or s == '\n':
                break
    # Remove last 30 labels due to data misalignment or incomplete recording
    return np.array(label[:-ignore])

def main(args):
    path_Extracted = args.root_folder + 'ExtractedChannels/'
    path_RawData = args.root_folder + 'RawData/'
    sub_num = 100

    for sub in range(1, sub_num + 1):
        print('Subject', sub, 'of', sub_num)

        psg = read_psg(path_Extracted, sub)
        label = read_label(path_RawData, sub)

        print('Subject', sub, ':', label.shape, psg.shape)
        assert len(label) == len(psg)

        # In ISRUC: 0-Wake, 1-N1, 2-N2, 3-N3, 5-REM → map REM (5) to 4 for consistency
        label[label == 5] = 4

        preprocess_EEG(psg, label, sub, out_folder=args.out_folder)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_folder', type=str, default='/path/to/edf/')
    parser.add_argument('--out_folder', type=str, default='/path/to/save/fif/')
    args = parser.parse_args()
    main(args)

    # Example:
    # python3 preprocess_isruc.py \
    #   --root_folder /disk1/nfs/ihui/SeqCLR_data/ISRUC_S1/ \
    #   --out_folder /disk1/nfs/ihui/SeqCLR_data/Preprocess_ISRUC_S1_New/

    # Raw: /disk1/nfs/ihui/SeqCLR_data/ISRUC_S1/RawData/
    # Output: /disk1/nfs/ihui/SeqCLR_data/Preprocess_ISRUC_S1/
