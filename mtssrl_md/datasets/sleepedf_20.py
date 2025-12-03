import mne
import os
import glob
import argparse
import numpy as np

def preprocess_EEG(file, out_folder=None):

    raw = mne.io.read_raw_edf(file, stim_channel='Event marker', preload=True)
    file_split = file.split('/')
    subject = file_split[-1][:5]
    session = file_split[-1][5:7]
    file_path = '/'.join(file_split[:-1])
    
    # 1) Read EDF and load the corresponding hypnogram
    anno_path = glob.glob(f'{file_path}/{subject}{session}*-Hypnogram.edf')[0]
    annot_train = mne.read_annotations(anno_path)
    raw.set_annotations(annot_train, emit_warning=False)

    # 2) Filter out "Movement time" and keep only valid sleep stages;
    #    remove all annotations not included in events_dict.
    events_dict = {
        'Sleep stage W': 0,
        'Sleep stage 1': 1,
        'Sleep stage 2': 2,
        'Sleep stage 3': 3,
        'Sleep stage 4': 3,
        'Sleep stage R': 4
    }
    orig_descs     = np.array(raw.annotations.description)
    orig_onsets    = raw.annotations.onset
    orig_durations = raw.annotations.duration

    mask = np.array([d in events_dict for d in orig_descs])
    filtered_annot = mne.Annotations(
        onset       = orig_onsets[mask],
        duration    = orig_durations[mask],
        description = orig_descs[mask].tolist()
    )
    raw.set_annotations(filtered_annot, emit_warning=False)

    sleep_stages = ['Sleep stage 1', 'Sleep stage 2', 'Sleep stage 3',
                    'Sleep stage 4', 'Sleep stage R']
    annotations = raw.annotations
    sleep_mask = np.array([desc in sleep_stages for desc in annotations.description])
    sleep_onsets = annotations.onset[sleep_mask]

    if len(sleep_onsets) > 0:
        tmin = sleep_onsets[0] - 30 * 60     # 30 minutes before first sleep epoch
        tmax = sleep_onsets[-1] + 30 * 60    # 30 minutes after last sleep epoch
        tmin = max(tmin, raw.times[0])
        tmax = min(tmax, raw.times[-1])
        raw.crop(tmin=tmin, tmax=tmax)

    available_descriptions = set(raw.annotations.description)

    events_dict = {
        'Sleep stage W': 0, 'Sleep stage 1': 1, 'Sleep stage 2': 2,
        'Sleep stage 3': 3, 'Sleep stage 4': 3, 'Sleep stage R': 4
    }
    events = mne.events_from_annotations(
        raw, event_id=events_dict, chunk_duration=30
    )[0]
    print('events: ', events)

    if len(events) == 0:
        raise ValueError("No matching events found.")
    labels, counts = np.unique(events[:, 2], return_counts=True)

    # Select the target channels from PSG
    picks = mne.pick_channels(
        raw.info['ch_names'], include=['EEG Fpz-Cz', 'EEG Pz-Oz', 'EMG submental']
    )
    raw.pick(picks)

    # Set the standard 10–20 montage
    montage = mne.channels.make_standard_montage('standard_1020')

    mapping = {
        'EEG Fpz-Cz': 'Fpz',
        'EEG Pz-Oz': 'Pz',
        'EMG submental': 'EMG'
    }
    # Rename channel names for compatibility
    raw.rename_channels(mapping)

    # Apply montage (ignore missing channels)
    raw.set_montage(montage, on_missing='ignore')

    # Find spatial layout
    layout = mne.find_layout(raw.info)

    # Apply 5th-order band-pass filter (0.3–40 Hz)
    raw.filter(l_freq=0.3, h_freq=40, method='iir',
               iir_params={'order': 5, 'ftype': 'butter', 'btype': 'band'})
    print("Applied band-pass filter (0.3–40 Hz)")

    # Save processed file
    out_path = f'{out_folder}{subject}/'
    os.makedirs(out_path, exist_ok=True)
    raw.save(f'{out_path}{subject}{session}_raw.fif', overwrite=True)

    # Count class occurrences for this file
    labels, counts = np.unique(events[:, 2], return_counts=True)
    return dict(zip(labels, counts))  # Return label:count dictionary


def main(args):
    root_folder = args.root_folder + '*-PSG.edf'

    subjects = glob.glob(root_folder)
    total_counts = {}

    for i, subject in enumerate(subjects):
        print('Subject', i + 1, 'of', len(subjects))
        file_counts = preprocess_EEG(subject, out_folder=args.out_folder)

        # Accumulate total statistics across all files
        for label, count in file_counts.items():
            total_counts[label] = total_counts.get(label, 0) + count

    # Convert label indices back to descriptive names
    event_id = {
        'Sleep stage W': 0, 'Sleep stage 1': 1, 'Sleep stage 2': 2,
        'Sleep stage 3': 3, 'Sleep stage 4': 3, 'Sleep stage R': 4
    }
    inverse_event_dict = {v: k for k, v in event_id.items()}

    print("\n📊 Overall statistics across all files:")
    total_epochs = sum(total_counts.values())
    for label, count in sorted(total_counts.items()):
        name = inverse_event_dict.get(label, f"Unknown({label})")
        ratio = count / total_epochs * 100
        print(f"  {name:16s} ({label}): {count:4d} epochs ({ratio:.2f}%)")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_folder', type=str, default='/path/to/edf/')
    parser.add_argument('--out_folder', type=str, default='/path/to/save/fif/')
    args = parser.parse_args()
    main(args)
