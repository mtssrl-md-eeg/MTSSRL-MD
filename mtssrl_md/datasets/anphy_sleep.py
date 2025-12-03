import mne
import os
import glob
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

def preprocess_EEG(file, out_folder=None):
    # Original preprocess_EEG function content
    file_split = file.split('/')
    subject = file_split[-1][:-4]
    print(f'Processing subject: {subject}')

    raw = mne.io.read_raw_edf(file, preload=True)

    # Ensure sampling rate is valid
    if raw.info['sfreq'] < 90:
        raise ValueError(f"{subject}: Sampling rate is too low to process.")

    # Read annotation file (.txt)
    annotations = []
    anno_file = file[:-4] + '.txt'
    with open(anno_file, 'r') as f:
        for line in f:
            parts = line.split()
            label = parts[0]      # Annotation label
            onset = float(parts[1])   # Start time
            duration = float(parts[2]) # Duration
            annotations.append((onset, duration, label))

    # Convert annotations into an MNE Annotation object
    onsets, durations, descriptions = zip(*annotations)

    annotations = mne.Annotations(
        onset=np.array(onsets),
        duration=np.array(durations),
        description=list(descriptions)
    )

    # Add annotations to the raw object
    raw.set_annotations(annotations)

    print("Annotations:", raw.annotations)
    print("Annotations onsets:", raw.annotations.onset)
    print("Annotations durations:", raw.annotations.duration)
    print("Annotations descriptions:", raw.annotations.description)

    available_descriptions = set(raw.annotations.description)
    print("Available annotation descriptions:", available_descriptions)

    # Remove '-REF' in channel names and update raw.info['ch_names']
    new_ch_names = {ch_name: ch_name.replace('-Ref', '') for ch_name in raw.info['ch_names']}
    raw.rename_channels(new_ch_names)

    # Convert 'Z' in channel names to lowercase 'z'
    updated_channel_names = {ch_name: ch_name.replace('Z', 'z') for ch_name in raw.info['ch_names']}
    raw.rename_channels(updated_channel_names)

    # Channel renaming mapping
    channel_mapping = {
        'FPz': 'Fpz',
    }
    # Apply channel renaming
    raw.rename_channels(channel_mapping)

    # Select channels of interest
    selected_channels = ['C3', 'C4', 'Cz', 'O1', 'O2', 'P3', 'P4', 'Pz', 'F3', 'F4', 'Fpz']
    raw.pick(selected_channels)

    # Apply standard montage and ignore missing channels
    montage = mne.channels.make_standard_montage('standard_1020')
    raw.set_montage(montage, on_missing='ignore')

    # Find spatial layout
    layout = mne.find_layout(raw.info)

    events_dict = {'L': -1, 'W': 0, 'N1': 1, 'N2': 2, 'N3': 3, 'R': 4}
    events = mne.events_from_annotations(raw, event_id=events_dict)[0]
    print('events: ', events)

    if len(events) == 0:
        raise ValueError("No matching events found.")

    labels, counts = np.unique(events[:, 2], return_counts=True)
    print("Unique events:", labels)
    print("Event counts:", counts)

    # Resample to 100Hz
    print(f"Original sampling rate: {raw.info['sfreq']} Hz")
    raw.resample(100)
    print(f"Resampled to: {raw.info['sfreq']} Hz")

    # Apply band-pass filtering
    raw.filter(
        l_freq=0.3, 
        h_freq=40,
        method='iir',
        iir_params={'order': 5, 'ftype': 'butter', 'btype': 'band'}
    )

    # Save the processed file
    out_path = f'{out_folder}{subject}/'
    os.makedirs(out_path, exist_ok=True)
    raw.save(f'{out_path}{subject}_raw.fif', overwrite=True)
    print(f"Saved preprocessed data for {subject} to {out_path}")


def main(args):
    # Search for all EDF files
    root_folder = os.path.join(args.root_folder, '**', '*.edf')
    subjects = glob.glob(root_folder, recursive=True)

    max_workers = 4

    # Parallel processing of each file
    # os.cpu_count()
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(preprocess_EEG, subject, args.out_folder): subject 
            for subject in subjects
        }

        for future in as_completed(futures):
            subject = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"Error processing {subject}: {e}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_folder', type=str, default='/path/to/edf/')
    parser.add_argument('--out_folder', type=str, default='/path/to/save/fif/')
    args = parser.parse_args()
    main(args)
