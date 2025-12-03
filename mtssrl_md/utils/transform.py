import torch
import random
import numpy as np
from scipy import signal
from scipy.signal import filtfilt, butter, sosfiltfilt

aug_map = {
    0: "time_shift",
    1: "amp_scale",  
    2: "dc_shift",  
    3: "zero_mask",  
    4: "gauss_noise", 
    5: "band_stop", 
}

def augmentation_multichannel(x, aug_selection, window_length, sample_rate):


    channels, length = x.shape
    padding = int((length - window_length) / 2) # 4400-4000=400, 400/2=200
    results = []

    mode = aug_map[aug_selection]

    for channel_data in x:
        if mode == 'time_shift':
            # Time shift
            max_shift = padding 
            shift = np.random.randint(1, max_shift)
            sign = np.random.choice([-1, 1])
            modified_data = channel_data[padding + shift * sign: padding + shift * sign + window_length]
        elif mode == 'amp_scale':
            # Amplitude scaling
            scale = np.random.uniform(0.5, 2)
            modified_data = channel_data[padding:padding+window_length] * scale
        elif mode == 'dc_shift':
            # DC shift
            shift = np.random.uniform(-10, 10)
            modified_data = channel_data[padding:padding+window_length] + shift
        elif mode == 'zero_mask':
            # Zero masking
            max_mask = padding
            mask_length = np.random.randint(1, max_mask)
            mask_start = np.random.randint(0, window_length - mask_length)
            modified_data = channel_data[padding:padding+window_length]
            modified_data[mask_start:mask_start + mask_length] = 0
        elif mode == 'gauss_noise':
            # Gaussian noise
            sigma = np.random.uniform(0, 0.2)
            noise = np.random.normal(0, sigma, size=window_length)
            modified_data = channel_data[padding:padding+window_length] + noise
        elif mode == 'band_stop':
            # Band stop filter
            fs = sample_rate  # Sample frequency
            if sample_rate == 100:
                center = np.random.uniform(2.8, 47.5)
            elif sample_rate == 200:
                center = np.random.uniform(2.8, 82.5)
            width = 2.5

            low = max((center - width / 2), 1e-6)  
            high = min((center + width / 2), fs / 2 - 1e-6)  

            if high > low:
                sos = butter(5, [low, high], btype='bandstop', fs=fs, output='sos')
                modified_data = sosfiltfilt(sos, channel_data[padding:padding+window_length])
            else:
                modified_data = channel_data[padding:padding+window_length]

        results.append(modified_data)

    augmented_data = np.stack(results, axis=0)
    return torch.tensor(augmented_data)

