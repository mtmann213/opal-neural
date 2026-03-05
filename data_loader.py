import h5py
import numpy as np
import os

def load_radioml_2018(file_path, snr_threshold=10, target_mods=['BPSK', 'QPSK']):
    """
    Loads DeepSig RadioML 2018.01A HDF5 dataset and filters for high SNR.
    
    Args:
        file_path (str): Path to GOLD_XYZ_OSC.0001_1024.hdf5
        snr_threshold (int): Minimum SNR (dB) to include.
        target_mods (list): List of modulation types to filter for.
        
    Returns:
        X (numpy.ndarray): Reshaped I/Q data (N, 128, 2)
        Y (numpy.ndarray): One-hot encoded labels
    """
    print(f"Opening {file_path}...")
    with h5py.File(file_path, 'r') as f:
        # X shape: (samples, 1024, 2)
        # Y shape: (samples, 24)
        # Z shape: (samples, 1) - SNR
        
        X_all = f['X'][:]
        Y_all = f['Y'][:]
        Z_all = f['Z'][:]
        
        # RadioML 2018.01A has 24 modulation classes. 
        # Mod names can usually be found in documentation or derived.
        # This list corresponds to the 2018 dataset order.
        all_mods = [
            'OOK', '4ASK', '8ASK', 'BPSK', 'QPSK', '8PSK', '16PSK', '32PSK',
            '16APSK', '32APSK', '64APSK', '128APSK', '16QAM', '32QAM', '64QAM',
            '128QAM', '256QAM', 'AM-SSB-WC', 'AM-SSB-SC', 'AM-DSB-WC', 'AM-DSB-SC',
            'FM', 'GMSK', 'OQPSK'
        ]
        
        # Find indices of target modulations
        mod_indices = [all_mods.index(m) for m in target_mods]
        
        # Filtering for SNR and Modulations
        # Z is (N, 1). We check SNR > threshold.
        # Y is (N, 24). We check if the active index is in our mod_indices.
        
        mask = (Z_all[:, 0] >= snr_threshold) & (np.argmax(Y_all, axis=1) == mod_indices[0]) # Simplified for BPSK/QPSK
        # Re-apply correctly for multiple target_mods
        mask = (Z_all[:, 0] >= snr_threshold) & np.isin(np.argmax(Y_all, axis=1), mod_indices)
        
        X_filtered = X_all[mask]
        Y_filtered = Y_all[mask][:, mod_indices] # Narrow labels to our target classes
        
        # Dataset 2018.01A has 1024-sample windows. 
        # Requirement: Slice/Reshape into (Batch, 128, 2)
        # Take the first 128 samples for each window (or slice middle)
        X_128 = X_filtered[:, :128, :]
        
        print(f"Loaded {X_128.shape[0]} samples.")
        print(f"Shape: {X_128.shape}")
        
        return X_128, Y_filtered

if __name__ == "__main__":
    # Example usage (assuming dataset is present)
    data_path = 'data/2018.01/GOLD_XYZ_OSC.0001_1024.hdf5'
    if os.path.exists(data_path):
        X, Y = load_radioml_2018(data_path)
        np.save('data/X_processed.npy', X)
        np.save('data/Y_processed.npy', Y)
    else:
        print(f"Data file not found at {data_path}. Please download it manually.")
