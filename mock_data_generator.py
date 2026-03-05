import numpy as np
import os

def generate_mock_data(num_samples=1000):
    """
    Generates synthetic I/Q data (BPSK, QPSK) to test training scripts.
    BPSK: Maps 0/1 to [-1, 1]
    QPSK: Maps 0-3 to [1+1j, 1-1j, -1+1j, -1-1j]
    """
    os.makedirs('data', exist_ok=True)
    
    # 1. BPSK Samples (Random Noise + Signal)
    bpsk_data = np.random.choice([-1, 1], size=(num_samples // 2, 128))
    # Interleave I/Q (Q is zero for pure BPSK baseband, adding noise)
    bpsk_iq = np.stack([bpsk_data, np.random.normal(0, 0.1, (num_samples // 2, 128))], axis=-1)
    bpsk_labels = np.zeros((num_samples // 2, 2))
    bpsk_labels[:, 0] = 1 # BPSK index
    
    # 2. QPSK Samples
    qpsk_symbols = np.array([1+1j, 1-1j, -1+1j, -1-1j])
    qpsk_data = np.random.choice(qpsk_symbols, size=(num_samples // 2, 128))
    qpsk_iq = np.stack([qpsk_data.real, qpsk_data.imag], axis=-1)
    qpsk_labels = np.zeros((num_samples // 2, 2))
    qpsk_labels[:, 1] = 1 # QPSK index
    
    X = np.concatenate([bpsk_iq, qpsk_iq], axis=0).astype(np.float32)
    Y = np.concatenate([bpsk_labels, qpsk_labels], axis=0).astype(np.float32)
    
    # Shuffle
    idx = np.random.permutation(len(X))
    X, Y = X[idx], Y[idx]
    
    np.save('data/X_processed.npy', X)
    np.save('data/Y_processed.npy', Y)
    print(f"Generated {len(X)} mock samples in data/X_processed.npy")

if __name__ == "__main__":
    generate_mock_data()
