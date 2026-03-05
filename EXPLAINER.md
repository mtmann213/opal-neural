# Opal-Neural Technical Explainer

This document outlines the core concepts and mechanics of the **Opal-Neural** AI-Native RF pipeline.

## 1. The Anatomy of an RF Sample (I/Q Data)
Signals in RF are complex numbers: `I` (In-phase) and `Q` (Quadrature).
- **The Data Loader:** Extracts these samples from HDF5 and reshapes them into `(128, 2)`.
- **The Window:** Instead of analyzing a single sample, we analyze a "window" of 128 samples. This allows the neural network to "see" patterns, like the phase shifts of BPSK or the constellation points of QPSK.

## 2. Why a 1D-CNN?
- **Convolutional Neural Networks (CNNs)** excel at pattern recognition.
- **1D Convolution:** We use 1D instead of 2D because RF signals are temporal sequences. The kernel (filter) slides over the 128 samples to find features like edges, shifts, and repetitions in the waveform.
- **Global Average Pooling:** This reduces the spatial dimensions, making the model more robust to signal offsets and reducing compute cost for real-time inference.

## 3. The GNU Radio 3.10 Bridge
The most critical part of this project is the `gr_neural_block.py`.
- **Embedded Python Block:** GNU Radio 3.10 allows you to write custom signal processing blocks in Python.
- **The Lifecycle:**
    - `__init__`: The model (`.h5`) is loaded into RAM once when you start the flowgraph.
    - `work()`: This is the high-speed loop. For every incoming block of data, it calls `model.predict()`.
- **Input Syncing:** In GRC, we use a `Stream to Vector` block set to `128`. This ensures that the Python block receives exactly one "window" of data at a time, preventing data corruption and alignment errors.

## 4. Why Mock Data?
Training on the 20GB RadioML 2018.01A dataset is compute-intensive.
- The `mock_data_generator.py` uses basic trigonometry to create synthetic BPSK and QPSK signals.
- This allows you to verify that your training code (`model_train.py`) and your deployment code (`gr_neural_block.py`) are structurally correct before you commit hours of GPU time.

## 5. Deployment Checklist
- [ ] **Phase 1:** Train on high-SNR samples (>10dB).
- [ ] **Phase 2:** Export `.h5` model to `models/`.
- [ ] **Phase 3:** Update the `model_path` in your GRC Embedded Python Block.
- [ ] **Phase 4:** Attach a `QT GUI Vector Sink` to visualize classification probabilities in real-time.
