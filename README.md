# Project Opal-Neural: AI-Native RF Sandbox

Opal-Neural is a standalone development environment for training and deploying deep learning models for Radio Frequency (RF) signal classification. It is designed as a modular precursor to **Project Opal Vanguard**, focusing on the integration of TensorFlow-based 1D-CNNs into GNU Radio 3.10.

## 🚀 Quick Start (Mock Mode)
If you are on a low-compute machine, follow these steps to verify the pipeline:
1. **Setup Environment:** `pip install -r requirements.txt`
2. **Generate Mock Data:** `python3 mock_data_generator.py`
3. **Train Model:** `python3 model_train.py`
4. **Verify Inference:** `python3 test_inference.py`

## 📡 Production Workflow (RadioML 2018.01A)
1. **Data Sourcing:** Download the [DeepSig RadioML 2018.01A](https://www.deepsig.ai/datasets) dataset.
2. **Data Preparation:** Place the HDF5 file in `data/` and run `python3 data_loader.py`.
3. **Training:** Run `python3 model_train.py`. The script will detect the processed `.npy` files and train the real classifier.
4. **Deployment:** Open GNU Radio Companion and use `gr_neural_block.py` within an Embedded Python Block.

## 🐳 Docker Deployment (Recommended for High-Compute)

To ensure environment parity across machines, use Docker:
1. **Build Container:** `docker compose build`
2. **Train (Mock Mode):** `docker compose up`
3. **Train (Production):** 
   - Ensure the RadioML HDF5 file is in `./data/`.
   - Run: `docker compose run opal-trainer python3 data_loader.py && docker compose up`

*Note: For GPU acceleration, ensure the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) is installed.*

## 📂 Project Structure
- `data/`: Local storage for datasets (ignored by git).
- `models/`: Exported Keras/TensorFlow model binaries (ignored by git).
- `data_loader.py`: Handles high-volume HDF5 parsing, SNR filtering, and window slicing.
- `model_train.py`: Defines the 1D-CNN architecture and executes the training loop.
- `mock_data_generator.py`: Generates synthetic BPSK/QPSK signals for CI/CD and low-compute testing.
- `gr_neural_block.py`: The bridge to GNU Radio 3.10.
- `test_inference.py`: A utility to verify model performance on local data.

## 🛠 Technical Specifications
- **Input:** I/Q data reshaped to `(Batch, 128, 2)`.
- **Architecture:** 1D Convolutional Neural Network (CNN).
- **Target SNR:** Filtered for >10dB to ensure initial convergence.
- **Integration:** GNU Radio 3.10 Sync Block.
