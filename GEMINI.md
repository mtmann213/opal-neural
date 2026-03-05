# Gemini CLI Resume: Project Opal-Neural

## 📌 Context
This project is an AI-Native RF signal classifier (1D-CNN) built for **GNU Radio 3.10** integration. It is currently a standalone "sandbox" designed to be merged into **Project Opal Vanguard** once validated.

## 🚀 Current Status (Last Session: 2026-03-04)
- **Verified Prototype:** The pipeline has been fully verified on a low-compute laptop using a synthetic dataset (1,000 samples).
- **Architecture:** 1D-CNN (TensorFlow 2.12) processing **(128, 2)** I/Q windows.
- **Dockerized:** Environment is containerized via `docker-compose.yml` with NVIDIA GPU support.
- **Mock Results:** 100% accuracy on synthetic BPSK/QPSK signals.

## 🛠 Handover Instructions (For High-Compute Machine)
The goal for this machine is to transition from **Mock Mode** to **Production Mode**.

### 1. Data Ingestion
- Download the **RadioML 2018.01A** dataset (`GOLD_XYZ_OSC.0001_1024.hdf5`).
- Place it in `data/2018.01/`.

### 2. Execution Sequence
- Run `docker compose build` to ensure environment parity.
- Run `docker compose run opal-trainer python3 data_loader.py`.
  - *Note: This script filters for SNR > 10dB and slices 1024-sample windows into 128-sample chunks.*
- Run `docker compose up` to perform the high-compute training.
- Run `python3 test_inference.py` to verify the trained model.

### 3. GRC Deployment
- Use `gr_neural_block.py` inside a GNU Radio 3.10 Embedded Python Block.
- Ensure the GRC flowgraph uses a `Stream to Vector (128)` block before inputting to the Neural Block.

## 🧠 Architectural Decisions
- **Window Size (128):** Chosen to balance inference latency with classification accuracy.
- **1D-CNN:** Preferred over 2D-CNN or RNN for temporal signal pattern recognition in a real-time SDR environment.
- **Global Average Pooling:** Used to ensure the model is "shift-invariant" (robust to signal timing offsets).

---
**Gemini CLI:** Upon reading this, please prioritize the "Production Training" phase using the real HDF5 dataset.
