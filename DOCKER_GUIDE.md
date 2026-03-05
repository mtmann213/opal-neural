# 🐳 Beginner's Guide to Docker for Opal-Neural

If you are new to Docker, think of it as a "Digital Shipping Container." It packages all the complex libraries (TensorFlow, HDF5, Python) into one box that runs exactly the same on your laptop as it does on a high-power server.

## 1. Prerequisites (Install These First)
Before starting, ensure you have these two tools installed on your machine:
1. **Docker Desktop** (or Docker Engine on Linux): [Download here](https://docs.docker.com/get-docker/)
2. **Docker Compose**: Usually comes with Docker Desktop. On Linux, install `docker-compose-plugin`.

---

## 2. Testing on Your Laptop (Mock Mode)
Since your laptop has limited compute, we use "Mock Mode" to verify everything is working without needing the 20GB dataset.

### Step 1: Build the Container
This "assembles" your digital container. Run this from inside the `opal-neural` folder:
```bash
docker compose build
```

### Step 2: Run the Training
This starts the container, generates 1,000 fake signals, and trains the model:
```bash
docker compose up
```
*Wait for it to finish. You will see "Model saved to models/signal_classifier_v1.h5" in your terminal.*

---

## 3. Production Training (Capable Machine)
When you move to a machine with more RAM and a GPU, follow these steps:

### Step 1: Add the Real Data
Place your `GOLD_XYZ_OSC.0001_1024.hdf5` file into the `data/` folder on your machine.

### Step 2: Process the Real Data
Run the data loader inside the container to prepare the HDF5 file:
```bash
docker compose run opal-trainer python3 data_loader.py
```

### Step 3: Start Real Training
Now run the trainer. Docker will automatically detect your GPU if you have the NVIDIA drivers installed:
```bash
docker compose up
```

---

## 4. Common "Newbie" Questions

### "Where is my trained model?"
Even though the training happens *inside* the container, Docker "maps" the folders. Your trained model will appear in your local `models/` folder automatically!

### "How do I stop it?"
Press `Ctrl + C` in your terminal to stop a running container.

### "It says 'Permission Denied' on Linux"
If you get a permission error, you might need to run commands with `sudo` or add your user to the docker group:
```bash
sudo usermod -aG docker $USER
```
*(Then log out and log back in)*

---

## 5. Cheat Sheet
| Command | What it does |
| :--- | :--- |
| `docker compose build` | Initial setup / Updates after code changes. |
| `docker compose up` | Starts the standard training loop. |
| `docker compose down` | Stops everything and cleans up temporary files. |
| `docker compose run opal-trainer bash` | "Go inside" the container to explore files manually. |
