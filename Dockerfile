# Use official TensorFlow image (supports GPU if available)
FROM tensorflow/tensorflow:2.12.0

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory
WORKDIR /app

# Install system dependencies for HDF5 and Signal Processing
RUN apt-get update && apt-get install -y \
    libhdf5-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project
COPY . .

# Default command: run the mock data generator then train
CMD ["bash", "-c", "python3 mock_data_generator.py && python3 model_train.py"]
