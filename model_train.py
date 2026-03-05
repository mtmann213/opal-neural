import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os

def create_1d_cnn(input_shape=(128, 2), num_classes=2):
    """
    Builds a 1D-CNN optimized for real-time inference on signal windows.
    """
    model = models.Sequential([
        # Input: (128, 2)
        layers.Conv1D(64, kernel_size=7, activation='relu', input_shape=input_shape, padding='same'),
        layers.MaxPooling1D(pool_size=2),
        
        layers.Conv1D(128, kernel_size=5, activation='relu', padding='same'),
        layers.MaxPooling1D(pool_size=2),
        
        layers.Conv1D(256, kernel_size=3, activation='relu', padding='same'),
        layers.GlobalAveragePooling1D(),
        
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    
    return model

def train_and_save():
    # Attempt to load processed data
    if os.path.exists('data/X_processed.npy') and os.path.exists('data/Y_processed.npy'):
        X = np.load('data/X_processed.npy')
        Y = np.load('data/Y_processed.npy')
        
        # Split into train/test
        from sklearn.model_selection import train_test_split
        X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
        
        # Create and train
        model = create_1d_cnn(num_classes=Y.shape[1])
        model.summary()
        
        model.fit(X_train, Y_train, epochs=10, batch_size=32, validation_data=(X_test, Y_test))
        
        # Save model
        model.save('models/signal_classifier_v1.h5')
        print("Model saved to models/signal_classifier_v1.h5")
    else:
        print("Processed data not found. Please run data_loader.py first.")

if __name__ == "__main__":
    train_and_save()
