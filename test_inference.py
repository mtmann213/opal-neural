import tensorflow as tf
import numpy as np
import os

def test_model():
    model_path = 'models/signal_classifier_v1.h5'
    data_path = 'data/X_processed.npy'
    label_path = 'data/Y_processed.npy'
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}. Train it first using mock data.")
        return

    # Load model
    model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")

    # Load a few test samples
    X = np.load(data_path)[:10]
    Y_true = np.load(label_path)[:10]

    # Predict
    predictions = model.predict(X)
    
    classes = ['BPSK', 'QPSK']
    
    print("\n--- Inference Results ---")
    for i in range(len(X)):
        pred_idx = np.argmax(predictions[i])
        true_idx = np.argmax(Y_true[i])
        confidence = predictions[i][pred_idx] * 100
        
        status = "PASS" if pred_idx == true_idx else "FAIL"
        print(f"Sample {i}: True={classes[true_idx]}, Pred={classes[pred_idx]} ({confidence:.2f}%) [{status}]")

if __name__ == "__main__":
    test_model()
