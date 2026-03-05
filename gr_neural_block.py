import numpy as np
from gnuradio import gr
import tensorflow as tf
import os

class neural_classifier_block(gr.sync_block):
    """
    Embedded Python Block for Real-time Signal Classification.
    Vector Length: 128 (samples)
    Input: Complex Float32 stream (after conversion to vector)
    Output: Float32 probability stream
    """
    def __init__(self, model_path='/home/tx15/sionna1/opal-neural/models/signal_classifier_v1.h5'):
        gr.sync_block.__init__(
            self,
            name='Neural Signal Classifier',
            in_sig=[(np.float32, 128 * 2)], # Assuming stream-to-vector(128) then interleaved I/Q
            out_sig=[(np.float32, 2)]        # Output probabilities for BPSK, QPSK
        )
        self.model_path = model_path
        self.model = None
        
        if os.path.exists(self.model_path):
            try:
                self.model = tf.keras.models.load_model(self.model_path)
                print(f"Successfully loaded model from {self.model_path}")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print(f"Warning: Model not found at {self.model_path}. Work will be a passthrough.")

    def work(self, input_items, output_items):
        # input_items[0] shape: (n_vectors, 256) where 256 = 128 samples * 2 (I, Q)
        in0 = input_items[0]
        out = output_items[0]
        
        if self.model:
            # Reshape input to (n_vectors, 128, 2)
            # RadioML 2018 format is [samples, 128, 2]
            # Assuming GRC 'Stream to Vector' of 256 (for 128 complex samples interleaved)
            data = in0.reshape(-1, 128, 2)
            
            # Predict
            preds = self.model.predict(data, verbose=0)
            
            # Write to output
            out[:] = preds
        else:
            # Fallback (zero output)
            out[:] = np.zeros(out.shape)
            
        return len(output_items[0])
