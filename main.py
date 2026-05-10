from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import numpy as np
import tensorflow as tf

# 1. Define the Custom Layer for Keras to recognize it
class PrimeResonanceLayer(tf.keras.layers.Layer):
    def __init__(self, prime_sequence, resonance_factor=1.0, **kwargs):
        super().__init__(**kwargs)
        self.primes = tf.constant(prime_sequence, dtype=tf.float32)
        self.resonance_factor = tf.constant(resonance_factor, dtype=tf.float32)

    def call(self, inputs):
        expanded = tf.expand_dims(inputs, axis=-1)
        num_primes = tf.shape(self.primes)[0]
        aligned = tf.reshape(self.primes, (1, 1, num_primes))
        resonance = tf.sin((expanded * aligned) * self.resonance_factor)
        return tf.reduce_mean(resonance, axis=-1)

# 2. Load the frozen model
print("Loading PRTA Model Engine...")
model = tf.keras.models.load_model(
    'prta_model.keras', 
    custom_objects={'PrimeResonanceLayer': PrimeResonanceLayer}
)

# Use the exact threshold you locked in during training
LOCKED_THRESHOLD = 0.01156 

app = FastAPI(title="PRTA Industrial Telemetry API")

class TelemetryPayload(BaseModel):
    sensor_data: list[float]

@app.post("/scan")
async def scan_telemetry(payload: TelemetryPayload):
    try:
        raw_data = np.array(payload.sensor_data)
        if len(raw_data) != 50:
             raise HTTPException(status_code=400, detail="Payload must contain exactly 50 timesteps.")

        model_input = raw_data.reshape(1, 50)
        reconstruction = model.predict(model_input, verbose=0)
        mse_loss = float(np.mean(np.square(reconstruction - model_input)))

        is_anomalous = bool(mse_loss > LOCKED_THRESHOLD)

        return {
            "status": "success",
            "mse_loss": round(mse_loss, 5),
            "anomaly_detected": is_anomalous,
            "action": "CRITICAL_ALERT" if is_anomalous else "NOMINAL"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))