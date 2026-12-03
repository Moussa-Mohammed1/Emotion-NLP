import os

# Keras 3 runs on JAX here (no TensorFlow wheels for this Python version).
os.environ.setdefault("KERAS_BACKEND", "jax")
