import tensorflow as tf
print(tf.__version__)  # должно быть 2.13+
print("GPU available:", tf.config.list_physical_devices('GPU'))
