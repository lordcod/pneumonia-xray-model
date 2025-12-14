from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input
import numpy as np

model = load_model("pneumonia_model.keras")

img_path = r"C:\Users\2008d\Downloads\chest-xray-pneumonia\chest_xray\train\NORMAL\NORMAL2-IM-1334-0001.jpeg"

IMG_SIZE = (224, 224)
img = image.load_img(img_path, target_size=IMG_SIZE)
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

pred = model.predict(x)[0][0]

if pred >= 0.5:
    print(f"Pneumonia detected (score={pred:.3f})")
else:
    print(f"Normal (score={pred:.3f})")
