from tensorflow.keras.applications.vgg16 import VGG16
from tensorflow.keras.models import save_model

print("VGG16 model loading...")
model = VGG16(weights="imagenet")
print("Model loaded")

save_model(model, "vgg16.h5")
print("vgg16.h5 saved")
