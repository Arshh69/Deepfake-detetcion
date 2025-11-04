# train_model.py
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # hide TF logs

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# -----------------------------
# Dataset paths
# -----------------------------
train_dir = r"C:\Users\ASUS\OneDrive\Desktop\deepfake\dataset\train"
val_dir = r"C:\Users\ASUS\OneDrive\Desktop\deepfake\dataset\test"

# -----------------------------
# Data generators (for loading images)
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)
val_datagen = ImageDataGenerator(rescale=1.0/255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=4,
    class_mode='binary'
)
val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=4,
    class_mode='binary'
)

# -----------------------------
# Model definition
# -----------------------------
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base layers

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# -----------------------------
# Compile and train
# -----------------------------
model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=5  # you can increase later
)

# -----------------------------
# Save model
# -----------------------------
model.save(r"C:\Users\ASUS\OneDrive\Desktop\deepfake\deepfake_model.keras")

print("\n✅ Training complete! Model saved as deepfake_model.keras")
