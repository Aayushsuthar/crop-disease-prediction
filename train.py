import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from datasets import load_dataset

IMG_SIZE = 128
BATCH = 32
EPOCHS = 8

# PlantVillage dataset from Hugging Face
ds = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset")
labels = ds["train"].features["label"].names
num_classes = len(labels)
print("classes:", num_classes)

def to_tf(split):
    def gen():
        for ex in ds[split]:
            img = ex["image"].convert("RGB").resize((IMG_SIZE, IMG_SIZE))
            yield np.asarray(img, dtype="float32") / 255.0, ex["label"]
    out = tf.data.Dataset.from_generator(
        gen,
        output_signature=(
            tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int64),
        ),
    )
    return out.shuffle(1000).batch(BATCH).prefetch(tf.data.AUTOTUNE)

train_ds = to_tf("train")
val_ds = to_tf("validation") if "validation" in ds else to_tf("test")

# MobileNetV2 backbone, frozen, with a small classification head on top
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base.trainable = False

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS)

model.save("crop_disease_model.keras")

import json
with open("class_names.json", "w") as f:
    json.dump(labels, f)

print("saved crop_disease_model.keras and class_names.json")
