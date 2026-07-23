import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from datasets import load_dataset

IMG_SIZE = 128
BATCH = 32
EPOCHS = 10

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

# light augmentation, runs only during training
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# frozen MobileNetV2 backbone + custom classification head
base = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights="imagenet",
)
base.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = augment(inputs)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)
model = models.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy", patience=3, restore_best_weights=True
)

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=[stop])

model.save("crop_disease_classifier.keras")
with open("class_names.json", "w") as f:
    json.dump(labels, f)

print("saved crop_disease_classifier.keras and class_names.json")
