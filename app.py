import gradio as gr, numpy as np, json, tensorflow as tf
from PIL import Image

IMG_SIZE = 128
model = tf.keras.models.load_model("crop_disease_classifier.keras")
class_names = json.load(open("class_names.json"))


def pretty_name(raw):
    parts = raw.split("___")
    return parts[0].replace("_", " ") + " - " + (parts[1].replace("_", " ") if len(parts) > 1 else "unknown")


def advice_for(raw):
    if "healthy" in raw.lower():
        return "Healthy leaf. Keep monitoring, balanced watering and good airflow."
    return "Disease signs detected. Remove affected leaves, avoid overhead watering, improve airflow, apply a suitable treatment; consult a local agronomist for dosage."


def predict_disease(img):
    img = Image.fromarray(img).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, 0)
    probs = model.predict(arr, verbose=0)[0]
    top3 = probs.argsort()[-3:][::-1]
    confidences = {pretty_name(class_names[i]): float(probs[i]) for i in top3}
    best_raw = class_names[int(np.argmax(probs))]
    return confidences, pretty_name(best_raw) + "\n\n" + advice_for(best_raw)


demo = gr.Interface(
    fn=predict_disease,
    inputs=gr.Image(type="numpy", label="Upload a leaf photo"),
    outputs=[
        gr.Label(num_top_classes=3, label="Top predictions"),
        gr.Textbox(label="Diagnosis & advice"),
    ],
    title="Crop Disease Prediction",
    description="Upload a plant-leaf photo. MobileNetV2 trained on PlantVillage (38 classes, ~92% test accuracy) predicts the crop and disease.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
