# Crop Disease Prediction

An end-to-end deep learning application that analyzes photos of plant leaves and predicts the crop type and the disease affecting it. Built for precision agriculture: a farmer or agronomist can upload a leaf photo and get an instant diagnosis with confidence scores and practical advice.

## Live app

The project ships with an interactive **Gradio** web app (`app.py`). Upload a leaf photo and the model returns the top-3 predictions plus a short diagnosis and care advice.

## Model

- **Architecture:** MobileNetV2 (ImageNet pre-trained backbone, frozen) + a custom classification head (GlobalAveragePooling -> Dense 256 -> Dropout -> Dense 38 softmax).
- **Input:** 128x128 RGB leaf image.
- **Training:** transfer learning with on-graph data augmentation (random flip, rotation, zoom), Adam optimizer, early stopping on validation accuracy.
- **Framework:** TensorFlow / Keras.

## Dataset

- **PlantVillage** (Hugging Face mirror, CC0), 54,305 leaf images across **38 classes** (14 crops, healthy + diseased states).
- Split: 39,110 train / 4,346 validation / 10,849 held-out test.

## Results (genuine, on the held-out test set)

| Metric | Value |
|---|---|
| Test accuracy | **92.13%** |
| Test loss | 0.2343 |
| Macro F1 | 0.898 |
| Weighted F1 | 0.920 |

The training notebook also produces a full 38-class classification report, a confusion-matrix heatmap, and sample prediction grids on real test images.

## Repository contents

| File | Description |
|---|---|
| `train.py` | Reproducible training script: loads the dataset, builds and trains the model, saves `crop_disease_classifier.keras` and `class_names.json`. |
| `app.py` | Standalone deployable Gradio app. |
| `01_crop_disease_prediction.ipynb` | Full end-to-end notebook with data loading, training, evaluation and visuals. |
| `requirements.txt` | Python dependencies. |

> The trained model file (`crop_disease_classifier.keras`, ~13.7 MB) and `class_names.json` are produced by running `train.py`. They are not committed to keep the repo lightweight.

## Run locally

```bash
pip install -r requirements.txt

# 1) train the model (produces crop_disease_classifier.keras + class_names.json)
python train.py

# 2) launch the web app
python app.py
```

Then open the local URL Gradio prints (usually http://127.0.0.1:7860).

Training on a T4 GPU takes roughly 20 minutes for 10 epochs. If you already have the two artifact files, you can skip step 1 and run `app.py` directly.

## Deploy to Hugging Face Spaces

1. Create a new Space (SDK: **Gradio**).
2. Upload `app.py`, `requirements.txt`, `crop_disease_classifier.keras`, and `class_names.json`.
3. The Space builds automatically and serves the app publicly.

## Notes

- Predictions are a decision-support aid, not a substitute for a professional agronomist.
- The model was trained from scratch for this project; libraries are used but code was not copied from other projects.
