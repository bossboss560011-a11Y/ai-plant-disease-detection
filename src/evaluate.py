"""
Evaluate the trained model on the held-out test dataset.
"""
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "dataset" / "test"
MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

with open(ROOT / "models" / "class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)

test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="int", shuffle=False, class_names=class_names
)

model = tf.keras.models.load_model(MODEL_PATH)
loss, accuracy = model.evaluate(test_ds, verbose=1)

y_true = np.concatenate([y.numpy() for _, y in test_ds])
probs = model.predict(test_ds, verbose=1)
y_pred = np.argmax(probs, axis=1)

report = classification_report(
    y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
)
with open(RESULTS / "classification_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(9, 7))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(RESULTS / "confusion_matrix.png", dpi=180)
plt.close()

metrics = {
    "test_loss": float(loss),
    "test_accuracy": float(accuracy)
}
with open(RESULTS / "metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print(json.dumps(metrics, indent=2))
print("Saved evaluation files in:", RESULTS)
