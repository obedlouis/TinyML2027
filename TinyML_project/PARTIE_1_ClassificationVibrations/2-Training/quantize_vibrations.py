import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
import tflite_tools as tt

root = Path(__file__).parent
models = root / "models"

config = json.loads((models / "config.json").read_text())

df = pd.read_csv(root / "dataset" / "features.csv")
trial = df.recording_id.str.extract(r"_t(\d+)$")[0].astype(int)

X = df[config["features"]].to_numpy()
X = ((X - config["mean"]) / config["std"]).astype(np.float32)

y = df.condition.map({
    c: i for i, c in enumerate(config["labels"])
}).to_numpy()

# Calibration avec les donnees d'entrainement uniquement
calibration = X[trial <= 3]
X_test = X[trial == 5]
y_test = y[trial == 5]

model = tf.keras.models.load_model(
    models / "model_vibrations.keras", compile=False
)

fp32 = (models / "model_vibrations.tflite").read_bytes()
int8 = tt.convert_int8(model, calibration)

report = tt.inspect(int8)
tt.check_int8(report)
tt.check_tflm_compatible(report)

(models / "model_int8.tflite").write_bytes(int8)

pred32 = tt.run(fp32, X_test)["y"].argmax(axis=1)
pred8 = tt.run(int8, X_test)["y"].argmax(axis=1)

print("Taille FP32 :", len(fp32), "octets")
print("Taille INT8 :", len(int8), "octets")
print("Accuracy FP32 :", np.mean(pred32 == y_test))
print("Accuracy INT8 :", np.mean(pred8 == y_test))
print("Accord FP32 / INT8 :", np.mean(pred32 == pred8))
print("Operateurs :", report.ops)
print("Entree :", report.inputs)
print("Sortie :", report.outputs)
