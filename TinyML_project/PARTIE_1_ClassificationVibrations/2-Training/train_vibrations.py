import json
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

root = Path(__file__).parent
out = root / "models"
out.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(42)

df = pd.read_csv(root / "dataset" / "features.csv")

features = [
    "rms_mg",
    "dominant_hz",
    "energie20_35",
    "energie40_55"
]

labels = ["son1", "son2", "son3"]

df["label"] = df["condition"].map(
    {son: i for i, son in enumerate(labels)}
)

df["trial"] = df["recording_id"].str.extract(
    r"_t(\d+)$"
).astype(int)

train = df[df.trial <= 3]
val = df[df.trial == 4]
test = df[df.trial == 5]

scaler = StandardScaler()
X_train = scaler.fit_transform(train[features]).astype(np.float32)
X_val = scaler.transform(val[features]).astype(np.float32)
X_test = scaler.transform(test[features]).astype(np.float32)

y_train = train["label"].to_numpy()
y_val = val["label"].to_numpy()
y_test = test["label"].to_numpy()

model = tf.keras.Sequential([
    tf.keras.Input(shape=(4,)),
    tf.keras.layers.Dense(16, activation="relu"),
    tf.keras.layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(0.01),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=80,
    batch_size=16,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=12,
            restore_best_weights=True
        )
    ]
)

loss, accuracy = model.evaluate(X_test, y_test)

pred = np.argmax(model.predict(X_test), axis=1)

print("Accuracy test :", accuracy)
print(classification_report(y_test, pred, target_names=labels))
print(confusion_matrix(y_test, pred))

model.save(out / "model_vibrations.keras")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

(out / "model_vibrations.tflite").write_bytes(tflite_model)

config = {
    "features": features,
    "labels": labels,
    "mean": scaler.mean_.tolist(),
    "std": scaler.scale_.tolist(),
    "window_size": 256,
    "step": 128,
    "sampling_hz": 120.4
}

(out / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

print("Taille du modele TFLite :", len(tflite_model), "octets")
