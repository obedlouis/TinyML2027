import json
import numpy as np
import pandas as pd
from pathlib import Path
import tflite_tools as tt

root = Path(__file__).parent
fw = root.parent / "3-Inference_Arduino"
dataset = root / "dataset"
models = root / "models"

config = json.loads((models / "config.json").read_text())
table = pd.read_csv(dataset / "features.csv")
model = (models / "model_int8.tflite").read_bytes()
info = tt.inspect(model).inputs[0]

names, signals, features = [], [], []

for son in config["labels"]:

    name = f"s01_{son}_t05"
    df = pd.read_csv(dataset / "raw/s01" / (name + ".csv"))

    names.append(name)
    signals.append(df.az_g.to_numpy()[:256])

    row = table[table.recording_id == name].iloc[0]
    features.append(row[config["features"]].to_numpy(dtype=float))

X = ((np.array(features) - config["mean"]) /
     config["std"]).astype(np.float32)

Xq = tt.quantize(X, info.scale, info.zero_point)
Yq = tt.run(model, X)["q"]

def matrix(name, typ, data, formatter):

    a = np.asarray(data)

    rows = [
        "  {" + ", ".join(formatter(v) for v in row) + "}"
        for row in a
    ]

    return (
        f"const {typ} {name}[{a.shape[0]}][{a.shape[1]}] = {{\n"
        + ",\n".join(rows) + "\n};\n"
    )

text = "#pragma once\n#include <stdint.h>\n"
text += "constexpr int kNumGolden = 3;\n"
text += "const char* const kGoldenNames[] = {" + ", ".join(
    json.dumps(n) for n in names
) + "};\n"

text += matrix("kGoldenZ", "float", signals,
               lambda v: f"{v:.9e}f")
text += matrix("kGoldenFeat", "float", features,
               lambda v: f"{v:.9e}f")
text += matrix("kGoldenXq", "int8_t", Xq,
               lambda v: str(int(v)))
text += matrix("kGoldenYq", "int8_t", Yq,
               lambda v: str(int(v)))

(fw / "golden.h").write_text(text, encoding="utf-8")

print("golden.h genere : 3 fenetres temoins")
