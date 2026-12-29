import json
from pathlib import Path
import tflite_tools as tt

root = Path(__file__).parent
models = root / "models"
firmware = root.parent / "3-Inference_Arduino"

config = json.loads((models / "config.json").read_text())
model = (models / "model_int8.tflite").read_bytes()

# Conversion du modele en tableau C++
(firmware / "model_data.h").write_text(
    tt.c_array(model, "g_model", "model_int8.tflite"),
    encoding="utf-8"
)

def c_array(values):
    return "{" + ", ".join(f"{float(v):.9e}f" for v in values) + "}"

labels = "{" + ", ".join(json.dumps(s) for s in config["labels"]) + "}"

params = [
    "#pragma once",
    'constexpr char kModelVersion[] = "vibrations-v1";',
    "constexpr int kNumClasses = 3;",
    "constexpr int kWindowSize = 256;",
    "constexpr int kHop = 128;",
    "constexpr float kSamplingHz = 120.4f;",
    "constexpr float kMinConfidence = 0.60f;",
    "constexpr float kMinRmsMg = 1.0f;",
    "const char* const kLabels[kNumClasses] = " + labels + ";",
    "const float kMean[4] = " + c_array(config["mean"]) + ";",
    "const float kStd[4] = " + c_array(config["std"]) + ";"
]

(firmware / "model_params.h").write_text(
    "\n".join(params) + "\n",
    encoding="utf-8"
)

print("model_data.h genere")
print("model_params.h genere")
