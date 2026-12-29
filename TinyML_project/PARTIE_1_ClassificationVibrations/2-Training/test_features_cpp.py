import io
import sys
import tempfile
import subprocess
import numpy as np
import pandas as pd
from pathlib import Path

root = Path(__file__).parent
fw = root.parent / "3-Inference_Arduino"
tp = Path(sys.argv[1])

gpp = tp / ".tools/w64devkit/bin/g++.exe"
lib = tp / ".arduino/user/libraries/Arduino_TensorFlowLite/src"

cpp_code = """
#include <iostream>
#include <iomanip>
#include "features.h"

int main() {
    Extractor extractor;
    if (!extractor.begin()) return 1;

    float z[kWindowSize];

    while (std::cin >> z[0]) {
        for (int i = 1; i < kWindowSize; i++) {
            if (!(std::cin >> z[i])) return 2;
        }

        Features f = extractor.compute(z);

        std::cout << std::setprecision(9)
                  << f.rms_mg << " "
                  << f.dominant_hz << " "
                  << f.energie20_35 << " "
                  << f.energie40_55 << "\\n";
    }

    return 0;
}
"""

windows = []
recordings = []

for file in sorted((root / "dataset/raw").glob("*/*_t05.csv")):

    df = pd.read_csv(file)
    z = df.az_g.to_numpy()
    t = df.t_us.to_numpy()
    seq = df.seq.to_numpy()
    dt = np.median(np.diff(t))

    for start in range(0, len(z) - 256 + 1, 128):

        end = start + 256

        if np.any(np.diff(t[start:end]) > 1.5 * dt):
            continue

        if np.any(np.diff(seq[start:end]) != 1):
            continue

        windows.append(z[start:end])
        recordings.append(file.stem)

table = pd.read_csv(root / "dataset/features.csv")
test = table[table.recording_id.str.endswith("_t05")]

assert recordings == test.recording_id.tolist()

cols = [
    "rms_mg",
    "dominant_hz",
    "energie20_35",
    "energie40_55"
]

expected = test[cols].to_numpy()

with tempfile.TemporaryDirectory() as tmp:

    tmp = Path(tmp)
    cpp = tmp / "test.cpp"
    exe = tmp / "test.exe"

    cpp.write_text(cpp_code, encoding="utf-8")

    subprocess.run([
        str(gpp),
        "-std=c++14",
        "-O2",
        "-ffp-contract=off",
        "-I" + str(lib),
        "-I" + str(fw),
        str(cpp),
        str(fw / "kissfft_float.cpp"),
        "-o", str(exe)
    ], check=True)

    inputs = "\n".join(
        " ".join(str(x) for x in window)
        for window in windows
    )

    result = subprocess.run(
        [str(exe)],
        input=inputs,
        capture_output=True,
        text=True,
        check=True
    )

    actual = np.loadtxt(io.StringIO(result.stdout))

errors = np.max(np.abs(actual - expected), axis=0)

print("Nombre de fenetres testees :", len(actual))

for name, error in zip(cols, errors):
    print(name, "- erreur maximale :", error)

np.testing.assert_allclose(
    actual, expected, rtol=0.001, atol=0.005
)

print("TEST C++ / PYTHON : OK")
