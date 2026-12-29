import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

dataset = Path(__file__).parent / "dataset" / "raw" / "s01"

fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, sharey=True)

for ax, son in zip(axes, ["son1", "son2", "son3"]):

    # Lecture des mesures
    df = pd.read_csv(dataset / f"s01_{son}_t02.csv")
    t = df["t_us"].to_numpy() / 1e6
    z = df["az_g"].to_numpy()

    # Frequence d'echantillonnage
    N = len(z)
    Fe = (N - 1) / (t[-1] - t[0])

    # Suppression de la composante continue
    z = z - np.mean(z)

    # Fenetre de Hann et FFT
    w = np.hanning(N)
    f = np.fft.rfftfreq(N, d=1/Fe)
    A = 2 * np.abs(np.fft.rfft(z * w)) / np.sum(w)
    A[0] /= 2
    if N % 2 == 0:
        A[-1] /= 2

    # Recherche du pic dominant au-dessus de 0,5 Hz
    indices = np.where(f >= 0.5)[0]
    pic = indices[np.argmax(A[indices])]

    print(f"{son} : {f[pic]:.2f} Hz")

    ax.plot(f, A * 1000)
    ax.set_title(son)
    ax.set_ylabel("Amplitude (mg)")
    ax.grid(True)

axes[-1].set_xlabel("Frequence (Hz)")
plt.tight_layout()
plt.show()
