import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

root = Path(__file__).parent
dataset = root / "dataset"
out = root.parent / "doc" / "figures"
out.mkdir(parents=True, exist_ok=True)

N = 256
STEP = 128
FE = 120.4

classes = ["son1", "son2", "son3"]
colors = ["#4c72b0", "#dd8452", "#55a868"]

w = np.hanning(N)
f = np.fft.rfftfreq(N, 1 / FE)

rows = []
spectres = {c: [] for c in classes}

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def sauvegarder(fig, nom):
    fig.tight_layout()
    fig.savefig(out / nom, dpi=300, bbox_inches="tight")
    print("Figure sauvegardee :", nom)

# Extraction des caracteristiques

for file in sorted(dataset.glob("raw/*/*.csv")):

    df = pd.read_csv(file)
    z = df["az_g"].to_numpy()
    t = df["t_us"].to_numpy()
    seq = df["seq"].to_numpy()
    dt = np.median(np.diff(t))

    son = file.stem.split("_")[1]

    for start in range(0, len(z) - N + 1, STEP):

        end = start + N

        if np.any(np.diff(t[start:end]) > 1.5 * dt):
            continue

        if np.any(np.diff(seq[start:end]) != 1):
            continue

        x = z[start:end].copy()
        x -= np.mean(x)

        rms = np.sqrt(np.mean(x**2)) * 1000

        P = np.abs(np.fft.rfft(x * w))**2
        P /= FE * np.sum(w**2)
        P[1:-1] *= 2

        total = P[f >= 0.5].sum()

        if total <= 0:
            continue

        indices = np.where(f >= 0.5)[0]
        dominant = f[indices[np.argmax(P[indices])]]

        b1 = 100 * P[(f >= 20) & (f < 35)].sum() / total
        b2 = 100 * P[(f >= 40) & (f < 55)].sum() / total

        spectres[son].append(P)

        rows.append({
            "recording_id": file.stem,
            "condition": son,
            "rms_mg": rms,
            "dominant_hz": dominant,
            "energie20_35": b1,
            "energie40_55": b2
        })

table = pd.DataFrame(rows)
table.to_csv(dataset / "features.csv", index=False)

print(table.groupby("condition").size())
print("Total :", len(table), "fenetres")

# FIGURE 1 - Signaux temporels X, Y, Z

fig, axes = plt.subplots(3, 3, figsize=(14, 8), sharex=True)

for i, son in enumerate(classes):

    df = pd.read_csv(dataset / "raw" / "s01" / f"s01_{son}_t02.csv")
    t = df["t_us"].to_numpy() / 1e6

    for j, axe in enumerate(["ax_g", "ay_g", "az_g"]):
        a = df[axe].to_numpy()
        a = (a - a.mean()) * 1000

        axes[i, j].plot(t, a, color=colors[i], lw=0.7)
        axes[i, j].set_title(f"{son} - {axe}")
        axes[i, j].set_ylabel("Acceleration (mg)")
        axes[i, j].grid(alpha=0.3)

for ax in axes[-1]:
    ax.set_xlabel("Temps (s)")

fig.suptitle("Signaux temporels centres")
sauvegarder(fig, "01_signaux_temporels.png")

# FIGURE 2 - Densite spectrale de puissance

fig, ax = plt.subplots(figsize=(10, 5))

for son, color in zip(classes, colors):
    psd = np.mean(spectres[son], axis=0)
    ax.semilogy(f[1:], psd[1:] * 1e6, color=color, label=son)

ax.axvspan(20, 35, color="blue", alpha=0.08)
ax.axvspan(40, 55, color="orange", alpha=0.08)
ax.set_xlabel("Frequence (Hz)")
ax.set_ylabel("DSP (mg2/Hz)")
ax.set_title("Comparaison des densites spectrales de puissance")
ax.legend()
ax.grid(alpha=0.3)

sauvegarder(fig, "02_densite_spectrale.png")

# FIGURE 3 - Diagramme en barres

fig, ax = plt.subplots(figsize=(9, 5))

m = table.groupby("condition").median(numeric_only=True)
m = m.reindex(classes)

x = np.arange(3)
width = 0.35

b1 = ax.bar(x - width/2, m["energie20_35"], width,
            label="20-35 Hz", color="#4c72b0")

b2 = ax.bar(x + width/2, m["energie40_55"], width,
            label="40-55 Hz", color="#dd8452")

ax.bar_label(b1, fmt="%.1f%%")
ax.bar_label(b2, fmt="%.1f%%")

ax.set_xticks(x, classes)
ax.set_ylim(0, 110)
ax.set_ylabel("Part de puissance spectrale (%)")
ax.set_title("Repartition de la puissance par bande")
ax.legend()
ax.grid(axis="y", alpha=0.3)

sauvegarder(fig, "03_energie_frequentielle.png")

# FIGURE 4 - Boites a moustaches

fig, axes = plt.subplots(1, 4, figsize=(14, 4))

features = [
    "rms_mg",
    "dominant_hz",
    "energie20_35",
    "energie40_55"
]

titres = [
    "RMS (mg)",
    "Frequence dominante (Hz)",
    "Energie 20-35 Hz (%)",
    "Energie 40-55 Hz (%)"
]

for ax, feature, titre in zip(axes, features, titres):

    data = [
        table.loc[table.condition == son, feature]
        for son in classes
    ]

    bp = ax.boxplot(data, patch_artist=True)

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks([1, 2, 3], classes)
    ax.set_title(titre)
    ax.grid(axis="y", alpha=0.3)

fig.suptitle("Distribution des caracteristiques par classe")
sauvegarder(fig, "04_features_boites.png")

# FIGURE 5 - Nuages de points

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for son, color in zip(classes, colors):

    d = table[table.condition == son]

    axes[0].scatter(
        d["dominant_hz"], d["rms_mg"],
        s=20, alpha=0.7, color=color, label=son
    )

    axes[1].scatter(
        d["energie20_35"], d["energie40_55"],
        s=20, alpha=0.7, color=color, label=son
    )

axes[0].set_xlabel("Frequence dominante (Hz)")
axes[0].set_ylabel("RMS (mg)")

axes[1].set_xlabel("Energie 20-35 Hz (%)")
axes[1].set_ylabel("Energie 40-55 Hz (%)")

for ax in axes:
    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle("Separation des trois classes")
sauvegarder(fig, "05_features_nuages.png")

plt.show()
