# Analyse et entraînement

## Programmes

| Fichier | Rôle |
|---|---|
| analyse_fft.py | Comparaison des spectres d'amplitude |
| analyse_features.py | Extraction des caractéristiques, features.csv et figures |
| train_vibrations.py | Entraînement du réseau et export FP32 |
| notebooks/training_vibrations.ipynb | Analyse, apprentissage, courbes et export interactifs |
| quantize_vibrations.py | Quantification INT8 et comparaison FP32/INT8 |
| export_arduino.py | Génération de model_data.h et model_params.h |
| export_golden.py | Génération de trois fenêtres témoins pour le REPLAY |
| test_features_cpp.py | Comparaison Python/C++ des 51 fenêtres de test |
| tflite_tools.py | Outils de conversion/inspection issus du TP3 (licence jointe) |

## Exécution

Depuis ce dossier, avec le Python installé pour les TP :

~~~powershell
$TP = "C:\Users\obedl\stage2027\TinyML2027"
$Python = "$TP\.venv\Scripts\python.exe"
& $Python -B .\analyse_fft.py
& $Python -B .\analyse_features.py
& $Python -B .\train_vibrations.py
& $Python -B .\quantize_vibrations.py
& $Python -B .\export_arduino.py
& $Python -B .\test_features_cpp.py "$TP"
& $Python -B .\export_golden.py
~~~

Fermer les fenêtres Matplotlib pour poursuivre après les scripts d'analyse.

Le notebook est l'alternative interactive utilisée pour le rapport ; il reproduit l'analyse et l'entraînement FP32 et sauvegarde les courbes et la matrice de confusion. Après tout nouvel entraînement, refaire la quantification et les deux exports Arduino, puis recompiler le firmware.

## Configuration

Fenêtre de 256 échantillons, recouvrement de 50 % (pas 128), fréquence de référence 120,4 Hz. Quatre variables : RMS vibratoire, fréquence dominante, énergie relative 20–35 Hz et 40–55 Hz.

La normalisation est ajustée uniquement sur les essais d'entraînement. Les fenêtres d'un même enregistrement ne sont jamais réparties entre entraînement, validation et test.

| Ensemble | Essais par classe | Fenêtres |
|---|---|---:|
| Entraînement | 1 à 3 | 151 |
| Validation | 4 | 51 |
| Test | 5 | 51 |

Consulter le [dataset](dataset/README.md), les [modèles](models/README.md), le [notebook](notebooks/README.md) et les [résultats détaillés](../doc/documentation.md).
