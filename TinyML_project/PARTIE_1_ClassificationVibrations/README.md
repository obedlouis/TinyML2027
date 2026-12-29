# Partie 1 — Classification des vibrations

## Objectif

Identifier trois signatures vibratoires à partir de l'accéléromètre d'une Arduino Nano 33 BLE Sense, puis exécuter le modèle directement sur le microcontrôleur. Les trois sources sont des effets sonores de vibrations de téléphone ; les entrées du modèle sont des mesures d'accélération, et non le signal du microphone.

## Organisation

| Dossier | Contenu |
|---|---|
| [1-DataGeneration_Arduino](1-DataGeneration_Arduino/README.md) | Acquisition et enregistrement des mesures |
| [2-Training](2-Training/README.md) | FFT, caractéristiques, entraînement, quantification et tests |
| [3-Inference_Arduino](3-Inference_Arduino/README.md) | Firmware, modèle INT8 et validation embarquée |
| [doc](doc/documentation.md) | Protocole, résultats, figures, captures et démonstration |

## Résultats

- 15 enregistrements (5 par classe), environ 20 s chacun.
- 36 395 échantillons, 253 fenêtres exploitables.
- 4 caractéristiques extraites de l'axe Z par fenêtre de 256 points.
- Modèle dense de 131 paramètres, quantifié en INT8 (2 232 octets).
- Test réservé sur PC : 51/51 fenêtres classées correctement avant et après quantification.
- REPLAY sur Arduino : 3/3.
- Programme : 167 832 octets de Flash (17 %) ; variables globales : 63 896 octets de RAM (24 %).

Le test en direct reconnaît les trois classes, mais présente quelques erreurs et rejets. Le résultat de 100 % concerne le jeu de test réservé, pas les conditions nouvelles en général.

![Répartition de la puissance spectrale](doc/figures/03_energie_frequentielle.png)

![Matrice de confusion du jeu de test](doc/figures/07_matrice_confusion.png)

## Reproduction et démonstration

L'environnement Arduino et Python du TP est réutilisé. Consulter les README de chaque étape et la [documentation technique](doc/documentation.md).

- [Notebook d'entraînement](2-Training/notebooks/training_vibrations.ipynb)
- [Vidéo de démonstration](doc/figures/captures/VIDEO_partie1.mp4)

Des éléments de code issus des TP de Walid Abdaoui ont été adaptés ; les fichiers LICENSE-TP.txt correspondants sont conservés.
