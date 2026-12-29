# Modèles

| Fichier | Format | Contenu |
|---|---|---|
| model_vibrations.keras | Keras | Modèle entraîné |
| model_vibrations.tflite | FP32 | Modèle TensorFlow Lite, 2 280 octets |
| model_int8.tflite | INT8 | Modèle quantifié, 2 232 octets |
| config.json | JSON | Variables, classes, moyennes, écarts types, paramètres des fenêtres |

Architecture : 4 entrées → Dense(16, ReLU) → Dense(3, Softmax), soit 131 paramètres. Le modèle reçoit des caractéristiques standardisées et non les 256 échantillons bruts.

La calibration INT8 utilise uniquement les fenêtres d'entraînement. Opérateurs du modèle INT8 : FULLY_CONNECTED, FULLY_CONNECTED, SOFTMAX.

| Tenseur | Forme | Type | Échelle | Point zéro |
|---|---|---|---:|---:|
| Entrée | (1, 4) | int8 | 0,0137874521 | -1 |
| Sortie | (1, 3) | int8 | 0,00390625 | -128 |

FP32 et INT8 classent correctement les 51 fenêtres de test et produisent le même argmax. La réduction de taille du fichier est de 48 octets (2,1 %) ; ce faible gain s'explique par la petite taille du réseau et la présence de métadonnées dans le modèle.

Pour le déploiement, exécuter les scripts de quantification et d'export du dossier parent. Les dimensions, la normalisation et l'ordre des classes doivent rester identiques dans Python et sur Arduino.
