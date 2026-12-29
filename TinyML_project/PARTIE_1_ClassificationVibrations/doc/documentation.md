# Classification embarquée de trois vibrations

## Objectif et chaîne de traitement

L'objectif est de distinguer trois signatures vibratoires, de construire un modèle TinyML à partir de mesures réelles et de le déployer sur une Arduino Nano 33 BLE Sense. L'analyse suit les étapes des TP : acquisition, contrôle qualité, traitement du signal, entraînement, quantification, validation numérique puis inférence sur carte.

**Acquisition et apprentissage :** source de vibration → accélération X/Y/Z (IMU) → liaison série USB → CSV → fenêtres Z → RMS et FFT → normalisation → réseau de neurones → conversion INT8.

**Inférence embarquée :** IMU → tampon circulaire de 256 points → calcul en C++ des 4 caractéristiques → normalisation et quantification → TensorFlow Lite Micro → décision et affichage série.

## Matériel et sources

- Arduino Nano 33 BLE Sense originale, équipée du microcontrôleur nRF52840 et de l'IMU LSM9DS1.
- PC sous Windows, port USB COM3 pendant les essais, moniteur série à 115200 bauds.
- Python 3.12.16 avec NumPy, pandas, Matplotlib, scikit-learn et TensorFlow dans l'environnement des TP.
- Arduino CLI 1.5.1, core arduino:mbed_nano 4.6.0, Arduino_LSM9DS1 1.1.1 et Arduino_TensorFlowLite 2.4.0-ALPHA (commit 7948b85e020470a30a83bf00e10fc43b486bfcba du dépôt tflite-micro-arduino-examples, version du TP).

Les classes désignent les vibrations induites pendant la diffusion des trois effets sonores suivants :

| Classe | Source |
|---|---|
| son1 | [iPhone Ringing Vibration Sound Effect – Himu Motion](https://www.youtube.com/watch?v=RJz-ikyELdg) |
| son2 | [Mobile Phone Vibrating Sound Effect – Sound4effects](https://www.youtube.com/watch?v=ceh3dYZlWaE&t=11s) |
| son3 | [Mobile Phone Vibration Sound Effect – Car Features](https://www.youtube.com/watch?v=h3axmXESErA) |

Les données utilisées sont les mesures physiques de l'accéléromètre. Les fichiers audio des vidéos ne sont pas inclus dans le dataset. Le volume de diffusion, le support et le positionnement exact de la carte ne sont pas consignés quantitativement dans les métadonnées disponibles ; ces paramètres sont à contrôler et relever pour une répétition indépendante.

## Acquisition

Une session s01 a été réalisée le 29 décembre 2026. Pour chaque classe, cinq enregistrements ont été effectués successivement, d'une durée demandée de 20 s. Les commandes série INFO, START et STOP assurent le dialogue entre le PC et le firmware. Chaque ligne de mesure comprend le numéro de séquence, le temps en microsecondes et les accélérations X, Y et Z en g. Un JSON par fichier contient les informations de la carte et les résultats du contrôle qualité.

| Indicateur | Valeur |
|---|---:|
| Enregistrements acceptés | 15 |
| Échantillons | 36 395 |
| Durée cumulée mesurée | 302,06 s |
| Fréquence nominale de l'IMU | 119 Hz |
| Cadence mesurée moyenne par essai | 120,439 Hz |
| Fréquence de référence du traitement | 120,4 Hz |
| Fenêtres valides | 253 |

La cadence réelle varie entre 120,381 et 120,526 Hz. Pour les données d'entraînement, les fenêtres recouvrant une lacune de durée supérieure à 1,5 fois l'intervalle médian ou une rupture de séquence sont exclues. Une lacune dans le premier essai du son3 entraîne le rejet de deux fenêtres. Aucun enregistrement complet n'a été écarté dans le dataset final.

![Acquisition du son2 dans PowerShell](figures/captures/01_acquisition.png)

![Signaux temporels centrés](figures/01_signaux_temporels.png)

## Analyse du signal et caractéristiques

Le traitement porte sur l'axe Z, retenu pour la discrimination des vibrations dans cette expérience. Le signal est centré en soustrayant la moyenne de chaque fenêtre ; cela retire notamment la composante continue liée à la gravité.

Le fenêtrage utilise N = 256 points et un pas H = 128 (recouvrement de 50 %). Pour Fe = 120,4 Hz :

- Durée nominale d'une fenêtre : N / Fe = 2,126 s.
- Intervalle nominal entre prédictions : H / Fe = 1,063 s.
- Résolution fréquentielle : Fe / N = 0,4703 Hz.
- Fréquence de Nyquist : Fe / 2 = 60,2 Hz.

Une fenêtre de Hann symétrique limite les effets de bord avant la FFT réelle. L'analyse de l'essai 2 complet de chaque son fournit les pics suivants : 28,76 Hz (son1), 48,93 Hz (son2), 48,74 Hz (son3).

![FFT d'amplitude des trois sons](fft_3_sons.png)

Les grandeurs retenues pour le modèle sont :

1. RMS vibratoire : racine carrée de la moyenne des carrés de l'accélération centrée, convertie de g en mg.
2. Fréquence dominante : fréquence du maximum de la densité spectrale de puissance pour f ≥ 0,5 Hz.
3. Énergie relative 20–35 Hz : somme des puissances des bins de la bande [20, 35[ Hz divisée par la puissance totale retenue, en pourcentage.
4. Énergie relative 40–55 Hz : même calcul dans la bande [40, 55[ Hz.

La densité spectrale est obtenue par le carré du module de la FFT, normalisé par Fe et par la somme des carrés de la fenêtre. La puissance des bins strictement positifs hors Nyquist est doublée pour obtenir le spectre unilatéral. Les bins de fréquence inférieure à 0,5 Hz sont exclus des caractéristiques spectrales.

![Densité spectrale moyenne par classe](figures/02_densite_spectrale.png)

| Caractéristique médiane des fenêtres | son1 | son2 | son3 |
|---|---:|---:|---:|
| Fréquence dominante (Hz) | 28,74 | 17,39 | 48,52 |
| RMS (mg) | 9,80 | 2,09 | 7,44 |
| Énergie relative 20–35 Hz (%) | 91,3 | 20,0 | 7,2 |
| Énergie relative 40–55 Hz (%) | 3,1 | 12,6 | 81,2 |

Le son1 concentre la puissance autour de 29 Hz. Le son3 concentre principalement la puissance autour de 48–49 Hz. Le son2 a une amplitude plus faible et une répartition spectrale plus variable. Les pics de certains essais des sons 2 et 3 sont proches ; la fréquence dominante seule ne suffit donc pas pour les distinguer.

![Répartition par bande de fréquence](figures/03_energie_frequentielle.png)

![Distribution des caractéristiques](figures/04_features_boites.png)

![Nuages de points](figures/05_features_nuages.png)

## Apprentissage supervisé

Les essais 1 à 3 de chaque classe sont utilisés pour l'entraînement, l'essai 4 pour la validation et l'essai 5 pour le test réservé. Toutes les fenêtres d'un enregistrement restent dans le même ensemble, ce qui évite que des fenêtres recouvrantes du même signal se retrouvent à la fois dans l'entraînement et dans le test. La moyenne et l'écart type sont estimés uniquement sur l'entraînement et stockés dans config.json.

| Ensemble | Fenêtres |
|---|---:|
| Entraînement | 151 |
| Validation | 51 |
| Test | 51 |

Le modèle est un réseau dense compact de 131 paramètres : quatre entrées, une couche cachée de 16 neurones ReLU, trois sorties Softmax. L'optimiseur Adam utilise un taux d'apprentissage de 0,01, avec une entropie croisée catégorielle creuse et une taille de lot de 16. L'entraînement a été réalisé sur un maximum de 80 époques, avec restauration des meilleurs poids selon la perte de validation (patience 12).

![Courbes d'entraînement et de validation](figures/06_entrainement.png)

La dernière époque enregistrée dans le notebook indique 98,68 % de précision d'entraînement et 92,16 % de précision de validation. Sur les essais réservés au test, les 51 fenêtres sont classées correctement (17 par classe). La matrice de confusion est diagonale.

![Matrice de confusion — 51 fenêtres réservées au test](figures/07_matrice_confusion.png)

Ce résultat concerne une session unique, avec des fenêtres corrélées au sein de chaque essai. Ce n'est pas une mesure de généralisation à un montage ou à des sources inconnus.

## Quantification et vérification avant le déploiement

Le modèle Keras est converti en TensorFlow Lite FP32 puis en INT8 avec la calibration des entrées standardisées des seuls essais d'entraînement. L'INT8 est utilisé en entrée et en sortie. Le firmware enregistre uniquement les noyaux FullyConnected et Softmax nécessaires.

| Mesure | FP32 | INT8 |
|---|---:|---:|
| Taille du fichier | 2 280 o | 2 232 o |
| Exactitude sur les 51 fenêtres test | 100 % | 100 % |
| Accord de l'argmax | | 100 % |

Le gain de taille du fichier est de 2,1 % ; un réseau aussi petit contient relativement beaucoup de métadonnées. Le modèle INT8 et ses paramètres sont exportés en tableaux C++.

Le programme test_features_cpp.py compare la chaîne C++ à Python sur les 51 fenêtres de test. Les erreurs maximales observées sont de 0,00000665 mg pour le RMS, 0,00000230 Hz pour la fréquence dominante, 0,000148 point de pourcentage pour la bande 20–35 Hz et 0,000170 point pour la bande 40–55 Hz. Le test numérique est validé.

## Validation embarquée et essais en direct

Le firmware utilise un tampon circulaire de 256 échantillons et calcule une prédiction tous les 128 nouveaux points lorsque la fenêtre est complète. Une lacune temporelle entraîne la remise à zéro de la fenêtre. Les quatre caractéristiques sont standardisées avec les coefficients d'entraînement puis quantifiées selon l'échelle et le point zéro du tenseur d'entrée INT8. Les scores de sortie sont déquantifiés.

Avant le fonctionnement LIVE, le mode REPLAY compare trois fenêtres de référence issues des essais t05 aux résultats Python (caractéristiques, tenseurs quantifiés et classe), avec des tolérances numériques définies dans le firmware. Le résultat sur carte est **REPLAY : 3/3**.

![Validation REPLAY et son1 en direct](figures/captures/02_replay_son1.png)

La décision accepte la classe de score maximal si celui-ci est au moins égal à 0,60 et si le RMS est au moins égal à 1 mg. Dans le cas contraire, le firmware affiche inconnu. Ce seuil est une heuristique de rejet et non une quatrième classe apprise.

![Exemples de rejets par le seuil RMS ou le score](figures/captures/03_rejet_inconnu.png)

Les captures en direct montrent :

- Son1 : plusieurs prédictions correctes à 96,5–99,6 % de confiance.
- Son2 : des reconnaissances correctes, mais aussi des rejets et une confusion avec son3.
- Son3 : des reconnaissances majoritairement correctes, souvent à 99,6 %, avec au moins une confusion avec son1.

![Son2](figures/captures/04_inference_son2.png)

![Son3](figures/captures/05_inference_son3.png)

Des exemples de sortie inconnu sont visibles, dont un RMS de 0,705 mg avec un score élevé et un score de 56,6 % avec un RMS supérieur à 1 mg. Ces exemples démontrent les deux règles de rejet. Les captures n'apportent pas une mesure systématique du taux de rejet du silence ou de bruits inconnus ; un modèle Softmax peut donner un score élevé à un signal non représenté dans l'entraînement.

La [vidéo de démonstration](figures/captures/VIDEO_partie1.mp4) complète les captures.

### Ressources et temps de calcul

Compilation réussie et téléversement à 100 % sur la Nano 33 BLE Sense :

| Ressource | Utilisée | Disponible | Occupation |
|---|---:|---:|---:|
| Flash (programme) | 167 832 o | 983 040 o | 17 % |
| RAM (variables globales) | 63 896 o | 262 144 o | 24 % |

Les captures indiquent typiquement 651 à 671 µs pour l'extraction des caractéristiques (FFT et préparation de l'entrée incluses), avec un exemple à 916 µs, et 120 à 122 µs pour Invoke(). Le calcul typique dure donc environ 0,8 ms par fenêtre, très inférieur à l'intervalle de 1,06 s entre deux prédictions. La durée totale de réponse dépend aussi de l'acquisition de la fenêtre (environ 2,13 s pour la première décision) et de la communication série.

## Reproductibilité et limites

L'ensemble des fichiers nécessaires au traitement et au déploiement est fourni ; l'installation de la chaîne de compilation Arduino du TP reste un prérequis. Les versions Python observées sont dans [requirements.txt](../requirements.txt). Les chemins des commandes dans les README sont des exemples Windows à adapter. Les sources empruntées aux TP conservent leur licence MIT et leur attribution.

Pour répéter le protocole : [acquisition](../1-DataGeneration_Arduino/README.md), [analyse et entraînement](../2-Training/README.md), [inférence](../3-Inference_Arduino/README.md). Réutiliser les données déjà présentes si l'objectif est de vérifier les résultats historiques. En cas de nouvel entraînement, générer à nouveau le modèle INT8, les paramètres et les vecteurs de référence.

Les améliorations possibles concernent de nouvelles sessions indépendantes, une meilleure maîtrise du couplage mécanique et du volume, une évaluation chronométrée du silence et des bruits variés, un réglage des seuils sur des données de validation dédiées et éventuellement une classe « inconnu » explicitement entraînée.

## Conclusion

La chaîne complète acquisition–traitement–apprentissage–quantification–déploiement est opérationnelle. Le modèle tient dans la mémoire de l'Arduino et réalise l'inférence directement sur la carte. Les résultats du test réservé et du REPLAY confirment la cohérence de l'implémentation. Les confusions rencontrées en direct et l'absence de sessions indépendantes justifient cependant de conserver une distinction entre précision sur le dataset historique et robustesse en situation nouvelle.
