# Inférence sur Arduino

Le firmware utilise TensorFlow Lite Micro et l'IMU LSM9DS1. Chaque fenêtre de 256 mesures de l'axe Z est centrée ; quatre caractéristiques sont calculées puis standardisées et quantifiées. Le modèle INT8 produit trois scores.

| Fichier | Fonction |
|---|---|
| inference_vibrations.ino | Initialisation, acquisition continue, inférence, commandes série |
| features.h | RMS, fenêtre de Hann, FFT réelle et puissance par bandes |
| kissfft_float.cpp | Intégration de KissFFT (source adaptée du TP3) |
| model_data.h | Modèle INT8 sous forme de tableau C++ |
| model_params.h | Paramètres de la fenêtre, normalisation et seuils |
| golden.h | Trois signaux témoins et résultats de référence Python |
| LICENSE-TP.txt | Licence MIT des éléments du TP |

## Compilation et téléversement

Dans PowerShell, depuis la racine du dépôt du projet. Les chemins du TP et COM3 sont à adapter. Pour une carte Rev2, le firmware d'inférence doit être adapté à la bibliothèque BMI270 ; la version ici est celle testée sur LSM9DS1.

~~~powershell
$Projet = (Get-Location).Path
$Partie = "$Projet\TinyML_project\PARTIE_1_ClassificationVibrations"
$TP = "C:\Users\obedl\stage2027\TinyML2027"
$CLI = "$TP\.arduino\bin\arduino-cli.exe"
$env:ARDUINO_DIRECTORIES_DATA = "$TP\.arduino\data"
$env:ARDUINO_DIRECTORIES_USER = "$TP\.arduino\user"
$env:ARDUINO_DIRECTORIES_DOWNLOADS = "$Projet\build\downloads"
$Source = "$Partie\3-Inference_Arduino"
$Sketch = "$Projet\build\partie1\sketch\inference_vibrations"
$Build = "$Projet\build\partie1\inference"
New-Item -ItemType Directory -Force -Path $Sketch, $Build | Out-Null
Copy-Item -Path "$Source\inference_vibrations.ino","$Source\*.h","$Source\kissfft_float.cpp" -Destination $Sketch -Force
& $CLI --config-file "$TP\arduino-cli.yaml" compile --fqbn arduino:mbed_nano:nano33ble --build-path "$Build" "$Sketch"
& $CLI --config-file "$TP\arduino-cli.yaml" board list
& $CLI --config-file "$TP\arduino-cli.yaml" upload --fqbn arduino:mbed_nano:nano33ble --port COM3 --input-dir "$Build" "$Sketch"
~~~

La première compilation de TensorFlow Lite Micro depuis les sources peut prendre plusieurs minutes. Fermer tout autre moniteur série avant l'upload.

## Moniteur série

Ouvrir un autre PowerShell :

~~~powershell
$TP = "C:\Users\obedl\stage2027\TinyML2027"
$CLI = "$TP\.arduino\bin\arduino-cli.exe"
$env:ARDUINO_DIRECTORIES_DATA = "$TP\.arduino\data"
$env:ARDUINO_DIRECTORIES_USER = "$TP\.arduino\user"
& $CLI --config-file "$TP\arduino-cli.yaml" monitor --port COM3 --config baudrate=115200
~~~

- R puis Entrée : rejouer les trois fenêtres de référence. Résultat observé : REPLAY : 3/3.
- L puis Entrée : démarrer ou arrêter la classification en temps réel.
- Ctrl+C : quitter le moniteur série.

L'affichage LIVE donne le résultat, les trois scores, le RMS, la fréquence dominante et les temps de calcul. La sortie est « inconnu » si le RMS est inférieur à 1 mg ou si le score maximal est inférieur à 60 %. Ce rejet est une règle de décision, pas une quatrième classe entraînée.

![Validation embarquée et son1](../doc/figures/captures/02_replay_son1.png)

Voir les [résultats et limites](../doc/documentation.md).
