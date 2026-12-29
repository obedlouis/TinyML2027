# Acquisition des vibrations

Arduino Nano 33 BLE Sense originale (IMU LSM9DS1), reliée en USB sur COM3 lors de l'expérience. Transmission des mesures d'accélération triaxiales au PC à 115200 bauds.

## Fichiers

- data_generation.ino : lecture de l'IMU et protocole série.
- capture_vibrations.py : acquisition et contrôle des enregistrements.
- recording.py : validation de la cadence, des ruptures, des lacunes, des valeurs invalides et de la saturation.
- dataset.py : noms, classes et organisation du dataset.
- LICENSE-TP.txt : licence MIT des éléments adaptés du TP1.

## Compilation du firmware d'acquisition (Windows PowerShell)

Depuis la racine du dépôt du projet, adapter le chemin du TP et le port COM si nécessaire.

~~~powershell
$Projet = (Get-Location).Path
$Partie = "$Projet\TinyML_project\PARTIE_1_ClassificationVibrations"
$TP = "C:\Users\obedl\stage2027\TinyML2027"
$CLI = "$TP\.arduino\bin\arduino-cli.exe"
$Python = "$TP\.venv\Scripts\python.exe"
$env:ARDUINO_DIRECTORIES_DATA = "$TP\.arduino\data"
$env:ARDUINO_DIRECTORIES_USER = "$TP\.arduino\user"
$env:ARDUINO_DIRECTORIES_DOWNLOADS = "$Projet\build\downloads"
$Sketch = "$Projet\build\partie1\sketch\data_generation"
$Build = "$Projet\build\partie1\acquisition"
New-Item -ItemType Directory -Force -Path $Sketch, $Build | Out-Null
Copy-Item "$Partie\1-DataGeneration_Arduino\data_generation.ino" "$Sketch\"
& $CLI --config-file "$TP\arduino-cli.yaml" compile --fqbn arduino:mbed_nano:nano33ble --build-path "$Build" "$Sketch"
& $CLI --config-file "$TP\arduino-cli.yaml" board list
& $CLI --config-file "$TP\arduino-cli.yaml" upload --fqbn arduino:mbed_nano:nano33ble --port COM3 --input-dir "$Build" "$Sketch"
~~~

Fermer tout moniteur série avant le téléversement ou l'acquisition.

## Enregistrement

Les fichiers déjà enregistrés sont conservés dans le [dataset](../2-Training/dataset/README.md). Pour une nouvelle expérience sans écraser ces fichiers, utiliser un dossier séparé (ici build/reprise) et une nouvelle session. Lancer les sons successivement, en conservant autant que possible le même montage et le même volume.

~~~powershell
cd "$Partie\1-DataGeneration_Arduino"
& $Python -B .\capture_vibrations.py info --port COM3

foreach ($son in @("son1","son2","son3")) {
    foreach ($essai in 1..5) {
        & $Python -B .\capture_vibrations.py record --port COM3 --session s02 --condition $son --trial $essai --duration 20 --countdown 2 --data "$Projet\build\reprise" --yes
        if ($LASTEXITCODE -ne 0) { throw "Acquisition non valide : $son essai $essai" }
    }
}
~~~

Le programme affiche la validation de chaque essai. Le dataset historique (s01) comporte cinq essais de 20 s par son, soit environ 5 minutes. Ne pas mélanger de nouvelles acquisitions au jeu de test historique sans redéfinir la séparation des données.

![Exemple d'acquisition](../doc/figures/captures/01_acquisition.png)
