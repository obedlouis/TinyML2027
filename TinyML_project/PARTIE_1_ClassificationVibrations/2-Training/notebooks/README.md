# Notebook de la partie 1

Le [notebook training_vibrations.ipynb](training_vibrations.ipynb) contient les huit étapes exécutées :

1. Import et vérification des 15 enregistrements.
2. Analyse FFT.
3. Extraction des caractéristiques et figures.
4. Construction des ensembles d'entraînement, de validation et de test.
5. Entraînement du réseau.
6. Évaluation et matrice de confusion.
7. Export du modèle FP32 et des paramètres.
8. Vérification TensorFlow Lite sur PC.

Pour l'ouvrir sous Windows, depuis le dossier 2-Training :

~~~powershell
$Python = "C:\Users\obedl\stage2027\TinyML2027\.venv\Scripts\python.exe"
& $Python -m jupyterlab
~~~

Ouvrir notebooks/training_vibrations.ipynb dans JupyterLab. Les sorties de l'expérience sont conservées. Une nouvelle exécution remplace les artefacts exportés : refaire ensuite la quantification INT8 et l'export embarqué pour éviter une incohérence entre modèles et firmware.
