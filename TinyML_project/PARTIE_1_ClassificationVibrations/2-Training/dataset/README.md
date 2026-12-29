# Jeu de données

- raw/s01/ : 15 fichiers CSV de mesures et 15 fichiers JSON de métadonnées/contrôle qualité.
- manifest.csv : index des essais, classe, identifiant de session, numéro d'essai, carte, cadence et validité.
- features.csv : caractéristiques calculées pour les fenêtres exploitables.

Les fichiers sont nommés s01_sonX_tYY : session s01, son X, essai YY. Les trois classes contiennent chacune cinq enregistrements.

### Mesures brutes

| Colonne | Description |
|---|---|
| seq | Numéro d'échantillon |
| t_us | Temps écoulé depuis le début de l'enregistrement (µs) |
| ax_g, ay_g, az_g | Accélérations selon X, Y, Z en g |

La fréquence nominale annoncée est 119 Hz. Les fréquences moyennes mesurées par enregistrement vont de 120,381 à 120,526 Hz ; la référence fixée pour l'analyse et le firmware est 120,4 Hz.

### Caractéristiques

| Colonne | Description |
|---|---|
| recording_id | Identifiant du fichier brut |
| condition | Classe son1, son2 ou son3 |
| rms_mg | RMS de l'accélération Z centrée, en mg |
| dominant_hz | Fréquence dominante à partir de 0,5 Hz |
| energie20_35 | Pourcentage de puissance spectrale dans [20, 35[ Hz |
| energie40_55 | Pourcentage de puissance spectrale dans [40, 55[ Hz |

| Classe | Enregistrements | Fenêtres valides |
|---|---:|---:|
| son1 | 5 | 85 |
| son2 | 5 | 85 |
| son3 | 5 | 83 |
| **Total** | **15** | **253** |

Une lacune temporelle est relevée dans s01_son3_t01 : deux fenêtres la recouvrant sont écartées. Les 15 enregistrements ont passé le contrôle qualité global. Les 36 395 échantillons représentent 302,06 s d'acquisition.

Les mesures ont été effectuées pendant une seule session ; elles ne permettent pas d'estimer seules la généralisation à une autre configuration matérielle.
