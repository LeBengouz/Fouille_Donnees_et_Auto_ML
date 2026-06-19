# Fouille de Données et AutoML — FIFA 2025

Projet étudiant réalisé dans le cadre du Master 2 Informatique — Machine Learning, pour l’UE **De la Fouille de Données à l’Auto-ML**.

Ce projet avait pour objectif d'utiliser les données du jeu FIFA 2025 afin d'explorer différentes facettes d'un projet de machine learning. Il s'agissait alors de les préparer, d’en extraire des informations utiles, puis d’appliquer plusieurs méthodes de fouille de données et de machine learning. Dans un dernier temps, ce projet a été l"occasion de s'essayer à l'auto ML.

## Overview du projet

Le projet est organisé en quatre parties progressives :

| Partie   | Sujet                                                     | Notebook                    | Rapport                              |
| -------- | --------------------------------------------------------- | --------------------------- | ------------------------------------ |
| Partie 1 | Préparation, nettoyage et analyse descriptive des données | `P1-Preparation-Data.ipynb` | `PARTIE1_rapport.md`  |
| Partie 2 | Clustering et recherche de profils similaires             | `P2-Clustering.ipynb`       | `PARTIE2_rapport.md`  |
| Partie 3 | Prédiction par classification et régression               | `P3 - Prédiction.ipynb`     | `PARTIE3_rapport.md`  |
| Partie 4 | AutoML avec TPOT                                          | `P4_AutoML.ipynb`           | `PARTIE4_rapport.pdf` |

## Évolution du projet

### Partie 1 — Préparation et exploration

Cette première étape consiste à rendre les données exploitables :

* compléter le dataset à l'aide d'un dataset legacy,
* nettoyage les lignes comprenants des valeurs manquantes,
* création de nouvelles variables,
* simplifier les postes des joueurs,
* agréger des compétences sous forme de scores : attaque, passe, dribble, défense, physique,
* premières analyses descriptives et visualisations.

### Partie 2 — Clustering

Cette partie a pour objectif d'utiliser des méthodes de clustering afin de regrouper les joueurs selons leurs statistiques.

Les méthodes testées incluent notamment :

* K-means,
* DBSCAN,
* clustering hiérarchique utilisant Ward,
* validation avec différents indices de clustering,
* chercher un joueur similaire à un autre, en trouvant par exemple un joueur équivalent à MBappé.

### Partie 3 — Prédiction

Cette étape applique des modèles supervisés pour prédire des catégories ou des valeurs numériques.

Deux types de tâches sont étudiés :

* classification de `DWage` et `DValue`,
* régression sur `wage` et `value`,

Les modèles utilisés incluent notamment :

* régression logistique,
* Random Forest,
* Gradient Boosting,
* régression linéaire,
* Random Forest Regressor,
* Gradient Boosting Regressor.

### Partie 4 — AutoML

La dernière partie utilise TPOT qui permet d'automatiser la recherche de pipelines en machine learning.

L’objectif était comparer les performances obtenues automatiquement avec celles des modèles construits manuellement dans la Partie 3.

## Où consulter les rapports ?

Les rapports peuvent être consultés directement depuis GitHub :

* [Rapport Partie 1 — Préparation et analyse descriptive](./rapports/PARTIE1_rapport.md)
* [Rapport Partie 2 — Clustering](./rapports/PARTIE2_rapport.md)
* [Rapport Partie 3 — Prédiction](./rapports/PARTIE3_rapport.md)
* [Rapport Partie 4 — AutoML](./rapports/PARTIE4_rapport.pdf)

