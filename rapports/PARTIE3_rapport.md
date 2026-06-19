# Projet de Fouille de Données et Auto-ML  
## Partie 3 – Prédiction
### Rapport sur des prédictions de données FIFA

**Master 2 Informatique – Université de Lille**  
**UE: De la Fouille de Données à l’Auto-ML**  
**Année universitaire : 2025-2026**

**Auteur :**  Benjamin OLIVE 

**Date :** 
18/11/2025

---

## Introduction

Nous allons réaliser plusieurs expériences visant à prédire des valeurs et des classes en suivant les propositions du sujet. Ce rapport est la partie 3 suivant les parties 1 et 2 qui concernait le traitement au préalable des données. Bien que nous devrons à nouveau traiter les données afin de pouvoir appliquer les algorithmes de régression et classification, nous commençons par le traitement qui a avait été détaillé dans le rapport P1. Ce pré-traitement ne sera pas abordé ici.

## Préparation des données

Nous commençons par charger à nouveau les données et appliquer le traitement des données fait lors de la partie 1. Nous partirons du principe que tout à été détaillé dans la partie 1 et ne le sera donc pas ici. Cependant, nous reviendrons sur le traitement des données ensuite afin de l'appliquer spécifiquement aux tâches prédictives.

Nous allons maintenant réutiliser certaines parties détaillées lors de la P2. En effet, afin de réaliser les classifications et régressions, nous devons réaliser certaines modifications similaires à la P2 (Normalisation, gestion des valeurs manquantes etc.). Cependant, puisque le travail effectué est spécifique à la P3, nous détaillerons les choix effectués. Il s'agira de :
- Imputer les valeurs manquantes
- Supprimer les colonnes non pertinentes pour la prédiction (les id etc.)
- Encodage des variables catégorielles
- Normalisation / Standardisation

**Question** Veut-on vraiment supprimer la league, le pays ou même le club ? cela a peut-être une incidence sur le prix des joueurs ! En effet certains clubs sont surements plus prestigieux que d'autres. Pour cela, détaillions notre réflexion.

Voici ce que nous décidons de garder ou supprimer (et jsutifications): 
- club_name : Surement très corrélé au salaire et à la valeur, mais c’est une variable peu traitable. On la supprimera pour privilégier club_rating ou club_league_id.
- club_league_name : en faire un onehotencoding afin d'avoir la présence ou non dans chaque league. Car la league indique fortement le niveau de jeu du joueur, certaines league ont différents standarts de rémunération etc.
- club_league_id : ne garder plutôt que league_name
- club_joined : à retirer, complexe à valroiser numériquement
- country_name : retirer puisque l'id de la ligue indique déjà l'information avec la league. De plus la league contient plus d'informations comme le classement.
- country_league_name : redondant donc supprimé

- supprimer taille et poids car redondant acvec BMI calculé
- supprimer l'ensemble des features ayant servi à faire des score agrégés
- country_position, club_position car déjà simplifiés
- country_rating car trop de valeurs manquantes

Nous avons aussi supprimer les variables ayant plus de 50% de Nan values. Pour le reste, on choisit d'imputer la nan par la valeur moyenne. On utilise la médiane afin d'éviter d'être influencé par des valeurs extremes comme si on utilisait la moyenne. De plus, nous avions dans la Partie 1 déjà imputé certaines valeurs manquantes, features soigneusement sélectionnées, par la valeur minimale puisqu'on estimait que les valeurs manquantes concernaient les joueurs les moins connus et dont nous manquions d'informations comme le salaire (que nous prédirons par la suite).

## Classification

Nous voulons prédire les variables DWage et DValue. Nous ferons en parrallèle les deux expériences. Il faudra bien évidemment supprimer
- DWage et DValue puisqu'on veut les prédire
- Et aussi wage et value puisque DWage (respectivement DValue) est juste une discrétisation de wage (respectivement value)

Nous testerons 3 algorithmes de classification :
- Régression logistique
- Random Forest
- GBoost (Gradient Boosting optimisé)

Nous pouvons estimer que knn est moins adapté car nous avons beaucoup de features, et c'est pour cela qu'il n'a pas été sélectionné.

### résultats pour DWage

Voici les matricesde confusion pour les 3 algorithmes :
![Matrices confusions](../images/Matrices_confusion.png)

Et voici aussi dans l'ordre le classement des score pour l'accuracy et le f1 score.

![Classement scores ](../images/classement_DWage_algos.png)

On remarque que la régression logistique obtient un bien moins bon score que les deux autres. la fôret aléatoire a la meilleure accuracy et le Gradient Boosting le meilleur f1-score. Pour résumer :

![graphe comparaison algos pour DWage](../images/Graph_DWage_algos.png)

### résultats pour DValue

De même pour DValue nous obtenons :
![Matrices confusions DValue](../images/matrices_confusion_DValue.png)

Le classement est donc (classé selon l'accuracy) :
![Classement scores DValue](../images/classement_DValue_algos.png)

On remarque que les scores sont absolument faramineux. En effet, 95% d'accuracy signifie que l'algorithme ne se trompe vraiment pas. Résumons :

![graphe comparaison algos pour DValue](../images/Graph_DValue_algos.png)

On peut alors se questionner sur ces résultats. Nous avons moins de 5% d'erreur pour le meilleur model. Faisons une heatmap des corrélations afin de vérifier qu'il n'y ait pas une donnée ayant leak ou bien une feature donnant déjà toute l'information. On affiche ici toute la matrice de corrélation mais ne regardons que la dernière ligne :

![Matrice de correlations](../images/heatmap_correlation_DValue.png)

On remarque dirèctement une grosse corrélation avec l'overall rating. On peut d'ailleurs afficher les 20 étriques les plus corrélées avec DValue :

![correlations top 20](../images/top_20_corr.png)

On a les meilleurs corrélations en valeur absolue car peut importe si la corrélation est positive ou négative. Les résultats ne sont pas très étonnants puisque la valeur du joueur est ici estimée grâce à son rating, son club, son contrat et ses capacités. 
Notre algorithme peut alors bien prédire grâce à l'ensemble de nos features mais on observe certaines à fort impact.

### Limiter le nombre de variables

On remarque que le potentiel est évidemment très fortement corrélé à la valeur. On pourrait tester si se limiter à certaines features suffit à la prédiction. testons avec les 3, 5 puis 10 features les plus corrélées :

![résultats limitation features pour DValue](../images/resultatats_limitation_features.png)
Sachant que l'accuracy du model avec l'ensemble des features était de 0.99566, on remarque que seulement 5 données parmi les 94 données disponibles suffisent à s'approcher à un accuracy de 0.9425. L'essentiel de l'information se trouve dans 5 features seulement !

## Régression

Nous allons maintenant réaliser une nouvelle expérience : prédire la valeur ou le salaire. Mais plutôt que prédire une catégorie, essayons de prédire la valeure brut. Il s'agit alors de problèmes de régression. 

Nous choisissons deux algorithmes afin d'estimer les montants en euro. les montants ne sont pas normalisés:
- Gradient Boosting Regressor (GBR) : car nous avons beaucoup de variables hétérogènes et qu'il est possible qu'il y ait un certain nombre d'outliers auquel l'algorithme doit résister
- Random Forest Regressor (RFR) : prédit la moyenne des valeurs d'entraînement d'une feuille. Donc ici puisque les random forest avaient bien fonctionné avec les catégories, cela peut biezn marché. Le problème est qu'il peut y avoir des gros écarts au sein des catégories.
On fait le choix d'écarter la régression linéaire car on peut douter de la linéarité des données mais testons le tout de même.

### Prédictions de wage 

Voici les résultats obtenus pour chacun des algorithmes :

![resultats régressions pour wage](../images/Régressions_wage.png)

Il est difficile d'onterpréter dirèctement ces valeurs. On peut noter que pour MAE et RMSE on cherche à minimiser la valeur alors qu'on cherche à maximiser R2. On observe alors que :
- Quelque soit l'indicateur, la régression linéaire échoue le plus
- Le random Forest Regressor semble obtenir les meilleurs résultats.
En observant sur des exemples, on se rend compte que les meilleurs algorithmes ici sont plutôt satisfaisant. Nous pouvons faire des observations sur l'ensemble des données :

![diff_reel_pred_wage](../images/diff_reel_pred_wage.png)
![difference reel prediction wage loglog](../images/diff_pred_reel_wage_loglog.png)

On peut observer que les points s'approchent de la droite y=x. Cela signifie que l'algorithme random forest tend à bien prédire le salaire des joueurs.

### Prédictions de value

En réitérant l'opération pour value, nous pouvons constater que les résultats sont à nouveau satisfaisant.

![résultats régressions value](../images/resultats_value_regressions.png)

On remarque que sur value:
- La régression linéaire est à nouveau le plus mauvais model comme attendu mais celle fois-ci vraiment moins bien
- Le meilleur model est cette fois le gradient Boosting Regressor. Utilisons le sur nos exemples.*
- Random Forest Regressor reste proche

En observant de la même manière, on se rend compte qu'ici aussi les valeurs prédites tendent à s'approcher des valeurs réelles.

![resultats prédictions vs réelle value avec GBR](../images/pred_vs_reel_GBR_Value.png)

## Questionnements supplémentaires

### Analyse comparative par sous-groupes

On peut alors se demander si ce qui rend un joueur cher rend-il aussi un joueur français cher ? On comparera le groupe des joueurs français avec l'ensemble des joueurs. Voici le procédé utilisé :
- Séparer le dataset en 2 groupes (Français ou non)
- Entraîner à chaque fois un RandomForestRegressor
- Comparer les 5 features les plus importantes dans chaque modèle

![analyse comparative des meilleures features France vs monde](../images/top_features_fr_vs_all.png)

On remarque que :
- realease clause overall_rating et potential sont impliqués dans les deux classification (pas exactement le même ordre)
- Mais dans tous les pays le club et le pays a une importance
- alors que pour la France, le score d'attaque ou le work_rate a plus d'impact.

## Limiter la prédiction à quelques critères :

On peut proposer un protocole pour vérifier l'affirmation du recruteur. Pour cela, nous entraînons 2 models pour prédire la value. On comparera les résultats uniquement utilisant ces features avec ceux de l'ensemble des données. Les tableaux suivants permettent de comparer pour les deux meilleurs algorithmes les résultats de toutes les données où seulement les paramètres pris en compte par le décideur :

![Comparaison critères décideurs ou critères généraux](../images/decideur_vs_all.png)

On observe que :
- sur le Gradient Boosting, il y a pour environ 600k moins d'erreur pour l'ensemble des données que pour celles du décideur !
- Pour la RMSE, on mesure un score 5 fois supérieur !
- Et R2 montre des résultats similaires.

Il n'est donc pas bon contrairement à ce qu'affirme le décideur de se limiter à ces 5 critères ! Son model est bien moins fiable qu'avec l'ensemble des données.



