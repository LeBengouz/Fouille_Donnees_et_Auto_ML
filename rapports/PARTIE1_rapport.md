# Projet de Fouille de Données et Auto-ML  
## Partie 1 – Analyse descriptive des données  
### Rapport de préparation des données (1.1)

**Master 2 Informatique – Université de Lille**  
**UE: De la Fouille de Données à l’Auto-ML**  
**Année universitaire : 2025-2026**

**Auteur :**  Benjamin OLIVE 

**Date :** 
05/10/2025

---

## Introduction

Dans le cadre de ce projet, nous travaillons sur l’analyse des données issues du jeu *FIFA 2025*. L’objectif est d’exploiter un jeu de données afin d’extraire des informations utiles, de préparer les données pour des analyses statistiques et, à terme, de permettre l’application d’algorithmes de machine learning.

La présente partie (Partie 1) est consacrée à l’analyse descriptive des données. Elle se décompose en deux étapes :  
1. La **préparation des données** (Section 1.1), qui consiste à nettoyer, transformer et enrichir les données brutes pour les rendre exploitables.  
2. L’**analyse descriptive** (Section 1.2), qui proposera une exploration statistique et visuelle approfondie.

Ce rapport couvre uniquement la première partie.

---

## 1.1 Préparation des données

L’ensemble de données initial contient 79 attributs pour plus de 18 000 joueurs. Avant toute analyse, il est nécessaire d’effectuer une série de transformations afin de corriger les incohérences, uniformiser les formats et créer de nouvelles variables pertinentes. Les étapes suivantes détaillent les traitements réalisés, leur justification et les résultats obtenus.

### Ajout de données manquantes

**Attention**, dans le dataset nous n'avons pas les informations concernant les attributs du niveau de jeu (tout est vide) : nous devons les aggréger à partir d'un autre jeu de données. C'est pourquoi si l'on consulte le code, deux datasets sont impliqués. A partir des données legacy, nous avons remplis toutes les colonnes pour lesquels l'eensemble des données étaient manquantes (ou Nan).

---

### 1. Création d’un groupe d’âge (GA)

**Démarche :**  
Nous avons créé une nouvelle variable `GA` (Group Age) à partir de la date de naissance (`dob`) de chaque joueur et de l’année de la version du jeu (`date_version`). L’objectif est de regrouper les joueurs dans des classes d’âge :  
- `-20` : moins de 20 ans  
- `20-25` : entre 20 et 25 ans  
- `25-30` : entre 25 et 30 ans  
- `30-35` : entre 30 et 35 ans  
- `+35` : plus de 35 ans  



**Résultats :**  
Chaque joueur est désormais associé à une catégorie d’âge; Nous avions remarqué qu'il n'y avait aucune valeur manquante pour les âges et la version du jeu est toujours la même dans nos données. Cette nouvelle variable `GA` sera particulièrement utile pour les analyses statistiques et les visualisations ultérieures. On peut par exemple visualiser la répartition des groupes d'âge dans le dataset :

![Histogramme de la distribution des groupes d’âge](../images/repartition_GA.png)

---

### 2. Calcul de l’indice de masse corporelle (BMI)

**Démarche :**  
Nous avons introduit une nouvelle variable `BMI` (Body Mass Index) en appliquant la formule :

\[
BMI = \frac{poids}{(taille/100)^2}
\]

où le poids est exprimé en kilogrammes et la taille en centimètres. Ici aussi il n'y a aucune valeurs manquantes.

**Résultats :**  
Une nouvelle colonne numérique `BMI` est désormais disponible pour l’ensemble des joueurs. Le BMI permettra d’évaluer la condition physique globale d’un joueur. Peut-être que les algorithmes pourront faire des déductions de ce nouvel indicateur : c'est une aggrégation de variables que nous avions déjà.

![Statistiques descriptives de la variable BMI](../images/repartition_BMI.png)

Au regard de la répartition (Gaussienne), l'ensemble des joueurs du dataset sont en grande forme.

---

### 3. Simplification des positions de jeu

**Démarche :**  
Les attributs `club_positions` et `country_positions` contiennent plusieurs positions détaillées (e.g., “CDM”, “CM”, “RW”). Nous avons créé deux nouvelles variables correspondant aux positions du joueur dans le club et dans l'équipe nationale s'il en fait partie :  
- `club_position_simple`  
- `country_position_simple`  

Chaque position détaillée a été convertie en une des quatre catégories :  
- `GK` : gardien  
- `DEF` : défenseur  
- `MID` : milieu  
- `FWD` : attaquant  

Si un joueur occupe plusieurs positions (e.g. “CDM, CM”), la catégorie principale (`MID`) est retenue. De plus, Il faut prendre en compte qu'il y a des joueurs avec comme position `RES` (réservistes) et `SUB` (remplaçants). C'est pourquoi un cinquieme rôle `BENCH`a été ajouté. Il regroupe ces deux positions. Enfin, on remarque beaucoup de NaN pour `country_positions` puisque beaucoup de joueurs ne sont pas en équipe nationale. Il faut alors concerver cette information. Nous nous proposons alors de créer un attribut `not_selected`. Le rôle indque l'abscence de qualification. Ce choix a été fait puisqu'on peut estimer que l'abscence de qualification est une information importante sur un joueur et l'introduction de cet attribut garantit une meilleure lisibilité : en visualisation (bar charts, pie charts), "not_selected" est plus compréhensible que NaN.

On pourra se proposer à l'avenir de créer un attribut de type OneHot pour indiquer si une personne a été ou non qualifiée en équipe nationale : "country_selected".

**Résultats :**  
Deux nouvelles colonnes catégorielles résument les positions club et pays. Il y avait beaucoup de psotions possible. Il sera surement plus simple d'analyser avec ces quelques catégories.


---

### 4. Nettoyage des valeurs avec “+”

**Démarche :**  
Certaines colonnes contenaient des valeurs sous la forme `88+2`, indiquant l’évolution de la statistique dans le temps. Nous avons choisi d’ignorer la partie après le `+` pour ne conserver que la valeur initiale.

**Résultats :**  
Sur ce dataset, seul `weak_foot` contenait des valeurs munies d'une mise à jour. Nous avons concervé l'ancienne valeure uniquement.

---

### 5. Uniformisation des valeurs financières

**Démarche :**  
Les attributs `Value`, `Wage` et `Release Clause` utilisaient des formats hétérogènes tels que `€105.3M` ou `€77K`. Nous avons converti toutes les valeurs en un format numérique uniforme en euros.


**Résultats :**  
Les colonnes financières sont désormais exprimées en valeurs numériques continues (en euros). Cela rend la comparaison beaucoup plus simple, notamment lorsqu'il s'agit de faire des calcul statistiques ou bien pour effectuer des calculs nécessaires à certains algorithmes d'apprentissage.

---

### 6 & 7. Discrétisation de `Value` en `DValue` et `Wage` en `DWage`

**Préliminaire**
Problème : on constate qu'il y a 94 valeur Nan pour Value et 149 pour Wage. Il nous faut décider de comment les traiter dans le dataset avant de procéder à la discrétisation ! On constate que les joueurs dont la valeur est manquante ont soit un salaire non indiqué soit un petit salaire (entre 3 et 25k). Puisque les Value des joueurs seront discrétisé en DValue, nous voudrons attribuer à chaque joueur n'ayant pas de valeur 'Value' la valeur minimum pour DValue : very low. Pour cela on remplace leur value par la value minimum.

Passons donc à la discrétisation à l'aide de valeurs statistiques :


**Démarche :**  
Discrétiser signifie transformer une feature à valeur continue en une feature à valeurs discrètes. Il s'agit donc ici d'avoir un nombre fini de classes de valeurs. Nous avons alors discrétisé les variables `Value` et `Wage` en cinq catégories ordinales dans les features respectives `DValue` et `DWage`:  
- `very_low`  
- `low`  
- `medium`  
- `high`  
- `elite`  

La discrétisation a été réalisée en utilisant des observations statistiques :

**Justification :**  
Les valeurs financières (value, wage) en euros ont une distribution extrêmement asymétrique, avec beaucoup de petits montants et quelques très grandes valeurs (outliers).

On veut discrétiser en 5 catégorie: On ne peut pas deviner à l’œil quelles sont les bornes de ces catégories. On doit justifier avec des statistiques et à partir de visualisations. Procédons par étapes.


1) Pour chaque colonne (value, wage) : 
- On affiche : min, max, moyenne, médiane, écart-type
- On calcule les quantiles (.quantile([0.25, 0.5, 0.75, 0.9, 0.95]))

Cela donne une idée de la concentration des joueurs par tranches de valeurs. Voici les résultats statistiques que nous obtenons : 

==Statistiques de Value == 
| Statistique | Valeur        |
| ----------- | ------------- |
| Count       | 18 205        |
| Mean        | 2 982 553 €   |
| Std         | 7 829 105 €   |
| Min         | 9 000 €       |
| 25%         | 500 000 €     |
| 50% (Med)   | 1 000 000 €   |
| 75%         | 2 100 000 €   |
| Max         | 174 500 000 € |

== Quantiles de Value ==
| Quantile | Valeur (€)   |
| -------- | ------------ |
| 25%      | 500 000 €    |
| 50%      | 1 000 000 €  |
| 75%      | 2 100 000 €  |
| 90%      | 5 500 000 €  |
| 95%      | 12 500 000 € |

== Statistiques de Wage ==
| Statistique | Valeur    |
| ----------- | --------- |
| Count       | 18 205    |
| Mean        | 13 758 €  |
| Std         | 19 890 €  |
| Min         | 1 000 €   |
| 25%         | 5 000 €   |
| 50% (Med)   | 8 000 €   |
| 75%         | 15 000 €  |
| Max         | 440 000 € |

== Quantiles de Wage ==
| Quantile | Valeur (€) |
| -------- | ---------- |
| 25%      | 5 000 €    |
| 50%      | 8 000 €    |
| 75%      | 15 000 €   |
| 90%      | 28 000 €   |
| 95%      | 42 000 €   |

Ces données statistiques nous serviront alors pour la discrétisation. On peut de plus observer la répartition des values et wages pour comprendre nos données :

![courbes value](../images/repartition_value.png)
![courbes wages](../images/repartition_wage.png)

Il me semble important de ne pas avoir des catégories remplies de manière égale : Si un salaire esr un outlier, c'est un indicateur d'un joueur excellent. On voudrait que la classe elite rende compte de la nature exceptionnelle du joueur et ne soit pas également remplie que les autres. A l'inverse, les classes low et medium devraient être très remplis car une grande partie de la population. Comment discrétiser en gardant ces propriétés.

**Loi statistique**:  
Il semble que nous pouvons reconnaître une loi log-normale :
- Les distributions de value et wage sont fortement asymétriques à droite (positivement skewed).
- La majorité des valeurs se concentrent vers les petites valeurs, tandis qu'une minorité forme une queue longue vers les très grandes valeurs.
- Ce comportement est typique d’une loi log-normale, ce qui n'est pas étonnant puisque cela s'observe dans la répartition des revenus ou des performances exceptionnelles (parfaitement le cas ici)

**Normaliser ?** 
Non, ici on ne veut pas normaliser (centrer-réduire) ces variables :
- Le but n’est pas de les rendre comparables avec d’autres variables numériques dans un modèle.
- On veut catégoriser des montants pour créer une variable qualitative explicative (niveau du montant).

**Stratégie de discrétisation adaptée**
L'argent rend compte de performance/perception du joueur. Les valeurs extrêmes correspondent aux joueur exceptionnel ce qui est rare. A partir des observations précédentes pour value (rappel): 
- Q1 = 500K : 25% des valeurs sont inférieur à 500 000€
- Médiane = 1M : 50% des values sont inférieur à 1M Donc classe low a une valeure sous la médiane
- Q3 = 2.1M : 75% des valeurs sont inférieur à 2.1M -> La classe moyenne a plus que la médiane mais reste une valeur basse par rapport aux plus hautes valeurs.
- 95e percentile = 12.5M : 95% des joueurs vont être inférieur à cette valeur -> on peut parler de salaire "high"
- Max = 174M : entre 12.5M et 174M correspond au top 5% des joueurs. Cela correspond à l'élite.

De même pour Wage : 
- Q1 = 5K
- Médiane = 8K
- Q3 = 15K
- 95e percentile = 42K
- Max = 440K

Nous avons donc pu déterminer les bornes des catégories.

**Résultats :**  
Chaque joueur est désormais associé à une catégorie de valeur (`DValue`) et une catégorie de salaire (`DWAGE`).

![Distribution des joueurs par catégorie de DValue](../images/repartition_DValue.png)
![Distribution des joueurs par catégorie de DWage](../images/repartition_DWage.png)

---

### 8. Suppression des attributs inutiles

**Démarche :**  
Voici une listes de critères permettant de déterminer une colonne inutile :
- n'apporte aucune info sur le niveau du joueur (image, country_flag etc.)
- Colonnes avec une seule valeur unique
- Colonnes avec un taux élevé de valeurs manquantes
- Colonnes avec une faible variance numérique (variance proche de 0)

Commencons par explorer si pour chacun de ces critères des colonnes correspondent : on fait la liste des colonnes à supprimer.

Bien que Wage et Value sont maintenant discrétisés, nous pouvons faire le choix de les garder puisque le format continue peut-être intéressant.

1) 
`Description` est inutile puisque elle contient du texte descriptif redondant, n'est pas normalisé (phrases complètes, style variable), n’ajoute rien d’utile pour des modèles tabulaires (classification, régression), est difficilement traitable. De plus, Pour le traitement des données, name et full_name ne sont pas utiles puisqu'on peut déjà retrouver les joueurs grâce à leur identifiant. Nous allons donc supprimer "name" et "full_name" des données. Il sera possible de retrouver le nom des joueurs avec leur identifiant. Enfin les images et drapeaux sont inutiles ou redondants. 

2) 
Colonnes avec une seule valeur unique : ['version'] : Nous en avons besoin pour le traitement des données suivant mais pourra être supprimé à terme. Puisque tous les joueurs ont la même valeur, cet attribut n'apporte aucune information pour distinguer les joueurs.

3) Les colonnes comme :
'country_name', 'country_rating', 'country_position', 'country_kit_number' 'play_styles', 'specialities'
...ne sont remplies que pour certains joueurs internationaux.

Cela ne signifie pas que les colonnes sont inutiles, mais qu'elles sont : pertinentes pour une minorité de joueurs, et très informatives pour cette minorité.

Idée : Garder les colonnes, mais indiquer leur manque

4) 
On remarque qu'il n'y a aucune colonne avec une faible variance numérique. Si cela avait été le cas, la feature n'aurait pas apporté beaucoup d'informations.

**Résultats :**  
La base de données a été allégée et ne contient plus que des variables pertinentes pour l’analyse. Voici la liste des features supprimées : ["version", "image", "country_flag", "description", "name", "full_name", "club_logo"].

---

### 9. Calcul de la durée de contrat restante

**Démarche :**  
Nous avons créé une nouvelle variable `duree_contrat_restante` à partir de `club_contract_valid_until` et de l’année de version (2025).  

**Résultats :**  
Chaque joueur dispose désormais d’un indicateur numérique de durée de contrat restante.

---

### 10. Calcul de scores agrégés par familles de compétences

**Prélimonaires**
Il faut d'abord gérer la nature des valeurs : On se rend compte par exemple dans Agility que certaines données sont des string et non pas des float. Par exemple : [nan 'AttackdRoaming' 'dAttack' 'Defendd' 'd' 'Build-UpdRoaming' 'Attackd']. Il correspondent à de données mal importées ou mélangées avec des labels textuels (par exemple : certains fichiers CSV FIFA mettent des informations de style de jeu dans des colonnes d’attributs).

On peut forcer la conversion en numérique et remplacer tout ce qui n’est pas numérique par NaN.

**Démarche :**  
Nous avons agrégé les attributs techniques [41–68] en cinq sous-scores :

- **Attaque** : moyenne de `finishing`, `shot_power`, `positioning`, `penalties`, `volleys`, `long_shots`  
- **Passe** : moyenne de `short_passing`, `long_passing`, `vision`, `crossing`, `fk_accuracy`, `curve`  
- **Dribble** : moyenne de `dribbling`, `agility`, `balance`, `ball_control`, `reactions`  
- **Défense** : moyenne de `interceptions`, `standing_tackle`, `sliding_tackle`, `defensive_awareness`, `aggression`  
- **Physique** : moyenne de `strength`, `stamina`, `jumping`

Avant de calculer des moyennes inter-colonnes ont peut se demander s'il ne faut pas normaliser les données afin que la moyenne aggrégée des colonnes rendent compte autant de chaque attribut : si les échelles ne sont pas les mêmes, la normalisation va permettre de rendre compte de l'ensemble de ces attributs de manière égale.

On se rend compte que les échelles sont les mêmes : un score sur 100 donc il n'y a pas beosin de normaliser.

Une fois cela réalisé, on peut se rendre compte qu'il y a un grand nombre de valeurs manquantes dans le jeu de données malgré l'enrichissement avec des données issue du dataset legacy. Par exemple, on observe : 

== Valeurs manquantes par score ==
| Score          | Valeurs manquantes |
| -------------- | ------------------ |
| score_attaque  | 5823               |
| score_passe    | 5823               |
| score_dribble  | 5823               |
| score_defense  | 5823               |
| score_physique | 5823               |

Mais nous pouvons remplir les Nan values par les valeurs moyenne. C'est une méthode pour gérer les valeurs manquantes. Puisque les joueurs les plus connus (et surement les plus forts) ont des valeurs qui sont à coup sûr indiquées, on peut supposer que les valeurs manquantes concernent des joueurs relativement dans la norme des joueurs professionnels. Nous pouvons alors calculer les valeurs moyennes :

| Score          | Moyenne   |
| -------------- | --------- |
| score_attaque  | 49.052940 |
| score_passe    | 51.726054 |
| score_dribble  | 60.799059 |
| score_defense  | 49.313132 |
| score_physique | 64.979917 |

Les Nan ont donc été remplacé par ces valeurs.

---

## Conclusion de la préparation des données

À l’issue de cette phase de préparation, le jeu de données a été considérablement enrichi, nettoyé et structuré. Les transformations réalisées facilitent non seulement l’analyse descriptive à venir (1.2) mais posent également les bases nécessaires à l’application d’algorithmes de machine learning dans les parties suivantes du projet.



## 1.2 Analyse descriptive

### A- Attributs et Statistiques descriptives

Voici les attributs intéressants qu’on a travaillés jusqu’ici et qu’il est pertinent d’explorer :

| Attribut               | Type       | Signification                          | Unité              |
| ---------------------- | ---------- | -------------------------------------- | ------------------ |
| `age`                  | Numérique  | Âge du joueur                          | Années             |
| `BMI`                  | Numérique  | Indice de masse corporelle             | kg/m²              |
| `value`                | Numérique  | Valeur du joueur                       | €                  |
| `wage`                 | Numérique  | Salaire du joueur                      | € / semaine        |
| `DValue`               | Catégoriel | Catégorie de valeur du joueur          | (very low → elite) |
| `DWage`                | Catégoriel | Catégorie de salaire                   | (very low → elite) |
| `GA`                   | Catégoriel | Groupe d’âge                           | (e.g. <20, 20-25…) |
| `club_position_simple` | Catégoriel | Poste dans le club simplifié           | (GK, DEF, MID…)    |
| `score_attaque`        | Numérique  | Score moyen des compétences offensives | 0 à 100            |
| `score_defense`        | Numérique  | Score moyen des compétences défensives | 0 à 100            |
| `score_*`              | Numérique  | De même, Score moyen                   | 0 à 100            |


Nous avons déjà abordé l'ensemble des valeurs de ces variables précédemment. Cependant, dans le code figure l'ensemble des moyennes, medianes et observations de bases des attributs numériques de ces variables. Nous avons déjà vu comment se répartissent les salaires. Cependant, il peut être intéressant de voir sous forme de boxplot la répartition de l'âge :

![boxplot age](../images/boxplot_age.png)

On observe par exemple que la moitié des joueurs a moins de 25 ans, l'autre moitié plus. La boîte représente environ les 50 % des âges les plus fréquents. Ces joueurs ont en majorité entre ~21 et ~30 ans, ce qui correspond à la tranche d’âge active en football professionnel. Les moustaches s'étendent approximativement de 17 à 37 ans : ce sont des valeurs peu fréquentes. Les footballers de plus de 39 ans sont des outleirs. 

En revanche, il y a d'autres attributs dont nous pourrions parler et observer la distribution. Par exemple, comparons le nombre de gauchers et droitiers (variable catégorielle) :

![histplot pieds](../images/repartition_pieds.png)

On n'observe une prévalence des gauchers dans le milieu du foot par rapport au reste de la population. En effet, dans la pupulation mondiale, 10% des hommes sont gauchers. En revanche, dans notre dataset le pourcentage de gauchers est de 24.56%. Il y a donc en proportion plus de gauchers dans le monde du foot que dans le reste de la population. Les gauchers ont peut-être un léger avantage quand à l'accès à certains posts du bon côté du terrain. En revanche, cela n'a peut-être pas de grand impact sur le niveau du joueur dans ce dataset.


On peut aussi observer la répartition de la vitesse de sprint des joueurs. On peut observer que la variable sprint_speed montre une répartition asymétrique, modérément étalée, que l’on peut analyser statistiquement comme suit :
- La majorité des joueurs ont une vitesse comprise entre 60 et 80, avec une queue qui s'étend du côté gauche (vers les faibles vitesses).
- Distribution unimodale : Le pic de fréquence (mode) se situe entre 70 et 75.
- La distribution ne suit pas une loi normale stricte (gaussienne), car elle est asymétrique et légèrement aplatie.
- On constate que tous les joueurs sont très rapides. Les valeurs esceptionnelles sont donc cette fois les joueurs particulièrement lent par rapport au niveau des joueurs de ce dataset. La plupart des joueurs ont une vitesse de sprint dans une gamme compétitive (60–80), ce qui est logique pour des joueurs professionnels.
- Les joueurs très rapides (>90) sont rares et donc potentiellement décisifs pour certains posts. 
- Les joueurs très lents (<40) sont probablement des gardiens, défenseurs centraux ou joueurs en fin de carrière.

![sprint speed](../images/sprint_speed.png)


Enfin, on peut effectuer des sunflower plot pour observer deux variables numériques continues. On peut par exemple observer l'équilibre des joueurs selon leur score d'attaque et de défense pour savoir si les joueurs sont plutôt spécialisés ou bien équilibrés.

![sunflower_attaque_defense](../images/sunflower_attaque_defense.png)

On peut donc observer :
- Groupe principal (milieu-droit du graphique) : Zone de forte densité autour de score_attaque ≈ 60 et score_defense ≈ 50. Cela représente la majorité des joueurs, qui ont des scores moyens à bons en attaque et défense.
- Groupe secondaire (en bas à gauche). Un groupe clair autour de score_attaque ≈ 20 et score_defense ≈ 20. Très probablement les gardiens de but ou des jeunes joueurs encore très peu développés.
- Extrêmes (outliers) : Quelques joueurs avec score_attaque > 80 ou score_defense > 80. Ces joueurs sont très spécialisés. Un joueur exceptionnel a plus de 80 en défense et en attaque : il s'agit en l'occurence d'Arturo Vidal, joueur chilien. Ce résultat est peu étonnant. Après quelques recherches c'est un milieu de terrain ayant joué dans des grand clubs (Bayern Munich, Juventus, Barcelone, Inter Milan...). Il est donc peu étonant qu'un grand joueur, milieu de terrain soit le plus équilibré attaque/défense.
Ces observations nous permettent de confirmer que l'ajout des données manquantes a bien fonctionné. De plus, cela permet de visualiser la densité de points ce qui semble correspondre à nos attentes. 


### B- Analyse de corrélation

Nous avons réalisé des analyses de corrélation. Les graphiques suivants sont des heatmap de seaborn réalisé sur les analyses de corrélations. Nous allons interpréter visuellement les relations linéaires entre différentes variables numériques du jeu de données. Pour cela, il faut noter que la matrice est carré, et chaque case donne la corrélation entre deux variables (numériques). 
- Dans notre cas, les couleurs proches de 1 (rouge/orange) indiquent une corrélation positive. Cela signifie que lorsque la valeur d'une variable augmente, l’autre aussi. 
- A l'inverse, les valeurs proches de -1 indiquent une corrélation négative : quand l’une augmente, l’autre diminue.
- Valeur proche de 0 : pas ou peu de corrélation.

On peut noter que certains algorithmes de machine learning sont plus performant lorsqu'il n'y a pas de fortes corrélations. Gardant cela en tête pour les analyses suivantes. 


**Observations générales des corrélations:** 

![corr générale](../images/correlation_generale.png)

- La diagonale est à 1 : c'est la corrélation d'un attribut avec lui-même. Ceci est donc évident et à ne pas prendre en compte
- On peut d'abord observer un bloc rouge : Les attributs de compétences techniques présentent une forte corrélation positive entre eux (souvent > 0.8). Cela peut s'expliquer par le fait qu'un bon joueur dans un domaine aura surement de bonnes capacités dans les autres aspects du foot. Nous reviendrons en détail sur les attrbitus techniques.*
- Les variables `overall_rating` (note globale) et `potential` sont très fortement corrélées (> 0.65). Les joueurs avec une note globale élevée ont généralement aussi un potentiel élevé. Cela parraît logique puisque le potentiel correspond à une estimation de la progression possible. Un bon joueur même en vieilissant a peu de chance de se voir attribuer un potentiel très bas. De même, la feature corrèle avec la `wage` est `value`. Cela confirme que les joueurs mieux notés ou à fort potentiel sont aussi ceux qui ont les plus hautes valeurs marchandes et salaires. Rien d'étonnant puisque la valeur d'un joueur et le prix qu'un investisseur est prêt à mettre pour un joueur doit être corrélé avec les performances du joueur. On pourrait donc imaginer que les gardiens sont très grands et les autres joueurs plus petit en comparaison. Chose plus étonnante, la taille est légèrement inversement corrélée à la durée de contrat restante : pas d'explication. 
- De même, `Poids`et `taille` sont fortement corrélés. Il semble logique qu'un grand joueur soit plus lourd. En revanche, une observation plus étonnante est que ces attributs sont corrélés négativement avec les attributs techniques des joueurs sauf s'il s'agit des attributs des guardiens : Le rôle de gardien est le seul rôle pour lequel la taille et le poids sont corrélés positivement aux capacités du joueur !
- On remarque que le classement du club (`club_ranking`) a une importance puisqu'il corrèle avec l'`overall_rating` du joueur. Une explication simple est que les meilleurs clubs attirent les meilleurs joueurs avec les meilleurs salaires.
- Les attributs calculés ssont fortement corrélés : `club_contract_valid_until` a permi de calculer la `duree_de_contrat_restante`. De même l'indice de masse corporelle (`BMI`) est lié au poids. 
- L'attribut `skill_move` est fortement corrélé à l'ensemble des attributs liés à la technique. 
- De manière générale le pays d'appartenance n'est pas corrélés aux capacités et performances individuelles du joueur
- A ce niveau de jeu, le niveau physique (BMI) n'est pas corrélé aux autres indicateurs. 


**Corrélation entre Overall rating et value :**

Corrélation entre 'overall_rating' et 'value' : 0.58.
- Cette corrélation positive est modérée. Cela indique qu’il existe un lien significatif mais pas très fort entre la note globale d’un joueur (`overall_rating`) et sa valeur marchande (`value`). 
- Il doit y avoir d'autres informations qui rentrent en compte pour déterminer la vlue d'un joueur. La note globale ne suffit pas à expliquer la valeur. On peut par exemple spéculer sur d'autres facteurs impactant la value : la popularité d'un joueur peut faire grimper sa valeur marchande. De plus, toutes le positions n'ont peut être pas la même valeur marchande. Lorsqu'on évalue la valeur marchande par poste :

![val par postes](../images/val_par_poste.png)

On peut se rendre compte que la value moyenne diffère selon les postes. Il est peu étonnanty de constater que les attaquants sont mieux payés en moyenne que les défenseurs. Cela peut confirmer notre hypothèse : la valeur marchande peut être influencée par le poste bien que le joueur ait un très bon rating.


**Corrélation entre Potential et wage :**

Corrélation entre 'potential' et 'wage' : 0.48.
- Ici aussi il y a une corrélation positive moyenne: Les sportifs au plus haut potentiel attireront 
- Le salaire n'est pas entièrement corrélé au potentiel estimé du joueur.
- On observe que le salaire est plus corrélé à la note actuelle, `overall_rating`, que le potentiel perçu du joueur.

**Attributs techniques :**

![correlations techniques](../images/correlation_attributs_techniques.png)

La matrice révèle une corrélation positive importante entre les attributs techniques liés à des compétences similaires. Par exemple :
- Dribbling, ball_control, agility, sprint_speed et reactions sont fortement corrélés entre eux.
- De même pour positioning, vision, composure et penalties.
- Pareil pour des attributs défensifs : defensive_awarness, standing_tackle, sliding_tackle et interceptions.
Les attributs techniques proches semblent aller ensemble, ce pourquoi on observe sur le graphe des carrés foncés. Il y a donc des groupes d'attributs (passe, attaque, défense, dribbles). Pour l'application de modèles nécessitant d'attributs peu corrélés, il serait possible d'aggréger les attributs techniques en classes d'attributs (attaque, defense etc.).

D'autres observations
- On voit que les attributs de gardien sont inversement proportionnels (valeurs jaunes) avec tous les autres attributs techniques. Un gardien n'aura pas de bonnes statistiques sur les autres postes et inversement. De plus, l'ensemble des attributs de gardien sont très fortement corrélés (presque 1). On ne pourrait garder qu'un seul attribut condensé pour le skill de guardien.  
- De manière générale, l'ensemble des attributs techniques sont corrélés entre eux. Un excellent joueur sera surement bon dans au moins tous les domaines. Cependant, cescorrélations sont modérées (< 0.5), ce qui signifie que chaque attribut procure des  informations unique. En revanche, on observe tout de même comme relevé précédemment d'encore plus fortes corrélations entre attributs de la même famille.
- Les notes d'attaque, défense etc. aggrégés sont évidemment fortement corrélés aux skills de la même famille. On ne pourraît garder que ces scores.

### C- Prise en main des données

Nous allons créer des équipes selon différents critères. On respecte la règle d'avoir un gardien et dix joueurs dont les postes respectifs correspondent aux postes qu'ils occupent (4 défenseurs, 4 milieux et 2 attaquants).

**1 Equipe la plus cher (`value`)**

Équipe la plus chère obtenue à l'aide de nos données:
| #  | Nom du joueur             | Poste simplifié | Valeur (€)  |
| -- | ------------------------- | --------------- | ----------- |
| 1  | Gianluigi Donnarumma      | GK              | 76,000,000  |
| 2  | Alessandro Bastoni        | DEF             | 88,500,000  |
| 3  | Jules Olivier Koundé      | DEF             | 83,000,000  |
| 4  | Achraf Hakimi Mouh        | DEF             | 78,500,000  |
| 5  | Virgil van Dijk           | DEF             | 77,500,000  |
| 6  | Lamine Yamal              | MID             | 140,500,000 |
| 7  | Jamal Musiala             | MID             | 133,500,000 |
| 8  | Cole Jermaine Palmer      | MID             | 111,000,000 |
| 9  | Mohamed Salah Hamed Ghaly | MID             | 104,000,000 |
| 10 | Vini Jr.                  | FWD             | 171,500,000 |
| 11 | Kylian Mbappé Lottin      | FWD             | 160,000,000 |


Valeur totale de l'équipe : 1,224,000,000 €. 
On remarque que la valeur totale de l'équipe est de plus d'un milliard ! De plus, il y a bien une hiérarchie des postes en terme de `value` puisque les attaquants les plus chers, sont plus chers que les meilleurs milieux, eux-même plus chers que les défenseurs et gardiens.

**2 Equipe la plus forte (`overall_rating`)**

| #  | Nom du joueur             | Poste simplifié | Note globale |
| -- | ------------------------- | --------------- | ------------ |
| 1  | Alisson                   | GK              | 89           |
| 2  | Virgil van Dijk           | DEF             | 90           |
| 3  | Antonio Rüdiger           | DEF             | 88           |
| 4  | Alessandro Bastoni        | DEF             | 87           |
| 5  | Jonathan Glao Tah         | DEF             | 87           |
| 6  | Mohamed Salah Hamed Ghaly | MID             | 91           |
| 7  | Kevin De Bruyne           | MID             | 89           |
| 8  | Jamal Musiala             | MID             | 88           |
| 9  | Raphinha                  | MID             | 88           |
| 10 | Vini Jr.                  | FWD             | 90           |
| 11 | Harry Edward Kane         | FWD             | 90           |
Valeur moyenne générale de l’équipe : 89


**3 Comparaison**

On remarque que l'équipe n'est pas la même. Cependant, de nombreux joueurs figurant comme les plus chers sont aussi dans les plus forts de leur poste (Jamal Musiala, Alessandro Bastoni, Virgil van Dijk).
- L’équipe la plus chère comprend des joueurs comme Lamine Yamal ou Kylian Mbappé, dont la valeur marchande est extrêmement haute.
- L'équipe la plus forte a des rating très élevés mais les joueurs coutent un peu moins cher que les précédents.
- On constate cependant que la valeur moyenne de l'équipe la plus cher est de 88, soit 1 point en dessous de la meilleure équipe. 

Interprétation:
- Ces observations confirment que l'overall rating influence fortement la valeur d’un joueur, elle n’explique pas entièrement celle-ci (corrélation de 0.58).
- Donc d'autres facteurs que le niveau de jeu viennent influencer la valeur marchande. Nous avions par exemple évoqué la question du poste, de la popularité et le marketing, et aussi le potentiel du joueur (s'il est jeune par exemple).

**Meilleurs équipes par leagues**

Nous avons créé les meilleurs équipes pour chaque legaue :

| Ligue              | Joueur                          | Poste | Note générale |
| ------------------ | ------------------------------- | ----- | ------------- |
| **Premier League** | Virgil van Dijk                 | DEF   | 90            |
|                    | Trent John Alexander-Arnold     | DEF   | 86            |
|                    | Joško Gvardiol                  | DEF   | 84            |
|                    | Micky van de Ven                | DEF   | 83            |
|                    | Bukayo Saka                     | FWD   | 88            |
|                    | Alexander Isak                  | FWD   | 86            |
|                    | Alisson                         | GK    | 89            |
|                    | Mohamed Salah Hamed Ghaly       | MID   | 91            |
|                    | Kevin De Bruyne                 | MID   | 89            |
|                    | Cole Jermaine Palmer            | MID   | 87            |
|                    | Sandro Tonali                   | MID   | 85            |
| **La Liga**        | Antonio Rüdiger                 | DEF   | 88            |
|                    | Jules Olivier Koundé            | DEF   | 86            |
|                    | Balde                           | DEF   | 83            |
|                    | Vivian                          | DEF   | 83            |
|                    | Vini Jr.                        | FWD   | 90            |
|                    | Kylian Mbappé Lottin            | FWD   | 90            |
|                    | Thibaut Nicolas Marc Courtois   | GK    | 89            |
|                    | Raphinha                        | MID   | 88            |
|                    | Lamine Yamal                    | MID   | 86            |
|                    | Nico Williams                   | MID   | 85            |
|                    | Dani Olmo                       | MID   | 85            |
| **Bundesliga**     | Jonathan Glao Tah               | DEF   | 87            |
|                    | Piero Martín Hincapié Reyna     | DEF   | 83            |
|                    | Kim Min Jae                     | DEF   | 83            |
|                    | Konrad Laimer                   | DEF   | 83            |
|                    | Harry Edward Kane               | FWD   | 90            |
|                    | Serhou Yadaly Guirassy          | FWD   | 86            |
|                    | Gregor Kobel                    | GK    | 86            |
|                    | Jamal Musiala                   | MID   | 88            |
|                    | Michael Akpovie Olise           | MID   | 85            |
|                    | Grimaldo                        | MID   | 85            |
|                    | Jeremie Agyekum Frimpong        | MID   | 84            |
| **Serie A**        | Alessandro Bastoni              | DEF   | 87            |
|                    | Theo Bernard François Hernández | DEF   | 86            |
|                    | Federico Dimarco                | DEF   | 85            |
|                    | Francesco Acerbi                | DEF   | 84            |
|                    | Romelu Lukaku                   | FWD   | 83            |
|                    | Randal Kolo Muani               | FWD   | 81            |
|                    | Mike Maignan                    | GK    | 87            |
|                    | Hakan Çalhanoğlu                | MID   | 86            |
|                    | Rafael Leão                     | MID   | 85            |
|                    | Christian Pulišić               | MID   | 84            |
|                    | Mattia Zaccagni                 | MID   | 83            |
| **Süper Lig**      | Stefan Savić                    | DEF   | 80            |
|                    | Abdülkerim Bardakcı             | DEF   | 79            |
|                    | Diego Carlos                    | DEF   | 79            |
|                    | Roland Sallai                   | DEF   | 77            |
|                    | Victor Osimhen                  | FWD   | 87            |
|                    | Ciro Immobile                   | FWD   | 82            |
|                    | Dominik Livaković               | GK    | 80            |
|                    | Rafa                            | MID   | 83            |
|                    | Dušan Tadić                     | MID   | 82            |
|                    | Filip Kostić                    | MID   | 81            |
|                    | Gabriel Sara                    | MID   | 79            |


Il y a 42 ligues. Nous n'afficheront donc pas toutes les équipes ici.
Nous pouvons faire de même pour les équipes nationale en triant par pays. Voici par exemple ce que nous obtenons pour la meilleure équipe de joueurs français :

| name                               | club_position_simple  | overall_rating | country_name |
|------------------------------------|-----------------------|----------------|--------------|
| Mike Peterson Maignan -            | GK                    | 87             | France       |
| Jules Olivier Koundé -             | DEF                   | 86             | France       |
| Theo Bernard François Hernández -  | DEF                   | 86             | France       |
| Lucas Digne -                      | DEF                   | 80             | France       |
| Michael Akpovie Olise -            | MID                   | 85             | France       |
| Aurélien Djani Tchouameni -        | MID                   | 84             | France       |
| Adrien Rabiot-Provost -            | MID                   | 83             | France       |
| Jonathan Clauss -                  | MID                   | 80             | France       |
| Kylian Mbappé Lottin -             | FWD                   | 90             | France       |
| Masour Ousmane Dembélé -           | FWD                   | 87             | France       |



**5 Nouvelle composition**

Nous allons choisir un nouveau critère pour composer la meilleure équipe possible selon ce critère. Puisque nous avons déjà des attributs 'score_attaque, score_defense' et score_physique par exemple, faisons une équipe avec le meilleur total : Cela va être déterminé par la moyenne de ces trois attributs.

| name                                  | club_position_simple | score_global |
|---------------------------------------|-----------------------|---------------|
| Bento -                               | GK                    | 54.45         |
| Emre Can -                            | DEF                   | 82.28         |
| Geoffrey Edwin Kondogbia -           | DEF                   | 80.13         |
| Marcos Javier Acuña -                | DEF                   | 78.82         |
| Robin Everardus Gosens -             | DEF                   | 78.10         |
| Jordan Brian Henderson -            | MID                   | 77.76         |
| Thomas Teye Partey -                | MID                   | 77.43         |
| Abdoulaye Doucouré -                | MID                   | 77.34         |
| Sandro Tonali -                     | MID                   | 76.69         |
| Ivan Perišić -                      | FWD                   | 78.44         |
| Georginio Gregion Emile Wijnaldum - | FWD                   | 76.21         |

Ici score_gloabl correspond à la moyenne de nos 3 attributs. 
Il serait possible de faire des équipes sur tous les attributs numériques possible. Par exemple, le meilleur ratio BMI/potentiel. 

