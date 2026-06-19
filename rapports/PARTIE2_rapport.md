# Projet de Fouille de Données et Auto-ML  
## Partie 2 – Clustering
### Rapport sur le Clustering des données FIFA

**Master 2 Informatique – Université de Lille**  
**UE: De la Fouille de Données à l’Auto-ML**  
**Année universitaire : 2025-2026**

**Auteur :**  Benjamin OLIVE 

**Date :** 
04/11/2025

---

## Introduction

Nous allons explorer plusieurs méthodes de clustering en suivant les propositions du sujet. Nous esseyerons de comprendre les résultats obtenus par le clustering, identifier les meilleurs résultats et enfin essayer de remplacer un joueur par un similaire. Ce rapport est la partie 2 suivant une partie 1 qui concernait le traitement au préalable des données. Bien que nous devrons à nouveau traiter les données afin de pouvoir appliquer les algorithmes de clustering, nous commençons par le traitement qui a avait été détaillé dans le rapport P1. Ce pré-traitement ne sera pas abordé ici.

## Préparation des données

Puisque les algorithmes de clustering nécessitent certains traitements supplémentaires, nous détaillerons les choix qui ont guidé cette préparation. Il y a 82 features au départ et nous réduiront ce nombre.

### 1. Filtrage et sélection


Puisque les algorithmes de clustering nécessitent que les variables soient numériques, nous avons supprimé l'ensemble des variables non numériques. Cependant, certaines variables non numériques pourraît être transformées.  Elles pourraîent être encodées par un OneHot ou bien de manière ordinale (valeur numérique classée). Pour cela,
- On détermine les variables de type objet
- On exclu les variables que l'on prévoit de supprimer à l'aide de la consigne et des observations personnelles.
- On peut par exemple se baser sur le nombre de modalités et leur type.

Ce travail a donc permi de déterminer trois classes de variables non numériques
- Variables à supprimer comme country_league_id et l'ensemble des id ou dob,
- Encodage ordinal pour les attributs ordonnés comme work_rate, Dwage ou même body_type (ordonné d'une certaine manière),
- Encodage One-Hot pour les attributs non ordonnés (ex. club_position_simple, preferred_foot),

L'ensemble des colonnes supprimées sont donc soit inutiles pour l'analyse, soit des valeurs uniques tels que les id qui ne permettront pas de distinguer les joueurs. Enfin nous supprimons aussi certaines colonnes conformément à la consigne notamment tous les doublons ou attributs ayant servi à calculer ainsi que tous les attributs des gardiens. En bref, seules les variables numériques ont été retenues pour le calcul des clusters, à l’exception de Player Value, Wage et Overall Rating, qui pourraient biaiser la classification par leur forte corrélation avec la performance globale.

### 2. Normalisation

Toutes les variables numériques ont été centrées et réduites à l’aide d’un StandardScaler de Scikit-learn afin d’éviter que certaines variables dont l'échelle serrait plus grande (ex. height, weight) n'influence plus les calculs à cause des calculs de distance. En effet, puisque la distance euclidienne est utilisée dans nos algorithmes de clustering, il faudrait que chaque catégorie soit sur des échelles comparable. Nous avons donc normalisé les données:
- Les variables numériques continues telles que value, wage, BMI, age, score_attaque, score_physique etc.
- Les variables ordinales que nous avons déterminé plus tôt : GA, DValue, DWage, international_reputation, skill_moves, etc.
- Mais ne PAS normaliser les variables boolléennes.

On peut aussi noter que les valeurs manquantes (Nan) on été remplacées par les valeurs moyennes. Ce choit a été fait pour ne pas influencer les résultats avec les valeurs manquantes sachant que dans la partie 1, un grand nombre de variables avaient été remplacé au cas par cas par la valeur minimale quand on estimer que les valeurs manquantes correspondaient aux joueurs peu connu (et donc pas exemple au plus bas salaire).

## 2.1 K-means

L’algorithme K-means cherche à partitionner les données en k groupes en minimisant l’inertie intra-classe, c’est-à-dire la somme des distances au centre de chaque cluster. Étant sensible à la position des centroïdes initiaux, il est recommandé d’effectuer plusieurs exécutions (jusqu’à 31 ici). On ne garde que la solution médiane afin de comparer les scores entre les différents paramètres.

### Méthode du coude

Nous avons d’abord appliqué la méthode du coude, en observant l’évolution de l’inertie intra-classe en fonction du nombre de clusters k. On observe sur le graphique le point d’inflexion du graphique qui nous indique le nombre optimal de cluster.

![courbe coude](../images/courbe_coude.png)


**Résultat** : On observe que le point d'inflexion est k=4. Le nombre optimal de cluster serait donc de 4. Cela correspond donc à un clusterinng avec 4 groupes.

### Méthode du coefficient de silhouette:

Recommençons pour déterminer k avec une seconde méthode. Cette second approche repose sur coefficient de silhouette, qui mesure la cohésion intra-cluster et la séparation inter-clusters. La valeur moyenne du coefficient pour chaque k a été calculée afin d’identifier la valeur optimale.

![evolution coeff silhouette](../images/coeff_silhouette.png)

**Résultat** : le maximum du score est atteint pour k = 2, Il y aurait donc une meilleure séparation pour 6 clusters.

### Comparaison entre les 2 méthodes :

On remarque que C1 présente 4 clusters relativement équilibrés alors que C2 a un cluster 0 aveec seulement 2002 individus contre plus de 15000 dans le second groupe. De plus, nous pouvons mener une analyse comparative entre les clusters obtenus. Le tableau suivant indique le nombre d'invididus d'une classe du clustering C1 se retrouvant dans les classes de C2.

![tableau comapraison clustering](../images/comp_c1_c2.png)

Ce tableau croisé permet de voir quels groupes se recoupent.
- Il n'y a aucune personne dans le groupe 0 de c1 et 0 de c2 : donc groupe 0 de c1 = groupe 1 de c2
- De même pour le groupe 2 de c1
- Inversement pour le groupe 3 de c1 qui correspond au groupe 0 de c2
- Mais le groupe 1 de c1 a autant de correspondances dans le groupe 1 que le groupe 0 de c2.

Ces observations peuvent en partie s'expliquer par le déséquilibre des catégories pour le clustering c2 (silhouette). De plus, on avait évoqué en cors qu'il y avait un biais poussant k=2 à avoir de meilleurs résultats.

### Recherche d’un remplaçant pour Mbappé

A l'aide des clusters obtenus, nous pouvons trouver des remplaçants pour un joueur donné. L'exemple suivant cherchait à trouver un remplçant à Mbappé. Nous avons tout d'abord identifié le clsuter de Mbappé puis avons sélectionné le joueur dont la distance euclidienne sur tous les axes est la plus proche avec Mbappé. 

Ainsi, le Joueur le plus proche de Mbappé dans le cluster (remplaçant potentiel) est **Vinicius José Paixão de Oliveira Junior**. Ce joueur est un allier gauche, donc considéré comme attaquant dans notre simplification des post, de la même taille à 2cm prêt que Mbappé et évoluant au Real Madrid. A la hauteur de mes connaissances en foot, ce résultat ne semble pas absurde. Son salaire est très élevé et se trouvait donc surement dans la même catégorie que Mbappé (malgré que celui de Mbappé soit bien supérieur, ils sont tous les deux dans la catégorie des plus hauts salaires), et a été multi-récompensé.

## 2.2 Autres algorithmes de clustering

Nous avons testé deux autres algorithmes de clustering :
- réutilisons data puisque le traitement a déjà été fait
- application de DBSCAN
- application de WARD

### 2.2.1 DBSCAN

Cet algorithme repose sur le rapprochement des points les uns aux autres.

![nombre clusters dbscan selon epsilon](../images/dbscan.png)

DBSCAN semble échouer fortement ici :
- Le score silhouette est toujours négatif. On en déduis que les joueurs sont plus proches d’autres clusters que du leur. Le clustering réalisé est donc mauvais
- Le nombre de cluster est très élevé. On n'arrive donc ici pas à différencier les joueurs en groupes.
- La méthode détecte plusieurs petits clusters denses et un nombre non négligeable de points considérés comme du bruit.

Il y a peut-être pas assez de variance dans les features pour le dbscan. Il n'arrive pas à différencier des groupes clairs. Il est donc difficile d'intépréter avec autant de clusters. 

### 2.2.2 Ward (Hierarchical Clustering)

Voici les résultats de l'expérience avec Ward :

![ward](../images/Ward_silhouette.png)

On en déduis que le nombre de cluster optimal ici est 2 puisqu'on obtient avec ce paramètre le meilleur score de silhouette. Avec deux cluster, le score de silhouette est de 0.7 soit bien meilleur que pour d'autres paramètres puisqu'il est plus proche de 1.

### Visualisation

On peut réaliser une PCA pour réduire les dimensions à 2 afin de visualiser les données et observer les clusters trouvés par nos différentes méthodes bien qu'il y ait une perte de sens dans les dimensions. On représente ici les clusterings pour chaque méthode où on a obtennu le nombre k optimal et le meilleur score possible.

![visualisation clusterings](../images/Visualisation_clusterings.png)

On observe bien que Dbscan détermine des clusters très localisés et la plupart des points ne sont pas dans un cluster. Ensuite, on peut comparer le choix de k=4 contre k=2. On observe qu'un des cluster est le même pour les deux méthodes. On a donc un cluster pour k=2 qui correspond à 3 lorsque k=4. Sur la PCA, il semble que l'ensemble ait été coupé verticalement. Globalement, les données après PCA ne sont pas facilement distinguables en clusters à l'oeil nu.

## 2.3 Indices de validité du clustering (PyCVI)

Nous avons utilisé la bibliothèque PyCVI, qui propose une douzaine d’indices afin de valider ou non les structures obtennues précedemment. Choisissons 3 mesure parmi les 12 permis par pycvi :-
- Nous choisirons à nouveau silhouette car très utilisé et on pourra comparer les résultats précédetns avec de nouvelles mesures
- Davies–Bouldin (DB) car indique si les cluster sont bien séparés ou bien trop proches
- Xie–Beni (XB) car de la forme (mesure de la densité intra-cluster)/(Séparation aux autres clusters) 

![comparaison avec pycvi](../images/comparaisons_pycvi.png)

On observe donc sur ces 3 mesures différentes que les k optimaux sont toujours 2. En effet, on cherche à maximiser le silhouette score et minimiser Davies-Bouldin index ainsi que l'index de Xie-Benie. On peut en déduire que pour l'ensemble de ces scores de similarité, le nombre optimal de cluster est 2. Cela correspond bien aux résultats obtenus précédemment. De plus, les visualisations avec PCA pour réduire les dimensions confirment cette manière de diviser en 2 cluster sur ce dataset. En revanche, l'interprétabilité est plus complexe.


## Conclusions

Nous pouvons faire plusieurs observations. Tout d'abord, l'ensemble des clusterings réalisés sont peu satisfaisant. Bien qu'on puisse obtenir au mieux un score de silhouette de 0.7 se rapprochant de 1, il est difficile d'interpréter les clusters obtenus et les algorithmes classique de clustering sont peu éfficient. Il est connu que ces algorithmes ont des difficultés lorsque les données sont soit en haute dimension ou bien lorsque les données sont très hétéorgènes. Or l'expérience avec le dbscan nous indique que les données sont très hétérogènes. Il est alors difficile d'tidentifier des clusters. Ainsi, l’étude montre que malgré la diversité des méthodes, la structure intrinsèque des données FIFA est faiblement segmentée. 

La démarche adoptée ici était de garder un maximum de features numériques. Cependant, si l'objectif était de classifier selon le profil de jeu des joueurs, on pourraît limiter encore plus le nombre de features. Les notions de salaire par exemple pourraît être retirées pour ne garder que ce qui concerne les capacités en match. Les résultats pourraîent alors plus classifier selon les profil de jeu des joueurs mais serait plus proche des notions des posts des joueurs. 

Cependant, la recherche d’un joueur équivalent à Mbappé illustre l’intérêt du clustering pour la recommandation de profils. On peut observer que le résultat obtenu est satisfaisant étant donné les qualifications du joueur proposé par l'algorithme. 

