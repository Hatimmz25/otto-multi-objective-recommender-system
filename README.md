# OTTO — Multi-Objective Recommender System

Projet universitaire — Web Mining & LLMs | Hatim Mazigh

Système de recommandation de produits à partir de sessions e-commerce anonymes. Trois objectifs : prochain clic, futurs ajouts au panier et futures commandes. Chaque objectif produit 20 identifiants de produits distincts.

![Architecture du système](assets/graphical_abstract.png)

## Données et métrique

[Compétition OTTO](https://www.kaggle.com/competitions/otto-recommender-system) — 12 899 779 sessions et 216 716 096 interactions dans le train complet, 1 671 803 sessions de test tronquées. Les événements contiennent `session`, `aid`, `ts` et `type` (0 = clic, 1 = panier, 2 = commande). Aucune métadonnée produit n'est utilisée.

Le Recall@20 micro-agrégé divise la somme des hits par la somme des min(20, nombre de cibles distinctes), séparément pour chaque objectif. Le score officiel est `0.1 * R_clicks + 0.3 * R_carts + 0.6 * R_orders`.

## Méthodologie

- **V1 — Baseline** : historique de session, fréquence, décroissance exponentielle de la récence, poids par interaction et complément par popularité.
- **V2 — Co-visitation** : trois matrices creuses (clicks, carts-orders, buy2buy), fenêtre de 24 h, 20 derniers événements, jusqu'à 40 voisins par produit. Calcul par blocs et shards, avec agrégation sur disque. Fusion des voisins, de l'historique et de la popularité pour obtenir 50 candidats, puis top 20.
- **V3 — Re-ranking** : 28 variables (session, historique, rang initial, popularité historique, signaux des trois matrices) et trois LGBMRanker LambdaRank indépendants. Les candidats sont classés puis tronqués à 20. Les modèles sont entraînés par groupes de session.

## Résultats

### Validation originale et leaderboard

| Modèle | Local original | Kaggle public | Kaggle privé |
|---|---:|---:|---:|
| V1 | 0.483918 | 0.48904 | 0.49066 |
| V2 | 0.566017 | 0.57790 | 0.57798 |
| V3 | Non comparable | **0.58738** | **0.58706** |

V2 atteint un Candidate Recall@50 pondéré de 0.606791 et un Oracle@20 de 0.608550 sur la validation originale. Les deux métriques ont des dénominateurs différents.

### Comparaison indépendante sur 450 312 sessions communes

| Modèle | Clicks | Carts | Orders | Score |
|---|---:|---:|---:|---:|
| V1 | 0.328722 | 0.310311 | 0.591839 | 0.481069 |
| V2 | 0.518948 | 0.405546 | 0.647448 | 0.562027 |
| V3 | 0.526156 | 0.416265 | 0.655172 | 0.570598 |
| Oracle | 0.588778 | 0.458220 | 0.679228 | 0.603881 |

Gain V3 contre V2 : +0.008571 (+1.53 % relatif) sur le même holdout. Sur Kaggle, V3 améliore le score public de V2 de +0.00948 (+1,64 %) et celui de V1 de +0.09834 (+20,11 %). Le score privé final est de 0.58706. Les trois soumissions ont été acceptées après la date limite. L’objectif initial de 0.575 est dépassé ; la cible expérimentale de 0.590 n’est pas atteinte. Le fichier de soumission V3 comporte 5 015 409 clés uniques, sans anomalie de format ni doublon selon les contrôles du notebook.

## Structure du dépôt

```text
notebooks/           # Six notebooks avec résultats enregistrés
assets/              # Graphical abstract
results/scores.csv   # Résultats historiques et holdout
requirements.txt     # Dépendances Python
script-video.md      # Présentation orale
README.md
```

## Reproduction sur Kaggle

Importer les notebooks dans l'ordre ci-dessous. Utiliser Python, CPU, et les données Kaggle en lecture seule. Bibliothèques : Polars, NumPy, Pandas, PyArrow, Numba, DuckDB, LightGBM, Matplotlib, Seaborn, psutil. Les versions observées au notebook 06 sont Polars 1.35.2 et LightGBM 4.6.0.

Ajouter les sources suivantes selon les instructions de chaque notebook :
- [Données officielles](https://www.kaggle.com/competitions/otto-recommender-system/data)
- [Parquet optimisés](https://www.kaggle.com/datasets/radek1/otto-full-optimized-memory-footprint)
- [Validation locale](https://www.kaggle.com/datasets/radek1/otto-train-and-test-data-for-local-validation)

| Notebook | Rôle | Dépendance supplémentaire | Soumission |
|---|---|---|---|
| 01 | Exploration | — | Non |
| 02 | Validation et métrique | — | Non |
| 03 | Baseline | — | Oui |
| 04 | Six matrices locales/officielles | — | Non |
| 05 | Top 50 et top 20 | Output 04 | Oui |
| 06 | Trois rankers et inférence | Outputs 04 et 05 | Oui |

Sauvegarder les versions exécutées et ajouter les outputs requis via **Add Input**. Les notebooks utilisent `/kaggle/input` et écrivent dans `/kaggle/working`. Soumettre uniquement `submission.csv` pour les notebooks 03, 05 et 06. Les fichiers de données, matrices, candidats et modèles volumineux sont à conserver sur Kaggle, pas dans Git. Les notebooks fournis contiennent les résultats d'exécution.

## Validation et limites

Le découpage historique est temporel : train local avant la semaine de validation ; train officiel avant le test. Pour V3, 75 % des sessions locales constituent le pool d'apprentissage et 25 % le holdout ; jusqu'à 100 000 groupes sont échantillonnés par objectif avant filtrage. Cette séparation par session ne simule pas strictement un service en temps réel. La popularité des préfixes observables utilisée par V1/V2 est transductive, sans labels cachés. La couverture des candidats limite le re-ranking ; les scores historiques et holdout ne doivent pas être comparés directement. Les ressources et temps dépendent de l'environnement Kaggle.

## Références

- [Documentation OTTO](https://github.com/otto-de/recsys-dataset)
- [LightGBM](https://lightgbm.readthedocs.io/)
- [Notebook V1 sur Kaggle](https://www.kaggle.com/code/hatimmz/otto-03-baseline?scriptVersionId=379463672)
- [Notebook V3 sur Kaggle](https://www.kaggle.com/code/hatimmz/otto-06-reranking?scriptVersionId=380066772)
- [Notebook V2 sur Kaggle](https://www.kaggle.com/code/hatimmz/otto-05-candidate-generation?scriptVersionId=380048327)

Les données sont soumises aux conditions de la compétition et de leurs sources. Vérifier ces conditions avant toute redistribution.
