# Emotion-NLP — Détection automatique des émotions dans les messages clients

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00)
![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-1f425f)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)

Système de classification de messages clients courts (réseaux sociaux, avis, chat, e-mails)
en **6 émotions**, chacune associée à une **action métier**. Le projet compare trois
représentations vectorielles — **Keras Embedding**, **Word2Vec CBOW** et **Word2Vec Skip-Gram** —
combinées à deux architectures récurrentes — **SimpleRNN** et **LSTM** — puis déploie le
meilleur modèle dans une application **Streamlit**.

---

## Sommaire

1. [Contexte métier](#1-contexte-métier)
2. [Données](#2-données)
3. [Structure du projet](#3-structure-du-projet)
4. [Installation](#4-installation)
5. [Reproductibilité](#5-reproductibilité)
6. [Méthodologie](#6-méthodologie)
   - [Partie 1 — EDA](#partie-1--analyse-exploratoire-eda)
   - [Partie 2 — Prétraitement](#partie-2--prétraitement-et-préparation)
   - [Partie 3 — Keras Embedding](#partie-3--expérimentation-1--keras-embedding)
   - [Partie 4 — Word2Vec](#partie-4--expérimentation-2--word2vec)
   - [Partie 5 — Évaluation](#partie-5--évaluation-et-comparaison)
7. [Lecture métier des erreurs](#7-lecture-métier-des-erreurs)
8. [Application Streamlit](#8-application-streamlit)
9. [Résultats](#9-résultats)
10. [Limites et perspectives](#10-limites-et-perspectives)
11. [Auteurs](#11-auteurs)

---

## 1. Contexte métier

Une entreprise de e-commerce et de services en ligne reçoit chaque jour des dizaines de
milliers de messages. Le service relation client ne peut pas les traiter un par un, alors
que la réactivité dépend de l'état émotionnel du client.

Le modèle assigne à chaque message une émotion, qui déclenche automatiquement une action :

| Émotion | Signal | Action métier | Priorité |
|---|---|---|---|
| `anger` | Colère, agressivité | Escalade prioritaire vers un conseiller senior | 🔴 Critique |
| `fear` | Peur, inquiétude | Réassurance + support dédié | 🟠 Haute |
| `sadness` | Tristesse, déception | Geste commercial + réponse empathique | 🟡 Moyenne |
| `joy` | Satisfaction | Fidélisation + demande d'avis | 🟢 Basse |
| `love` | Attachement à la marque | Intégration au programme ambassadeur | 🟢 Basse |
| `surprise` | Étonnement | Analyse manuelle + remontée feedback produit | 🟡 Moyenne |

**Enjeu central :** le coût d'une erreur n'est pas symétrique. Laisser passer une colère
(coût de l'escalade manquée) est bien plus grave que classer à tort un message joyeux en
`love`. Le choix du modèle et de la métrique de sélection doit refléter cette asymétrie
(voir [section 7](#7-lecture-métier-des-erreurs)).

---

## 2. Données

**Dataset :** [`dair-ai/emotion`](https://huggingface.co/datasets/dair-ai/emotion) — messages
courts en anglais, étiquetés avec 6 émotions.

| Configuration | Split | Taille |
|---|---|---|
| `split` | train | 16 000 |
| `split` | validation | 2 000 |
| `split` | test | 2 000 |
| `unsplit` | train | 416 809 (non utilisé par défaut) |

Distribution du **train** (déséquilibre marqué, ratio ≈ 9,4:1 entre `joy` et `surprise`) :

| Émotion | Effectif | Part |
|---|---:|---:|
| `joy` | 5 362 | 33,5 % |
| `sadness` | 4 666 | 29,2 % |
| `anger` | 2 159 | 13,5 % |
| `fear` | 1 937 | 12,1 % |
| `love` | 1 304 | 8,1 % |
| `surprise` | 572 | 3,6 % |

Caractéristiques des textes (train) : longueur de 7 à 300 caractères (limite Twitter),
médiane 86 caractères, moyenne 96,8. Les messages sont donc **très courts**, ce qui
limite la profondeur des modèles récurrents et justifie un `max_length` modéré.

**Chargement :**

```python
from datasets import load_dataset

ds = load_dataset("dair-ai/emotion", "split")
train_df = ds["train"].to_pandas()
val_df = ds["validation"].to_pandas()
test_df = ds["test"].to_pandas()
```

**Stratégie de split — justification :**

- Les splits officiels (16k / 2k / 2k) sont conservés : ils respectent approximativement
  la distribution des classes du train (notamment `surprise` à ~3–4 %) et permettent une
  comparaison directe avec les benchmarks.
- Un **split stratifié** est néanmoins reconstruit à partir du train pour l'entraînement
  et la validation (85/15) lorsque l'on veut un jeu de validation plus grand ; la
  stratification garantit la présence des 6 classes, y compris `surprise`.
- **Contrôle de fuite :** vérification de l'intersection exacte des textes normalisés
  entre train / validation / test (`set` d'empreintes) et des doublons
  texte + label contradictoires. Tout texte présent dans plusieurs splits est retiré du
  train (ou des doublons labellisés de façon incohérente sont supprimés) avant
  l'entraînement. Le test reste **strictement intact** jusqu'à l'évaluation finale.

---

## 3. Structure du projet

```
Emotion-NLP/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_eda.ipynb                 # EDA, distribution, word clouds, longueurs, doublons
│   ├── 02_preprocessing.ipynb       # normalisation, split, tokenizer, padding, class weights
│   ├── 03_keras_embedding.ipynb     # Embedding + SimpleRNN / LSTM
│   ├── 04_word2vec.ipynb            # CBOW / Skip-Gram + SimpleRNN / LSTM
│   └── 05_evaluation.ipynb          # métriques, matrices de confusion, analyse d'erreurs
├── src/
│   ├── config.py                    # chemins, seeds, hyperparamètres, labels
│   ├── data.py                      # chargement + contrôle des fuites
│   ├── preprocessing.py             # nettoyage reproductible (train == inférence)
│   ├── embeddings.py                # entraînement W2V + matrice alignée sur le vocabulaire
│   ├── models.py                    # fabriques de modèles Keras
│   ├── train.py                     # entraînement + EarlyStopping + sauvegarde
│   ├── evaluate.py                  # métriques, rapports, matrices de confusion
│   └── predict.py                   # inférence unitaire / batch
├── app/
│   └── streamlit_app.py             # interface de démonstration
├── artifacts/                       # généré, non versionné
│   ├── tokenizer.json
│   ├── preprocessing.json
│   ├── label_encoder.json
│   ├── word2vec_cbow.model
│   ├── word2vec_sg.model
│   ├── embedding_matrix_*.npy
│   ├── model_*.keras
│   └── metrics/
└── tests/
    └── test_preprocessing.py        # non-régression du prétraitement
```

> Structure cible du dépôt. Les artefacts (`artifacts/`) et le dataset téléchargé ne sont
> pas versionnés : ils sont régénérés par les notebooks / scripts.

---

## 4. Installation

```bash
git clone <url-du-depot>
cd Emotion-NLP

python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

Dépendances principales :

```
datasets
pandas
numpy
scikit-learn
matplotlib
seaborn
wordcloud
tensorflow
gensim
streamlit
plotly
```

L'application se lance avec :

```bash
streamlit run app/streamlit_app.py
```

---

## 5. Reproductibilité

La reproductibilité entre entraînement et inférence est une **exigence du projet**, pas un
détail :

- **Seeds fixées** : `keras.utils.set_random_seed(SEED)` initialise Python, NumPy et le
  backend Keras avant la construction de chaque modèle ; le projet utilise Keras 3 avec
  le backend JAX.
- **Un seul module de prétraitement** (`src/preprocessing.py`) utilisé par les notebooks,
  l'entraînement et Streamlit. Aucune duplication de la logique de nettoyage.
- **Tokenizer Keras fitté uniquement sur le train**, puis sauvegardé
  (`tokenizer.json`) et rechargé à l'inférence. Le `vocab_size`, le `max_length` et la
  politique OOV sont stockés dans `preprocessing.json`.
- **Encoder de labels** sauvegardé (`label_encoder.json`) pour garantir l'ordre des classes.
- **Même version de Keras et du backend JAX** à l'entraînement et à l'inférence
  (épinglée dans `requirements.txt`).
- Les métriques et matrices de confusion sont écrites dans `artifacts/metrics/` pour être
  régénérées et comparées sans ré-entraîner.

---

## 6. Méthodologie

### Partie 1 — Analyse exploratoire (EDA)

- Dimensions, types, valeurs manquantes, doublons exacts.
- **Doublons contradictoires** : même texte normalisé associé à deux labels différents →
  quantifiés puis supprimés (ils injectent du bruit et faussent l'évaluation).
- Distribution des classes et mesure du déséquilibre (ratio majoritaire/minoritaire,
  entropie).
- Fréquence globale des mots et **top mots par émotion** ; **word clouds** par classe.
- Longueur en mots et en caractères (histogrammes, quantiles 90/95/99) → choix de
  `max_length`.
- Analyse qualitative : exemples ambigus (`love` vs `joy`, `fear` vs `surprise`),
  mots fortement associés à chaque émotion, ironie et sarcasme.

**Choix de `max_length` :** les textes sont plafonnés à 300 caractères. L'analyse des
quantiles montre que la quasi-totalité des messages tient en **50 tokens** ; `max_length=50`
couvre le corpus sans padding excessif, tout en restant compatible avec les modèles
récurrents. Les messages plus longs sont tronqués (queue supprimée) — impact marginal
documenté dans le notebook.

### Partie 2 — Prétraitement et préparation

**Normalisation (identique train / inférence) :**

1. Minuscules.
2. Remplacement des URLs, mentions `@user` et hashtags par des tokens génériques
   (`<url>`, `<user>`, `<hashtag>`) plutôt que suppression, pour conserver le signal.
3. Nettoyage regex des caractères non pertinents (ponctuation répétée, caractères
   spéciaux), normalisation des espaces.
4. **Conservation des négations** (`not`, `never`, `no`, `n't`) : elles portent un sens
   émotionnel fort (« not happy » ≠ « happy »). La négation est explicitement préservée
   et documentée ; une ablation sans négations est comparée en analyse de sensibilité.
5. Pas de stemming/lemmatisation par défaut : les modèles récurrents et Word2Vec
   exploitent les formes fléchies, et le stemming dégrade la lisibilité des embeddings.
   Une variante lemmatisée est évaluée en option.

**Split stratifié** Train / Validation / Test avec `train_test_split(..., stratify=y)` ou
`StratifiedKFold`, contrôle des proportions par classe, puis vérification d'absence de
fuite (intersection de textes normalisés).

**Tokenization et encodage :**

```python
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(train_texts)          # train uniquement
sequences = tokenizer.texts_to_sequences(texts)
padded = pad_sequences(sequences, maxlen=max_length, padding="post", truncating="post")
```

- `vocab_size = 20 000` (le vocabulaire réel est bien plus petit ; la marge évite les
  collisions).
- Les mots inconnus deviennent `<OOV>` (index 1) ; les séquences sont tronquées à 50
  tokens et paddées **après** la séquence.
- Labels encodés en entiers 0–5 via `LabelEncoder`, ordre sauvegardé.

**Déséquilibre des classes :**

- Calcul de `class_weight` inversement proportionnel à la fréquence :
  `weight_i = n_samples / (n_classes × count_i)`.
- Passé à `model.fit(class_weight=...)`, ce qui pénalise davantage les erreurs sur
  `surprise` et `love`.
- Une comparaison avec sur-échantillonnage est menée en analyse de sensibilité ;
  `class_weight` est retenu par défaut car il ne duplique pas les données et reste
  compatible avec la validation officielle.

### Partie 3 — Expérimentation 1 : Keras Embedding

- `Embedding(vocab_size, embedding_dim=100)` sur des séquences de forme
  `(batch, 55)` (`vocab_size` vient du tokenizer fitté sur le train), poids initialisés
  aléatoirement avec une seed fixe. `mask_zero=True` ignore le padding préfixé.
- **Embedding + SimpleRNN** : `SimpleRNN(64)` → `Dropout(0.5)` → `Dense(6, softmax)`.
- **Embedding + LSTM** : `LSTM(64)` → `Dropout(0.5)` → `Dense(6, softmax)`.
- Entraînement : Adam (`lr=1e-3`), `batch_size=64`, jusqu'à 20 epochs,
  `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` et
  `ReduceLROnPlateau`. Les poids `class_weight` sont calculés sur le train.
- Courbes `loss` / `accuracy` (train vs validation), époques optimales et écarts
  train-validation sont sauvegardés par `notebooks/03_keras_baselines.ipynb` dans
  `artifacts/` pour diagnostiquer le surapprentissage.

### Partie 4 — Expérimentation 2 : Word2Vec

Deux modèles Gensim entraînés **sur le corpus d'entraînement uniquement** :

| Paramètre | CBOW | Skip-Gram |
|---|---|---|
| `sg` | 0 | 1 |
| `vector_size` | 100 | 100 |
| `window` | 5 | 5 |
| `min_count` | 2 | 2 |
| `epochs` | 20 | 20 |
| `workers` | 1 (déterminisme) | 1 |

**Matrice d'embeddings alignée sur le vocabulaire Keras :**

- Pour chaque mot du vocabulaire Keras (index 1..`vocab_size-1`), on récupère le vecteur
  Word2Vec.
- **Traitement explicite des mots absents** (hors vocabulaire W2V, typiquement les mots
  de fréquence < `min_count`, les tokens spéciaux et `<OOV>`) :
  - vecteur nul, ou
  - moyenne des vecteurs des mots connus, ou
  - petite initialisation aléatoire (seedée).
  Le choix retenu est documenté ; les lignes correspondant à `<PAD>` et `<OOV>` sont
  initialisées à zéro.
- La couche `Embedding` est initialisée avec cette matrice et `trainable=True`
  (**fine-tuning**), ce qui permet d'adapter les vecteurs au corpus et à la tâche.
- Quatre modèles entraînés : `W2V-CBOW + SimpleRNN`, `W2V-CBOW + LSTM`,
  `W2V-SG + SimpleRNN`, `W2V-SG + LSTM`, avec la même procédure d'early stopping.

**Qualité des embeddings :** mots les plus proches (`most_similar`) pour des mots pivots
(`happy`, `angry`, `afraid`, `sad`, `love`, `wow`) et projection 2D (t-SNE ou PCA) colorée
par émotion dominante.

### Partie 5 — Évaluation et comparaison

Tous les modèles sont évalués sur **le même jeu de test**, avec les mêmes métriques :

- Accuracy.
- Precision, Recall, F1-score **par classe**.
- **Macro-F1** (poids égal à chaque émotion) et **Weighted-F1** (poids selon le support).
- Matrice de confusion (valeurs absolues et normalisées).
- Rapport `classification_report` sauvegardé par modèle.

**Comparaisons demandées :**

1. **Keras Embedding vs Word2Vec** — apport du pré-entraînement sur un corpus court ;
   coût de la taille du vocabulaire et des mots OOV.
2. **CBOW vs Skip-Gram** — CBOW lisse le contexte et capture mieux les catégories
   fréquentes ; Skip-Gram est plus robuste sur les mots rares et les petites classes.
3. **SimpleRNN vs LSTM** — le LSTM gère mieux les dépendances longues et le gradient
   qui disparaît ; le SimpleRNN est plus rapide et peut suffire sur des messages de
   ~20 mots.
4. **Fine-tuning vs embeddings gelés** — ablation avec `trainable=False` pour mesurer
   l'impact de l'adaptation des vecteurs.

**Critères de sélection du meilleur modèle :**

| Critère | Ce qui est mesuré |
|---|---|
| Performance | Macro-F1, Recall `anger` / `fear`, Weighted-F1 |
| Stabilité | Écart-type des métriques sur 3 seeds |
| Coût | Temps d'entraînement, temps d'inférence |
| Taille | Nombre de paramètres, taille du fichier `.keras` |
| Simplicité | Facilité de déploiement et de maintenance |

---

## 7. Lecture métier des erreurs

Les émotions se recouvrent naturellement :

- **`joy` ↔ `love`** : même valence positive, différence d'intensité et de cible
  (« j'aime ce produit » vs « je suis content de mon achat »).
- **`fear` ↔ `surprise`** : arousal élevé, vocabulaire proche (« I can't believe »,
  « what happened »), l'incertitude est commune.
- **`anger` ↔ `sadness`** : frustration et déception partagent un vocabulaire négatif.
- **`sadness` ↔ `fear`** : détresse et inquiétude se chevauchent.

**Matrice de coût métier (hypothèse à valider avec le métier) :**

| Erreur | Coût relatif |
|---|---:|
| `anger` → `sadness` / `joy` | 10 |
| `fear` → `joy` / `surprise` | 8 |
| `sadness` → `joy` | 5 |
| `surprise` → `joy` | 3 |
| `joy` ↔ `love` | 1 |

**Conséquences :**

- La métrique principale est le **Recall de `anger`** (ne pas manquer une escalade),
  complétée par le **Macro-F1** pour ne pas sacrifier les classes rares.
- L'accuracy seule est trompeuse : un modèle prédisant toujours `joy` atteindrait déjà
  ~35 % sur le test.
- Le seuil de décision peut être ajusté par classe (seuil plus bas pour `anger`/`fear`)
  pour favoriser le rappel au prix d'un peu de précision.
- Les faux négatifs `anger` sont analysés manuellement dans le notebook 05 (exemples,
  mots déclencheurs manquants, sarcasme).

---

## 8. Application Streamlit

L'application (`app/streamlit_app.py`) permet de :

- **Saisir un message** dans une zone de texte, ou **importer un fichier**
  `.txt` (un message par ligne) / `.csv` (colonne `text` détectée ou sélectionnable).
- Appliquer **exactement** le prétraitement d'entraînement (module partagé), la
  tokenisation et le padding sauvegardés.
- Obtenir l'**émotion prédite**, le **graphique des probabilités** (bar chart Plotly) et
  l'**action métier recommandée** avec son niveau de priorité.
- Afficher les **mots hors vocabulaire** détectés et la part de tokens OOV, pour
  signaler une prédiction peu fiable.

**Gestion des erreurs :**

| Cas | Comportement |
|---|---|
| Texte vide ou uniquement des espaces | Message d'erreur, aucune prédiction |
| Texte trop court (< 2 tokens) | Avertissement « signal faible » + prédiction avec réserve |
| Fichier invalide / mauvaise extension / CSV sans colonne texte | Erreur explicite, pas de crash |
| Fichier vide ou > limite de lignes | Message d'erreur et invitation à réduire |
| Message 100 % OOV | Prédiction marquée comme non fiable, probabilités affichées |
| Modèle ou tokenizer absent | Message d'installation / d'entraînement requis |

Lancement :

```bash
streamlit run app/streamlit_app.py
```

---

## 9. Résultats

> Les tableaux ci-dessous sont alimentés par `artifacts/metrics/comparison.csv`, produit
> par `notebooks/05_evaluation.ipynb`. Tant que les expériences n'ont pas été exécutées,
> les métriques restent vides ; elles ne sont jamais saisies à la main.

### Comparaison globale (jeu de test)

| Modèle | Accuracy | Macro-F1 | Weighted-F1 | Recall `anger` | Temps d'entraînement | Paramètres |
|---|---:|---:|---:|---:|---:|---:|
| Keras Embedding + SimpleRNN | — | — | — | — | — | — |
| Keras Embedding + LSTM | — | — | — | — | — | — |
| W2V CBOW + SimpleRNN | — | — | — | — | — | — |
| W2V CBOW + LSTM | — | — | — | — | — | — |
| W2V Skip-Gram + SimpleRNN | — | — | — | — | — | — |
| W2V Skip-Gram + LSTM | — | — | — | — | — | — |

### Métriques par classe — meilleur modèle

| Émotion | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `sadness` | — | — | — | 581 |
| `joy` | — | — | — | 695 |
| `love` | — | — | — | 159 |
| `anger` | — | — | — | 275 |
| `fear` | — | — | — | 224 |
| `surprise` | — | — | — | 66 |

### Matrices de confusion

Les matrices (absolues et normalisées) sont enregistrées dans
`artifacts/metrics/confusion_<modele>.png` et dans le notebook 05. Les confusions
attendues à analyser : `joy`/`love`, `fear`/`surprise`, `anger`/`sadness`.

### Synthèse

La synthèse (quel modèle est retenu, pourquoi, et quel compromis performance / coût /
stabilité est fait) est rédigée à l'issue des expériences dans
`notebooks/05_evaluation.ipynb`, section « Conclusion ». Le modèle retenu est sauvegardé
sous `artifacts/model_best.keras` et exposé par Streamlit.

---

## 10. Limites et perspectives

- **Domaine** : le dataset est composé de tweets anglais ; un déploiement sur des e-mails
  ou avis produits introduit un décalage de domaine. Prévoir un ré-entraînement ou une
  adaptation sur des données internes.
- **Langue** : modèle monolingue anglais ; une version française nécessiterait un corpus
  annoté ou un modèle multilingue.
- **Classes** : 6 émotions, sans classe `neutral`, alors qu'une grande partie des
  messages clients est factuelle. Une classe `neutral` ou un modèle de détection
  « message actionnable » serait utile en production.
- **Sarcasme et ironie** : mal capturés par les modèles récurrents ; envisager des
  modèles pré-entraînés (BERT, DistilBERT) pour comparer.
- **Calibration** : les probabilités ne sont pas calibrées ; un seuillage métier par
  classe (plutôt qu'un `argmax`) est recommandé.
- **Dérive** : surveiller la distribution des prédictions et des OOV en production
  (data drift), avec ré-entraînement périodique.
- **Perspectives** : attention, BiLSTM, CNN + embeddings, Transformers, apprentissage
  multi-tâches (émotion + intention), explicabilité (mots saillants) pour les conseillers.

---

## 11. Auteurs

Projet réalisé dans le cadre du parcours **Ingénierie IA — NLP**.

- **Nom** : _à compléter_
- **Formation** : _à compléter_
- **Année** : 2026

---

## Licence

Projet pédagogique. Le dataset `dair-ai/emotion` est distribué sous licence
**« other »** ; se référer à sa [carte Hugging Face](https://huggingface.co/datasets/dair-ai/emotion)
et à la licence du corpus d'origine (*Emotion Dataset*, Saravia et al.) pour les
conditions d'utilisation.
