# MM-CTR : Multi-Modal Click-Through Rate Prediction

Modèle de prédiction de clic (CTR) qui combine l'identité de l'article, son contenu **textuel** (BERT) et **visuel** (CLIP), ses tags, les informations temporelles et le comportement de l'utilisateur.

## 🎥 Vidéo d'explication

Une vidéo présente l'architecture complète et le fonctionnement du code :

▶️ **[Voir la vidéo d'explication]
https://drive.google.com/file/d/1z0I-czrcwL0RF9oisQPE3noxn8Ma2DE9/view?usp=sharing**




## 🧠 Architecture du modèle

```
Données brutes
   │
   ▼
① Item Encoder ──► Article cible (96d)
   │
   ▼
② Target-aware Transformer ──► Short-Term (1536d) + Long-Term (96d)
   + Similarity Features (32d) + Statistical Features (32d)
   │
   ▼
③ Concaténation (1856d)
   │
   ▼
④ DCN-V2 ──► Dense 64 → Dense 32 → Sigmoid ──► Probabilité de clic
```

### ① Item Encoder : représentation de l'article

| Représentation | Type | Dimension | Projection |
|---|---|---|---|
| ID Embedding | entraînable | 64 | → 96 |
| PRE Embedding | pré-calculé | 128 | → 96 |
| BERT Embedding | pré-calculé (texte) | – | → 96 |
| CLIP Embedding | pré-calculé (image) | – | → 96 |
| Tags Embedding | EmbeddingBag entraînable | – | 96 |

PRE, BERT, CLIP et Tags sont combinés par une **Gate Fusion**. L'embedding **ID est ajouté après** cette fusion. **Sortie : article de 96 dimensions.**

Autres entrées : historique des 32 derniers éléments, Time Buckets, Likes (32d), Views (32d), 19 Statistical Features.

### ② Extraction des caractéristiques

**Target-aware Transformer**
1. Historique + embeddings temporels + embeddings positionnels.
2. Ajout de l'article cible à chaque position (192d).
3. Projection Target-aware : 192 → 96.
4. Transformer Encoder : 3 couches, 8 têtes, Feed Forward 256, Dropout 0,1.

**Blocs de sortie**
- **Short-Term Interest** : 16 dernières sorties, flatten, 16 × 96 = **1536d**.
- **Long-Term Interest** : Max Pooling masqué sur les positions valides, **96d**.
- **Similarity Features** : Max, Mean Top-3 et Mean pour PRE, BERT et CLIP, plus History Fill Ratio = 10 caractéristiques, MLP 10 → 32.
- **Statistical Features** : 19 caractéristiques, MLP 19 → 64 → 32.

### ③ Concaténation : 1856 dimensions

| Composant | Dimension |
|---|---|
| Short-Term Interest | 1536 |
| Long-Term Interest | 96 |
| Target Item | 96 |
| Likes | 32 |
| Views | 32 |
| Similarity Features | 32 |
| Statistical Features | 32 |
| **Total** | **1856** |

### ④ Prédiction DCN-V2

- **Cross Network** : 3 Cross Layers, interactions explicites entre les caractéristiques.
- **Deep Network** : Dense 1024 → 512 → 256, relations non linéaires.
- Fusion des deux branches, puis Dense 64, Dense 32 et **Sigmoid**, qui donne la probabilité de clic entre 0 et 1.

---

## ⚙️ Utilisation

Tout le code est dans **un seul notebook Jupyter** (`.ipynb`).

1. Ouvrir le notebook dans Jupyter, Google Colab ou Kaggle.
2. Installer les bibliothèques nécessaires (PyTorch, NumPy, Pandas, etc.).
3. Placer les données et les embeddings pré-calculés (BERT, CLIP, PRE) au bon emplacement.
4. Exécuter les cellules dans l'ordre : **Entrée → Extraction → Fusion → Prédiction**.

## 📌 Hyperparamètres principaux

| Paramètre | Valeur |
|---|---|
| Dimension de l'article | 96 |
| Longueur de l'historique | 32 |
| Couches Transformer | 3 |
| Têtes d'attention | 8 |
| Feed Forward | 256 |
| Dropout | 0,1 |
| Cross Layers | 3 |
| Deep Network | 1024 → 512 → 256 |
| Tête finale | 64 → 32 → Sigmoid |


