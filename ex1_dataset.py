# =============================================================================
# Exercice 1 — Exploration et Préparation du Dataset California Housing
# =============================================================================

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

torch.manual_seed(42)
np.random.seed(42)

# =============================================================================
# PARTIE 1.1 — Chargement et analyse exploratoire
# =============================================================================

# Q1 — Chargement du dataset
print("=" * 60)
print("Q1 — Chargement du dataset California Housing")
print("=" * 60)

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['Target'] = housing.target

print(f"\nNombre d'exemples   : {df.shape[0]}")
print(f"Nombre de features  : {len(housing.feature_names)}")
feature_names = list(housing.feature_names)
print(f"Noms des features   : {feature_names}")
print(f"\n--- 5 premières lignes ---")
print(df.head())
print(f"\n--- Statistiques descriptives ---")
print(df.describe().round(4))

# Q2 — Distribution de la variable cible
print("\n" + "=" * 60)
print("Q2 — Distribution de la variable cible (MedHouseVal)")
print("=" * 60)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Histogramme
axes[0].hist(df['Target'], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0].set_xlabel('Valeur médiane (x100k $)')
axes[0].set_ylabel('Fréquence')
axes[0].set_title('Distribution de MedHouseVal')
axes[0].axvline(df['Target'].mean(), color='red', linestyle='--', label=f"Moyenne={df['Target'].mean():.2f}")
axes[0].axvline(df['Target'].median(), color='orange', linestyle='--', label=f"Médiane={df['Target'].median():.2f}")
axes[0].legend()

# Boxplot
axes[1].boxplot(df['Target'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='steelblue', alpha=0.7))
axes[1].set_ylabel('Valeur médiane (x100k $)')
axes[1].set_title('Boxplot de MedHouseVal')

plt.tight_layout()
plt.savefig('q2_target_distribution.png', dpi=120)
plt.show()

# Commentaire automatique
skewness = df['Target'].skew()
print(f"\nAsymétrie (skewness) : {skewness:.4f}")
print(f"Valeur max           : {df['Target'].max():.2f}")
print(f"% de valeurs à 5.0   : {(df['Target'] == 5.0).mean() * 100:.2f}%")
print("\nCommentaire :")
print("  → Distribution asymétrique à droite (skewness > 0)")
print("  → Plafonnement artificiel visible à 5.0 (environ 5% des données)")
print("  → Présence de valeurs élevées (outliers) au-delà de 4.0")

# Q3 — Heatmap de corrélation
print("\n" + "=" * 60)
print("Q3 — Heatmap de corrélation")
print("=" * 60)

corr = df.corr()

plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8})
plt.title('Matrice de corrélation — California Housing')
plt.tight_layout()
plt.savefig('q3_correlation_heatmap.png', dpi=120)
plt.show()

# Feature la plus corrélée à la target
target_corr = corr['Target'].drop('Target').abs().sort_values(ascending=False)
print(f"\nFeature la plus corrélée à la target : {target_corr.index[0]} (r={corr['Target'][target_corr.index[0]]:.4f})")

# Paire la plus colinéaire (hors target)
feat_corr = corr.drop('Target', axis=0).drop('Target', axis=1)
np.fill_diagonal(feat_corr.values, 0)
max_idx = feat_corr.abs().stack().idxmax()
print(f"Paire la plus colinéaire : {max_idx[0]} / {max_idx[1]} (r={feat_corr.loc[max_idx]:.4f})")

# =============================================================================
# PARTIE 1.2 — Prétraitement et pipeline PyTorch
# =============================================================================

# Q4 — Split 70/15/15 avec stratification
print("\n" + "=" * 60)
print("Q4 — Split train/val/test (70/15/15)")
print("=" * 60)

X = housing.data
y = housing.target.reshape(-1, 1)

# Bins de stratification sur la target
y_bins = pd.cut(y.flatten(), bins=10, labels=False)

# Split 70/30 d'abord
X_train, X_temp, y_train, y_temp, bins_train, bins_temp = train_test_split(
    X, y, y_bins, test_size=0.30, random_state=42, stratify=y_bins
)

# Split 15/15 du reste
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42, stratify=bins_temp
)

print(f"Train      : {X_train.shape[0]} exemples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Validation : {X_val.shape[0]} exemples ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"Test       : {X_test.shape[0]} exemples ({X_test.shape[0]/len(X)*100:.1f}%)")

# Q5 — StandardScaler (fit sur train uniquement)
print("\n" + "=" * 60)
print("Q5 — Normalisation StandardScaler")
print("=" * 60)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit + transform sur train
X_val_sc   = scaler.transform(X_val)          # transform uniquement
X_test_sc  = scaler.transform(X_test)         # transform uniquement

print("Scaler fitté sur le train uniquement.")
print(f"Mean train après scaling : {X_train_sc.mean():.6f}  (attendu ≈ 0)")
print(f"Std  train après scaling : {X_train_sc.std():.6f}   (attendu ≈ 1)")
print("\nPourquoi ne pas fitter sur val/test ?")
print("  → Evite le data leakage : le modèle ne doit jamais 'voir' val/test")
print("  → Garantit que les statistiques de normalisation sont inconnues du modèle")
print("  → Simule les conditions réelles de déploiement")

# Q6 — TensorDataset et DataLoader
print("\n" + "=" * 60)
print("Q6 — Création des DataLoaders")
print("=" * 60)

# Conversion en tenseurs PyTorch
X_train_t = torch.FloatTensor(X_train_sc)
y_train_t = torch.FloatTensor(y_train)
X_val_t   = torch.FloatTensor(X_val_sc)
y_val_t   = torch.FloatTensor(y_val)
X_test_t  = torch.FloatTensor(X_test_sc)
y_test_t  = torch.FloatTensor(y_test)

# Datasets
train_ds = TensorDataset(X_train_t, y_train_t)
val_ds   = TensorDataset(X_val_t,   y_val_t)
test_ds  = TensorDataset(X_test_t,  y_test_t)

# DataLoaders
train_loader = DataLoader(train_ds, batch_size=64,  shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=256, shuffle=False)
test_loader  = DataLoader(test_ds,  batch_size=256, shuffle=False)

# Vérification
xb, yb = next(iter(train_loader))
print(f"X batch shape : {xb.shape}   (attendu [64, 8])")
print(f"y batch shape : {yb.shape}   (attendu [64, 1])")
print(f"X mean        : {xb.mean():.4f}   (attendu ≈ 0.0)")
print(f"X std         : {xb.std():.4f}    (attendu ≈ 1.0)")

print("\n✓ Exercice 1 terminé. Données prêtes pour l'entraînement.")

# =============================================================================
# Export des objets pour les autres exercices
# =============================================================================
# Ces variables seront importées dans les autres exercices via :
#   from ex1_dataset import train_loader, val_loader, test_loader
#   from ex1_dataset import X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t
#   from ex1_dataset import scaler
