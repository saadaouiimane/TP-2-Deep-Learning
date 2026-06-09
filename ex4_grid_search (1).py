# =============================================================================
# Exercice 4 — Grid Search — Recherche Exhaustive d'Hyperparamètres
# =============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
import time

torch.manual_seed(42)
np.random.seed(42)

# ── Préparation des données ───────────────────────────────────────────────
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def prepare_data():
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target.reshape(-1, 1)
    y_bins = pd.cut(y.flatten(), bins=10, labels=False)
    X_train, X_temp, y_train, y_temp, b_tr, b_te = train_test_split(
        X, y, y_bins, test_size=0.30, random_state=42, stratify=y_bins)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=b_te)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)
    def to_loader(X, y, bs, shuffle):
        return DataLoader(
            TensorDataset(torch.FloatTensor(X), torch.FloatTensor(y)),
            batch_size=bs, shuffle=shuffle)
    return (to_loader(X_train_sc, y_train, 64, True),
            to_loader(X_val_sc,   y_val,   256, False),
            to_loader(X_test_sc,  y_test,  256, False))

train_loader, val_loader, test_loader = prepare_data()

# ── DeepFFN ───────────────────────────────────────────────────────────────
class DeepFFN(nn.Module):
    def __init__(self, input_dim=8, hidden_dims=None, output_dim=1,
                 activation='relu', use_bn=True, dropout_rate=0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        self.activation_name = activation
        self.layers = nn.ModuleList()
        in_dim = input_dim
        for h_dim in hidden_dims:
            block = [nn.Linear(in_dim, h_dim)]
            if use_bn:
                block.append(nn.BatchNorm1d(h_dim))
            block.append(self._get_activation(activation))
            if dropout_rate > 0.0:
                block.append(nn.Dropout(p=dropout_rate))
            self.layers.append(nn.Sequential(*block))
            in_dim = h_dim
        self.output_layer = nn.Linear(in_dim, output_dim)
        self._init_weights()

    def _get_activation(self, name):
        return {'relu': nn.ReLU(), 'leaky_relu': nn.LeakyReLU(0.01),
                'elu': nn.ELU(), 'selu': nn.SELU(), 'tanh': nn.Tanh()}[name]

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self.activation_name in {'relu', 'leaky_relu', 'elu'}:
                    nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                else:
                    nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.output_layer(x)

# ── Fonctions d'entraînement ──────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, clip_value=1.0):
    model.train()
    total_loss, total_gnorm, n = 0.0, 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        total_gnorm += nn.utils.clip_grad_norm_(model.parameters(), clip_value).item()
        optimizer.step()
        total_loss += loss.item() * len(xb)
        n          += len(xb)
    return total_loss / n, total_gnorm / len(loader)

def evaluate(model, loader, criterion):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            all_preds.append(model(xb).numpy())
            all_targets.append(yb.numpy())
    y_pred = np.concatenate(all_preds).flatten()
    y_true = np.concatenate(all_targets).flatten()
    return (mean_squared_error(y_true, y_pred),
            mean_absolute_error(y_true, y_pred),
            r2_score(y_true, y_pred))

def train_model(model, train_loader, val_loader, config):
    optimizer = optim.Adam(model.parameters(),
                           lr=config['lr'],
                           weight_decay=config.get('weight_decay', 0.0))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5, min_lr=1e-6)
    criterion  = nn.MSELoss()
    clip_value = config.get('clip_value', 1.0)
    best_val   = float('inf')
    patience   = config.get('early_stopping_patience', 15)
    no_improve = 0
    t0 = time.time()
    for epoch in range(config.get('epochs', 80)):
        tr_loss, _ = train_one_epoch(model, train_loader, optimizer, criterion, clip_value)
        va_mse, _, _ = evaluate(model, val_loader, criterion)
        scheduler.step(va_mse)
        if va_mse < best_val:
            best_val   = va_mse
            no_improve = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    return None, best_val, time.time() - t0

# =============================================================================
# PARTIE 4.1 — Définition de la grille complète
# =============================================================================
print("=" * 60)
print("Q1 — Grille d'hyperparamètres complète")
print("=" * 60)

param_grid_full = {
    'hidden_dims' : [[64, 32], [128, 64], [128, 64, 32], [256, 128, 64]],
    'activation'  : ['relu', 'leaky_relu', 'elu'],
    'dropout_rate': [0.0, 0.2, 0.3],
    'lr'          : [1e-3, 5e-4],
    'weight_decay': [0.0, 1e-4],
    'clip_value'  : [1.0, 5.0],
}

n_configs = 1
for v in param_grid_full.values():
    n_configs *= len(v)
print(f"Total configurations Grid Search complet : {n_configs}")
print("  4 × 3 × 3 × 2 × 2 × 2 =", n_configs)

# =============================================================================
# PARTIE 4.2 — Implémentation du Grid Search
# =============================================================================

def grid_search(param_grid, train_loader, val_loader, epochs=80):
    """
    Recherche exhaustive sur toutes les combinaisons du param_grid.
    Retourne un DataFrame trié par val_mse croissant.
    """
    # Paramètres acceptés par DeepFFN.__init__
    model_params = {'input_dim', 'hidden_dims', 'output_dim',
                    'activation', 'use_bn', 'dropout_rate'}

    keys   = list(param_grid.keys())
    values = list(param_grid.values())
    combos = list(itertools.product(*values))
    results = []

    print(f'Grid Search : {len(combos)} configurations × {epochs} epochs max')
    print('-' * 60)

    for i, combo in enumerate(combos):
        config = dict(zip(keys, combo))
        config['epochs'] = epochs
        config['early_stopping_patience'] = 15
        config['use_bn'] = True

        torch.manual_seed(42)
        model_kwargs = {k: v for k, v in config.items() if k in model_params}
        model = DeepFFN(**model_kwargs)

        _, best_mse, elapsed = train_model(model, train_loader, val_loader, config)

        results.append({**config, 'val_mse': best_mse, 'time_s': elapsed})
        print(f'  [{i+1:3d}/{len(combos)}] val_MSE={best_mse:.4f}  ({elapsed:.1f}s)')

    df = pd.DataFrame(results).sort_values('val_mse').reset_index(drop=True)
    return df

# =============================================================================
# PARTIE 4.3 — Exécution sur sous-espace réduit
# =============================================================================
print("\n" + "=" * 60)
print("Q3 — Grid Search sur sous-espace réduit (48 configs)")
print("=" * 60)

param_grid_small = {
    'hidden_dims' : [[64, 32], [128, 64, 32], [256, 128, 64]],
    'activation'  : ['relu', 'leaky_relu'],
    'dropout_rate': [0.1, 0.3],
    'lr'          : [1e-3, 5e-4],
    'weight_decay': [1e-4, 1e-3],
    'clip_value'  : [1.0],
}

n_small = 1
for v in param_grid_small.values():
    n_small *= len(v)
print(f"Configurations dans le sous-espace : {n_small}")
print("  3 × 2 × 2 × 2 × 2 × 1 =", n_small)

gs_results = grid_search(param_grid_small, train_loader, val_loader, epochs=80)

print('\n=== TOP 10 configurations Grid Search ===')
display_cols = ['hidden_dims', 'activation', 'dropout_rate', 'lr', 'weight_decay', 'val_mse']
print(gs_results[display_cols].head(10).to_string(index=False))

# Sauvegarde des résultats
gs_results.to_csv('grid_search_results.csv', index=False)
print("\nRésultats sauvegardés dans : grid_search_results.csv")

# =============================================================================
# Q4 — Visualisations des résultats
# =============================================================================
print("\n" + "=" * 60)
print("Q4 — Visualisations Grid Search")
print("=" * 60)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Analyse des résultats — Grid Search', fontsize=14, fontweight='bold')

# a) Boxplot : val_mse par activation
ax = axes[0, 0]
acts = gs_results['activation'].unique()
data_act = [gs_results[gs_results['activation'] == a]['val_mse'].values for a in acts]
bp = ax.boxplot(data_act, labels=acts, patch_artist=True)
colors_bp = ['#4472C4', '#ED7D31', '#A9D18E']
for patch, color in zip(bp['boxes'], colors_bp):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_ylabel('Val MSE')
ax.set_title('(a) Distribution val_MSE par activation')
ax.grid(alpha=0.3, axis='y')

# b) Boxplot : val_mse par dropout_rate
ax = axes[0, 1]
drs = sorted(gs_results['dropout_rate'].unique())
data_dr = [gs_results[gs_results['dropout_rate'] == d]['val_mse'].values for d in drs]
bp2 = ax.boxplot(data_dr, labels=[str(d) for d in drs], patch_artist=True)
for patch, color in zip(bp2['boxes'], ['#4472C4', '#ED7D31']):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax.set_ylabel('Val MSE')
ax.set_xlabel('Dropout Rate')
ax.set_title('(b) Distribution val_MSE par dropout_rate')
ax.grid(alpha=0.3, axis='y')

# c) Heatmap : lr × weight_decay → val_mse moyen
ax = axes[1, 0]
pivot = gs_results.groupby(['lr', 'weight_decay'])['val_mse'].mean().unstack()
sns.heatmap(pivot, ax=ax, annot=True, fmt='.4f', cmap='YlOrRd',
            linewidths=0.5, cbar_kws={'label': 'Val MSE moyen'})
ax.set_title('(c) Heatmap : lr × weight_decay → val_MSE moyen')
ax.set_xlabel('Weight Decay')
ax.set_ylabel('Learning Rate')

# d) Barplot des 15 meilleures configurations
ax = axes[1, 1]
top15 = gs_results.head(15).copy()
top15['arch_size'] = top15['hidden_dims'].apply(lambda x: len(x))
colors_size = {2: '#4472C4', 3: '#ED7D31', 4: '#A9D18E'}
bar_colors = [colors_size.get(s, 'gray') for s in top15['arch_size']]
bars = ax.barh(range(len(top15)), top15['val_mse'], color=bar_colors, alpha=0.8)
ax.set_yticks(range(len(top15)))
ax.set_yticklabels([f"cfg_{i+1}" for i in range(len(top15))], fontsize=8)
ax.set_xlabel('Val MSE')
ax.set_title('(d) Top 15 configurations (couleur = nb couches)')
ax.invert_yaxis()
# Légende
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=f'{n} couches')
                   for n, c in colors_size.items()]
ax.legend(handles=legend_elements, loc='lower right', fontsize=8)
ax.grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('q4_grid_search_visualizations.png', dpi=120)
plt.show()

# =============================================================================
# Q5 — Impact individuel de chaque hyperparamètre
# =============================================================================
print("\n" + "=" * 60)
print("Q5 — Variance de val_mse par hyperparamètre")
print("=" * 60)

hp_variance = {}
for hp in ['hidden_dims', 'activation', 'dropout_rate', 'lr', 'weight_decay']:
    col = gs_results[hp].astype(str) if hp == 'hidden_dims' else gs_results[hp]
    grouped_std = gs_results.groupby(col)['val_mse'].mean().std()
    hp_variance[hp] = grouped_std

hp_var_df = pd.DataFrame.from_dict(hp_variance, orient='index',
                                    columns=['Variance inter-groupes (std)'])
hp_var_df = hp_var_df.sort_values('Variance inter-groupes (std)', ascending=False)
print(hp_var_df.to_string())

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(hp_var_df.index, hp_var_df['Variance inter-groupes (std)'],
       color='steelblue', alpha=0.8, edgecolor='white')
ax.set_ylabel('Std des moyennes de val_MSE')
ax.set_title('Impact individuel de chaque hyperparamètre (Grid Search)')
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('q4_5_hp_importance.png', dpi=120)
plt.show()

print(f"\nHyperparamètre le plus impactant : {hp_var_df.index[0]}")
print("\n✓ Exercice 4 terminé.")
print("  Figures : q4_grid_search_visualizations.png, q4_5_hp_importance.png")
print("  CSV     : grid_search_results.csv")
