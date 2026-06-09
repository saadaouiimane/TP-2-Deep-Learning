# =============================================================================
# Exercice 5 — Random Search — Exploration Efficace de l'Espace Continu
# =============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import time
from scipy import stats

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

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
        train_one_epoch(model, train_loader, optimizer, criterion, clip_value)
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
# PARTIE 5.1 — Espace de recherche continu
# =============================================================================
print("=" * 60)
print("Q1 — Espace de recherche continu + sample_config")
print("=" * 60)

search_space = {
    # Distributions continues (log-uniform pour lr et wd)
    'lr'          : ('log_uniform', 1e-4, 1e-2),
    'weight_decay': ('log_uniform', 1e-5, 1e-2),
    'dropout_rate': ('uniform',     0.0,  0.5),
    'clip_value'  : ('uniform',     0.5,  5.0),
    # Distributions discrètes
    'hidden_dims' : ('choice', [[64, 32], [128, 64], [128, 64, 32],
                                 [256, 128, 64], [256, 128, 64, 32]]),
    'activation'  : ('choice', ['relu', 'leaky_relu', 'elu', 'selu']),
}

def sample_config(space):
    """Tire une configuration aléatoire depuis l'espace de recherche."""
    config = {}
    for key, spec in space.items():
        dist = spec[0]
        if dist == 'log_uniform':
            # Échantillonnage log-uniforme : exp(U[log(min), log(max)])
            log_min = np.log(spec[1])
            log_max = np.log(spec[2])
            config[key] = float(np.exp(np.random.uniform(log_min, log_max)))
        elif dist == 'uniform':
            config[key] = float(random.uniform(spec[1], spec[2]))
        elif dist == 'choice':
            config[key] = random.choice(spec[1])
    return config

# Test
np.random.seed(0); random.seed(0)
cfg_test = sample_config(search_space)
print("Exemple de configuration tirée :")
for k, v in cfg_test.items():
    print(f"  {k:<15} : {v}")

# Illustration de la différence uniforme vs log-uniforme
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
N_samples = 10000

# Linéaire
lr_linear = np.random.uniform(1e-4, 1e-2, N_samples)
axes[0].hist(lr_linear, bins=50, color='steelblue', alpha=0.8, edgecolor='white')
axes[0].set_title('Sampling linéaire de lr\n(sur-représente les grandes valeurs)')
axes[0].set_xlabel('lr')
axes[0].set_ylabel('Fréquence')

# Log-uniforme
lr_log = np.exp(np.random.uniform(np.log(1e-4), np.log(1e-2), N_samples))
axes[1].hist(lr_log, bins=50, color='seagreen', alpha=0.8, edgecolor='white')
axes[1].set_title('Sampling log-uniforme de lr\n(équiprobable par décade)')
axes[1].set_xlabel('lr')
axes[1].set_xscale('log')

plt.tight_layout()
plt.savefig('q5_1_log_uniform_demo.png', dpi=120)
plt.show()

# =============================================================================
# PARTIE 5.2 — Implémentation du Random Search
# =============================================================================

model_init_params = {'input_dim', 'hidden_dims', 'output_dim',
                     'activation', 'use_bn', 'dropout_rate'}

def random_search(search_space, n_trials, train_loader, val_loader, epochs=80):
    """
    Random Search : n_trials tirages aléatoires depuis search_space.
    Retourne un DataFrame trié par val_mse croissant.
    """
    results = []
    print(f'Random Search : {n_trials} tirages × {epochs} epochs max')
    print('-' * 60)

    for trial in range(n_trials):
        config = sample_config(search_space)
        config['epochs'] = epochs
        config['early_stopping_patience'] = 15
        config['use_bn'] = True

        torch.manual_seed(trial)
        np.random.seed(trial)
        random.seed(trial)

        model_kwargs = {k: v for k, v in config.items() if k in model_init_params}
        model = DeepFFN(**model_kwargs)

        _, best_mse, elapsed = train_model(model, train_loader, val_loader, config)

        results.append({
            **config,
            'val_mse': best_mse,
            'trial'  : trial,
            'time_s' : elapsed
        })

        print(f'  Trial {trial+1:3d}/{n_trials} | val_MSE={best_mse:.4f}  ({elapsed:.1f}s)')
        print(f'  lr={config["lr"]:.2e}  wd={config["weight_decay"]:.2e}  '
              f'dr={config["dropout_rate"]:.2f}  act={config["activation"]}')

    df = pd.DataFrame(results).sort_values('val_mse').reset_index(drop=True)
    return df

# =============================================================================
# Q3 — Lancement du Random Search (n=48)
# =============================================================================
print("\n" + "=" * 60)
print("Q3 — Random Search avec 48 tirages")
print("=" * 60)

# Reset des seeds
np.random.seed(42)
random.seed(42)

rs_results = random_search(search_space, n_trials=48,
                            train_loader=train_loader,
                            val_loader=val_loader,
                            epochs=80)

print('\n=== TOP 10 configurations Random Search ===')
display_cols = ['hidden_dims', 'activation', 'dropout_rate', 'lr', 'weight_decay', 'val_mse']
print(rs_results[display_cols].head(10).to_string(index=False))

rs_results.to_csv('random_search_results.csv', index=False)
print("\nRésultats sauvegardés dans : random_search_results.csv")

# =============================================================================
# PARTIE 5.3 — Comparaison Grid Search vs Random Search
# =============================================================================
print("\n" + "=" * 60)
print("Q4 — Best-so-far : Grid Search vs Random Search")
print("=" * 60)

# Chargement des résultats Grid Search (ou simulation si non disponibles)
try:
    gs_results = pd.read_csv('grid_search_results.csv')
    print("Résultats Grid Search chargés depuis grid_search_results.csv")
except FileNotFoundError:
    print("Fichier grid_search_results.csv non trouvé. Utilisation d'un placeholder.")
    gs_results = pd.DataFrame({'val_mse': np.random.uniform(0.2, 0.5, 48)})

def best_so_far(df_results, col='val_mse'):
    """Meilleur MSE cumulatif après chaque essai (ordre d'évaluation)."""
    # Remettre dans l'ordre d'évaluation (index original avant tri)
    if 'trial' in df_results.columns:
        ordered = df_results.sort_values('trial')['val_mse'].values
    else:
        ordered = df_results['val_mse'].values  # suppose ordre d'éval = ordre d'index CSV
    return np.minimum.accumulate(ordered)

gs_bsf = best_so_far(gs_results)
rs_bsf = best_so_far(rs_results)

# Aligner sur le même nombre de configs
n_min = min(len(gs_bsf), len(rs_bsf))

plt.figure(figsize=(9, 5))
plt.plot(range(1, len(gs_bsf) + 1), gs_bsf, label='Grid Search',   color='royalblue',  lw=2)
plt.plot(range(1, len(rs_bsf) + 1), rs_bsf, label='Random Search', color='tomato',     lw=2)
plt.xlabel('Nombre de configurations évaluées')
plt.ylabel('Meilleur val_MSE trouvé')
plt.title('Convergence : Grid Search vs Random Search')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('q5_4_gs_vs_rs.png', dpi=120)
plt.show()

print(f"\nGrid Search   — meilleur MSE final : {gs_bsf[-1]:.4f}")
print(f"Random Search — meilleur MSE final : {rs_bsf[-1]:.4f}")

# =============================================================================
# Q5 — Analyse des distributions des hyperparamètres
# =============================================================================
print("\n" + "=" * 60)
print("Q5 — Distribution des HP pour les 10 meilleurs vs 10 pires")
print("=" * 60)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Analyse des hyperparamètres — Random Search', fontsize=13)

# a) Scatter lr vs val_mse, coloré par dropout_rate
sc = axes[0].scatter(rs_results['lr'], rs_results['val_mse'],
                     c=rs_results['dropout_rate'], cmap='plasma', alpha=0.7, s=50)
axes[0].set_xscale('log')
axes[0].set_xlabel('Learning Rate (log)')
axes[0].set_ylabel('Val MSE')
axes[0].set_title('(a) lr vs val_MSE (coloré par dropout)')
plt.colorbar(sc, ax=axes[0], label='dropout_rate')
axes[0].grid(alpha=0.3)

# b) Scatter weight_decay vs val_mse
axes[1].scatter(rs_results['weight_decay'], rs_results['val_mse'],
                color='seagreen', alpha=0.7, s=50)
axes[1].set_xscale('log')
axes[1].set_xlabel('Weight Decay (log)')
axes[1].set_ylabel('Val MSE')
axes[1].set_title('(b) weight_decay vs val_MSE')
axes[1].grid(alpha=0.3)

# c) Violin plot : dropout_rate top 10 vs bottom 10
top10_dr    = rs_results.head(10)['dropout_rate'].values
bottom10_dr = rs_results.tail(10)['dropout_rate'].values
vp = axes[2].violinplot([top10_dr, bottom10_dr], positions=[0, 1], showmedians=True)
for i, pc in enumerate(vp['bodies']):
    pc.set_facecolor(['royalblue', 'tomato'][i])
    pc.set_alpha(0.7)
axes[2].set_xticks([0, 1])
axes[2].set_xticklabels(['Top 10', 'Bottom 10'])
axes[2].set_ylabel('Dropout Rate')
axes[2].set_title('(c) Distribution dropout — top vs bottom 10')
axes[2].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('q5_5_hp_analysis.png', dpi=120)
plt.show()

# =============================================================================
# Q6 — Corrélation de Spearman
# =============================================================================
print("\n" + "=" * 60)
print("Q6 — Corrélation de Spearman : HP vs val_mse")
print("=" * 60)

continuous_hps = ['lr', 'weight_decay', 'dropout_rate', 'clip_value']
spearman_table = []

for hp in continuous_hps:
    corr, pval = stats.spearmanr(rs_results[hp], rs_results['val_mse'])
    spearman_table.append({
        'Hyperparamètre'   : hp,
        'Corrélation Spearman' : round(corr, 4),
        'p-value'          : round(pval, 4),
        'Significatif (p<0.05)': '✓' if pval < 0.05 else '✗'
    })

spearman_df = pd.DataFrame(spearman_table).sort_values(
    'Corrélation Spearman', key=abs, ascending=False)
print(spearman_df.to_string(index=False))

print(f"\nHyperparamètre le plus influent : "
      f"{spearman_df.iloc[0]['Hyperparamètre']} "
      f"(Spearman = {spearman_df.iloc[0]['Corrélation Spearman']})")

# Barplot des corrélations
fig, ax = plt.subplots(figsize=(8, 4))
colors_sp = ['tomato' if c > 0 else 'royalblue'
             for c in spearman_df['Corrélation Spearman']]
ax.barh(spearman_df['Hyperparamètre'], spearman_df['Corrélation Spearman'],
        color=colors_sp, alpha=0.8)
ax.set_xlabel('Corrélation de Spearman avec val_MSE')
ax.set_title('Influence des hyperparamètres continus (Random Search)')
ax.axvline(0, color='black', lw=0.8)
ax.grid(alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('q5_6_spearman.png', dpi=120)
plt.show()

print("\n✓ Exercice 5 terminé.")
print("  Figures : q5_1_log_uniform_demo.png, q5_4_gs_vs_rs.png,")
print("            q5_5_hp_analysis.png, q5_6_spearman.png")
print("  CSV     : random_search_results.csv")
