# =============================================================================
# Exercice 3 — Analyse de l'Impact de Chaque Technique de Stabilisation
# =============================================================================

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

torch.manual_seed(42)
np.random.seed(42)

# On importe les classes et fonctions définies dans ex2
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Re-création des données et des fonctions (pour fichier autonome)
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import time
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ── Préparation des données ────────────────────────────────────────────────
def prepare_data():
    housing = fetch_california_housing()
    X = housing.data
    y = housing.target.reshape(-1, 1)
    y_bins = pd.cut(y.flatten(), bins=10, labels=False)
    X_train, X_temp, y_train, y_temp, bins_train, bins_temp = train_test_split(
        X, y, y_bins, test_size=0.30, random_state=42, stratify=y_bins)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=bins_temp)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)
    X_train_t  = torch.FloatTensor(X_train_sc)
    y_train_t  = torch.FloatTensor(y_train)
    X_val_t    = torch.FloatTensor(X_val_sc)
    y_val_t    = torch.FloatTensor(y_val)
    X_test_t   = torch.FloatTensor(X_test_sc)
    y_test_t   = torch.FloatTensor(y_test)
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64,  shuffle=True)
    val_loader   = DataLoader(TensorDataset(X_val_t,   y_val_t),   batch_size=256, shuffle=False)
    test_loader  = DataLoader(TensorDataset(X_test_t,  y_test_t),  batch_size=256, shuffle=False)
    return (train_loader, val_loader, test_loader,
            X_train, y_train, X_val, y_val, X_test, y_test, scaler)

(train_loader, val_loader, test_loader,
 X_train, y_train, X_val, y_val, X_test, y_test, scaler) = prepare_data()

# ── DeepFFN ────────────────────────────────────────────────────────────────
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
        acts = {'relu': nn.ReLU(), 'leaky_relu': nn.LeakyReLU(0.01),
                'elu': nn.ELU(), 'selu': nn.SELU(), 'tanh': nn.Tanh()}
        return acts[name]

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

# ── Fonctions d'entraînement ───────────────────────────────────────────────
def train_one_epoch(model, loader, optimizer, criterion, clip_value=1.0):
    model.train()
    total_loss, total_gnorm, n = 0.0, 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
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
    import torch.optim as optim
    optimizer  = optim.Adam(model.parameters(),
                            lr=config['lr'],
                            weight_decay=config.get('weight_decay', 0.0))
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5, min_lr=1e-6)
    criterion  = nn.MSELoss()
    clip_value = config.get('clip_value', 1.0)
    history    = {'train_mse': [], 'val_mse': [], 'val_mae': [], 'val_r2': [],
                  'lr': [], 'grad_norm': []}
    best_val   = float('inf')
    patience   = config.get('early_stopping_patience', 20)
    no_improve = 0
    t0         = time.time()
    for epoch in range(config.get('epochs', 200)):
        tr_loss, gnorm = train_one_epoch(model, train_loader, optimizer, criterion, clip_value)
        va_mse, va_mae, va_r2 = evaluate(model, val_loader, criterion)
        scheduler.step(va_mse)
        history['train_mse'].append(tr_loss)
        history['val_mse'].append(va_mse)
        history['val_mae'].append(va_mae)
        history['val_r2'].append(va_r2)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        history['grad_norm'].append(gnorm)
        if va_mse < best_val:
            best_val = va_mse
            no_improve = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            no_improve += 1
            if no_improve >= patience:
                break
    return history, best_val, time.time() - t0

# =============================================================================
# PARTIE 3.1 — Ablation Study : BatchNorm vs Dropout vs L2
# =============================================================================
print("=" * 60)
print("Partie 3.1 — Ablation Study")
print("=" * 60)

BASE_CONFIG = {
    'hidden_dims'            : [128, 64, 32],
    'activation'             : 'relu',
    'lr'                     : 1e-3,
    'clip_value'             : 1.0,
    'epochs'                 : 100,
    'early_stopping_patience': 15,
}

# Q1 — 5 variantes
variants = {
    'A — Baseline complet' : {'use_bn': True,  'dropout_rate': 0.2, 'weight_decay': 1e-4},
    'B — Sans BatchNorm'   : {'use_bn': False, 'dropout_rate': 0.2, 'weight_decay': 1e-4},
    'C — Sans Dropout'     : {'use_bn': True,  'dropout_rate': 0.0, 'weight_decay': 1e-4},
    'D — Sans L2 (wd=0)'   : {'use_bn': True,  'dropout_rate': 0.2, 'weight_decay': 0.0},
    'E — Aucune régul.'    : {'use_bn': False, 'dropout_rate': 0.0, 'weight_decay': 0.0},
}

ablation_results = {}
for name, variant_cfg in variants.items():
    print(f"\n  Entraînement : {name}")
    config = {**BASE_CONFIG, **variant_cfg}
    torch.manual_seed(42)
    model = DeepFFN(
        hidden_dims  = config['hidden_dims'],
        activation   = config['activation'],
        use_bn       = config['use_bn'],
        dropout_rate = config['dropout_rate']
    )
    history, best_val, elapsed = train_model(model, train_loader, val_loader, config)
    ablation_results[name] = {
        'history'   : history,
        'best_val'  : best_val,
        'time'      : elapsed
    }
    print(f"    → best_val_MSE={best_val:.4f}  |  temps={elapsed:.1f}s")

# Tableau récapitulatif
print("\n" + "=" * 60)
print("Tableau récapitulatif — Ablation Study")
print("=" * 60)
print(f"{'Configuration':<25} {'Best Val MSE':>12} {'Temps (s)':>10}")
print("-" * 50)
for name, res in ablation_results.items():
    print(f"{name:<25} {res['best_val']:>12.4f} {res['time']:>10.1f}")

# Q2 — Comparaison des courbes val_mse
colors = ['royalblue', 'tomato', 'seagreen', 'darkorange', 'purple']
comparisons = [
    ('A — Baseline complet', 'B — Sans BatchNorm',  'Impact de BatchNorm'),
    ('A — Baseline complet', 'C — Sans Dropout',    'Impact de Dropout'),
    ('A — Baseline complet', 'E — Aucune régul.',   'Impact de toutes les régularisations'),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Ablation Study — Comparaison des courbes val_MSE', fontsize=13)

for ax, (cfg1, cfg2, title) in zip(axes, comparisons):
    h1 = ablation_results[cfg1]['history']['val_mse']
    h2 = ablation_results[cfg2]['history']['val_mse']
    ax.plot(range(1, len(h1) + 1), h1, label=cfg1, color='royalblue', linewidth=2)
    ax.plot(range(1, len(h2) + 1), h2, label=cfg2, color='tomato',    linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Val MSE')
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('q3_2_ablation_comparisons.png', dpi=120)
plt.show()

# Tracé de toutes les courbes sur un même graphe
fig, ax = plt.subplots(figsize=(12, 6))
for i, (name, res) in enumerate(ablation_results.items()):
    vals = res['history']['val_mse']
    ax.plot(range(1, len(vals) + 1), vals, label=name, color=colors[i], linewidth=1.8)
ax.set_xlabel('Epoch')
ax.set_ylabel('Val MSE')
ax.set_title('Ablation Study — Toutes les variantes')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('q3_2_ablation_all.png', dpi=120)
plt.show()

# =============================================================================
# PARTIE 3.2 — Effet du Gradient Clipping
# =============================================================================
print("\n" + "=" * 60)
print("Partie 3.2 — Effet du Gradient Clipping")
print("=" * 60)

# Q3 — Test de différentes valeurs de clip_value (50 epochs)
clip_values_test = [None, 0.1, 0.5, 1.0, 5.0, 10.0]
clip_histories   = {}

import torch.optim as optim

for clip_val in clip_values_test:
    label = 'Sans clipping' if clip_val is None else f'clip={clip_val}'
    print(f"  Test {label}...")

    torch.manual_seed(42)
    model = DeepFFN(hidden_dims=[128, 64, 32], activation='relu', use_bn=True, dropout_rate=0.2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()

    grad_norms = []
    val_mses   = []

    for epoch in range(50):
        model.train()
        epoch_gnorm = 0.0
        n_batches   = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()

            if clip_val is None:
                # Calcul de la norme sans clipping
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                epoch_gnorm += total_norm ** 0.5
            else:
                epoch_gnorm += nn.utils.clip_grad_norm_(model.parameters(), clip_val).item()

            optimizer.step()
            n_batches += 1

        grad_norms.append(epoch_gnorm / n_batches)
        va_mse, _, _ = evaluate(model, val_loader, criterion)
        val_mses.append(va_mse)

    clip_histories[label] = {'grad_norms': grad_norms, 'val_mses': val_mses}

# Q3 — Courbes des normes de gradient
fig, ax = plt.subplots(figsize=(12, 5))
palette = ['gray', 'red', 'orange', 'royalblue', 'seagreen', 'purple']
for i, (label, hist) in enumerate(clip_histories.items()):
    ax.plot(range(1, 51), hist['grad_norms'], label=label, color=palette[i], linewidth=1.8)
ax.set_xlabel('Epoch')
ax.set_ylabel('Norme gradient moyenne')
ax.set_title('Évolution de la norme du gradient selon clip_value')
ax.legend()
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('q3_3_gradient_norms.png', dpi=120)
plt.show()

# Q4 — Violin plot des normes de gradient
fig, ax = plt.subplots(figsize=(12, 5))
data_violin = [hist['grad_norms'] for hist in clip_histories.values()]
labels_violin = list(clip_histories.keys())

parts = ax.violinplot(data_violin, positions=range(len(labels_violin)),
                      showmedians=True, showmeans=False)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(palette[i])
    pc.set_alpha(0.7)
ax.set_xticks(range(len(labels_violin)))
ax.set_xticklabels(labels_violin, rotation=15)
ax.set_ylabel('Norme gradient')
ax.set_title('Distribution des normes de gradient (violin plot)')
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('q3_4_gradient_violin.png', dpi=120)
plt.show()

# Analyse du meilleur clip_value
print("\nVal MSE finale pour chaque clip_value :")
for label, hist in clip_histories.items():
    print(f"  {label:<18} → val_MSE={hist['val_mses'][-1]:.4f}  "
          f"| médiane norme={np.median(hist['grad_norms']):.4f}")

# Q5 — Sans StandardScaler : effet du clipping sur données brutes
print("\n" + "=" * 60)
print("Q5 — Impact du clipping sur données NON normalisées")
print("=" * 60)

housing = fetch_california_housing()
X_raw = housing.data
y_raw = housing.target.reshape(-1, 1)
y_bins_raw = pd.cut(y_raw.flatten(), bins=10, labels=False)

X_tr_raw, X_te_raw, y_tr_raw, y_te_raw, b_tr, b_te = train_test_split(
    X_raw, y_raw, y_bins_raw, test_size=0.30, random_state=42, stratify=y_bins_raw)
X_val_raw, X_test_raw, y_val_raw, y_test_raw = train_test_split(
    X_te_raw, y_te_raw, test_size=0.50, random_state=42, stratify=b_te)

train_loader_raw = DataLoader(
    TensorDataset(torch.FloatTensor(X_tr_raw),  torch.FloatTensor(y_tr_raw)),
    batch_size=64, shuffle=True)
val_loader_raw   = DataLoader(
    TensorDataset(torch.FloatTensor(X_val_raw), torch.FloatTensor(y_val_raw)),
    batch_size=256, shuffle=False)

raw_results = {}
for use_clip, clip_v in [(False, 1e9), (True, 1.0)]:
    label = 'Avec clipping (clip=1.0)' if use_clip else 'Sans clipping'
    torch.manual_seed(42)
    model = DeepFFN(hidden_dims=[128, 64, 32], activation='relu', use_bn=True, dropout_rate=0.2)
    optimizer_r = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion_r = nn.MSELoss()
    val_mses_raw = []
    grad_norms_raw = []
    print(f"  Training {label}...")
    for epoch in range(60):
        model.train()
        epoch_gnorm = 0.0
        n_b = 0
        for xb, yb in train_loader_raw:
            optimizer_r.zero_grad()
            try:
                loss = criterion_r(model(xb), yb)
                loss.backward()
                epoch_gnorm += nn.utils.clip_grad_norm_(model.parameters(), clip_v).item()
                optimizer_r.step()
            except Exception:
                pass
            n_b += 1
        grad_norms_raw.append(epoch_gnorm / max(n_b, 1))
        va_mse, _, _ = evaluate(model, val_loader_raw, criterion_r)
        val_mses_raw.append(min(va_mse, 100))  # cap pour visualisation
    raw_results[label] = {'val_mses': val_mses_raw, 'grad_norms': grad_norms_raw}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Données non normalisées : impact du gradient clipping', fontsize=12)
colors_raw = ['tomato', 'royalblue']
for i, (label, hist) in enumerate(raw_results.items()):
    axes[0].plot(range(1, 61), hist['val_mses'],   label=label, color=colors_raw[i], lw=2)
    axes[1].plot(range(1, 61), hist['grad_norms'], label=label, color=colors_raw[i], lw=2)
axes[0].set_title('Val MSE (données brutes)')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE')
axes[0].legend()
axes[0].grid(alpha=0.3)
axes[1].set_title('Norme du gradient')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Norme gradient')
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig('q3_5_raw_clipping.png', dpi=120)
plt.show()

print("\n✓ Exercice 3 terminé.")
print("  Figures : q3_2_ablation_*.png, q3_3_gradient_norms.png,")
print("            q3_4_gradient_violin.png, q3_5_raw_clipping.png")
