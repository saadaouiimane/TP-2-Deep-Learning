# =============================================================================
# Exercice 2 — Implémentation du MLP avec Régularisation intégrée
# =============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
import time

torch.manual_seed(42)
np.random.seed(42)

# Import des données depuis ex1
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

# On recrée les loaders ici pour que le fichier soit autonome
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd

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
    X_train_t = torch.FloatTensor(X_train_sc)
    y_train_t = torch.FloatTensor(y_train)
    X_val_t   = torch.FloatTensor(X_val_sc)
    y_val_t   = torch.FloatTensor(y_val)
    X_test_t  = torch.FloatTensor(X_test_sc)
    y_test_t  = torch.FloatTensor(y_test)
    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64,  shuffle=True)
    val_loader   = DataLoader(TensorDataset(X_val_t,   y_val_t),   batch_size=256, shuffle=False)
    test_loader  = DataLoader(TensorDataset(X_test_t,  y_test_t),  batch_size=256, shuffle=False)
    return train_loader, val_loader, test_loader, X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t

train_loader, val_loader, test_loader, X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t = prepare_data()

# =============================================================================
# PARTIE 2.1 — Architecture modulaire
# =============================================================================

class DeepFFN(nn.Module):
    """
    Réseau feedforward profond avec :
      - Architecture configurable (hidden_dims)
      - Activation configurable ('relu','tanh','leaky_relu','elu','selu')
      - BatchNorm1d optionnelle (use_bn)
      - Dropout configurable (dropout_rate, 0.0 = désactivé)
      - Initialisation He (ReLU) ou Xavier (tanh/autres)
    """
    def __init__(self,
                 input_dim   : int   = 8,
                 hidden_dims : list  = None,
                 output_dim  : int   = 1,
                 activation  : str   = 'relu',
                 use_bn      : bool  = True,
                 dropout_rate: float = 0.2):
        super().__init__()

        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        self.activation_name = activation
        self.use_bn = use_bn
        self.dropout_rate = dropout_rate

        # Construction des couches cachées
        self.layers = nn.ModuleList()
        in_dim = input_dim

        for h_dim in hidden_dims:
            block = []

            # Couche linéaire
            block.append(nn.Linear(in_dim, h_dim))

            # BatchNorm optionnelle (AVANT l'activation)
            if use_bn:
                block.append(nn.BatchNorm1d(h_dim))

            # Activation
            block.append(self._get_activation(activation))

            # Dropout optionnel (APRÈS l'activation)
            if dropout_rate > 0.0:
                block.append(nn.Dropout(p=dropout_rate))

            self.layers.append(nn.Sequential(*block))
            in_dim = h_dim

        # Couche de sortie (pas d'activation, pas de BN, pas de Dropout)
        self.output_layer = nn.Linear(in_dim, output_dim)

        # Initialisation des poids
        self._init_weights()

    def _get_activation(self, name):
        """Retourne le module d'activation correspondant au nom."""
        activations = {
            'relu'       : nn.ReLU(),
            'leaky_relu' : nn.LeakyReLU(negative_slope=0.01),
            'elu'        : nn.ELU(),
            'selu'       : nn.SELU(),
            'tanh'       : nn.Tanh(),
            'sigmoid'    : nn.Sigmoid(),
        }
        if name not in activations:
            raise ValueError(f"Activation inconnue : '{name}'. "
                             f"Choisir parmi {list(activations.keys())}")
        return activations[name]

    def _init_weights(self):
        """
        He (kaiming_normal_) pour ReLU / LeakyReLU / ELU
        Xavier uniforme pour Tanh / SELU / autres
        Biais initialisé à 0.
        """
        he_activations = {'relu', 'leaky_relu', 'elu'}

        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.activation_name in he_activations:
                    nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
                else:
                    nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        """Propagation avant."""
        for layer in self.layers:
            x = layer(x)
        return self.output_layer(x)


# =============================================================================
# Q3 — Test du modèle avec la configuration par défaut
# =============================================================================
print("=" * 60)
print("Q3 — Architecture DeepFFN par défaut")
print("=" * 60)

torch.manual_seed(42)
model = DeepFFN(hidden_dims=[128, 64, 32], activation='relu', use_bn=True, dropout_rate=0.2)
print(model)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'\nParamètres entraînables : {total_params:,}')

# Test forward pass
xb, _ = next(iter(train_loader))
model.eval()
with torch.no_grad():
    out = model(xb)
print(f'Sortie shape : {out.shape}')     # [64, 1]
print(f'Plage        : [{out.min().item():.3f}, {out.max().item():.3f}]')

# =============================================================================
# PARTIE 2.2 — Gradient Clipping et boucle d'entraînement
# =============================================================================

# Q4 — Fonction train_one_epoch
def train_one_epoch(model, loader, optimizer, criterion, clip_value=1.0):
    """
    Entraîne le modèle sur une epoch complète.
    Retourne : (loss_moyenne, norme_gradient_moyenne)
    """
    model.train()
    total_loss  = 0.0
    total_gnorm = 0.0
    n           = 0

    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()

        # Calcul de la norme du gradient AVANT clipping
        total_gnorm += nn.utils.clip_grad_norm_(model.parameters(), clip_value).item()

        optimizer.step()

        total_loss += loss.item() * len(xb)
        n          += len(xb)

    return total_loss / n, total_gnorm / len(loader)


# Q5 — Fonction evaluate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def evaluate(model, loader, criterion):
    """
    Évalue le modèle sur un DataLoader.
    Retourne : (MSE, MAE, R²)
    """
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for xb, yb in loader:
            pred = model(xb)
            all_preds.append(pred.numpy())
            all_targets.append(yb.numpy())

    y_pred = np.concatenate(all_preds).flatten()
    y_true = np.concatenate(all_targets).flatten()

    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2  = r2_score(y_true, y_pred)

    return mse, mae, r2


# Q6 — Boucle d'entraînement complète
def train_model(model, train_loader, val_loader, config):
    """
    Entraîne le modèle avec :
      - Adam optimizer + ReduceLROnPlateau scheduler
      - Early stopping sur val_loss
      - Sauvegarde du meilleur modèle
    Retourne : (history, best_val_mse, temps_entraînement)
    """
    optimizer = optim.Adam(model.parameters(),
                           lr=config['lr'],
                           weight_decay=config.get('weight_decay', 0.0))

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5, min_lr=1e-6)

    criterion  = nn.MSELoss()
    clip_value = config.get('clip_value', 1.0)

    history = {
        'train_mse': [],
        'val_mse'  : [],
        'val_mae'  : [],
        'val_r2'   : [],
        'lr'       : [],
        'grad_norm': []
    }

    best_val   = float('inf')
    patience   = config.get('early_stopping_patience', 20)
    no_improve = 0
    t0         = time.time()

    for epoch in range(config.get('epochs', 200)):
        # Entraînement
        tr_loss, gnorm = train_one_epoch(model, train_loader, optimizer,
                                         criterion, clip_value)
        # Évaluation
        va_mse, va_mae, va_r2 = evaluate(model, val_loader, criterion)

        # Scheduler
        scheduler.step(va_mse)

        # Enregistrement
        history['train_mse'].append(tr_loss)
        history['val_mse'  ].append(va_mse)
        history['val_mae'  ].append(va_mae)
        history['val_r2'   ].append(va_r2)
        history['lr'       ].append(optimizer.param_groups[0]['lr'])
        history['grad_norm'].append(gnorm)

        # Sauvegarde du meilleur modèle
        if va_mse < best_val:
            best_val   = va_mse
            no_improve = 0
            torch.save(model.state_dict(), 'best_model.pth')
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f'  Early stopping à l\'epoch {epoch + 1}')
                break

        # Affichage périodique
        if (epoch + 1) % 20 == 0:
            print(f'Ep {epoch+1:3d} | tr_MSE={tr_loss:.4f} | '
                  f'val_MSE={va_mse:.4f} | R²={va_r2:.4f} | '
                  f'lr={optimizer.param_groups[0]["lr"]:.6f}')

    return history, best_val, time.time() - t0


# =============================================================================
# Q7 — Entraînement du modèle baseline
# =============================================================================
print("\n" + "=" * 60)
print("Q7 — Entraînement du modèle baseline")
print("=" * 60)

config_baseline = {
    'hidden_dims'            : [128, 64, 32],
    'activation'             : 'relu',
    'use_bn'                 : True,
    'dropout_rate'           : 0.2,
    'lr'                     : 1e-3,
    'weight_decay'           : 1e-4,
    'clip_value'             : 1.0,
    'epochs'                 : 200,
    'early_stopping_patience': 25,
}

torch.manual_seed(42)
baseline_model = DeepFFN(
    input_dim    = 8,
    hidden_dims  = config_baseline['hidden_dims'],
    activation   = config_baseline['activation'],
    use_bn       = config_baseline['use_bn'],
    dropout_rate = config_baseline['dropout_rate']
)

history_baseline, best_val_baseline, time_baseline = train_model(
    baseline_model, train_loader, val_loader, config_baseline
)

print(f"\nBaseline — Meilleur val_MSE : {best_val_baseline:.4f}")
print(f"Temps d'entraînement       : {time_baseline:.1f}s")

# Chargement du meilleur état
baseline_model.load_state_dict(torch.load('best_model.pth'))
te_mse, te_mae, te_r2 = evaluate(baseline_model, test_loader, nn.MSELoss())
print(f"Test MSE : {te_mse:.4f}  |  MAE : {te_mae:.4f}  |  R² : {te_r2:.4f}")

# =============================================================================
# Courbes d'apprentissage — 5 sous-graphes
# =============================================================================
epochs_ran = range(1, len(history_baseline['train_mse']) + 1)

fig, axes = plt.subplots(5, 1, figsize=(12, 18))
fig.suptitle('Courbes d\'apprentissage — Modèle Baseline', fontsize=14, fontweight='bold')

# 1. Train vs Val MSE
axes[0].plot(epochs_ran, history_baseline['train_mse'], label='Train MSE', color='royalblue')
axes[0].plot(epochs_ran, history_baseline['val_mse'],   label='Val MSE',   color='tomato')
axes[0].set_ylabel('MSE')
axes[0].set_title('MSE Train vs Validation')
axes[0].legend()
axes[0].grid(alpha=0.3)

# 2. Val MAE
axes[1].plot(epochs_ran, history_baseline['val_mae'], color='seagreen')
axes[1].set_ylabel('MAE')
axes[1].set_title('MAE Validation')
axes[1].grid(alpha=0.3)

# 3. Val R²
axes[2].plot(epochs_ran, history_baseline['val_r2'], color='darkorange')
axes[2].set_ylabel('R²')
axes[2].set_title('R² Validation')
axes[2].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
axes[2].grid(alpha=0.3)

# 4. Learning Rate
axes[3].plot(epochs_ran, history_baseline['lr'], color='purple')
axes[3].set_ylabel('Learning Rate')
axes[3].set_title('Évolution du Learning Rate (ReduceLROnPlateau)')
axes[3].set_yscale('log')
axes[3].grid(alpha=0.3)

# 5. Gradient Norm
axes[4].plot(epochs_ran, history_baseline['grad_norm'], color='sienna', alpha=0.8)
axes[4].set_ylabel('Norme du gradient')
axes[4].set_xlabel('Epoch')
axes[4].set_title('Norme moyenne des gradients (après clipping)')
axes[4].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('q7_baseline_learning_curves.png', dpi=120)
plt.show()

print("\n✓ Exercice 2 terminé.")
print(f"  Figures sauvegardées : q7_baseline_learning_curves.png")
