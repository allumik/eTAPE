# eTAPE/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from torch.utils.data import Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings("ignore")

def initialize_weight(m):
  """
  Applies Xavier uniform initialization to linear layers and sets biases to zero.
  """
  if isinstance(m, nn.Linear):
    nn.init.xavier_uniform_(m.weight.data)
    if m.bias is not None:
      nn.init.constant_(m.bias.data, 0)

class eTAPE(nn.Module):
  """
  eTAPE model with separated Single-Cell VAE and Bulk Deconvolution Network.
  """
  def __init__(self, input_dim, n_cell_types, prop_dim=64, time_dim=64):
    super().__init__()
    self.name = 'eTAPE_Dual_VAE'
    self.state = 'train_sc' # 'train_sc' or 'train_bulk'
    self.input_dim = input_dim
    self.n_cell_types = n_cell_types
    self.prop_dim = prop_dim
    self.time_dim = time_dim
    self.latent_dim = prop_dim + time_dim
    self.loss_history = {'sc_recon': [], 'sc_kld': [], 'sc_cls': [], 'sc_regr': [],
                         'bulk_recon': [], 'bulk_prop': [], 'bulk_regr': [], 'bulk_kld': []}

    # --- Single-Cell VAE Components ---
    self.sc_encoder = nn.Sequential(
      nn.Linear(self.input_dim, 512),
      nn.ReLU(),
      nn.Dropout(0.1),
      nn.Linear(512, 256),
      nn.ReLU(),
      nn.Dropout(0.1),
      nn.Linear(256, 128),
      nn.ReLU(),
      nn.Dropout(0.1)
    )
    self.sc_mu = nn.Linear(128, self.latent_dim)
    self.sc_log_var = nn.Linear(128, self.latent_dim)

    self.sc_decoder = nn.Sequential(
      nn.Linear(self.latent_dim, 128),
      nn.ReLU(),
      nn.Linear(128, 256),
      nn.ReLU(),
      nn.Linear(256, 512),
      nn.ReLU(),
      nn.Linear(512, self.input_dim)
    )

    # Auxiliary Heads for SC
    self.sc_classifier = nn.Linear(self.latent_dim, self.n_cell_types)
    self.sc_regressor = nn.Sequential(
        nn.Linear(self.latent_dim, 64),
        nn.ReLU(),
        nn.Linear(64, 2), # sin, cos
        nn.Tanh()
    )

    # --- Bulk Deconvolution Components ---
    # Encodes bulk expression into cell type proportions and per-cell-type latent codes
    self.bulk_encoder_shared = nn.Sequential(
        nn.Linear(self.input_dim, 512),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.1)
    )
    
    # Predicts proportions
    self.bulk_prop_head = nn.Sequential(
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, self.n_cell_types) # Logits
    )

    # Predicts latent codes for each cell type: (Batch, N_CellTypes * LatentDim)
    self.bulk_latent_head = nn.Linear(256, self.n_cell_types * self.latent_dim)

    # Learnable parameters for dynamic loss weighting
    self.log_var_sc_recon = nn.Parameter(torch.zeros(1))
    self.log_var_sc_kld = nn.Parameter(torch.zeros(1))
    self.log_var_sc_cls = nn.Parameter(torch.zeros(1))
    self.log_var_sc_regr = nn.Parameter(torch.zeros(1))

    self.log_var_bulk_recon = nn.Parameter(torch.zeros(1))
    self.log_var_bulk_prop = nn.Parameter(torch.zeros(1))
    self.log_var_bulk_regr = nn.Parameter(torch.zeros(1))
    self.log_var_bulk_kld = nn.Parameter(torch.zeros(1))

    self.apply(initialize_weight)

  def reparameterize(self, mu, log_var):
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std

  def forward_sc(self, x):
    """Forward pass for Single-Cell VAE training."""
    h = self.sc_encoder(x)
    mu = self.sc_mu(h)
    log_var = self.sc_log_var(h)
    z = self.reparameterize(mu, log_var)
    
    x_recon = self.sc_decoder(z)
    cls_logits = self.sc_classifier(z)
    regr_pred = self.sc_regressor(z)
    
    return x_recon, cls_logits, regr_pred, mu, log_var

  def forward_bulk(self, x):
    """Forward pass for Bulk Deconvolution training/inference."""
    h = self.bulk_encoder_shared(x)
    
    # 1. Proportions
    prop_logits = self.bulk_prop_head(h)
    prop_softmax = F.softmax(prop_logits, dim=1)
    
    # 2. Per-cell-type latent codes
    # Shape: (Batch, N_CellTypes, LatentDim)
    z_per_type_flat = self.bulk_latent_head(h)
    z_per_type = z_per_type_flat.view(-1, self.n_cell_types, self.latent_dim)
    
    # 3. Reconstruct Bulk
    # Reconstruct each cell type's expression: (Batch, N_CellTypes, InputDim)
    # We process all cell types in parallel by reshaping
    z_flat = z_per_type.view(-1, self.latent_dim)
    x_recon_per_type_flat = self.sc_decoder(z_flat)
    x_recon_per_type = x_recon_per_type_flat.view(-1, self.n_cell_types, self.input_dim)
    
    # Weighted sum of reconstructed profiles
    # prop_softmax: (Batch, N_CellTypes) -> (Batch, N_CellTypes, 1)
    x_recon_bulk = torch.sum(x_recon_per_type * prop_softmax.unsqueeze(2), dim=1)
    
    # 4. Predict Stage per Cell Type
    regr_pred_per_type_flat = self.sc_regressor(z_flat)
    regr_pred_per_type = regr_pred_per_type_flat.view(-1, self.n_cell_types, 2) # (Batch, N_CellTypes, 2)

    return x_recon_bulk, prop_logits, prop_softmax, regr_pred_per_type, z_per_type

  def forward(self, x, mode='sc'):
    if mode == 'sc':
      return self.forward_sc(x)
    elif mode == 'bulk':
      return self.forward_bulk(x)
    else:
      raise ValueError("Invalid mode. Choose 'sc' or 'bulk'.")

class CustomDataset(Dataset):
  def __init__(self, X, Y=None, C=None, mode='sc'):
    self.X = X
    self.Y = Y # Cell Type Labels (SC) or Proportions (Bulk)
    self.C = C # Stage Targets (SC) or Stage Targets per Cell Type (Bulk)
    self.mode = mode

  def __len__(self):
    return len(self.X)

  def __getitem__(self, index):
    x = torch.from_numpy(self.X[index]).float().to(device)
    
    if self.Y is not None:
        y = torch.from_numpy(self.Y[index]).float().to(device)
    else:
        y = torch.zeros(1).to(device) # Placeholder

    if self.C is not None:
        c = torch.from_numpy(self.C[index]).float().to(device)
    else:
        c = torch.zeros(1).to(device) # Placeholder

    return x, y, c
