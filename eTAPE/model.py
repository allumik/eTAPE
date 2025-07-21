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
  eTAPE model as a β-VAE with dynamic loss weighting.
  """
  def __init__(self, input_dim, n_cell_types, prop_dim=64, time_dim=64):
    super().__init__()
    self.name = 'eTAPE_bVAE_dynamic'
    self.state = 'train'
    self.input_dim = input_dim
    self.n_cell_types = n_cell_types
    self.prop_dim = prop_dim
    self.time_dim = time_dim
    self.latent_dim = prop_dim + time_dim

    # Deeper Encoder
    self.encoder_fc = nn.Sequential(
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
    self.fc_mu = nn.Linear(128, self.latent_dim)
    self.fc_log_var = nn.Linear(128, self.latent_dim)

    # Prediction Heads
    self.proportion_head = nn.Sequential(
        nn.Linear(self.prop_dim, 128),
        nn.ReLU(),
        nn.Linear(128, self.n_cell_types)
    )
    self.regressor = nn.Sequential(
      nn.Linear(self.time_dim, 128),
      nn.ReLU(),
      nn.Linear(128, self.n_cell_types * 2),
      nn.Tanh()
    )
    
    # Deeper Decoder
    self.decoder = nn.Sequential(
      nn.Linear(self.latent_dim, 128),
      nn.ReLU(),
      nn.Linear(128, 256),
      nn.ReLU(),
      nn.Linear(256, 512),
      nn.ReLU(),
      nn.Linear(512, self.input_dim)
    )

    # Learnable parameters for dynamic loss weighting
    self.log_var_recon = nn.Parameter(torch.zeros(1))
    self.log_var_deconv = nn.Parameter(torch.zeros(1))
    self.log_var_regr = nn.Parameter(torch.zeros(1))
    self.log_var_kld = nn.Parameter(torch.zeros(1))

    self.apply(initialize_weight)

  def encode(self, x):
    h = self.encoder_fc(x)
    return self.fc_mu(h), self.fc_log_var(h)

  def reparameterize(self, mu, log_var):
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + eps * std

  def forward(self, x):
    mu, log_var = self.encode(x)
    z = self.reparameterize(mu, log_var)
    
    z_prop = z[:, :self.prop_dim]
    z_time = z[:, self.prop_dim:]

    prop_pred_logits = self.proportion_head(z_prop)
    time_pred = self.regressor(z_time)
    x_recon = self.decoder(z)
    prop_pred_softmax = F.softmax(prop_pred_logits, dim=1)

    return x_recon, prop_pred_logits, prop_pred_softmax, time_pred, mu, log_var

class CustomDataset(Dataset):
  def __init__(self, X, Y, head_target):
    self.X = X
    self.Y = Y
    self.head_target = head_target

  def __len__(self):
    return len(self.X)

  def __getitem__(self, index):
    x = torch.from_numpy(self.X[index]).float().to(device)
    y = torch.from_numpy(self.Y[index]).float().to(device)
    c = torch.from_numpy(self.head_target[index]).float().to(device)
    return x, y, c
