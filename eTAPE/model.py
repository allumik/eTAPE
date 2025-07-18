# eTAPE/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings
from torch.autograd import Function
from torch.utils.data import Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings("ignore")

class GradientReversalFunction(Function):
  """
  Gradient Reversal Layer from DANN paper.
  (https://arxiv.org/abs/1505.07818)
  """
  @staticmethod
  def forward(ctx, x, alpha):
    ctx.alpha = alpha
    return x.view_as(x)

  @staticmethod
  def backward(ctx, grad_output):
    output = grad_output.neg() * ctx.alpha
    return output, None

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
  eTAPE model with Adversarial Disentanglement.
  """
  def __init__(self, input_dim, n_cell_types, prop_dim=64):
    super().__init__()
    self.name = 'eTAPE'
    self.state = 'train'
    self.inputdim = input_dim
    self.n_cell_types = n_cell_types
    self.prop_dim = prop_dim
    self.time_dim = prop_dim # Keep proportion and time dimensions equal

    # Encoder: Maps input to a combined latent space
    self.encoder = nn.Sequential(
      nn.Dropout(.1),
      nn.Linear(self.inputdim, 512),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(512, 256),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(256, 128),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(128, self.prop_dim + self.time_dim) # Combined latent space
    )

    # Head to predict cell proportions from the proportion latent space
    self.proportion_head = nn.Linear(self.prop_dim, self.n_cell_types)

    # Decoder: Reconstructs from the proportion latent space (z_prop)
    self.decoder = nn.Sequential(
      nn.Linear(self.prop_dim, 64, bias=False),
      nn.Linear(64, 128, bias=False),
      nn.Linear(128, 256, bias=False),
      nn.Linear(256, 512, bias=False),
      nn.Linear(512, self.inputdim, bias=False),
    )

    # Regressor: Predicts time from the time latent space (z_time)
    self.regressor = nn.Sequential(
      nn.Linear(self.time_dim, 128),
      nn.ReLU(),
      nn.Linear(128, 64),
      nn.ReLU(),
      nn.Linear(64, self.n_cell_types * 2), # Predict sin/cos for each cell type
      nn.Tanh()
    )
    
    # Adversary: Tries to predict time from the proportion latent space (z_prop)
    self.adversary = nn.Sequential(
        nn.Linear(self.prop_dim, 128),
        nn.ReLU(),
        nn.Linear(128, self.n_cell_types * 2),
        nn.Tanh()
    )

    self.apply(initialize_weight)

  def sigmatrix(self):
    # The signature matrix is the effective weight of the decoder
    # Note: This is a conceptual signature. The decoder's input is a latent vector, not fractions.
    # To get a GxK matrix, we need to compose the weights.
    weight_matrices = [layer.weight.T for layer in self.decoder if isinstance(layer, nn.Linear)]
    sigmatrix = torch.mm(weight_matrices[0], weight_matrices[1])
    sigmatrix = torch.mm(sigmatrix, weight_matrices[2])
    sigmatrix = torch.mm(sigmatrix, weight_matrices[3])
    sigmatrix = torch.mm(sigmatrix, weight_matrices[4])
    return F.relu(sigmatrix)

  def refraction(self, x):
    x_sum = torch.sum(x, dim=1, keepdim=True)
    return x / (x_sum + 1e-8)

  def forward(self, x, alpha=1.0):
    # 1. Encode input to combined latent space
    latent_vec = self.encoder(x)
    
    # 2. Split latent space
    z_prop = latent_vec[:, :self.prop_dim]
    z_time = latent_vec[:, self.prop_dim:]

    # 3. Deconvolution Pathway
    # Predict explicit proportions for the deconvolution loss
    prop_pred = self.proportion_head(z_prop)
    
    # Reconstruct from the latent proportion vector z_prop
    sigmatrix = self.sigmatrix()
    x_recon = torch.mm(z_prop, sigmatrix)

    # 4. Time Pathway
    time_pred = self.regressor(z_time)
    
    # 5. Adversarial Pathway
    reversed_z_prop = GradientReversalFunction.apply(z_prop, alpha)
    adv_pred = self.adversary(reversed_z_prop)

    # During inference, apply relu and refraction to get final fractions
    final_prop_pred = prop_pred
    if self.state == 'test':
      final_prop_pred = F.relu(prop_pred)
      final_prop_pred = self.refraction(final_prop_pred)

    return x_recon, prop_pred, final_prop_pred, time_pred, adv_pred


class CustomDataset(Dataset):
  """Custom PyTorch Dataset for eTAPE."""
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
