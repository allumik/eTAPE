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
  eTAPE model for tissue-adaptive deconvolution and regression.
  """
  def __init__(self, input_dim, output_dim):
    super().__init__()
    self.name = 'eTAPE'
    self.state = 'train'  # or 'test'
    self.inputdim = input_dim
    self.outputdim = output_dim

    # Encoder
    self.encoder = nn.Sequential(
      nn.Dropout(.1),
      nn.Linear(self.inputdim, 1024),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(1024, 512),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(512, 256),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(256, 128),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(128, output_dim)
    )

    # Decoder
    self.decoder = nn.Sequential(
      nn.Linear(self.outputdim, 128, bias=False),
      nn.Linear(128, 256, bias=False),
      nn.Linear(256, 512, bias=False),
      nn.Linear(512, 1024, bias=False),
      nn.Linear(1024, self.inputdim, bias=False),
    )

    # Regression head takes the latent representation 'z' as input
    self.regression_decoder = nn.Sequential(
      nn.Linear(self.outputdim, 256), # Input is z, with size self.outputdim
      nn.ReLU(),
      nn.Linear(256, 128),
      nn.ReLU(),
      # Output is 2 values (sin, cos) for each cell type
      nn.Linear(128, self.outputdim * 2),
      nn.Tanh() # Tanh activation to constrain outputs to [-1, 1]
    )
    
    # Learnable parameters for dynamic loss weighting (Uncertainty Weighting)
    self.log_var_deconv = nn.Parameter(torch.zeros(1))
    self.log_var_recon = nn.Parameter(torch.zeros(1))
    self.log_var_regr = nn.Parameter(torch.zeros(1))

    # Apply the custom weight initialization
    self.apply(initialize_weight)

  def encode(self, x):
    return self.encoder(x)

  def decode(self, z):
    return self.decoder(z)

  def sigmatrix(self):
    weight_matrices = [layer.weight.T for layer in self.decoder if isinstance(layer, nn.Linear)]
    sigmatrix = torch.mm(weight_matrices[0], weight_matrices[1])
    sigmatrix = torch.mm(sigmatrix, weight_matrices[2])
    sigmatrix = torch.mm(sigmatrix, weight_matrices[3])
    sigmatrix = torch.mm(sigmatrix, weight_matrices[4])
    return F.relu(sigmatrix)

  def regress(self, z):
    # The regression head now only depends on the latent representation z
    return self.regression_decoder(z)

  def refraction(self, x):
    x_sum = torch.sum(x, dim=1, keepdim=True)
    # Add a small epsilon to prevent division by zero
    return x / (x_sum + 1e-8)

  def forward(self, x):
    z = self.encode(x)

    cell_prop = z
    if self.state == 'train':
      pass
    elif self.state == 'test':
      cell_prop = F.relu(z)
      cell_prop = self.refraction(cell_prop)

    sigmatrix = self.sigmatrix()
    x_recon = torch.mm(cell_prop, sigmatrix)
    
    # Pass only z to the decoupled regression head
    regression_output = self.regress(z)

    return x_recon, cell_prop, sigmatrix, regression_output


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
