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
  eTAPE model for tissue-adaptive deconvolution and regression.
  """
  def __init__(self, input_dim, output_dim):
    super().__init__()
    self.name = 'eTAPE'
    self.state = 'train'  # or 'test'
    self.inputdim = input_dim
    self.outputdim = output_dim
    self.sig_feature_dim = 128

    # Encoder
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
      nn.Linear(128, 64),
      nn.ReLU(),
      nn.Linear(64, output_dim)
    )

    # Decoder
    self.decoder = nn.Sequential(
      nn.Linear(self.outputdim, 64, bias=False),
      nn.Linear(64, 128, bias=False),
      nn.Linear(128, 256, bias=False),
      nn.Linear(256, 512, bias=False),
      nn.Linear(512, self.inputdim, bias=False),
      nn.ReLU()
    )

    # A small network to process the signature matrix
    self.sig_processor = nn.Sequential(
      nn.Dropout(.1),
      nn.Linear(self.outputdim * self.inputdim, 256),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(256, self.sig_feature_dim)
    )

    # Regression head takes a combined feature vector as input
    self.regression_decoder = nn.Sequential(
      nn.Dropout(.1),
      nn.Linear(self.outputdim + self.sig_feature_dim, 256),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(256, 128),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(128, 64),
      nn.ReLU(),
      nn.Dropout(.1),
      nn.Linear(64, self.outputdim),
      nn.Sigmoid()
    )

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

  def regress(self, z, sigmatrix):
    # Process the signature matrix to get a feature vector
    flat_sig = sigmatrix.view(1, -1)
    sig_features = self.sig_processor(flat_sig)

    # Expand signature features to match the batch size of z
    batch_size = z.shape[0]
    expanded_sig_features = sig_features.expand(batch_size, -1)

    # Concatenate latent representation (z) and signature features
    combined_input = torch.cat((z, expanded_sig_features), dim=1)
    
    return self.regression_decoder(combined_input)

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
    
    # Pass both z and sigmatrix to the regression head
    regression_output = self.regress(z, sigmatrix)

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
