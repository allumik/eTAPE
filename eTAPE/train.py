import torch
import numpy as np
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import pandas as pd

from .model import eTAPE, CustomDataset, device
from .utils import showloss

def loss_function(x_recon, x, prop_logits, prop_labels, time_pred, time_labels, mu, log_var, model):
  """
  Calculates the total loss for the β-VAE model using dynamic uncertainty weighting.
  """
  # Individual raw losses
  raw_recon_loss = F.mse_loss(x_recon, x, reduction='sum')
  raw_deconv_loss = F.cross_entropy(prop_logits, prop_labels, reduction='sum')
  raw_regr_loss = F.mse_loss(time_pred, time_labels, reduction='sum')
  raw_kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
  
  # Apply uncertainty weighting
  precision_recon = torch.exp(-model.log_var_recon)
  loss_recon = precision_recon * raw_recon_loss + model.log_var_recon

  precision_deconv = torch.exp(-model.log_var_deconv)
  loss_deconv = precision_deconv * raw_deconv_loss + model.log_var_deconv

  precision_regr = torch.exp(-model.log_var_regr)
  loss_regr = precision_regr * raw_regr_loss + model.log_var_regr

  precision_kld = torch.exp(-model.log_var_kld)
  loss_kld = precision_kld * raw_kld_loss + model.log_var_kld
  
  total_loss = loss_recon + loss_deconv + loss_regr + loss_kld
  
  return total_loss, raw_recon_loss, raw_deconv_loss, raw_regr_loss, raw_kld_loss

def _training_stage(model, train_loader, optimizer, epochs=128):
  """Internal function for the dynamic β-VAE training loop."""
  model.train()
  model.state = 'train'
  
  recon_losses, deconv_losses, regr_losses, kld_losses = [], [], [], []
  
  for i in tqdm(range(epochs), desc="Training Epochs"):
    for k, (data, label, reg_target) in enumerate(train_loader):
      optimizer.zero_grad()
      
      x_recon, prop_logits, _, time_pred, mu, log_var = model(data)
      
      total_loss, recon_loss, deconv_loss, regr_loss, kld_loss = loss_function(
          x_recon, data, prop_logits, label, time_pred, reg_target, mu, log_var, model
      )
      
      total_loss.backward()
      optimizer.step()

      # Log the raw, unweighted losses for monitoring
      recon_losses.append(recon_loss.cpu().detach().numpy() / len(data))
      deconv_losses.append(deconv_loss.cpu().detach().numpy() / len(data))
      regr_losses.append(regr_loss.cpu().detach().numpy() / len(data))
      kld_losses.append(kld_loss.cpu().detach().numpy() / len(data))

  return model, recon_losses, deconv_losses, regr_losses, kld_losses

def _adaptive_stage(model, data, optimizer, step=10, max_iter=5):
  """Fine-tuning stage for a single bulk sample (deterministic)."""
  data = torch.from_numpy(data).float().to(device)
  model.eval()
  model.state = 'test'
  
  with torch.no_grad():
      _, _, ori_pred, _, _, _ = model(data)
      ori_pred = ori_pred.detach()

  for k in range(max_iter):
    for i in range(step):
      optimizer.zero_grad()
      mu, _ = model.encode(data)
      z_prop = mu[:, :model.prop_dim]
      prop_logits = model.proportion_head(z_prop)
      prop_softmax = F.softmax(prop_logits, dim=1)
      x_recon = model.decoder(mu)
      loss = F.mse_loss(x_recon, data) + F.l1_loss(prop_softmax, ori_pred)
      loss.backward()
      optimizer.step()

  model.eval()
  model.state = 'test'
  with torch.no_grad():
      _, _, final_pred, final_regr, _, _ = model(data)
  
  return final_pred.detach().cpu().numpy(), final_regr.detach().cpu().numpy()


def train_model(train_x, train_y, train_reg_target,
                batch_size=128, epochs=128, model_name=None):
  """Trains the dynamic β-VAE eTAPE model."""
  n_cell_types = train_y.shape[1]

  train_dataset = CustomDataset(train_x, train_y, train_reg_target)
  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  
  model = eTAPE(train_x.shape[1], n_cell_types).to(device)
  optimizer = Adam(model.parameters(), lr=1e-4)
  
  print('Start Dynamic β-VAE training')
  model, recon_loss, deconv_loss, regr_loss, kld_loss = _training_stage(
      model, train_loader, optimizer, epochs=epochs
  )
  print('Training is done')

  print('Reconstruction Loss:')
  showloss(recon_loss)
  print('Deconvolution Loss (Cross-Entropy):')
  showloss(deconv_loss)
  print('Regression Loss:')
  showloss(regr_loss)
  print('KL Divergence Loss:')
  showloss(kld_loss)

  if model_name is not None:
    print(f'Model is saved to {model_name}')
    torch.save(model.state_dict(), model_name)

  return model

def predict_model(test_x, genename, celltypes, samplename, model):
  """Performs high-resolution prediction on bulk samples."""
  n_samples = test_x.shape[0]
  
  all_cell_props = np.zeros((n_samples, len(celltypes)))
  all_head_preds = np.zeros((n_samples, len(celltypes) * 2))

  print('Start high-definition prediction for each sample')
  for i in tqdm(range(n_samples), desc="Predicting Samples"):
    sample_x = test_x[i, :].reshape(1, -1)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    
    cell_prop, head_pred = _adaptive_stage(model, sample_x, optimizer, step=50, max_iter=3)
    
    all_cell_props[i, :] = np.squeeze(cell_prop, axis=0)
    all_head_preds[i, :] = np.squeeze(head_pred, axis=0)
  
  TestPred = pd.DataFrame(all_cell_props, columns=celltypes, index=samplename)
  CellTypeSigm = None

  print('Prediction is done')
  return CellTypeSigm, TestPred, all_head_preds


def reproducibility(seed=1):
  """Sets random seeds for reproducibility."""
  torch.manual_seed(seed)
  random.seed(seed)
  np.random.seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
