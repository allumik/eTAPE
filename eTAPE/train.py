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

def _training_stage(model, train_loader, optimizer_main, optimizer_adv, epochs=128, adv_weight=0.5):
  """Internal function for the adversarial training loop."""
  model.train()
  model.state = 'train'
  
  deconv_losses, recon_losses, regr_losses, adv_losses = [], [], [], []
  
  len_dataloader = len(train_loader)
  for i in tqdm(range(epochs), desc="Training Epochs"):
    for k, (data, label, reg_target) in enumerate(train_loader):
      # Calculate alpha for the GRL, progressing from 0 to 1
      p = float(k + i * len_dataloader) / (epochs * len_dataloader)
      alpha = 2. / (1. + np.exp(-5 * p)) - 1

      # --- Train Main Model and Adversary ---
      optimizer_main.zero_grad()
      optimizer_adv.zero_grad()
      
      x_recon, prop_pred, _, time_pred, adv_pred = model(data, alpha)
      
      # Main model losses
      loss_recon = F.l1_loss(x_recon, data)
      loss_deconv = F.l1_loss(prop_pred, label) 
      loss_regr = F.mse_loss(time_pred, reg_target)
      
      # Adversarial loss
      loss_adv = F.mse_loss(adv_pred, reg_target)
      
      # Combined loss for the main model components
      # The GRL ensures that loss_adv pushes the encoder in the opposite direction
      total_loss = loss_recon + loss_deconv + loss_regr + (adv_weight * loss_adv)
      
      total_loss.backward()
      
      optimizer_main.step()
      optimizer_adv.step()

      deconv_losses.append(loss_deconv.cpu().detach().numpy())
      recon_losses.append(loss_recon.cpu().detach().numpy())
      regr_losses.append(loss_regr.cpu().detach().numpy())
      adv_losses.append(loss_adv.cpu().detach().numpy())

  return model, deconv_losses, recon_losses, regr_losses, adv_losses

def _adaptive_stage(model, data, optimizerD, optimizerE, step=10, max_iter=5):
  """Fine-tuning stage for a single bulk sample."""
  # FIX: Convert numpy array to torch tensor
  data = torch.from_numpy(data).float().to(device)
  
  model.train() # Set to train for adaptation
  model.state = 'train'

  # Get original predictions to use as targets for adaptation
  with torch.no_grad():
      _, _, ori_pred, ori_regr, _ = model(data)
      ori_pred = ori_pred.detach()
      ori_sigm = model.sigmatrix().detach()

  for k in range(max_iter):
      # Fine-tune decoder (signature matrix)
      for _ in range(step):
          optimizerD.zero_grad()
          latent_vec = model.encoder(data)
          z_prop = latent_vec[:, :model.prop_dim]
          sigm = model.sigmatrix()
          x_recon = torch.mm(z_prop, sigm)
          loss = F.l1_loss(x_recon, data) + F.l1_loss(sigm, ori_sigm)
          loss.backward()
          optimizerD.step()

      # Fine-tune encoder (proportion prediction)
      for _ in range(step):
          optimizerE.zero_grad()
          _, pred, _, _, _ = model(data)
          latent_vec = model.encoder(data)
          z_prop = latent_vec[:, :model.prop_dim]
          x_recon = torch.mm(z_prop, model.sigmatrix())
          loss = F.l1_loss(x_recon, data) + F.l1_loss(pred, ori_pred)
          loss.backward()
          optimizerE.step()

  model.eval()
  model.state = 'test'
  _, _, final_pred, final_regr, _ = model(data)
  final_sigm = model.sigmatrix()
  
  return final_sigm.cpu().detach().numpy(), final_pred.detach().cpu().numpy(), final_regr.detach().cpu().numpy()


def train_model(train_x, train_y, train_reg_target,
                batch_size=128, epochs=128, adv_weight=0.5, model_name=None):
  """Trains the adversarial eTAPE model."""
  n_cell_types = train_y.shape[1]
  prop_dim = 64 

  train_dataset = CustomDataset(train_x, train_y, train_reg_target)
  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  
  model = eTAPE(train_x.shape[1], n_cell_types, prop_dim=prop_dim).to(device)
  
  optimizer_main = Adam(
      list(model.encoder.parameters()) + 
      list(model.decoder.parameters()) + 
      list(model.regressor.parameters()) +
      list(model.proportion_head.parameters()), 
      lr=1e-4
  )
  optimizer_adv = Adam(model.adversary.parameters(), lr=1e-6)
  
  print('Start adversarial training')
  model, deconv_loss, recon_loss, regr_loss, adv_loss = _training_stage(
      model, train_loader, optimizer_main, optimizer_adv, epochs=epochs, adv_weight=adv_weight
  )
  print('Training is done')

  print('Deconvolution Loss (prop_pred vs. target):')
  showloss(deconv_loss)
  print('Reconstruction Loss:')
  showloss(recon_loss)
  print('Regression Loss:')
  showloss(regr_loss)
  print('Adversarial Loss:')
  showloss(adv_loss)

  if model_name is not None:
    print(f'Model is saved to {model_name}')
    torch.save(model.state_dict(), model_name)

  return model

def predict_model(test_x, genename, celltypes, samplename, model):
  """Performs high-resolution prediction on bulk samples."""
  n_samples = test_x.shape[0]
  
  all_cell_props = np.zeros((n_samples, len(celltypes)))
  all_head_preds = np.zeros((n_samples, len(celltypes) * 2))
  TestSigmList = np.zeros((n_samples, model.prop_dim, len(genename)))

  print('Start high-definition prediction for each sample')
  for i in tqdm(range(n_samples), desc="Predicting Samples"):
    sample_x = test_x[i, :].reshape(1, -1)
    
    decoder_params = [{'params': model.decoder.parameters()}]
    encoder_params = [{'params': model.encoder.parameters()}]

    optimizerD = torch.optim.Adam(decoder_params, lr=1e-4)
    optimizerE = torch.optim.Adam(encoder_params, lr=1e-4)
    
    sigm, cell_prop, head_pred = _adaptive_stage(model, sample_x, optimizerD, optimizerE, step=50, max_iter=3)
    
    TestSigmList[i, :, :] = sigm
    
    all_cell_props[i, :] = np.squeeze(cell_prop, axis=0)
    all_head_preds[i, :] = np.squeeze(head_pred, axis=0)
  
  TestPred = pd.DataFrame(all_cell_props, columns=celltypes, index=samplename)
  
  CellTypeSigm = pd.DataFrame(TestSigmList[0].T, columns=[f'Latent_{i}' for i in range(model.prop_dim)], index=genename)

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
