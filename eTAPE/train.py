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

def _training_stage(model, train_loader, optimizer, epochs=128):
  """Internal function for the main training loop with dynamic loss weighting."""
  model.train()
  model.state = 'train'
  
  deconv_losses, recon_losses, regr_losses = [], [], []
  
  for i in tqdm(range(epochs), desc="Training Epochs"):
    for k, (data, label, reg_target) in enumerate(train_loader):
      optimizer.zero_grad()
      x_recon, cell_prop, sigm, regression_output = model(data)
      
      # Calculate the raw, unweighted losses
      deconv_loss_raw = F.l1_loss(cell_prop, label)
      recon_loss_raw = F.l1_loss(x_recon, data)
      regr_loss_raw = F.mse_loss(regression_output, reg_target)
      
      # Apply uncertainty weighting to balance the tasks
      precision_deconv = torch.exp(-model.log_var_deconv)
      loss_deconv = precision_deconv * deconv_loss_raw + model.log_var_deconv

      precision_recon = torch.exp(-model.log_var_recon)
      loss_recon = precision_recon * recon_loss_raw + model.log_var_recon

      precision_regr = torch.exp(-model.log_var_regr)
      loss_regr = precision_regr * regr_loss_raw + model.log_var_regr

      # The total loss is the sum of the weighted losses
      batch_loss = loss_deconv + loss_recon + loss_regr
      batch_loss.backward()
      optimizer.step()

      # Store the raw losses for monitoring purposes
      deconv_losses.append(deconv_loss_raw.cpu().detach().numpy())
      recon_losses.append(recon_loss_raw.cpu().detach().numpy())
      regr_losses.append(regr_loss_raw.cpu().detach().numpy())

  return model, deconv_losses, recon_losses, regr_losses

def _adaptive_stage(model, data, optimizerD, optimizerE, step=10, max_iter=5):
  """Internal function for the adaptive fine-tuning stage."""
  data = torch.from_numpy(data).float().to(device)
  model.eval()
  model.state = 'test'
  _, ori_pred, ori_sigm, ori_regr = model(data)
  ori_sigm = ori_sigm.detach()
  ori_pred = ori_pred.detach()
  ori_regr = ori_regr.detach()
  model.state = 'train'
  
  for k in range(max_iter):
    model.train()
    for i in range(step):
      optimizerD.zero_grad()
      x_recon, _, sigm, _ = model(data)
      batch_loss = F.l1_loss(x_recon, data) + F.l1_loss(sigm, ori_sigm)
      batch_loss.backward()
      optimizerD.step()

    for i in range(step):
      optimizerE.zero_grad()
      x_recon, pred, _, regr = model(data)
      loss_pred = F.l1_loss(ori_pred, pred)
      loss_recon = F.l1_loss(x_recon, data)
      loss_regr = F.l1_loss(ori_regr, regr) # Using L1 here for consistency in adaptive stage
      batch_loss = loss_pred + loss_recon + loss_regr
      batch_loss.backward()
      optimizerE.step()

  model.eval()
  model.state = 'test'
  _, pred, sigm, regr = model(data)
  return sigm.cpu().detach().numpy(), pred.detach().cpu().numpy(), regr.detach().cpu().numpy()

def train_model(train_x, train_y, train_reg_target,
                batch_size=128, epochs=128, model_name=None):
  """Trains the eTAPE model."""
  train_dataset = CustomDataset(train_x, train_y, train_reg_target)
  train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
  
  model = eTAPE(train_x.shape[1], train_y.shape[1]).to(device)
  optimizer = Adam(model.parameters(), lr=1e-4)
  
  print('Start training')
  model, deconv_loss, recon_loss, regr_loss = _training_stage(
      model, train_loader, optimizer, epochs=epochs
  )
  print('Training is done')

  print('Deconvolution Loss (Cell Fraction Prediction):')
  showloss(deconv_loss)
  print('Reconstruction Loss:')
  showloss(recon_loss)
  print('Regression Loss:')
  showloss(regr_loss)

  if model_name is not None:
    print(f'Model is saved to {model_name}')
    torch.save(model.state_dict(), model_name)

  return model

def predict_model(test_x, genename, celltypes, samplename, model):
  """Performs high-resolution prediction on bulk samples."""
  n_samples = test_x.shape[0]
  
  all_cell_props = np.zeros((n_samples, len(celltypes)))
  # The regression head now outputs 2 values per cell type
  all_head_preds = np.zeros((n_samples, len(celltypes) * 2))
  TestSigmList = np.zeros((n_samples, len(celltypes), len(genename)))

  print('Start high-definition prediction for each sample')
  for i in tqdm(range(n_samples), desc="Predicting Samples"):
    sample_x = test_x[i, :].reshape(1, -1)
    
    decoder_parameters = [{'params': [p for n, p in model.named_parameters() if 'decoder' in n]}]
    encoder_parameters = [{'params': [p for n, p in model.named_parameters() if 'encoder' in n]}]
    optimizerD = torch.optim.Adam(decoder_parameters, lr=1e-4)
    optimizerE = torch.optim.Adam(encoder_parameters, lr=1e-4)
    
    # Adaptive stage does not use dynamic loss weighting, keeping its logic separate
    sigm, cell_prop, head_pred = _adaptive_stage(model, sample_x, optimizerD, optimizerE, step=50, max_iter=3)
    
    TestSigmList[i, :, :] = sigm
    all_cell_props[i, :] = cell_prop
    all_head_preds[i, ...] = np.squeeze(head_pred, axis=0)
  
  TestPred = pd.DataFrame(all_cell_props, columns=celltypes, index=samplename)
  CellTypeSigm = {}
  for i in range(len(celltypes)):
    cellname = celltypes[i]
    sigm = TestSigmList[:,i,:]
    sigm = pd.DataFrame(sigm, columns=genename, index=samplename)
    CellTypeSigm[cellname] = sigm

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
