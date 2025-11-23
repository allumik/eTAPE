import torch
import numpy as np
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import pandas as pd

from .model import eTAPE, CustomDataset, device

def loss_function_sc(x_recon, x, cls_logits, cls_labels, regr_pred, regr_targets, mu, log_var, model):
  """
  Calculates loss for Single-Cell VAE training.
  """
  # 1. Reconstruction Loss
  raw_recon_loss = F.mse_loss(x_recon, x, reduction='sum')
  
  # 2. KL Divergence
  raw_kld_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
  
  # 3. Classification Loss (Auxiliary)
  # cls_labels are one-hot encoded
  raw_cls_loss = F.cross_entropy(cls_logits, torch.argmax(cls_labels, dim=1), reduction='sum')
  
  # 4. Regression Loss (Auxiliary)
  raw_regr_loss = F.mse_loss(regr_pred, regr_targets, reduction='sum')
  
  # Dynamic Weighting
  loss_recon = torch.exp(-model.log_var_sc_recon) * raw_recon_loss + model.log_var_sc_recon
  loss_kld = torch.exp(-model.log_var_sc_kld) * raw_kld_loss + model.log_var_sc_kld
  loss_cls = torch.exp(-model.log_var_sc_cls) * raw_cls_loss + model.log_var_sc_cls
  loss_regr = torch.exp(-model.log_var_sc_regr) * raw_regr_loss + model.log_var_sc_regr
  
  total_loss = loss_recon + loss_kld + loss_cls + loss_regr
  
  return total_loss, raw_recon_loss, raw_kld_loss, raw_cls_loss, raw_regr_loss

def loss_function_bulk(x_recon_bulk, x_bulk, prop_logits, prop_targets, regr_pred_per_type, regr_targets_per_type, z_per_type, model):
  """
  Calculates loss for Bulk Deconvolution training.
  """
  # 1. Bulk Reconstruction Loss
  raw_recon_loss = F.mse_loss(x_recon_bulk, x_bulk, reduction='sum')
  
  # 2. Proportion Loss
  # prop_targets are ground truth proportions
  raw_prop_loss = F.mse_loss(F.softmax(prop_logits, dim=1), prop_targets, reduction='sum')
  
  # 3. Stage Regression Loss (Per Cell Type)
  # regr_targets_per_type: (Batch, N_CellTypes, 2)
  # We only supervise this if we have ground truth (which we do in simulation)
  raw_regr_loss = F.mse_loss(regr_pred_per_type, regr_targets_per_type, reduction='sum')
  
  # 4. Latent Regularization (KL Divergence for inferred z_c)
  # Assuming standard normal prior for z_c
  # z_per_type: (Batch, N_CellTypes, LatentDim)
  # We want z_c to be likely under the prior P(z) ~ N(0, I)
  # Since we predict z directly (deterministic), this is more like L2 regularization on z
  # Or we could treat the predicted z as mu and assume fixed sigma, reducing to MSE against 0?
  # Let's just use L2 norm of z as a proxy for "staying close to the prior mean"
  # or better, we don't strictly enforce KLD here if we are using the decoder as a generator.
  # But to keep it in the VAE manifold, we might want to penalize deviation from 0.
  raw_kld_loss = torch.sum(z_per_type.pow(2)) # Simple L2 regularization
  
  # Dynamic Weighting
  loss_recon = torch.exp(-model.log_var_bulk_recon) * raw_recon_loss + model.log_var_bulk_recon
  loss_prop = torch.exp(-model.log_var_bulk_prop) * raw_prop_loss + model.log_var_bulk_prop
  loss_regr = torch.exp(-model.log_var_bulk_regr) * raw_regr_loss + model.log_var_bulk_regr
  loss_kld = torch.exp(-model.log_var_bulk_kld) * raw_kld_loss + model.log_var_bulk_kld
  
  total_loss = loss_recon + loss_prop + loss_regr + loss_kld
  
  return total_loss, raw_recon_loss, raw_prop_loss, raw_regr_loss, raw_kld_loss

def train_sc_vae(model, train_loader, optimizer, epochs=50):
    model.train()
    model.state = 'train_sc'
    
    for i in tqdm(range(epochs), desc="Training SC VAE"):
        for x, y, c in train_loader:
            optimizer.zero_grad()
            x_recon, cls_logits, regr_pred, mu, log_var = model(x, mode='sc')
            
            total_loss, recon, kld, cls_loss, regr = loss_function_sc(
                x_recon, x, cls_logits, y, regr_pred, c, mu, log_var, model
            )
            
            total_loss.backward()
            optimizer.step()
            
            # Log history (averaged per batch for simplicity, or just append)
            model.loss_history['sc_recon'].append(recon.item() / len(x))
            model.loss_history['sc_kld'].append(kld.item() / len(x))
            model.loss_history['sc_cls'].append(cls_loss.item() / len(x))
            model.loss_history['sc_regr'].append(regr.item() / len(x))
            
    return model

def train_bulk_deconv(model, train_loader, optimizer, epochs=50):
    model.train()
    model.state = 'train_bulk'
    
    # Freeze SC components
    for param in model.sc_encoder.parameters(): param.requires_grad = False
    for param in model.sc_mu.parameters(): param.requires_grad = False
    for param in model.sc_log_var.parameters(): param.requires_grad = False
    for param in model.sc_decoder.parameters(): param.requires_grad = False
    for param in model.sc_classifier.parameters(): param.requires_grad = False
    for param in model.sc_regressor.parameters(): param.requires_grad = False
    
    for i in tqdm(range(epochs), desc="Training Bulk Deconv"):
        for x, y, c in train_loader:
            # x: Bulk Expression
            # y: Proportions (Ground Truth)
            # c: Stage Targets per Cell Type (Ground Truth) -> (Batch, N_CellTypes * 2)
            
            optimizer.zero_grad()
            
            # Reshape c to (Batch, N_CellTypes, 2)
            c_reshaped = c.view(-1, model.n_cell_types, 2)
            
            x_recon_bulk, prop_logits, prop_softmax, regr_pred_per_type, z_per_type = model(x, mode='bulk')
            
            total_loss, recon, prop, regr, kld = loss_function_bulk(
                x_recon_bulk, x, prop_logits, y, regr_pred_per_type, c_reshaped, z_per_type, model
            )
            
            total_loss.backward()
            optimizer.step()
            
            model.loss_history['bulk_recon'].append(recon.item() / len(x))
            model.loss_history['bulk_prop'].append(prop.item() / len(x))
            model.loss_history['bulk_regr'].append(regr.item() / len(x))
            model.loss_history['bulk_kld'].append(kld.item() / len(x))
            
    # Unfreeze SC components (optional, if we want to fine-tune later)
    for param in model.parameters(): param.requires_grad = True
            
    return model

def train_model(sc_train_x, sc_train_y, sc_train_c,
                bulk_train_x, bulk_train_y, bulk_train_c,
                batch_size=128, sc_epochs=50, bulk_epochs=50, model_name=None):
  """
  Trains the eTAPE model in two phases.
  """
  n_cell_types = sc_train_y.shape[1]
  input_dim = sc_train_x.shape[1]
  
  model = eTAPE(input_dim, n_cell_types).to(device)
  
  # --- Phase 1: Single-Cell VAE ---
  print('Start Phase 1: Single-Cell VAE Training')
  sc_dataset = CustomDataset(sc_train_x, sc_train_y, sc_train_c, mode='sc')
  sc_loader = DataLoader(sc_dataset, batch_size=batch_size, shuffle=True)
  
  optimizer_sc = Adam(model.parameters(), lr=1e-4)
  model = train_sc_vae(model, sc_loader, optimizer_sc, epochs=sc_epochs)
  print('Phase 1 Done')
  
  # --- Phase 2: Bulk Deconvolution ---
  print('Start Phase 2: Bulk Deconvolution Training')
  bulk_dataset = CustomDataset(bulk_train_x, bulk_train_y, bulk_train_c, mode='bulk')
  bulk_loader = DataLoader(bulk_dataset, batch_size=batch_size, shuffle=True)
  
  # Only optimize bulk parameters
  bulk_params = list(model.bulk_encoder_shared.parameters()) + \
                list(model.bulk_prop_head.parameters()) + \
                list(model.bulk_latent_head.parameters()) + \
                [model.log_var_bulk_recon, model.log_var_bulk_prop, model.log_var_bulk_regr, model.log_var_bulk_kld]
                
  optimizer_bulk = Adam(bulk_params, lr=1e-4)
  model = train_bulk_deconv(model, bulk_loader, optimizer_bulk, epochs=bulk_epochs)
  print('Phase 2 Done')

  if model_name is not None:
    print(f'Model is saved to {model_name}')
    torch.save(model.state_dict(), model_name)

  return model

def predict_model(test_x, genename, celltypes, samplename, model):
  """
  Performs prediction on bulk samples using the trained Bulk Encoder.
  """
  model.eval()
  model.state = 'test'
  
  test_x_tensor = torch.from_numpy(test_x).float().to(device)
  
  with torch.no_grad():
      # Forward pass in bulk mode
      _, _, prop_softmax, regr_pred_per_type, _ = model(test_x_tensor, mode='bulk')
      
  # prop_softmax: (N_Samples, N_CellTypes)
  # regr_pred_per_type: (N_Samples, N_CellTypes, 2)
  
  all_cell_props = prop_softmax.cpu().numpy()
  all_head_preds = regr_pred_per_type.cpu().numpy() # Keep as 3D array or flatten?
  # Flatten to match previous interface: (N_Samples, N_CellTypes * 2)
  all_head_preds_flat = all_head_preds.reshape(test_x.shape[0], -1)
  
  TestPred = pd.DataFrame(all_cell_props, columns=celltypes, index=samplename)
  CellTypeSigm = None # Not explicitly computed

  print('Prediction is done')
  return CellTypeSigm, TestPred, all_head_preds_flat

def reproducibility(seed=1):
  """Sets random seeds for reproducibility."""
  torch.manual_seed(seed)
  random.seed(seed)
  np.random.seed(seed)
  if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
