import torch
import numpy as np
from torch.optim import Adam
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import pandas as pd

from .model import eTAPE, CustomDataset, device

def loss_function_sc(x_recon, x, cls_logits, cls_labels, regr_pred, regr_targets, mu, log_var, 
                     kld_weight=0.005, clf_weight=1.0, reg_weight=1.0):
    """
    Calculates loss for Single-Cell VAE training using explicit weighting (TemporalVAE style).
    """
    # 1. Reconstruction Loss (MSE)
    # Using MSE sum to keep magnitude comparable to original code, or mean?
    # TemporalVAE often uses Sum or Mean depending on implementation. 
    # Provided code uses MSE.
    recon_loss = F.mse_loss(x_recon, x, reduction='sum') / x.shape[0] # Average over batch
    
    # 2. KL Divergence
    # Standard VAE KLD
    kld_loss = torch.mean(-0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1), dim=0)
    
    # 3. Cell Type Classification Loss (Auxiliary)
    # cls_labels: One-hot
    cls_target_indices = torch.argmax(cls_labels, dim=1)
    cls_loss = F.cross_entropy(cls_logits, cls_target_indices)
    
    # 4. Stage Regression Loss (Auxiliary)
    regr_loss = F.mse_loss(regr_pred, regr_targets)
    
    # Total Loss
    total_loss = recon_loss + \
                 (kld_weight * kld_loss) + \
                 (clf_weight * cls_loss) + \
                 (reg_weight * regr_loss)
    
    return total_loss, recon_loss, kld_loss, cls_loss, regr_loss

def loss_function_bulk(x_recon_bulk, x_bulk, prop_logits, prop_targets, 
                       regr_pred_per_type, regr_targets_per_type, z_per_type,
                       prop_weight=10.0, reg_weight=1.0):
    """
    Calculates loss for Bulk Deconvolution training.
    """
    # 1. Bulk Reconstruction Loss
    recon_loss = F.mse_loss(x_recon_bulk, x_bulk, reduction='sum') / x_bulk.shape[0]
    
    # 2. Proportion Loss
    prop_loss = F.mse_loss(F.softmax(prop_logits, dim=1), prop_targets)
    
    # 3. Stage Regression Loss (Per Cell Type)
    regr_loss = F.mse_loss(regr_pred_per_type, regr_targets_per_type)
    
    # 4. Latent Regularization (L2 on z to keep it near VAE prior)
    # Important because z is now deterministically predicted, not sampled
    kld_proxy = torch.mean(z_per_type.pow(2))
    
    total_loss = recon_loss + \
                 (prop_weight * prop_loss) + \
                 (reg_weight * regr_loss) + \
                 (0.01 * kld_proxy)
    
    return total_loss, recon_loss, prop_loss, regr_loss, kld_proxy

def train_sc_vae(model, train_loader, optimizer, epochs=50):
    model.train()
    model.state = 'train_sc'
    
    # Freeze Bulk Components
    for p in model.bulk_encoder_shared.parameters(): p.requires_grad = False
    for p in model.bulk_prop_head.parameters(): p.requires_grad = False
    for p in model.bulk_latent_head.parameters(): p.requires_grad = False
    
    # Unfreeze SC Components
    for p in model.sc_encoder.parameters(): p.requires_grad = True
    for p in model.fc_mu.parameters(): p.requires_grad = True
    for p in model.fc_var.parameters(): p.requires_grad = True
    for p in model.decoder_input.parameters(): p.requires_grad = True
    for p in model.sc_decoder_body.parameters(): p.requires_grad = True
    for p in model.final_layer.parameters(): p.requires_grad = True
    for p in model.sc_classifier.parameters(): p.requires_grad = True
    for p in model.sc_regressor.parameters(): p.requires_grad = True

    for i in tqdm(range(epochs), desc="Training SC VAE"):
        epoch_recon = 0
        for x, y, c in train_loader:
            optimizer.zero_grad()
            x_recon, cls_logits, regr_pred, mu, log_var = model(x, mode='sc')
            
            total_loss, recon, kld, cls_loss, regr = loss_function_sc(
                x_recon, x, cls_logits, y, regr_pred, c, mu, log_var,
                kld_weight=0.005, clf_weight=5.0, reg_weight=5.0
            )
            
            total_loss.backward()
            optimizer.step()
            
            model.loss_history['sc_recon'].append(recon.item())
            model.loss_history['sc_kld'].append(kld.item())
            model.loss_history['sc_cls'].append(cls_loss.item())
            model.loss_history['sc_regr'].append(regr.item())
            
    return model

def train_bulk_deconv(model, train_loader, optimizer, epochs=50):
    model.train()
    model.state = 'train_bulk'
    
    # Freeze SC components
    for p in model.sc_encoder.parameters(): p.requires_grad = False
    for p in model.fc_mu.parameters(): p.requires_grad = False
    for p in model.fc_var.parameters(): p.requires_grad = False
    for p in model.decoder_input.parameters(): p.requires_grad = False
    for p in model.sc_decoder_body.parameters(): p.requires_grad = False
    for p in model.final_layer.parameters(): p.requires_grad = False
    for p in model.sc_classifier.parameters(): p.requires_grad = False
    for p in model.sc_regressor.parameters(): p.requires_grad = False

    # Unfreeze Bulk Components
    for p in model.bulk_encoder_shared.parameters(): p.requires_grad = True
    for p in model.bulk_prop_head.parameters(): p.requires_grad = True
    for p in model.bulk_latent_head.parameters(): p.requires_grad = True
    
    for i in tqdm(range(epochs), desc="Training Bulk Deconv"):
        for x, y, c in train_loader:
            optimizer.zero_grad()
            
            # FIXED: Reshape to 1 dimension (scalar regression), not 2
            c_reshaped = c.view(-1, model.n_cell_types, 1)
            
            x_recon_bulk, prop_logits, prop_softmax, regr_pred_per_type, z_per_type = model(x, mode='bulk')
            
            total_loss, recon, prop, regr, kld = loss_function_bulk(
                x_recon_bulk, x, prop_logits, y, regr_pred_per_type, c_reshaped, z_per_type
            )
            
            total_loss.backward()
            optimizer.step()
            
            model.loss_history['bulk_recon'].append(recon.item())
            model.loss_history['bulk_prop'].append(prop.item())
            model.loss_history['bulk_regr'].append(regr.item())
            model.loss_history['bulk_kld'].append(kld.item())
            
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
  
  optimizer_sc = Adam(model.parameters(), lr=1e-3) # Typically higher for VAEs
  model = train_sc_vae(model, sc_loader, optimizer_sc, epochs=sc_epochs)
  print('Phase 1 Done')
  
  # --- Phase 2: Bulk Deconvolution ---
  print('Start Phase 2: Bulk Deconvolution Training')
  bulk_dataset = CustomDataset(bulk_train_x, bulk_train_y, bulk_train_c, mode='bulk')
  bulk_loader = DataLoader(bulk_dataset, batch_size=batch_size, shuffle=True)
  
  # Only optimize bulk parameters
  bulk_params = list(model.bulk_encoder_shared.parameters()) + \
                list(model.bulk_prop_head.parameters()) + \
                list(model.bulk_latent_head.parameters())
                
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
  
  all_cell_props = prop_softmax.cpu().numpy()
  all_head_preds = regr_pred_per_type.cpu().numpy()
  all_head_preds_flat = all_head_preds.reshape(test_x.shape[0], -1)
  
  TestPred = pd.DataFrame(all_cell_props, columns=celltypes, index=samplename)
  CellTypeSigm = None 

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