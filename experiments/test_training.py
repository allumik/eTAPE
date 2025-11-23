import torch
import numpy as np
import pandas as pd
import anndata
import os
import sys

# Add parent directory to path
sys.path.append(os.getcwd())

from eTAPE.model import eTAPE
from eTAPE.train import train_model, predict_model
from eTAPE.simulation import generate_simulated_data
from eTAPE.deconvolution import Deconvolution, encode_stage_targets

def test_model_shapes():
    print("\n--- Testing Model Shapes ---")
    input_dim = 100
    n_cell_types = 5
    batch_size = 16
    
    model = eTAPE(input_dim, n_cell_types)
    
    # Test SC Forward
    x_sc = torch.randn(batch_size, input_dim)
    x_recon, cls_logits, regr_pred, mu, log_var = model(x_sc, mode='sc')
    
    assert x_recon.shape == (batch_size, input_dim), f"SC Recon shape mismatch: {x_recon.shape}"
    assert cls_logits.shape == (batch_size, n_cell_types), f"SC Cls shape mismatch: {cls_logits.shape}"
    assert regr_pred.shape == (batch_size, 2), f"SC Regr shape mismatch: {regr_pred.shape}"
    print("SC Forward Pass: OK")
    
    # Test Bulk Forward
    x_bulk = torch.randn(batch_size, input_dim)
    x_recon_bulk, prop_logits, prop_softmax, regr_pred_per_type, z_per_type = model(x_bulk, mode='bulk')
    
    assert x_recon_bulk.shape == (batch_size, input_dim), f"Bulk Recon shape mismatch: {x_recon_bulk.shape}"
    assert prop_softmax.shape == (batch_size, n_cell_types), f"Bulk Prop shape mismatch: {prop_softmax.shape}"
    assert regr_pred_per_type.shape == (batch_size, n_cell_types, 2), f"Bulk Regr shape mismatch: {regr_pred_per_type.shape}"
    print("Bulk Forward Pass: OK")

def test_training_loop():
    print("\n--- Testing Training Loop (Mock Data) ---")
    input_dim = 50
    n_cell_types = 3
    n_samples = 100
    
    # Mock SC Data
    sc_train_x = np.random.randn(n_samples, input_dim).astype(np.float32)
    sc_train_y = np.zeros((n_samples, n_cell_types))
    for i in range(n_samples): sc_train_y[i, np.random.randint(0, n_cell_types)] = 1
    sc_train_c = np.random.randn(n_samples, 2).astype(np.float32)
    
    # Mock Bulk Data
    bulk_train_x = np.random.randn(n_samples, input_dim).astype(np.float32)
    bulk_train_y = np.random.rand(n_samples, n_cell_types).astype(np.float32)
    bulk_train_y /= bulk_train_y.sum(axis=1, keepdims=True)
    bulk_train_c = np.random.randn(n_samples, n_cell_types * 2).astype(np.float32)
    
    try:
        model = train_model(
            sc_train_x, sc_train_y, sc_train_c,
            bulk_train_x, bulk_train_y, bulk_train_c,
            batch_size=32, sc_epochs=2, bulk_epochs=2,
            model_name="test_model.pth"
        )
        print("Training Loop: OK")
    except Exception as e:
        print(f"Training Loop Failed: {e}")
        raise e

def test_simulation():
    print("\n--- Testing Simulation ---")
    # Create mock AnnData
    n_cells = 100
    n_genes = 50
    X = np.random.randint(0, 10, (n_cells, n_genes))
    obs = pd.DataFrame({
        'celltype': np.random.choice(['A', 'B', 'C'], n_cells),
        'samplename': np.random.choice(['D1', 'D2'], n_cells),
        'cyclephase_class': np.random.choice([0, 1, 2, 3, 4, 5], n_cells)
    })
    var = pd.DataFrame(index=[f'gene_{i}' for i in range(n_genes)])
    adata = anndata.AnnData(X=X, obs=obs, var=var)
    
    sim_adata = generate_simulated_data(
        adata, samplenum=10, stage_col='cyclephase_class', donor_col='samplename'
    )
    
    assert 'cyclephase_class' in sim_adata.obs.columns, "Stage column missing in simulated data"
    assert sim_adata.n_obs == 10, f"Expected 10 samples, got {sim_adata.n_obs}"
    print("Simulation: OK")

if __name__ == "__main__":
    test_model_shapes()
    test_training_loop()
    test_simulation()
    print("\nAll Tests Passed!")
