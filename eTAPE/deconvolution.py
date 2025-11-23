import anndata
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from .simulation import generate_simulated_data
from .utils import ProcessInputData, deseq2_normalize
from .train import train_model, predict_model, reproducibility
from .model import eTAPE

def encode_stage_targets(stages, n_cell_types, period=6):
    """
    Encodes stage labels (0..period-1) into sin/cos targets.
    Returns shape (N_Samples, N_CellTypes * 2)
    """
    # stages: (N_Samples,)
    sin_val = np.sin(2 * np.pi * stages / period)
    cos_val = np.cos(2 * np.pi * stages / period)
    
    # (N_Samples, 2)
    targets = np.stack([sin_val, cos_val], axis=1)
    
    # Repeat for each cell type: (N_Samples, N_CellTypes, 2)
    targets_expanded = np.repeat(targets[:, np.newaxis, :], n_cell_types, axis=1)
    
    # Flatten last two dims: (N_Samples, N_CellTypes * 2)
    return targets_expanded.reshape(len(stages), -1)

def Deconvolution(necessary_data, real_bulk, stage_col='cyclephase_class', sep='\t', variance_threshold=0.98,
                  scaler='mms', d_prior=None,
                  save_model_name=None, sparse=True,
                  batch_size=128, epochs=128, seed=0):
    """
    Performs deconvolution using the eTAPE Dual VAE model.
    """
    # 1. Load Single-Cell Data
    if isinstance(necessary_data, str):
        if necessary_data.endswith('.h5ad'):
            sc_adata = anndata.read_h5ad(necessary_data)
        else:
            raise ValueError('necessary_data must be .h5ad for this version.')
    elif isinstance(necessary_data, anndata.AnnData):
        sc_adata = necessary_data
    else:
        raise TypeError('necessary_data must be path to .h5ad or AnnData object.')

    # 2. Process SC Data and Real Bulk (to get gene intersection and processed SC)
    print("Processing Single-Cell Data and Real Bulk...")
    
    # ProcessInputData expects sc_adata.obs to be ONLY one-hot encoded cell types.
    # We need to prepare this, but first extract stage info.
    
    # Extract Stage Info
    if stage_col in sc_adata.obs:
        stages = sc_adata.obs[stage_col].values.astype(float)
        sin_val = np.sin(2 * np.pi * stages / 6)
        cos_val = np.cos(2 * np.pi * stages / 6)
        train_reg_target = np.stack([sin_val, cos_val], axis=1)
    else:
        print(f"Warning: '{stage_col}' not found in SC data. Using zeros for SC stage targets.")
        train_reg_target = np.zeros((sc_adata.n_obs, 2))
        
    # One-Hot Encode Cell Types
    if 'celltype' not in sc_adata.obs:
        raise ValueError("'celltype' column required in SC data.")
        
    cell_types = sorted(sc_adata.obs['celltype'].unique())
    # Create one-hot encoding
    # We can use pandas get_dummies
    y_one_hot = pd.get_dummies(sc_adata.obs['celltype'])[cell_types]
    
    # Create a temporary AnnData for ProcessInputData
    # We need to keep X and var, but replace obs
    sc_adata_for_proc = anndata.AnnData(
        X=sc_adata.X,
        obs=y_one_hot,
        var=sc_adata.var
    )
    
    sc_train_x, sc_train_y, real_bulk_x, genename, celltypes, samplename, _, _ = \
        ProcessInputData(sc_adata_for_proc, real_bulk, sep=sep,
                         variance_threshold=variance_threshold, scaler=scaler)
    
    # sc_train_y should now be correct (one-hot)
    # train_reg_target is computed above.


    # 3. Generate Simulated Pseudobulk Data
    print("Generating Simulated Pseudobulk Data...")
    # We use the ORIGINAL sc_adata for simulation to capture full diversity, 
    # but we need to ensure we eventually use the same genes.
    sim_bulk_adata = generate_simulated_data(sc_adata, samplenum=2000, stage_col=stage_col)
    
    # 4. Process Simulated Bulk Data
    print("Processing Simulated Bulk Data...")
    # Subset to intersected genes
    sim_bulk_adata = sim_bulk_adata[:, genename].copy()
    
    # Normalize (DESeq2 -> log1p -> Scale)
    # Note: ProcessInputData applies DESeq2 to test_data (bulk).
    # We need to replicate this for sim_bulk.
    sim_bulk_df = pd.DataFrame(sim_bulk_adata.X, index=sim_bulk_adata.obs_names, columns=sim_bulk_adata.var_names)
    
    # DESeq2 expects genes x samples
    sim_bulk_norm = deseq2_normalize(sim_bulk_df.T).T
    sim_bulk_log = np.log1p(sim_bulk_norm)
    
    # Scale
    if scaler == 'mms':
        s = MinMaxScaler()
        bulk_train_x = s.fit_transform(sim_bulk_log)
    elif scaler == 'ss':
        s = StandardScaler()
        bulk_train_x = s.fit_transform(sim_bulk_log)
        
    bulk_train_y = sim_bulk_adata.obs[celltypes].values # Proportions
    
    # 5. Prepare Bulk Stage Targets
    # sim_bulk_adata.obs[stage_col] contains stage info
    if stage_col in sim_bulk_adata.obs:
        stages = sim_bulk_adata.obs[stage_col].values.astype(float)
        # Handle NaNs if any (shouldn't be if donor has stage)
        # Fill NaNs with 0 or mode?
        stages = np.nan_to_num(stages, nan=0)
        bulk_train_c = encode_stage_targets(stages, len(celltypes))
    else:
        print(f"Warning: '{stage_col}' not found in simulated data. Using zeros for bulk stage targets.")
        bulk_train_c = np.zeros((len(bulk_train_x), len(celltypes) * 2))

    print(f'SC Train shape: {sc_train_x.shape}')
    print(f'Bulk Train shape: {bulk_train_x.shape}')
    print(f'Real Bulk shape: {real_bulk_x.shape}')
    
    reproducibility(seed)
    
    # 6. Train Model
    model = train_model(sc_train_x, sc_train_y, train_reg_target,
                        bulk_train_x, bulk_train_y, bulk_train_c,
                        batch_size=batch_size, sc_epochs=epochs, bulk_epochs=epochs,
                        model_name=save_model_name)

    print('Using Bulk Encoder for prediction.')
    
    CellTypeSigm, Pred, HeadPred = \
        predict_model(test_x=real_bulk_x, genename=genename, celltypes=celltypes, 
                      samplename=samplename, model=model)
    
    return CellTypeSigm, Pred, HeadPred
