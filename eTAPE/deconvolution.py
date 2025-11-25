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
    sin_val = np.sin(2 * np.pi * stages / period)
    cos_val = np.cos(2 * np.pi * stages / period)
    targets = np.stack([sin_val, cos_val], axis=1)
    targets_expanded = np.repeat(targets[:, np.newaxis, :], n_cell_types, axis=1)
    return targets_expanded.reshape(len(stages), -1)

def Deconvolution(necessary_data, real_bulk, stage_col='cyclephase_class', sep='\t', variance_threshold=0.98,
                  scaler='mms', d_prior=None,
                  save_model_name=None, sparse=True,
                  batch_size=128, epochs=128, 
                  sc_epochs=None, bulk_epochs=None, # New arguments for granular control
                  seed=0,
                  sampling_method='dirichlet', noise_fraction=0.05):
    """
    Performs deconvolution using the eTAPE Dual VAE model.
    """
    # Handle epoch defaults
    if sc_epochs is None: sc_epochs = epochs
    if bulk_epochs is None: bulk_epochs = epochs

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

    # 2. Process SC Data and Real Bulk
    print("Processing Single-Cell Data and Real Bulk...")
    
    if stage_col in sc_adata.obs:
        stages = sc_adata.obs[stage_col].values.astype(float)
        sin_val = np.sin(2 * np.pi * stages / 6)
        cos_val = np.cos(2 * np.pi * stages / 6)
        train_reg_target = np.stack([sin_val, cos_val], axis=1) # (N, 2)
    else:
        print(f"Warning: '{stage_col}' not found in SC data. Using zeros for SC stage targets.")
        train_reg_target = np.zeros((sc_adata.n_obs, 2))
        
    if 'celltype' not in sc_adata.obs:
        raise ValueError("'celltype' column required in SC data.")
        
    cell_types_sc = sorted(sc_adata.obs['celltype'].unique())
    y_one_hot = pd.get_dummies(sc_adata.obs['celltype'])[cell_types_sc]
    
    sc_adata_for_proc = anndata.AnnData(
        X=sc_adata.X,
        obs=y_one_hot,
        var=sc_adata.var
    )
    
    sc_train_x, sc_train_y, real_bulk_x, genename, celltypes_processed, samplename, _, _ = \
        ProcessInputData(sc_adata_for_proc, real_bulk, sep=sep,
                         variance_threshold=variance_threshold, scaler=scaler)

    # 3. Generate Simulated Pseudobulk Data
    print(f"Generating Simulated Pseudobulk Data (Method: {sampling_method}, Noise: {noise_fraction})...")
    
    sim_bulk_adata = generate_simulated_data(
        sc_adata, 
        samplenum=3000, 
        stage_col=stage_col,
        sampling_method=sampling_method,
        noise_fraction=noise_fraction
    )
    
    # 4. Process Simulated Bulk Data
    print("Processing Simulated Bulk Data...")
    sim_bulk_adata = sim_bulk_adata[:, genename].copy()
    
    sim_bulk_df = pd.DataFrame(sim_bulk_adata.X, index=sim_bulk_adata.obs_names, columns=sim_bulk_adata.var_names)
    sim_bulk_norm = deseq2_normalize(sim_bulk_df.T).T
    sim_bulk_log = np.log1p(sim_bulk_norm)
    
    if scaler == 'mms':
        s = MinMaxScaler()
        bulk_train_x = s.fit_transform(sim_bulk_log)
    elif scaler == 'ss':
        s = StandardScaler()
        bulk_train_x = s.fit_transform(sim_bulk_log)
        
    sim_celltypes = sim_bulk_adata.obs.columns.tolist()
    if stage_col in sim_celltypes: sim_celltypes.remove(stage_col)
    
    bulk_train_y = sim_bulk_adata.obs[sim_celltypes].values
    
    if noise_fraction > 0:
        print("Adapting Single-Cell targets for Noise class...")
        sc_zeros = np.zeros((sc_train_y.shape[0], 1))
        sc_train_y = np.hstack([sc_train_y, sc_zeros])

    # 5. Prepare Bulk Stage Targets (Sin/Cos)
    if stage_col in sim_bulk_adata.obs:
        stages = sim_bulk_adata.obs[stage_col].values.astype(float)
        stages = np.nan_to_num(stages, nan=0)
        
        n_bio_types = len(sim_celltypes) - 1 if noise_fraction > 0 else len(sim_celltypes)
        bulk_c_bio = encode_stage_targets(stages, n_bio_types) # (N, Bio*2)
        
        if noise_fraction > 0:
            noise_c = np.zeros((len(stages), 2))
            bulk_train_c = np.hstack([bulk_c_bio, noise_c]) # (N, (Bio+1)*2)
        else:
            bulk_train_c = bulk_c_bio
    else:
        bulk_train_c = np.zeros((len(bulk_train_x), len(sim_celltypes) * 2))

    print(f'SC Train shape: {sc_train_x.shape}')
    print(f'SC Targets shape: {sc_train_y.shape}')
    print(f'Bulk Train shape: {bulk_train_x.shape}')
    print(f'Bulk Targets shape: {bulk_train_y.shape}')
    
    reproducibility(seed)
    
    # 6. Train Model
    print(f"Training Config - SC Epochs: {sc_epochs}, Bulk Epochs: {bulk_epochs}")
    model = train_model(sc_train_x, sc_train_y, train_reg_target,
                        bulk_train_x, bulk_train_y, bulk_train_c,
                        batch_size=batch_size, 
                        sc_epochs=sc_epochs, 
                        bulk_epochs=bulk_epochs,
                        model_name=save_model_name)

    print('Using Bulk Encoder for prediction.')
    
    CellTypeSigm, Pred, HeadPred, model = \
        predict_model(test_x=real_bulk_x, genename=genename, celltypes=sim_celltypes, 
                      samplename=samplename, model=model)
    
    return CellTypeSigm, Pred, HeadPred, model