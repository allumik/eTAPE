import anndata
import numpy as np
import pandas as pd
from tqdm import tqdm
from numpy.random import choice

def generate_simulated_data(
  sc_data,
  outname=None,
  d_prior=None,
  n=500,
  samplenum=5000,
  random_state=None,
  sparse=True,
  sparse_prob=0.5,
  rare=False,
  rare_percentage=0.4,
  donor_col='samplename',
  stage_col='cyclephase_class'
):
  """
  Generates simulated bulk RNA-seq data from single-cell data,
  stratifying by donor to ensure biological consistency.

  :param sc_data: AnnData object or path to .h5ad file. Must contain 'celltype' and donor_col in .obs.
  :param outname: Optional path to save the output AnnData object.
  :param d_prior: Not used in donor-aware mode. Kept for compatibility.
  :param n: Number of cells to sample for each pseudobulk replicate.
  :param samplenum: Total number of pseudobulk samples to generate across all donors.
  :param random_state: Seed for reproducibility.
  :param donor_col: Column name in sc_data.obs that identifies the donor for each cell.
  :param stage_col: Column name in sc_data.obs that identifies the stage/phase for each cell.
  """
  print('Reading single-cell dataset...')
  if isinstance(sc_data, str):
    sc_data = anndata.read_h5ad(sc_data)

  if not isinstance(sc_data, anndata.AnnData):
    raise TypeError("sc_data must be an AnnData object or a path to an .h5ad file.")
    
  if donor_col not in sc_data.obs.columns:
    raise ValueError(f"Donor column '{donor_col}' not found in sc_data.obs.")

  if 'celltype' not in sc_data.obs.columns:
    raise ValueError("'celltype' column not found in sc_data.obs.")

  print('Reading dataset is done.')

  # Ensure data is in memory and get gene names
  sc_data = sc_data.to_memory()
  genename = sc_data.var_names.tolist()
  
  # Get unique donors and cell types
  unique_donors = sc_data.obs[donor_col].unique()
  unique_celltypes = sorted(sc_data.obs['celltype'].unique())
  
  # Calculate number of samples per donor
  samples_per_donor = samplenum // len(unique_donors)
  if samples_per_donor == 0:
    samples_per_donor = 1
    print(f"Warning: samplenum ({samplenum}) is less than the number of donors. Generating 1 sample per donor.")

  print(f"Generating {samples_per_donor} pseudobulk samples per donor.")

  # Prepare lists to store results
  all_samples = []
  all_props = []
  all_stages = []

  if random_state is not None:
    np.random.seed(random_state)

  print('Sampling cells from each donor to compose pseudo-bulk data...')
  for donor in tqdm(unique_donors, desc="Processing Donors"):
    # Filter cells for the current donor
    donor_adata = sc_data[sc_data.obs[donor_col] == donor]
    donor_cell_indices = np.arange(donor_adata.n_obs)
    
    # Get donor stage (assume constant per donor)
    if stage_col in donor_adata.obs.columns:
        donor_stage = donor_adata.obs[stage_col].iloc[0]
    else:
        donor_stage = np.nan

    for _ in range(samples_per_donor):
      # Sample n cells with replacement from the current donor
      selected_indices = choice(donor_cell_indices, size=n, replace=True)
      
      # Aggregate expression data
      pseudobulk_sample = donor_adata.X[selected_indices, :].sum(axis=0)
      # If sparse, sum returns matrix (1, n_vars). Convert to 1D array.
      if hasattr(pseudobulk_sample, "A1"):
          pseudobulk_sample = pseudobulk_sample.A1
      else:
          pseudobulk_sample = np.asarray(pseudobulk_sample).flatten()
          
      all_samples.append(pseudobulk_sample)
      
      # Calculate cell type proportions for the sample
      sampled_cell_types = donor_adata.obs['celltype'].iloc[selected_indices]
      counts = sampled_cell_types.value_counts().reindex(unique_celltypes, fill_value=0)
      proportions = counts / counts.sum()
      all_props.append(proportions.values)
      all_stages.append(donor_stage)

  # Convert lists to numpy arrays
  final_samples = np.array(all_samples)
  final_props = np.array(all_props)
  final_stages = np.array(all_stages)

  # Create the final AnnData object
  prop_df = pd.DataFrame(final_props, columns=unique_celltypes)
  if stage_col is not None:
      prop_df[stage_col] = final_stages
      
  simudata = anndata.AnnData(
    X=final_samples,
    obs=prop_df,
    var=pd.DataFrame(index=genename)
  )

  print('Sampling is done.')
  if outname is not None:
    simudata.write_h5ad(outname + '.h5ad')
    
  return simudata
