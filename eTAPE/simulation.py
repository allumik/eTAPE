import anndata
import numpy as np
import pandas as pd
from tqdm import tqdm
from numpy.random import choice, dirichlet, shuffle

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
  stage_col='cyclephase_class',
  sampling_method='dirichlet',  # 'natural' or 'dirichlet'
  noise_fraction=0.0,           # Fraction of reads from 'noise' source
  alpha=0.5                     # Concentration parameter for Dirichlet
):
  """
  Generates simulated bulk RNA-seq data with advanced sampling strategies.
  
  New Parameters:
  :param sampling_method: 'natural' (preserves SC frequencies) or 'dirichlet' (uniform coverage of simplex).
  :param noise_fraction: Float 0.0-1.0. Adds a synthetic 'Unknown' noise component.
  :param alpha: Dirichlet concentration. <1.0 favors sparse mixtures (pure samples), >1.0 favors even mixtures.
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

  # Ensure data is in memory
  sc_data = sc_data.to_memory()
  genename = sc_data.var_names.tolist()
  n_genes = len(genename)
  
  unique_donors = sc_data.obs[donor_col].unique()
  unique_celltypes = sorted(sc_data.obs['celltype'].unique())
  n_types = len(unique_celltypes)
  
  # Calculate background noise profile (average expression shuffled)
  # This serves as the "Unknown" profile
  if noise_fraction > 0:
    print("Generating background noise profile...")
    avg_expression = np.array(sc_data.X.mean(axis=0)).flatten()
    noise_profile = avg_expression.copy()
    np.random.shuffle(noise_profile) # Shuffle genes to break biological correlations
    unique_celltypes.append("Unknown_Noise")

  samples_per_donor = samplenum // len(unique_donors)
  if samples_per_donor == 0:
    samples_per_donor = 1
  
  all_samples = []
  all_props = []
  all_stages = []

  if random_state is not None:
    np.random.seed(random_state)

  print(f'Sampling cells ({sampling_method} strategy) from each donor...')
  
  for donor in tqdm(unique_donors, desc="Processing Donors"):
    donor_adata = sc_data[sc_data.obs[donor_col] == donor]
    
    # Pre-calculate indices per cell type for this donor
    type_indices = {ct: np.where(donor_adata.obs['celltype'] == ct)[0] for ct in unique_celltypes if ct != "Unknown_Noise"}
    
    # Get donor stage
    if stage_col in donor_adata.obs.columns:
        donor_stage = donor_adata.obs[stage_col].iloc[0]
    else:
        donor_stage = np.nan

    for _ in range(samples_per_donor):
      current_sample_counts = np.zeros(n_genes)
      current_sample_props = pd.Series(0.0, index=unique_celltypes)
      
      # Determine target proportions
      if sampling_method == 'dirichlet':
        # Sample proportions from Dirichlet distribution
        # This ensures we see samples dominated by rare cell types
        target_props = dirichlet(np.full(n_types, alpha))
        counts_per_type = np.random.multinomial(n, target_props)
        target_dict = dict(zip([ct for ct in unique_celltypes if ct != "Unknown_Noise"], counts_per_type))
      else:
        # Natural sampling
        target_props = None
        donor_indices = np.arange(donor_adata.n_obs)
        selected = choice(donor_indices, size=n, replace=True)
        # We process 'natural' via indices directly usually, but for consistency with noise:
        sel_types = donor_adata.obs['celltype'].iloc[selected].value_counts()
        target_dict = sel_types.to_dict()

      # Construct Pseudobulk
      effective_n = 0
      for ct, count in target_dict.items():
        if count == 0 or ct not in type_indices or len(type_indices[ct]) == 0:
          continue
        
        # Sample cells for this specific type
        chosen_cells = choice(type_indices[ct], size=count, replace=True)
        
        # Sum expression
        ct_sum = donor_adata.X[chosen_cells, :].sum(axis=0)
        if hasattr(ct_sum, "A1"): ct_sum = ct_sum.A1
        else: ct_sum = np.asarray(ct_sum).flatten()
        
        current_sample_counts += ct_sum
        current_sample_props[ct] = count
        effective_n += count
      
      # Inject Noise if requested
      if noise_fraction > 0:
        # Calculate how much signal is "noise"
        # We scale noise to match the total count depth roughly
        total_counts = current_sample_counts.sum()
        noise_counts = noise_profile * (total_counts * noise_fraction / (1 - noise_fraction))
        
        current_sample_counts += noise_counts
        
        # Update proportions
        # Re-normalize props to sum to 1 including noise
        current_sample_props = current_sample_props / effective_n # Now sums to 1 (excluding noise)
        current_sample_props *= (1 - noise_fraction)
        current_sample_props["Unknown_Noise"] = noise_fraction
      else:
        current_sample_props = current_sample_props / effective_n

      all_samples.append(current_sample_counts)
      all_props.append(current_sample_props.values)
      all_stages.append(donor_stage)

  final_samples = np.array(all_samples)
  final_props = np.array(all_props)
  final_stages = np.array(all_stages)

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