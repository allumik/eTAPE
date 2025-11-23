import os
import sys
import pandas as pd
import numpy as np
import anndata

# Add parent directory to path
sys.path.append(os.getcwd())

from eTAPE.deconvolution import Deconvolution

def run_pipeline():
    with open("debug_start.txt", "w") as f: f.write("Script started\n")
    print("Starting Deconvolution Pipeline...", flush=True)
    
    # Paths
    sc_path = "data/endometriumAtlasV2_cells_with_counts.h5ad"
    
    # Load Bulk Data
    print("Loading Bulk Data...")
    raw_bulk_df = pd.read_feather('data/star_mat_pheno.feather').set_index("sample")
    cols_to_keep = ["Timing_LH", "status_rif", "no_lb", "HID", "ages"]
    bulk_counts = (
      raw_bulk_df
      .drop(columns=cols_to_keep)
      .transpose()
      .rename_axis("gene_id")
      .infer_objects()
      .iloc[:-1]
    )
    # Deconvolution expects samples as rows for 'real_bulk' if it's a DataFrame?
    # Let's check ProcessInputData:
    # if type(test_data) is pd.DataFrame: test_x = test_data
    # ... test_x.var(axis=0) -> implies columns are genes.
    # ... deseq2_normalize(test_x.T).T -> implies test_x is samples x genes.
    # bulk_counts is genes x samples. So we transpose.
    real_bulk = bulk_counts.T
    
    # Run Deconvolution
    # Note: sc_adata must have 'cyclephase_class' in .obs.
    # The raw h5ad might not have it pre-computed as in preprocess_data.qmd.
    # We might need to load the h5ad, add the column, and pass the object.
    
    print("Loading and Pre-annotating SC Data...")
    sc_adata = anndata.read_h5ad(sc_path)
    
    # Replicate annotation logic from preprocess_data.qmd
    replace_dict = {
      "Proliferative Early": "EP",
      "Proliferative Late": "LP",
      "Proliferative": "LP",
      "Secretory Early": "ES",
      "Secretory Mid": "MS",
      "Secretory Late": "LS",
      "Secretory Early-Mid": "MS",
      "Mid-Secretory": "MS",
      "Proliferative Disordered": "EP",
      "Menstrual": "M"
    }
    replace_ct = { "Glandular_secretory": ["Glandular_secretory_FGF7"] }
    inv_replace_ct = {value: key for key, values in replace_ct.items() for value in values}
    cyclephase_to_include = ["LS", "LP", "EP", "ES", "MS", "M"]
    ct_to_exclude = [
      *sc_adata.obs
      .query('lineage == "Immune" or lineage == "Endothelial"')
      .celltype
      .unique()
      .tolist()
    ]
    
    sc_adata.obs = (
      sc_adata.obs
      .assign(cyclephase=lambda x: x.Stage.replace(replace_dict).astype(str))
      .rename(columns={"sample": "samplename"})
      .assign(celltype=lambda x: x.celltype.replace(inv_replace_ct).astype(str))
    )
    
    count_tmp = sc_adata.obs.celltype.value_counts()
    no_go_celltype = list(count_tmp[count_tmp < 100].index) + ['eHormones', 'sHormones', 'dHormones'] + ct_to_exclude
    the_condition = "(celltype not in @sc_adata.var.index & celltype not in @no_go_celltype) & (Endometrial_pathology == 'C') & (cyclephase in @cyclephase_to_include)"
    sc_adata = sc_adata[sc_adata.obs.query(the_condition).index, :].copy()
    
    phase_to_class = {'M': 0, 'EP': 1, 'LP': 2, 'ES': 3, 'MS': 4, 'LS': 5}
    sc_adata.obs['cyclephase_class'] = sc_adata.obs['cyclephase'].astype(str).map(phase_to_class)
    
    # Ensure raw counts
    sc_adata = sc_adata.to_memory()
    if "counts" in sc_adata.layers:
        sc_adata.X = sc_adata.layers["counts"].copy()
    
    print("Starting Deconvolution...")
    CellTypeSigm, Pred, HeadPred = Deconvolution(
        necessary_data=sc_adata,
        real_bulk=real_bulk,
        stage_col='cyclephase_class',
        save_model_name="results/eTAPE_Dual_VAE.pth",
        epochs=10 # Reduced epochs for verification run
    )
    
    print("Deconvolution Complete.")
    print("Predicted Proportions Head:\n", Pred.head())
    print("Predicted Stage Head:\n", HeadPred[:5])
    
    # Save results
    os.makedirs("results", exist_ok=True)
    Pred.to_csv("results/predicted_proportions.csv")
    np.save("results/predicted_stages.npy", HeadPred)

if __name__ == "__main__":
    run_pipeline()
