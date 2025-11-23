import anndata
import numpy as np
import pandas as pd
from scipy.sparse import issparse, diags
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def filter_genes_by_counts(adata, min_counts):
  """Filters genes by a minimum total count.
  
  Arguments:
    adata: An AnnData object.
    min_counts: The minimum number of counts for a gene to be kept.
  
  Returns:
    A new AnnData object with filtered genes.
  """
  gene_counts = np.array(adata.X.sum(axis=0)).flatten()
  gene_mask = gene_counts >= min_counts
  return adata[:, gene_mask].copy()


def filter_genes_by_cells(adata, min_cells):
  """Filters genes based on the number of cells they are expressed in.
  
  Arguments:
    adata: An AnnData object.
    min_cells: The minimum number of cells a gene must be expressed in to be kept.
  
  Returns:
    A new AnnData object with filtered genes.
  """
  cells_per_gene = np.array((adata.X > 0).sum(axis=0)).flatten()
  gene_mask = cells_per_gene >= min_cells
  return adata[:, gene_mask].copy()


def normalize_total(adata, target_sum=1e6, exclude_highly_expressed=True, max_fraction=0.05):
  """Normalizes total counts per cell.

  Arguments:
    adata: An AnnData object.
    target_sum: The target total count for each cell after normalization.
    exclude_highly_expressed: Whether to exclude highly expressed genes from size factor calculation.
    max_fraction: The fraction of total counts a gene can have in a cell to be considered highly expressed.

  Returns:
    An AnnData object with the normalized data in .X.
  """
  X = adata.X
  
  if not np.issubdtype(X.dtype, np.floating):
    X = X.astype(np.float32)

  counts_per_cell = np.array(X.sum(axis=1)).flatten()
  
  if exclude_highly_expressed:
    X_dense = X.toarray() if issparse(X) else np.array(X)
    # Avoid division by zero for cells with no counts
    counts_per_cell_safe = np.where(counts_per_cell == 0, 1, counts_per_cell)
    # Identify genes that are highly expressed in any cell
    is_highly_expressed = np.any(X_dense / counts_per_cell_safe[:, np.newaxis] > max_fraction, axis=0)
    gene_subset = ~is_highly_expressed
    # Recalculate counts per cell using only non-highly-expressed genes
    counts_per_cell = np.array(X[:, gene_subset].sum(axis=1)).flatten()
  
  # Calculate size factors, handling division by zero for cells with zero counts
  size_factors = np.full(counts_per_cell.shape, 0.0)
  np.divide(counts_per_cell, target_sum, out=size_factors, where=counts_per_cell > 0)

  # Apply normalization by multiplying by the inverse of the size factors
  scaling_vector = np.where(size_factors > 0, 1.0 / size_factors, 1.0)

  if issparse(adata.X):
    scaler = diags(scaling_vector)
    adata.X = scaler @ X
  else:
    # Use broadcasting for dense arrays
    adata.X = X * scaling_vector[:, np.newaxis]
  
  return adata


def log1p(adata):
  """Computes log(X + 1) on the data matrix.

  Arguments:
    adata: An AnnData object.
  
  Returns:
    The AnnData object with log-transformed data in .X.
  """
  if issparse(adata.X):
    # Apply log1p only to the non-zero elements for sparse matrices
    adata.X.data = np.log1p(adata.X.data)
  else:
    adata.X = np.log1p(adata.X)
  return adata


def deseq2_normalize(data:pd.DataFrame)->pd.DataFrame:
  """Normalize the data using DESeq2 method.
  Arguments:
      data: The data to be normalized (genes x samples).
  Returns:
      data: The normalized data.
  """
  # calculate the geometric mean of each gene across all samples
  # replace -inf with nan and drop genes with all zeros
  with np.errstate(divide='ignore'):
    avg1=data.apply(np.log,axis=1).mean(axis=1).replace([np.inf,-np.inf],np.nan).dropna()
  
  data1=data.loc[avg1.index]
  data_log=data1.apply(np.log,axis=1)
  
  # For each sample, calculate the median of the log-ratios to get the size factor
  scale=data_log.sub(avg1.values,axis=0).median(axis=0).apply(np.exp)
  
  return data/scale


def ProcessInputData(
  train_data, test_data, sep=None, variance_threshold=0.98,
  scaler="mms", sc_target_sum=1e6
  ):
  ### read train data
  print('Reading training data')
  if type(train_data) is anndata.AnnData:
    pass
  elif type(train_data) is str:
    train_data = anndata.read_h5ad(train_data)
  train_x = train_data.to_memory().copy()
  train_y = train_data.to_memory().copy().obs
  print('Reading is done!')


  print('Reading test data')
  if type(test_data) is str:
    test_x = pd.read_csv(test_data, index_col=0, sep=sep)
  elif type(test_data) is pd.DataFrame:
    test_x = test_data
  print('Reading test data is done!')


  ### variance cutoff
  print('Cutting variance for bulk data...')
  var_cutoff = test_x.var(axis=0).sort_values(ascending=False)[int(test_x.shape[1] * variance_threshold)]
  test_x = test_x.loc[:, test_x.var(axis=0) > var_cutoff]

  ### find intersected genes
  print('Finding intersected genes...')
  print("......filtering out under and over expressed genes in both datasets")
  train_x = filter_genes_by_counts(train_x, min_counts=100)
  train_x = filter_genes_by_cells(train_x, min_cells=10)
  test_x = test_x.loc[:, (test_x.sum(axis=0) >= 10)]
  print("......finding intersected genes")
  inter = train_x.var_names.intersection(test_x.columns)
  train_x = train_x[:, inter]
  test_x = test_x[inter]
  print('Intersected gene number is ', len(inter))

  genename = list(inter)
  celltypes = train_y.columns
  samplename = test_x.index


  print('Normalizing...')
  print("......normalize the single cell data")
  train_x = normalize_total(train_x, target_sum=sc_target_sum, exclude_highly_expressed=True)
  print("......log1p the single cell data")
  train_x = log1p(train_x)

  ### Apply DESeq2 normalization to bulk data (test_x) by default
  print('......applying DESeq2 normalization to bulk data')
  # Transpose because deseq2_normalize expects genes x samples
  test_x = deseq2_normalize(test_x.T).T
  print("......log1p the bulk data")
  test_x = np.log1p(test_x)
  # Drop any columns that became all NaN (if a gene was removed during normalization)
  test_x.dropna(axis=1, how='all', inplace=True)

  # Store data for visualization before scaling
  unscaled_train_x = train_x.X.toarray() if issparse(train_x.X) else train_x.X.copy()
  unscaled_test_x = test_x.copy()
  
  if scaler=='ss':
    print("......Using standard scaler")
    ss = StandardScaler()
    scaled_train_x = ss.fit_transform(unscaled_train_x.T).T
    scaled_test_x = ss.fit_transform(test_x.T).T

  elif scaler == 'mms':
    print("......Using minmax scaler")
    mms = MinMaxScaler()
    scaled_train_x = mms.fit_transform(unscaled_train_x.T).T
    scaled_test_x = mms.fit_transform(test_x.T).T

  return (
    scaled_train_x, train_y.values, scaled_test_x, genename, 
    celltypes, samplename, unscaled_train_x, unscaled_test_x
  )


def L1error(pred, true):
    return np.mean(np.abs(pred - true))


def CCCscore(y_pred, y_true, mode='all'):
  # pred: shape{n sample, m cell}
  if mode == 'all':
    y_pred = y_pred.reshape(-1, 1)
    y_true = y_true.reshape(-1, 1)
  elif mode == 'avg':
    pass
  ccc_value = 0
  for i in range(y_pred.shape[1]):
    r = np.corrcoef(y_pred[:, i], y_true[:, i])[0, 1]
    # Mean
    mean_true = np.mean(y_true[:, i])
    mean_pred = np.mean(y_pred[:, i])
    # Variance
    var_true = np.var(y_true[:, i])
    var_pred = np.var(y_pred[:, i])
    # Standard deviation
    sd_true = np.std(y_true[:, i])
    sd_pred = np.std(y_pred[:, i])
    # Calculate CCC
    numerator = 2 * r * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    ccc = numerator / denominator
    ccc_value += ccc
  return ccc_value / y_pred.shape[1]


def score(pred, label):
  print('L1 error is', L1error(pred, label))
  print('CCC is ', CCCscore(pred, label))


def transformation(train_x, test_x):
  sigma_2 = np.sum((train_x - np.mean(train_x, axis=0)) ** 2, axis=0) / (train_x.shape[0] + 1)
  sigma = np.sqrt(sigma_2)
  test_x = ((test_x - np.mean(test_x, axis=0)) / np.std(test_x, axis=0)) * sigma + np.mean(train_x, axis=0)
  return test_x