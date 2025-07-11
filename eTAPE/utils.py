import anndata
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler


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
  sc.pp.filter_genes(train_x, min_counts=100, inplace=True)
  sc.pp.filter_genes(train_x, min_cells=10, inplace=True)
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
  sc.pp.normalize_total(train_x, target_sum=sc_target_sum, exclude_highly_expressed=True)
  print("......log1p the single cell data")
  sc.pp.log1p(train_x)

  ### Apply DESeq2 normalization to bulk data (test_x) by default
  print('......applying DESeq2 normalization to bulk data')
  # Transpose because deseq2_normalize expects genes x samples
  test_x = deseq2_normalize(test_x.T).T
  print("......log1p the bulk data")
  test_x = np.log1p(test_x)
  # Drop any columns that became all NaN (if a gene was removed during normalization)
  test_x.dropna(axis=1, how='all', inplace=True)


  ### Plotting the distribution expression of training and test data before scaling
  colors = sns.color_palette('RdYlBu', 10)
  fig = plt.figure()
  sns.histplot(data=np.mean(train_x.X, axis=0), kde=True, color=colors[3], edgecolor=None)
  sns.histplot(data=np.mean(test_x, axis=0), kde=True, color=colors[7], edgecolor=None)
  plt.legend(title='datatype', labels=['trainingdata', 'testdata'])
  plt.show()

  if scaler=='ss':
    print("......Using standard scaler")
    ss = StandardScaler()
    scaled_train_x = ss.fit_transform(train_x.X.T).T
    scaled_test_x = ss.fit_transform(test_x.T).T
    # scaled_train_x = sc.pp.scale(train_x, zero_center=False, max_value=np.max(scaled_test_x), copy=True).X

  elif scaler == 'mms':
    print("......Using minmax scaler")
    mms = MinMaxScaler()
    scaled_train_x = mms.fit_transform(train_x.X.T).T
    scaled_test_x = mms.fit_transform(test_x.T).T

  ## Plotting the distribution expression of training and test data after scaling
  sns.histplot(data=np.mean(scaled_train_x, axis=0), kde=True, color=colors[3], edgecolor=None)
  sns.histplot(data=np.mean(scaled_test_x, axis=0), kde=True, color=colors[7], edgecolor=None)
  plt.legend(title='datatype', labels=['trainingdata', 'testdata'])
  plt.show()

  return scaled_train_x, train_y.values, scaled_test_x, genename, celltypes, samplename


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


def showloss(loss):
  sns.set_theme()
  plt.plot(loss)
  plt.xlabel('iteration')
  plt.ylabel('loss')
  plt.show()


def transformation(train_x, test_x):
  sigma_2 = np.sum((train_x - np.mean(train_x, axis=0)) ** 2, axis=0) / (train_x.shape[0] + 1)
  sigma = np.sqrt(sigma_2)
  test_x = ((test_x - np.mean(test_x, axis=0)) / np.std(test_x, axis=0)) * sigma + np.mean(train_x, axis=0)
  return test_x
