import anndata
import pandas as pd
import numpy as np
from .simulation import generate_simulated_data
from .utils import ProcessInputData
from .train import train_model, predict_model, reproducibility
from .model import eTAPE

def Deconvolution(necessary_data, real_bulk, train_reg_target, sep='\t', variance_threshold=0.98,
                  scaler='mms', d_prior=None,
                  save_model_name=None, sparse=True,
                  batch_size=128, epochs=128, seed=0,
                  regression_weight=1.5):
    """
    Performs deconvolution of bulk RNA-seq data using the eTAPE model.
    
    :param necessary_data: Path to single-cell data (.txt or .h5ad), or a pandas DataFrame/AnnData object.
    :param real_bulk: Path to bulk RNA-seq data, or a pandas DataFrame.
    :param train_reg_target: Numpy array of regression targets for the training data.
    :param sep: Separator for reading bulk data file.
    :param variance_threshold: Proportion of genes to keep based on variance.
    :param scaler: Scaler to use for preprocessing ('mms' or 'ss').
    :param d_prior: Prior knowledge for generating cell fractions.
    :param save_model_name: Name to save the trained model.
    :param sparse: Whether to generate sparse simulated data.
    :param batch_size: Batch size for training.
    :param epochs: Number of training epochs.
    :param seed: Random seed for reproducibility.
    :param regression_weight: Weight for the regression loss component.
    :return: A tuple containing:
             - Dictionary of signature matrices for each cell type.
             - DataFrame of predicted cell fractions.
             - Numpy array of predicted regression values.
    """
    if isinstance(necessary_data, str):
        postfix = necessary_data.split('.')[-1]
        if postfix == 'txt':
            simudata = generate_simulated_data(sc_data=necessary_data, samplenum=5000, d_prior=d_prior, sparse=sparse)
        elif postfix == 'h5ad':
            simudata = anndata.read_h5ad(necessary_data)
        else:
            raise ValueError('Invalid file type for necessary_data. Use .txt or .h5ad.')
    elif isinstance(necessary_data, (pd.DataFrame, anndata.AnnData)):
        simudata = necessary_data
    else:
        raise TypeError('necessary_data must be a file path, pandas DataFrame, or AnnData object.')

    train_x, train_y, test_x, genename, celltypes, samplename = \
        ProcessInputData(simudata, real_bulk, sep=sep,
                         variance_threshold=variance_threshold, scaler=scaler)

    print(f'Training data shape is {train_x.shape}\nTest data shape is {test_x.shape}')
    
    reproducibility(seed)
    model = train_model(train_x, train_y, train_reg_target, 
                        batch_size=batch_size, epochs=epochs,
                        model_name=save_model_name,
                        regression_weight=regression_weight)

    print('Using high-resolution mode for prediction.')
    
    CellTypeSigm, Pred, HeadPred = \
        predict_model(test_x=test_x, genename=genename, celltypes=celltypes, 
                      samplename=samplename, model=model)
    
    return CellTypeSigm, Pred, HeadPred
