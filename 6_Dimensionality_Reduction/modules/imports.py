import pandas as pd
import numpy as np
import scipy as sp
import optuna
import umap
import matplotlib.pyplot as plt
import os

from sklearn.decomposition import PCA, randomized_svd, TruncatedSVD
from sklearn.manifold import TSNE, LocallyLinearEmbedding

from sklearn.datasets import fetch_openml
from scipy.sparse import csr_matrix, coo_matrix

from sklearn.linear_model import ElasticNet, Ridge
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error as MAE
from sklearn.metrics import r2_score as R2
from sklearn.model_selection import train_test_split

import cv2

optuna.logging.set_verbosity(optuna.logging.WARNING)