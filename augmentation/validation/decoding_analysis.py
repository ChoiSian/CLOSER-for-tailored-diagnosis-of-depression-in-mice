import numpy as np
import pandas as pd
import random 
import torch 
import torch.backends.cudnn as cudnn 
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

NUM_CLUSTERS = 50 
MALE_SEGMENTATION_DF_DIR = '...'
MALE_EMBEDDING_DF_DIR = '...'
EMBEDDING_DIM = 128 
NUM_MALE_MICE = 22 
NUM_MALE_MICE_USED = 5

embedding_df_male = pd.read_csv(MALE_EMBEDDING_DF_DIR) 
embedding_df_male = embedding_df_male.loc[:, [str(i) for i in range(EMBEDDING_DIM)]]
PER_MOUSE_MALE = len(embedding_df_male) // (2 * 2 * NUM_MALE_MICE)

X_all_embeddings, y_composite_labels = [], [] 
for i in range(NUM_MALE_MICE_USED):
    base = PER_MOUSE_MALE * (4*i + 1) 
    segmentation_df = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_0wk_ctrl_mouse_' + str(i + 1) + '.csv')
    for j in range(len(segmentation_df)): 
        start_frame = int(segmentation_df.iloc[j]['start_frame'])
        end_frame = int(segmentation_df.iloc[j]['end_frame'])
        cluster = int(segmentation_df.iloc[j]['cluster'])
        for k in range(start_frame, end_frame - 10 + 1, 10): 
            X_all_embeddings.append(embedding_df_male.iloc[base + k].values) 
            y_composite_labels.append(2*cluster) 
    base = PER_MOUSE_MALE * (4*i + 1) 
    segmentation_df = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_4wk_ctrl_mouse_' + str(i + 1) + '.csv')
    for j in range(len(segmentation_df)):
    start_frame = int(segmentation_df.iloc[j]['start_frame'])
    end_frame = int(segmentation_df.iloc[j]['end_frame'])
    cluster = int(segmentation_df.iloc[j]['cluster'])
    for k in range(start_frame, end_frame - 10 + 1, 10):
      X_all_embeddings.append(embedding_df_male.iloc[base + k].values)
      y_composite_labels.append(2*cluster + 1)
X_all_embeddings, y_composite_labels = np.array(X_all_embeddings), np.array(y_composite_labels)
