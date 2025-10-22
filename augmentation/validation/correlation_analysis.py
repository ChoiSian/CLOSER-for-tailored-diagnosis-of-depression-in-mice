import numpy as np
import pandas as pd
import torch

def compute_pairwise_correlation(X, Y):
  X = torch.from_numpy(X).cuda()
  Y = torch.from_numpy(Y).cuda()

  X_centered = X - torch.mean(X, dim=1, keepdim=True)
  Y_centered = Y - torch.mean(Y, dim=1, keepdim=True)

  X_norms = torch.linalg.norm(X_centered, dim=1, keepdim=True)
  Y_norms = torch.linalg.norm(Y_centered, dim=1, keepdim=True)

  X_norms[X_norms == 0] = 1
  Y_norms[Y_norms == 0] = 1

  corr_matrix = (X_centered @ Y_centered.T) / (X_norms * Y_norms.T)
  return corr_matrix.detach().cpu().numpy()

def rowwise_correlation_inter(A, B):
  A = np.array(A)
  B = np.array(B)
  corr_matrix = compute_pairwise_correlation(A, B)
  return corr_matrix.reshape(-1)

def rowwise_correlation_intra(A, B): 
  A = np.array(A)
  B = np.array(B)
  corr_matrix = compute_pairwise_correlation(A, B)
  n_samples = class_embeddings.shape[0]
  upper_tri_indices = np.triu_indices(n_samples, k=1)
  corr_values = corr_matrix[upper_tri_indices]
  return corr_values.reshape(-1)

NUM_CLUSTERS = 50 
EXCEL_OUTPUT_PATH = '...' 
MALE_SEGMENTATION_DF_DIR = '...'
MALE_EMBEDDING_DF_DIR = '...' 
EMBEDDING_DIM = 128 
NUM_MALE_MICE = 22 

embedding_df_male = pd.read_csv(MALE_EMBEDDING_DIF_DIR)
embedding_df_male = embedding_df_male.loc[:, [str(i) for i in range(EMBEDDING_DIM)]]
PER_MOUSE_MALE = len(embedding_df_male) // (2 * 2 * MALE_NUM_MICE)

with pd.ExcelWriter(EXCEL_OUTPUT_PATH, engine = 'openpyxl') as writer: 
    for target_cluster in range(NUM_CLUSTERS): 
        segmentation_df_1 = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_4wk_ctrl_mouse_1.csv')
        segmentation_df_2 = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_0wk_ctrl_mouse_1.csv')
        base1 = PER_MOUSE_MALE * 3
        base2 = PER_MOUSE_MALE  

        lst_1, lst_2, lst_3 = [], [], []

        for i in range(len(segmentation_df_1)): 
            start_frame = int(segmentation_df_1.iloc[i]['start_frame'])
            end_frame = int(segmentation_df_1.iloc[i]['end_frame'])
            cluster = int(segmentation_df_1.iloc[i]['cluster'])

            if cluster == target_cluster: 
                for j in range(start_frame, end_frame - 10 + 1, 10): 
                    lst_1.append(embeddign_df_male.iloc[base_1 + j]) 
            else: 
                for j in range(start_frame, end_frame - 10 + 1, 10): 
                    lst_3.apped(embedding_df_male.iloc[base_1 + j]) 
        
        for i in range(len(segmentation_df_2)): 
            start_frame = int(segmentation_df_2.iloc[i]['start_frame'])
            end_frame = int(segmentation_df_2.iloc[i]['end_frame'])
            cluster = int(segmentation_df_2.iloc[i]['cluster])

            if cluster == target_cluster: 
                for j in range(start_frame, end_frame - 10 + 1, 10): 
                    lst_2.append(embedding_df_male.iloc[base_2 + j])
        
        corr_1 = rowwise_correlation_intra(lst_1, lst_1) 
        corr_2 = rowwise_correlation_inter(lst_1, lst_2) 
        corr_3 = rowwise_correlation_inter(lst_1, lst_3) 

        cluster_results_df = pd.DataFrame({
            'corr_1' : pd.Series(corr_1, dtype = 'float64'), 
            'corr_2' : pd.Series(corr_2, dtype = 'float64'), 
            'corr_3' : pd.Series(corr_3, dtype = 'float64')
        })

        sheet_name = f'Cluster_{target_cluster + 1}' 
        cluster_results_df.to_excel(write, sheet_name = sheet_name, index = False) 
