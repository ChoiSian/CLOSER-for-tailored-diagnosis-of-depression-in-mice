import numpy as np
import pandas as pd
import umap
import matplotlib.pyplot as plt
from tqdm import tqdm

def umap_visualization(
  embedding_dir, 
  embedding_dim, 
  segmentation_df_dir_without_extension, 
  num_of_mice,
  num_of_weeks, 
  num_of_clusters,
  save_dir
):   
  embedding_df = pd.read_csv(embedding_dir)
  
  reduced_embedding_df = []
  cluster_list = []
  base = 0
  for mouse in range(1, num_of_mice + 1):
    for week in tqdm(range(0, num_of_weeks + 1)):
      segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv')
      for i in range(len(segmentation_df)):
        start_frame = segmentation_df.iloc[i]['start_frame']
        end_frame = segmentation_df.iloc[i]['end_frame']
        cluster = segmentation_df.iloc[i]['cluster']
        if end_frame - start_frame + 1 >= 10:
          for j in range(start_frame, end_frame + 1, 10):
            if j + 10 > end_frame:
              base += end_frame - j + 1
              break
            if week == 0:
              reduced_embedding_df.append(embedding_df.iloc[base])
              cluster_list.append(cluster)
            base += 10
        else:
          base += end_frame - start_frame + 1
      base -= 9
  
      segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv')
      for i in range(len(segmentation_df)):
        start_frame = segmentation_df.iloc[i]['start_frame']
        end_frame = segmentation_df.iloc[i]['end_frame']
        cluster = segmentation_df.iloc[i]['cluster']
        if end_frame - start_frame + 1 >= 10:
          for j in range(start_frame, end_frame + 1, 10):
            if j + 10 > end_frame:
              base += end_frame - j + 1
              break
            if week == 0:
              reduced_embedding_df.append(embedding_df.iloc[base])
              cluster_list.append(cluster)
            base += 10
        else:
          base += end_frame - start_frame + 1
      base -= 9

  reduced_embedding_df = pd.DataFrame(np.array(reduced_embedding_df))
  reduced_embedding_df['Cluster'] = cluster_list
  reduced_embedding_df.columns = ['Embedding Dimension ' + str(i) for i in range(0, embedding_dim + 1)] + ['Cluster']
  reduced_embedding_df = reduced_embedding_df.loc[:, ['Embedding Dimension ' + str(i) for i in range(1, embedding_dim + 1)] + ['Cluster']]

  mapper = umap.UMAP(random_state = 0).fit(reduced_embedding_df.loc[:, ['Embedding Dimension ' + str(i) for i in range(1, embedding_dim + 1)]])

  umap_embedding = mapper.transform(reduced_embedding_df.loc[:, ['Embedding Dimension ' + str(i) for i in range(1, embedding_dim + 1)]])

  plt.figure(figsize = (20, 20))
  plt.scatter(umap_embedding[:, 0], umap_embedding[:, 1],
              c = reduced_embedding_df['Cluster'], cmap = 'Spectral', s = 20)
  plt.savefig(save_dir)
  plt.show()
