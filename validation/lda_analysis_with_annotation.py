import numpy as np 
import pandas as pd 
import random
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

INPUT_LENGTH = 10
STRIDE = 10
NUM_JOINTS = 9 
JOINT_SIZE = 3 

def lda_analysis_with_annotation(
    annotation_df_dir, 
    embedding_dir, 
    embedding_dim, 
    lda_df_behavior_save_dir, 
    lda_behavior_figure_save_dir, 
    erase_time, 
    cluster_dict, 
    num_of_clusters, 
    colors = None, 
    figure = False
  ):
    
  annotation_df = pd.read_csv(annotation_df_dir) 
  annotation_df.columns = ['start_frame', 'end_frame', 'cluster']
  embedding = pd.read_csv(embedding_dir).loc[:, [str(i) for i in range(embedding_dim)]]
  
  cluster_list = []
  embedding_list = []
  
  for i in range(len(annotation_df)):
    start_frame = int(annotation_df.iloc[i]['start_frame'])
    end_frame = int(annotation_df.iloc[i]['end_frame'])
    cluster = int(annotation_df.iloc[i]['cluster'])
  
    if end_frame - start_frame + 1 < INPUT_LENGTH:
      continue
  
    idx = (start_frame + end_frame) // 2 - erase_time - INPUT_LENGTH // 2
    if idx < 0:
      continue
  
    cluster_list.append(cluster_dict[cluster])
    embedding_list.append(embedding.iloc[idx].values)

  validation_df = pd.DataFrame()
  validation_df['cluster'] = cluster_list

  embedding_df = pd.DataFrame(embedding_list)

  lda = LinearDiscriminantAnalysis(n_components = 2).fit(embedding_df, np.array(validation_df.loc[:, ['cluster']]).ravel())
  lda_df_behaviors = pd.DataFrame(lda.transform(embedding_df), columns = ['lda_component_1', 'lda_component_2'])
  lda_df_behaviors['cluster'] = validation_df['cluster']
  lda_df_behaviors.to_csv(lda_df_behavior_save_dir)
  lda_df_behaviors.head()

  if colors == None: 
    colors = ["#"+''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(num_of_clusters)]
  for i in range(num_of_clusters):
    for j in range(num_of_clusters):
      if j == i:
        continue
      plt.scatter(lda_df_behaviors.loc[lda_df_behaviors['cluster'] == j, 'lda_component_1'],
                  lda_df_behaviors.loc[lda_df_behaviors['cluster'] == j, 'lda_component_2'],
                  color = 'grey', s = 10.0, alpha = 0.1)
    plt.scatter(lda_df_behaviors.loc[lda_df_behaviors['cluster'] == i, 'lda_component_1'],
                lda_df_behaviors.loc[lda_df_behaviors['cluster'] == i, 'lda_component_2'],
                color = colors[i], s = 10.0)
    plt.title('Cluster %d Result'%i)
    plt.show()

  plt.clf() 
  
  for i in range(num_of_clusters):
    plt.scatter(lda_df_behaviors.loc[lda_df_behaviors['cluster'] == i, 'lda_component_1'],
                lda_df_behaviors.loc[lda_df_behaviors['cluster'] == i, 'lda_component_2'],
                color = colors[i], s = 10.0, label = 'Cluster %d'%i)
  if figure: 
    plt.tick_params(labelcolor = 'w', grid_linewidth = 0.5, length = 10)
    plt.xticks(xticks)
    plt.yticks(yticks) 
  plt.savefig(lda_behavior_figure_save_dir, dpi = 300) 
  plt.show()
