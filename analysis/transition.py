
import numpy as np 
import pandas as pd 
import matplotlib as mpl 
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import cm as cmx
from matplotlib.patches import ArrowStyle
import seaborn as sns
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import networkx as nx 
from sklearn.metrics import PrecisionRecallDisplay, ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score, precision_score, recall_score, roc_auc_score
from model.read_data import * 
from validation.linear_evaluation import evaluate_model 
from segmentation.segmentation import plot_dendrogram, find_hierarchy

from matplotlib.patches import ArrowStyle

def inspect_transition_between_clusters_two_weeks(
    graph_save_dir, 
    segmentation_df_dir_without_extension, 
    mean_points_df_dir, 
    embedding_dim, 
    num_of_weeks,
    num_of_mice, 
    num_of_clusters, 
    week1, 
    week2, 
    ctrl1 = False, 
    ctrl2 = False):
  transition_matrix1, transition_matrix2 = np.zeros((num_of_clusters + 1, num_of_clusters + 1)), np.zeros((num_of_clusters + 1, num_of_clusters + 1))
  transition_matrix1_all = [np.zeros((num_of_clusters + 1, num_of_clusters + 1)) for i in range(num_of_mice)]
  transition_matrix2_all = [np.zeros((num_of_clusters + 1, num_of_clusters + 1)) for i in range(num_of_mice)]
  segmentation_df1, segmentation_df2 = [], []
  for mouse in tqdm(range(1, num_of_mice + 1)):
    if ctrl1:
      segmentation_df1 = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week1) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
    else:
      segmentation_df1 = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week1) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
    if ctrl2:
      segmentation_df2 = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week2) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
    else:
      segmentation_df2 = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week2) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
    for i in range(len(segmentation_df1) - 1):
      cur_cluster = segmentation_df1.iloc[i]['cluster']
      nxt_cluster = segmentation_df1.iloc[i+1]['cluster']
      transition_matrix1[cur_cluster + 1][nxt_cluster + 1] += 1
      transition_matrix1_all[mouse - 1][cur_cluster + 1][nxt_cluster + 1] += 1
    for i in range(len(segmentation_df2) - 1):
      cur_cluster = segmentation_df2.iloc[i]['cluster']
      nxt_cluster = segmentation_df2.iloc[i+1]['cluster']
      transition_matrix2[cur_cluster + 1][nxt_cluster + 1] += 1
      transition_matrix2_all[mouse - 1][cur_cluster + 1][nxt_cluster + 1] += 1
    for i in range(1, num_of_clusters + 1):
      s1 = sum(transition_matrix1_all[mouse - 1][i])
      s2 = sum(transition_matrix2_all[mouse - 1][i])
      if s1 != 0:
        for j in range(1, num_of_clusters + 1):
          transition_matrix1_all[mouse - 1][i][j] /= s1
      if s2 != 0:
        for j in range(1, num_of_clusters + 1):
          transition_matrix2_all[mouse - 1][i][j] /= s2

  for i in range(1, num_of_clusters + 1):
    s1 = sum(transition_matrix1[i])
    s2 = sum(transition_matrix2[i])
    if s1 != 0:
      for j in range(1, num_of_clusters + 1):
        transition_matrix1[i, j] /= s1
    if s2 != 0:
      for j in range(1, num_of_clusters + 1):
        transition_matrix2[i, j] /= s2

  G = nx.DiGraph()
  for i in range(1, num_of_clusters + 1):
    G.add_node(i)
  G.add_node(2)
  for i in range(1, num_of_clusters + 1):
    for j in range(1, num_of_clusters + 1):
      _, p_value = stats.ttest_ind([transition_matrix1_all[mouse][i, j] for mouse in range(num_of_mice)], [transition_matrix2_all[mouse][i, j] for mouse in range(num_of_mice)])
      if p_value >= 0.05:
        continue
      weight = transition_matrix2[i, j] - transition_matrix1[i, j]
      if abs(weight) < 0.05:
        continue
      G.add_edge(i, j, weight = weight)

  pos = nx.circular_layout(G)
  plt.figure(figsize = (20, 20))
  edge_set11, edge_set12, edge_set13, edge_set21, edge_set22, edge_set23 = [], [], [], [], [], []
  for u, v in G.edges:
    if G[u][v]['weight'] >= 0.15:
      edge_set13.append((u, v))
    elif G[u][v]['weight'] >= 0.10:
      edge_set12.append((u, v))
    elif G[u][v]['weight'] >= 0.05:
      edge_set11.append((u, v))
    elif G[u][v]['weight'] <= -0.15:
      edge_set23.append((u, v))
    elif G[u][v]['weight'] <= -0.10:
      edge_set22.append((u, v))
    else:
      edge_set21.append((u, v))

  nx.draw(G, pos, node_size = 4000, node_color = '#495057', edge_color = '#a0a0a0', width = 0) #, arrowstyle = ArrowStyle('simple', head_length = 4, head_width = 6, tail_width = 4))
  nx.draw(G.edge_subgraph(edge_set11), pos, node_size = 4000, node_color = '#495057', edge_color = '#e3020b', alpha = 0.3, arrowstyle = ArrowStyle('simple', head_length = 3, head_width = 6, tail_width = 3)) #, connectionstyle = 'arc3,rad=0.2')
  nx.draw(G.edge_subgraph(edge_set12), pos, node_size = 4000, node_color = '#495057', edge_color = '#e3020b', alpha = 0.6, arrowstyle = ArrowStyle('simple', head_length = 5, head_width = 9, tail_width = 5)) #, connectionstyle = 'arc3,rad=0.2')
  nx.draw(G.edge_subgraph(edge_set13), pos, node_size = 4000, node_color = '#495057', edge_color = '#e3020b', alpha = 0.9, arrowstyle = ArrowStyle('simple', head_length = 7, head_width = 12, tail_width = 7)) #, connectionstyle = 'arc3,rad=0.2')
  nx.draw(G.edge_subgraph(edge_set21), pos, node_size = 4000, node_color = '#495057', edge_color = '#2d4395', alpha = 0.3, arrowstyle = ArrowStyle('simple', head_length = 3, head_width = 6, tail_width = 3)) #, connectionstyle = 'arc3,rad=0.2')
  nx.draw(G.edge_subgraph(edge_set22), pos, node_size = 4000, node_color = '#495057', edge_color = '#2d4395', alpha = 0.6, arrowstyle = ArrowStyle('simple', head_length = 5, head_width = 9, tail_width = 5)) #, connectionstyle = 'arc3,rad=0.2')
  nx.draw(G.edge_subgraph(edge_set23), pos, node_size = 4000, node_color = '#495057', edge_color = '#2d4395', alpha = 0.9, arrowstyle = ArrowStyle('simple', head_length = 7, head_width = 12, tail_width = 7)) #, connectionstyle = 'arc3,rad=0.2')
  plt.savefig(graph_save_dir, dpi = 300)
  plt.show()
