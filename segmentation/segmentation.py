import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.cluster import KMeans, AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram
import torch 
import warnings

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

NUM_JOINTS = 9
JOINT_SIZE = 3
INPUT_LENGTH = 10

def kmeans_clustering(df, num_of_clusters):
  df = df.astype(np.float64) 
  print(df.head())
  print('num_of_clusters : %d'%num_of_clusters)
  
  kmeans = KMeans(n_clusters = num_of_clusters, 
                  random_state = 0, 
                  init = 'k-means++', 
                  n_init = 'auto').fit(df) 
  return kmeans.labels_

def get_frame_level_clustering(df, num_of_clusters, total_frames = 36000, erase_time = 900, stride = 1):
  frame_level_clustering_df = pd.DataFrame()
  clustering_list = [[] for i in range(34200)]
  for i in tqdm(range(len(df))):
    for j in range(stride*i, stride*i + INPUT_LENGTH):
      clustering_list[j].append(df.iloc[i]['cluster'])
  new_clustering_list = [[] for i in range(num_of_clusters)]
  count_list = [[] for i in range(num_of_clusters)]
  for i in range(total_frames - 2 * erase_time):
    d = dict()
    for cluster in clustering_list[i]:
      if cluster not in d:
        d[cluster] = 1
      else:
        d[cluster] += 1
    d = sorted(d.items(), key = lambda x : -x[1])
    for j in range(num_of_clusters):
      if j + 1 > len(d):
        new_clustering_list[j].append(-1)
        count_list[j].append(-1)
      else:
        new_clustering_list[j].append(d[j][0])
        count_list[j].append(d[j][1])
  for i in range(num_of_clusters):
    frame_level_clustering_df['cluster' + str(i+1)] = new_clustering_list[i]
    frame_level_clustering_df['count' + str(i+1)] = count_list[i]
  return frame_level_clustering_df

def get_segmentation_df(df):
  st_list, ed_list, cluster_list = [], [], []
  st, cur = 0, df.iloc[0]['cluster1']
  for i in tqdm(range(1, len(df))):
    if df.iloc[i]['cluster1'] != cur:
      st_list.append(st)
      ed_list.append(i-1)
      cluster_list.append(cur)
      st = i
      cur = df.iloc[i]['cluster1']
  st_list.append(st)
  ed_list.append(len(df) - 1)
  cluster_list.append(cur)
  segmentation_df = pd.DataFrame()
  segmentation_df['start_frame'] = st_list
  segmentation_df['end_frame'] = ed_list
  segmentation_df['cluster'] = cluster_list
  return segmentation_df

def plot_dendrogram(model, name, flag):
    counts = np.zeros(model.children_.shape[0])
    n_samples = len(model.labels_)
    for i, merge in enumerate(model.children_):
        current_count = 0
        for child_idx in merge:
            if child_idx < n_samples:
                current_count += 1
            else:
                current_count += counts[child_idx - n_samples]
        counts[i] = current_count

    linkage_matrix = np.column_stack(
        [model.children_, model.distances_, counts]
    ).astype(float)

    plt.figure(figsize = (100, 20))
    link_colors = ['black'] * 200
    with plt.rc_context({'lines.linewidth': 5.0}):
      R = dendrogram(linkage_matrix, link_color_func = lambda k : link_colors[k])
    plt.tick_params(axis = 'x', labelcolor = 'w')
    if flag:
      plt.savefig(name, dpi = 300)
    plt.show()
    return R['leaves']

def get_mean_points_df(embedding, embedding_dim, clustering_df, SEGMENT_PER_MOUSE, num_clusters, num_of_weeks, mean_points_save_dir):
    mean_points = np.zeros((num_clusters, embedding_dim))
    frequency = np.zeros((num_of_weeks, num_clusters))
    for i in tqdm(range(len(clustering_df))):
        cluster = int(clustering_df.iloc[i]['cluster'])
        mean_points[cluster] += embedding.iloc[i].values
        frequency[(i//(2*SEGMENT_PER_MOUSE))%num_of_weeks, cluster] += 1
    cluster_names, new_mean_points = [], []
    for i in range(num_clusters):
      flag = 0
      for j in range(num_of_weeks):
        if frequency[j, i] == 0:
          flag = 1
          break
      if flag:
        continue
      cluster_names.append(i)
      new_mean_points.append(mean_points[i] / np.sum(frequency[:, i]))
    new_mean_points = np.array(new_mean_points)
    mean_points_df = pd.DataFrame(new_mean_points)
    mean_points_df['cluster'] = cluster_names
    mean_points_df.to_csv(mean_points_save_dir)
    return mean_points_df

def find_hierarchy(mean_points_df, embedding_dim, num_clusters, hierarchy_save_dir, flag = 1):
  cluster_names = mean_points_df.loc[:, ['cluster']].values
  mean_points = mean_points_df.loc[:, [i for i in range(embedding_dim)]]

  agglomerative_clustering = AgglomerativeClustering(distance_threshold = 0, n_clusters = None, linkage = 'complete').fit(mean_points)
  leaves = plot_dendrogram(agglomerative_clustering, hierarchy_save_dir, flag)

  hierarchy = np.zeros((num_clusters, ))
  for i in range(num_clusters):
    hierarchy[i] = np.inf
  for i in range(len(leaves)):
    hierarchy[cluster_names[leaves[i]]] = i
  return hierarchy

def segmentation(embedding_dir, 
                 clustering_df_save_dir,
                 frame_level_clustering_df_save_dir_without_extension, 
                 segmentation_df_save_dir_without_extension, 
                 mean_points_save_dir, 
                 hierarchy_save_dir,
                 total_frames = 36000, 
                 erase_time = 900, 
                 stride = 1, 
                 num_of_clusters = 50, 
                 num_of_weeks = 5,
                 num_of_mice = 12):
  
  print('Get the embedding') 
  embedding = pd.read_csv(embedding_dir)
  embedding = embedding.loc[:, [str(i) for i in range(128)]]
  SEGMENT_PER_MOUSE = len(embedding) // (2 * num_of_weeks * num_of_mice) 
  print(embedding.head())
  print() 
  print('Do K-means clustering in the embedding') 
  labels = kmeans_clustering(embedding, num_of_clusters)
  clustering_df = pd.DataFrame()
  clustering_df['cluster'] = labels
  clustering_df.to_csv(clustering_df_save_dir)
  print(clustering_df.head())
  print() 
  print('Get hierarcy of clusters') 
  mean_points_df = get_mean_points_df(embedding, 128, clustering_df, SEGMENT_PER_MOUSE, num_of_clusters, num_of_weeks, mean_points_save_dir)
  mean_points_df.columns = [i for i in range(128)] + ['cluster']
  hierarchy = find_hierarchy(mean_points_df, 128, num_of_clusters, hierarchy_save_dir)
  print('hierarchy order') 
  cluster_list = sorted([i for i in range(num_of_clusters) if hierarchy[i] != np.inf], key = lambda x : hierarchy[x])
  for cluster in cluster_list: 
    print(cluster, end = ' ') 
  print() 
                   
  print('Get frame_level_clustering_df') 
  warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)
  base = 0
  for mouse in range(1, num_of_mice + 1):
    for week in range(num_of_weeks):
      frame_level_clustering_df = get_frame_level_clustering(clustering_df.iloc[base + SEGMENT_PER_MOUSE * 2 * week:base + SEGMENT_PER_MOUSE * (2 * week + 1)], 100)
      frame_level_clustering_df.to_csv(frame_level_clustering_df_save_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv')
      print(frame_level_clustering_df.head())
    for week in range(num_of_weeks):
      frame_level_clustering_df = get_frame_level_clustering(clustering_df.iloc[base + SEGMENT_PER_MOUSE * (2 * week + 1):base + SEGMENT_PER_MOUSE * (2 * week + 2)], 100)
      frame_level_clustering_df.to_csv(frame_level_clustering_df_save_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv') 
      print(frame_level_clustering_df.head())
    base += 2 * num_of_weeks * SEGMENT_PER_MOUSE
  print()
  print('Get segmentation_df') 
  for mouse in range(1, num_of_mice + 1):
    for week in range(num_of_weeks):
      frame_level_clustering_df = pd.read_csv(frame_level_clustering_df_save_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv')
      segmentation_df = get_segmentation_df(frame_level_clustering_df)
      segmentation_df.to_csv(segmentation_df_save_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv')
      print(segmentation_df.head())
    for week in range(num_of_weeks):
      frame_level_clustering_df = pd.read_csv(frame_level_clustering_df_save_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv')
      segmentation_df = get_segmentation_df(frame_level_clustering_df)
      segmentation_df.to_csv(segmentation_df_save_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv')
      print(segmentation_df.head())
