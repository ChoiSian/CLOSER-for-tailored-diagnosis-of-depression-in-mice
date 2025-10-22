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

def extract_features_of_each_cluster(
    mean_points_df_dir,
    embedding_dim, 
    pose_data_dir, 
    ctrl_pose_data_dir, 
    total_frames,
    erase_time,
    frame_level_clustering_df_dir_without_extension, 
    feature_df_save_dir, 
    num_of_weeks, 
    num_of_mice, 
    num_of_clusters
):
  print('Get the hierarchy') 
  mean_points_df = pd.read_csv(mean_points_df_dir).loc[:, [str(i) for i in range(embedding_dim)] + ['cluster']]
  mean_points_df.columns = [i for i in range(embedding_dim)] + ['cluster']
  hierarchy = find_hierarchy(mean_points_df, embedding_dim, num_of_clusters, "", flag = 0)

  print('Get the pose data') 
  pose_data = read_data(pose_data_dir, total_frames, erase_time)
  pose_X = process_posed_data_only(pose_data)
  
  ctrl_pose_data = read_data(ctrl_pose_data_dir, total_frames, erase_time) 
  ctrl_pose_X = process_posed_data_only(ctrl_pose_data) 
  
  print('Get the features') 
  cluster_frequency_df = np.zeros((num_of_clusters, ))
  speed_df = np.zeros((num_of_clusters, ))
  center_distance_df = np.zeros((num_of_clusters, ))
  z_coordinate_df = np.zeros((num_of_clusters, ))

  base = 0; segment_per_mouse = len(pose_X) // (num_of_weeks * num_of_mice) 
  for week in range(num_of_weeks):
    for mouse in tqdm(range(1, num_of_mice + 1)):
      lx, ly, lz = pose_X[0, 0, 3*3], pose_X[0, 0, 3*3 + 1], pose_X[0, 0, 3*3 + 2]

      frame_level_clustering_df = pd.read_csv(frame_level_clustering_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv')

      for i in range(1, len(frame_level_clustering_df)):
        cluster = int(frame_level_clustering_df.iloc[i]['cluster1'])
        if i >= segment_per_mouse or cluster == -1: 
          break 
          
        cluster_frequency_df[cluster] += 1

        cx, cy, cz = pose_X[base + i, 0, 3*3], pose_X[base + i, 0, 3*3 + 1], pose_X[base + i, 0, 3*3 + 2]
        speed = ((cx - lx)**2 + (cy - ly)**2 + (cz - lz)**2)**(1/2) * 30
        speed_df[cluster] += speed

        center_distance = (cx**2 + cy**2)**(1/2)
        center_distance_df[cluster] += center_distance

        z_coordinate_df[cluster] += cz

        lx, ly, lz = cx, cy, cz

      base += segment_per_mouse

  base = 0; segment_per_mouse = len(ctrl_pose_X) // (num_of_weeks * num_of_mice) 
  for week in range(num_of_weeks):
    for mouse in tqdm(range(1, num_of_mice + 1)):
      lx, ly, lz = ctrl_pose_X[0, 0, 3*3], ctrl_pose_X[0, 0, 3*3 + 1], ctrl_pose_X[0, 0, 3*3 + 2]

      frame_level_clustering_df = pd.read_csv(frame_level_clustering_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv')

      for i in range(1, len(frame_level_clustering_df)):
        cluster = int(frame_level_clustering_df.iloc[i]['cluster1'])
        if i >= segment_per_mouse or cluster == -1: 
          break 
          
        cluster_frequency_df[cluster] += 1

        cx, cy, cz = ctrl_pose_X[base + i, 0, 3*3], ctrl_pose_X[base + i, 0, 3*3 + 1], ctrl_pose_X[base + i, 0, 3*3 + 2]
        speed = ((cx - lx)**2 + (cy - ly)**2 + (cz - lz)**2)**(1/2) * 30
        speed_df[cluster] += speed

        center_distance = (cx**2 + cy**2)**(1/2)
        center_distance_df[cluster] += center_distance

        z_coordinate_df[cluster] += cz

        lx, ly, lz = cx, cy, cz

      base += segment_per_mouse

  cluster_list = [i for i in range(num_of_clusters) if hierarchy[i] != np.inf]
  cluster_list = sorted(cluster_list, key = lambda x : hierarchy[x])

  _speed_df, _center_distance_df, _z_coordinate_df = [], [], []
  for cluster in cluster_list:
    _speed_df.append(speed_df[cluster] / cluster_frequency_df[cluster])
    _center_distance_df.append(center_distance_df[cluster] / cluster_frequency_df[cluster])
    _z_coordinate_df.append(z_coordinate_df[cluster] / cluster_frequency_df[cluster])

  feature_df = pd.DataFrame()
  feature_df['cluster'] = cluster_list
  feature_df['speed'] = (np.array(_speed_df) - np.min(np.array(_speed_df))) / (np.max(np.array(_speed_df)) - np.min(np.array(_speed_df)))
  feature_df['center_distance'] = (np.array(_center_distance_df) - np.min(np.array(_center_distance_df))) / (np.max(np.array(_center_distance_df)) - np.min(np.array(_center_distance_df)))
  feature_df['z_coordinate'] = (np.array(_z_coordinate_df) - np.min(np.array(_z_coordinate_df))) / (np.max(np.array(_z_coordinate_df)) - np.min(np.array(_z_coordinate_df)))
  feature_df.to_csv(feature_df_save_dir)

  plt.figure(figsize = (2, 20))
  sns.heatmap(feature_df.loc[:, ['speed', 'center_distance', 'z_coordinate']], cmap = sns.color_palette("rocket_r", as_cmap=True))
  plt.xticks(list(range(3)), ['speed', 'center_distance', 'z_coordinate'], rotation = 90)
  plt.yticks(list(range(len(cluster_list))), cluster_list) 
  plt.show()

def find_distribution_of_state_duration(
    num_of_weeks, 
    num_of_mice, 
    segmentation_df_dir_without_extension, 
    state_duration_save_dir
):
    state_duration = []
    for week in range(num_of_weeks):
        for mouse in tqdm(range(1, num_of_mice + 1)):
          segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
          for i in range(len(segmentation_df)):
            if int(segmentation_df.iloc[i]['cluster'] == -1):
              break
            duration = int(segmentation_df.iloc[i]['end_frame'] - segmentation_df.iloc[i]['start_frame'] + 1)
            state_duration.append(duration)
    for week in range(num_of_weeks):
        for mouse in tqdm(range(1, num_of_mice + 1)):
          segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
          for i in range(len(segmentation_df)):
            if int(segmentation_df.iloc[i]['cluster'] == -1):
              break
            duration = int(segmentation_df.iloc[i]['end_frame'] - segmentation_df.iloc[i]['start_frame'] + 1)
            state_duration.append(duration)
    
    tmp_duration_df = pd.DataFrame()
    tmp_duration_df['duration'] = state_duration
    tmp_duration_df.to_csv(state_duration_save_dir + 'before_processing.csv')
    
    duration_mean = np.mean(state_duration)
    duration_std = np.std(state_duration)
    print('duration_mean : %.3f, duration_std : %.3f'%(duration_mean, duration_std))
    
    state_duration_df = pd.DataFrame()
    count_list = [0] * 10000
    for duration in state_duration:
        count_list[duration//2] += 1
        idx = 9999
    while count_list[idx] == 0:
        idx -= 1
    state_duration_df['Interval'] = [str(2*i) + '~' + str(2*i+2) for i in range(idx+1)]
    state_duration_df['Count'] = count_list[:idx+1]
    state_duration_df.to_csv(state_duration_save_dir)
    print(state_duration_df.head())
    
    colors = ['#B4031D']
    sns.set_palette(sns.color_palette(colors))
    sns.displot(state_duration, binwidth = 5, kde = True, legend = False)
    plt.xlim(0, 60)
    plt.show()
