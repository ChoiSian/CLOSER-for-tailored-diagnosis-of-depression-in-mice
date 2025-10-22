import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
from model.read_data import *

def inspect_walking_clusters_by_height(segmentation_df_dir_without_extension, pose_X, walking_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = False):
  walking_dict = {cluster : step for step, cluster in enumerate(walking_clusters)}
  distance = np.zeros((len(walking_clusters) + 1, num_of_fractions))
  frequency = np.zeros((len(walking_clusters) + 1 , num_of_fractions))
  base = 0; segment_per_mouse = len(pose_X) // (num_of_weeks * num_of_mice)
  for week in range(num_of_weeks):
    for mouse in tqdm(range(1, num_of_mice + 1)):
      if ctrl:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      else:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      for i in range(len(segmentation_df)):
        start_frame = int(segmentation_df.iloc[i]['start_frame'])
        end_frame = int(segmentation_df.iloc[i]['end_frame'])
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if end_frame - start_frame + 1 < num_of_fractions:
          continue
        length_for_fraction = (end_frame - start_frame + 1) // num_of_fractions
        d = 0
        for j in range(num_of_fractions):
          for k in range(length_for_fraction):
            if start_frame + j * length_for_fraction + k == 0 or start_frame + j * length_for_fraction + k >= segment_per_mouse:
              continue
            d += ((pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*3] - pose_X[base + start_frame + j * length_for_fraction + k - 1, 0, 3*3])**2
                              + (pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*3 + 1] - pose_X[base + start_frame + j * length_for_fraction + k - 1, 0, 3*3 + 1])**2)**(1/2)
          if cluster in walking_dict:
            distance[walking_dict[cluster], j] += d
            frequency[walking_dict[cluster], j] += 1
          distance[len(walking_clusters), j] += d
          frequency[len(walking_clusters), j] += 1
      base += segment_per_mouse
  return distance, frequency

def inspect_rearing_clusters_by_height(segmentation_df_dir_without_extension, pose_X, rearing_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = False):
  rearing_dict = {cluster : step for step, cluster in enumerate(rearing_clusters)}
  height = np.zeros((len(rearing_clusters) + 1, num_of_fractions))
  frequency = np.zeros((len(rearing_clusters) + 1, num_of_fractions))
  base = 0; segment_per_mouse = len(pose_X) // (num_of_weeks * num_of_mice)
  for week in range(num_of_weeks):
    for mouse in tqdm(range(1, num_of_mice + 1)):
      if ctrl:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      else:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      for i in range(len(segmentation_df)):
        start_frame = int(segmentation_df.iloc[i]['start_frame'])
        end_frame = int(segmentation_df.iloc[i]['end_frame'])
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if end_frame - start_frame + 1 < num_of_fractions:
          continue
        length_for_fraction = (end_frame - start_frame + 1) // num_of_fractions
        for j in range(num_of_fractions):
          avg_height = 0
          for k in range(length_for_fraction):
            if start_frame + j * length_for_fraction + k >= segment_per_mouse:
              continue
            avg_height += pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*0 + 2]
          avg_height /= length_for_fraction
          if cluster in rearing_dict:
            height[rearing_dict[cluster], j] += avg_height
            frequency[rearing_dict[cluster], j] += 1
          height[len(rearing_clusters), j] += avg_height
          frequency[len(rearing_clusters), j] += 1
      base += segment_per_mouse
  return height, frequency

def inspect_falling_clusters_by_height(segmentation_df_dir_without_extension, pose_X, falling_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = False):
  falling_dict = {cluster : step for step, cluster in enumerate(falling_clusters)}
  height = np.zeros((len(falling_clusters) + 1, num_of_fractions))
  frequency = np.zeros((len(falling_clusters) + 1, num_of_fractions))
  base = 0; segment_per_mouse = len(pose_X) // (num_of_weeks * num_of_mice)
  for week in range(num_of_weeks):
    for mouse in tqdm(range(1, num_of_mice + 1)):
      if ctrl:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      else:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      for i in range(len(segmentation_df)):
        start_frame = int(segmentation_df.iloc[i]['start_frame'])
        end_frame = int(segmentation_df.iloc[i]['end_frame'])
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if end_frame - start_frame + 1 < num_of_fractions:
          continue
        length_for_fraction = (end_frame - start_frame + 1) // num_of_fractions
        for j in range(num_of_fractions):
          avg_height = 0
          for k in range(length_for_fraction):
            if start_frame + j * length_for_fraction + k >= segment_per_mouse:
              continue
            avg_height += pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*0 + 2]
          avg_height /= length_for_fraction
          if cluster in falling_dict:
            height[falling_dict[cluster], j] += avg_height
            frequency[falling_dict[cluster], j] += 1
          height[len(falling_clusters), j] += avg_height
          frequency[len(falling_clusters), j] += 1
      base += segment_per_mouse
  return height, frequency

def inspect_turning_clusters_by_angle(segmentation_df_dir_without_extension, pose_X, turning_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = False):
  turning_dict = {cluster : step for step, cluster in enumerate(turning_clusters)}
  angle = np.zeros((len(turning_clusters) + 1, num_of_fractions))
  frequency = np.zeros((len(turning_clusters) + 1, num_of_fractions))
  base = 0; segment_per_mouse = len(pose_X) // (num_of_weeks * num_of_mice)
  for week in range(num_of_weeks):
    for mouse in tqdm(range(1, num_of_mice + 1)):
      if ctrl:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      else:
        segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      for i in range(len(segmentation_df)):
        start_frame = int(segmentation_df.iloc[i]['start_frame'])
        end_frame = int(segmentation_df.iloc[i]['end_frame'])
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if end_frame - start_frame + 1 < num_of_fractions:
          continue
        length_for_fraction = (end_frame - start_frame + 1) // num_of_fractions
        for j in range(num_of_fractions):
          avg_angle = 0
          for k in range(length_for_fraction):
            if start_frame + j * length_for_fraction + k >= segment_per_mouse:
              break
            v1 = np.array([pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*3] - pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*2],
                           pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*3+ 1] - pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*2 + 1]])
            v2 = np.array([pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*1] - pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*3],
                           pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*1+ 1] - pose_X[base + start_frame + j * length_for_fraction + k, 0, 3*3 + 1]])
            avg_angle += np.arctan2(v2[1] - v1[1], v2[0] - v1[0]) 
          avg_angle /= length_for_fraction
          if cluster in turning_dict:
            angle[turning_dict[cluster], j] += avg_angle 
            frequency[turning_dict[cluster], j] += 1
          angle[len(turning_clusters), j] += avg_angle
          frequency[len(turning_clusters), j] += 1
      base += segment_per_mouse
  return angle, frequency

def inspection_of_some_clusters(
    segmentation_df_dir_without_extension, 
    pose_data_dir, 
    ctrl_pose_data_dir, 
    total_frames, 
    erase_time, 
    walking_df_save_dir, 
    rearing_df_save_dir, 
    falling_df_save_dir, 
    turning_df_save_dir, 
    comparison_matrix_save_dir, 
    walking_clusters, 
    rearing_clusters, 
    falling_clusters, 
    turning_clusters, 
    num_of_fractions, 
    num_of_weeks, 
    num_of_mice):
  print('Get the pose data')
  pose_data = read_data(pose_data_dir, total_frames, erase_time)
  pose_X = process_posed_data_only(pose_data)

  ctrl_pose_data = read_data(ctrl_pose_data_dir, total_frames, erase_time)
  ctrl_pose_X = process_posed_data_only(ctrl_pose_data)

  print('Inspect walking clusters')
  distance_change_of_walking_clusters, frequency = inspect_walking_clusters_by_height(segmentation_df_dir_without_extension, pose_X, walking_clusters, num_of_fractions, num_of_weeks, num_of_mice)
  ctrl_distance_change_of_walking_clusters, ctrl_frequency = inspect_walking_clusters_by_height(segmentation_df_dir_without_extension, pose_X, walking_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = True)
  for i in range(len(distance_change_of_walking_clusters)):
    for j in range(num_of_fractions):
      distance_change_of_walking_clusters[i, j] = (distance_change_of_walking_clusters[i, j] + ctrl_distance_change_of_walking_clusters[i, j]) / (frequency[i, j] + ctrl_frequency[i, j])
  walking_df = pd.DataFrame()
  walking_df['Frames'] = [str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)]
  for step, cluster in enumerate(walking_clusters):
    walking_df['Distance Change of Cluster ' + str(cluster)] = distance_change_of_walking_clusters[step]
  walking_df['Average'] = distance_change_of_walking_clusters[len(walking_clusters)]
  walking_df.to_csv(walking_df_save_dir)
  colors = ["#"+''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(len(walking_clusters) + 1)]
  plt.figure(figsize = (10, 3))
  for i in range(len(walking_clusters)):
    plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], distance_change_of_walking_clusters[i], label = 'Cluster ' + str(walking_clusters[i]), color = colors[i])
  plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], distance_change_of_walking_clusters[len(rearing_clusters)], label = 'Average', color = colors[len(rearing_clusters)])
  plt.legend()
  plt.show()

  print('Inspect rearing clusters')
  height_change_of_rearing_clusters, frequency = inspect_rearing_clusters_by_height(segmentation_df_dir_without_extension, pose_X, rearing_clusters, num_of_fractions, num_of_weeks, num_of_mice)
  ctrl_height_change_of_rearing_clusters, ctrl_frequency = inspect_rearing_clusters_by_height(segmentation_df_dir_without_extension, ctrl_pose_X, rearing_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = True)
  for i in range(len(height_change_of_rearing_clusters)):
    for j in range(num_of_fractions):
      height_change_of_rearing_clusters[i, j] = (height_change_of_rearing_clusters[i, j] + ctrl_height_change_of_rearing_clusters[i, j]) / (frequency[i, j] + ctrl_frequency[i, j])
  rearing_df = pd.DataFrame()
  rearing_df['Frames'] = [str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)]
  for step, cluster in enumerate(rearing_clusters):
    rearing_df['Height Change of Cluster ' + str(cluster)] = height_change_of_rearing_clusters[step]
  rearing_df['Average'] = height_change_of_rearing_clusters[len(rearing_clusters)]
  rearing_df.to_csv(rearing_df_save_dir)
  colors = ["#"+''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(len(rearing_clusters) + 1)]
  plt.figure(figsize = (10, 3))
  for i in range(len(rearing_clusters)):
    plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], height_change_of_rearing_clusters[i], label = 'Cluster ' + str(rearing_clusters[i]), color = colors[i])
  plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], height_change_of_rearing_clusters[len(rearing_clusters)], label = 'Average', color = colors[len(rearing_clusters)])
  plt.legend()
  plt.show()

  print('Inspect falling clusters')
  height_change_of_falling_clusters, frequency = inspect_falling_clusters_by_height(segmentation_df_dir_without_extension, pose_X, falling_clusters, num_of_fractions, num_of_weeks, num_of_mice)
  ctrl_height_change_of_falling_clusters, frequency_ctrl = inspect_falling_clusters_by_height(segmentation_df_dir_without_extension, ctrl_pose_X, falling_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = True)
  for i in range(len(height_change_of_falling_clusters)):
    for j in range(num_of_fractions):
      height_change_of_falling_clusters[i, j] = (height_change_of_falling_clusters[i, j] + ctrl_height_change_of_falling_clusters[i, j]) / (frequency[i, j] + ctrl_frequency[i, j])
  falling_df = pd.DataFrame()
  falling_df['Frames'] = [str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)]
  for step, cluster in enumerate(falling_clusters):
    falling_df['Height Change of Cluster ' + str(cluster)] = height_change_of_falling_clusters[step]
  falling_df['Average'] = height_change_of_falling_clusters[len(falling_clusters)]
  falling_df.to_csv(falling_df_save_dir)
  colors = ["#"+''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(len(falling_clusters) + 1)]
  plt.figure(figsize = (10, 3))
  for i in range(len(falling_clusters)):
    plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], height_change_of_falling_clusters[i], label = 'Cluster ' + str(falling_clusters[i]), color = colors[i])
  plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], height_change_of_falling_clusters[len(falling_clusters)], label = 'Average', color = colors[len(falling_clusters)])
  plt.legend()
  plt.show()

  print('Inspect turning clusters')
  angle_change_of_turning_clusters, frequency = inspect_turning_clusters_by_angle(segmentation_df_dir_without_extension, pose_X, turning_clusters, num_of_fractions, num_of_weeks, num_of_mice)
  ctrl_angle_change_of_turning_clusters, ctrl_frequency = inspect_turning_clusters_by_angle(segmentation_df_dir_without_extension, ctrl_pose_X, turning_clusters, num_of_fractions, num_of_weeks, num_of_mice, ctrl = True)
  for i in range(len(angle_change_of_turning_clusters)):
    for j in range(num_of_fractions):
      angle_change_of_turning_clusters[i, j] = (angle_change_of_turning_clusters[i, j] + ctrl_angle_change_of_turning_clusters[i, j]) / (frequency[i, j] + ctrl_frequency[i, j])
  turning_df = pd.DataFrame()
  turning_df['Frames'] = [str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)]
  for step, cluster in enumerate(turning_clusters):
    turning_df['Angle Change(Radian) of Cluster ' + str(cluster)] = angle_change_of_turning_clusters[step]
  turning_df['Average'] = angle_change_of_turning_clusters[len(turning_clusters)]
  turning_df.to_csv(turning_df_save_dir)
  colors = ["#"+''.join([random.choice('0123456789ABCDEF') for j in range(6)]) for i in range(len(turning_clusters) + 1)]
  plt.figure(figsize = (10, 3))
  for i in range(len(turning_clusters)):
    plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], angle_change_of_turning_clusters[i], label = 'Cluster ' + str(turning_clusters[i]), color = colors[i])
  plt.plot([str((100 // num_of_fractions) * i) + '%' for i in range(num_of_fractions)], angle_change_of_turning_clusters[len(turning_clusters)], label = 'Average', color = colors[len(turning_clusters)])
  plt.legend()
  plt.show()
