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

def make_histogram_for_changes_of_clusters(segmentation_df_dir_without_extension, num_of_mice, target_week, target_cluster, num_of_bins, isctrl = False, total_frames = 36000, erase_time = 900):
  size_of_bin = (total_frames - erase_time * 2)//num_of_bins
  histogram = [0] * num_of_mice * num_of_bins
  count_list_0wk = []
  for mouse in range(1, num_of_mice + 1):
    segmentation_df_0wk = pd.read_csv(segmentation_df_dir_without_extension + '_0' + ('wk_ctrl_mouse_' if isctrl else 'wk_mouse_') + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
    count_list = [0] * num_of_bins
    for i in range(len(segmentation_df_0wk)):
      cluster = segmentation_df_0wk.iloc[i]['cluster']
      start_frame = segmentation_df_0wk.iloc[i]['start_frame']
      if cluster not in target_cluster:
        continue
      count_list[start_frame//size_of_bin] += 1
    count_list_0wk.append(count_list)
  for mouse in range(1, num_of_mice + 1):
    segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(target_week) + ('wk_ctrl_mouse_' if isctrl else 'wk_mouse_') + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
    count_list = [0] * len(segmentation_df)
    for i in range(len(segmentation_df)):
      cluster = segmentation_df.iloc[i]['cluster']
      start_frame = segmentation_df.iloc[i]['start_frame']
      if cluster not in target_cluster:
        continue
      count_list[start_frame//size_of_bin] += 1
    for i in range(num_of_bins):
      tmp = count_list_0wk[mouse-1][i]
      if tmp == 0:
        tmp = np.mean([count_list_0wk[mouse-1][i] for i in range(num_of_bins)])
      if tmp == 0:
        tmp = np.mean([count_list_0wk[j][i] for i in range(num_of_bins) for j in range(num_of_mice)])
      histogram[(mouse - 1) * num_of_bins + i] = count_list[i] / tmp
  return histogram

def draw_histogram(
    segmentation_df_dir_without_extension, 
    num_of_mice, 
    target_week, 
    target_clusters, 
    num_of_bins, 
    CTRL_save_dir, 
    CUMS_save_dir, 
    p_value_save_dir):
  CTRL_list = np.zeros((len(target_clusters), num_of_bins * num_of_mice))
  CUMS_list = np.zeros((len(target_clusters), num_of_bins * num_of_mice))
  p_value_list = np.zeros((len(target_clusters), num_of_bins))

  for step, target_cluster in enumerate(tqdm(target_clusters)):
    histogram_CTRL = make_histogram_for_changes_of_clusters(segmentation_df_dir_without_extension = segmentation_df_dir_without_extension, num_of_mice = num_of_mice, target_week = target_week, target_cluster = target_cluster, num_of_bins = num_of_bins, isctrl = True)
    histogram_CUMS = make_histogram_for_changes_of_clusters(segmentation_df_dir_without_extension = segmentation_df_dir_without_extension, num_of_mice = num_of_mice, target_week = target_week, target_cluster = target_cluster, num_of_bins = num_of_bins)

    CTRL_list[step] = histogram_CTRL
    CUMS_list[step] = histogram_CUMS
    _p_value_list = []
    for i in range(num_of_bins):
      _CTRL_list = histogram_CTRL[i*num_of_mice:(i+1)*num_of_mice]
      _CUMS_list = histogram_CUMS[i*num_of_mice:(i+1)*num_of_mice]
      _, p_value = stats.ttest_ind(_CTRL_list, _CUMS_list)
      _p_value_list.append(p_value)
    p_value_list[step] = np.array(_p_value_list)

  CTRL_list = pd.DataFrame(CTRL_list)
  CUMS_list = pd.DataFrame(CUMS_list)
  p_value_list = pd.DataFrame(p_value_list)
  CTRL_list.index = [str(target_cluster) for target_cluster in target_clusters]
  CUMS_list.index = [str(target_cluster) for target_cluster in target_clusters]
  p_value_list.index = [str(target_cluster) for target_cluster in target_clusters]
  CTRL_list.columns = ['Fraction ' + str(j) + ' Mouse ' + str(i) for j in range(1, num_of_bins + 1) for i in range(1, num_of_mice + 1)]
  CUMS_list.columns = ['Fraction ' + str(j) + ' Mouse ' + str(i) for j in range(1, num_of_bins + 1) for i in range(1, num_of_mice + 1)]
  p_value_list.columns = ['Fraction ' + str(i) for i in range(1, num_of_bins + 1)]

  CTRL_list.to_csv(CTRL_save_dir)
  CUMS_list.to_csv(CUMS_save_dir)
  p_value_list.to_csv(p_value_save_dir)
  print(CTRL_list.head())
  print(CUMS_list.head())
  print(p_value_list.head())

def show_normalized_table_by_frequency_with_normalization(
      segmentation_df_dir_without_extension, 
      normalized_table_save_dir, 
      averaged_normalized_table_save_dir, 
      ctrl_normalized_table_save_dir, 
      ctrl_averaged_normalized_table_save_dir, 
      p_values_df_save_dir, 
      to_exclude, 
      num_of_clusters,
      week, 
      num_of_mice
):
    cluster_frequency_CUMS_0wk = np.zeros((num_of_mice, num_of_clusters))
    cluster_frequency_CTRL_0wk = np.zeros((num_of_mice, num_of_clusters))
    cluster_frequency_CUMS = np.zeros((num_of_mice, num_of_clusters))
    cluster_frequency_CTRL = np.zeros((num_of_mice, num_of_clusters))

    for mouse in tqdm(range(1, num_of_mice + 1)):
      segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_0wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      total_segments_for_mouse = len(segmentation_df)
      mouse_cluster_frequencies = np.zeros(num_of_clusters)
      for i in range(len(segmentation_df)):
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if cluster == -1:
            break
        if cluster in to_exclude:
            continue
        cluster_frequency_CUMS_0wk[mouse - 1, cluster] += 1
      for cluster in range(num_of_clusters):
        cluster_frequency_CUMS_0wk[mouse - 1, cluster] /= len(segmentation_df)

    for mouse in tqdm(range(1, num_of_mice + 1)):
      segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_0wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      total_segments_for_mouse = len(segmentation_df)
      mouse_cluster_frequencies = np.zeros(num_of_clusters)
      for i in range(len(segmentation_df)):
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if cluster == -1:
            break
        if cluster in to_exclude:
            continue
        cluster_frequency_CTRL_0wk[mouse - 1, cluster] += 1
      for cluster in range(num_of_clusters):
        cluster_frequency_CTRL_0wk[mouse - 1, cluster] /= len(segmentation_df)

    for mouse in tqdm(range(1, num_of_mice + 1)):
      segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      for i in range(len(segmentation_df)):
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if cluster == -1:
          break
        if cluster in to_exclude:
          continue
        cluster_frequency_CUMS[mouse - 1, cluster] += 1
      for cluster in range(num_of_clusters):
        cluster_frequency_CUMS[mouse - 1, cluster] /= len(segmentation_df)

    for mouse in tqdm(range(1, num_of_mice + 1)):
      segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_ctrl_mouse_' + str(mouse) + '.csv').loc[:, ['start_frame', 'end_frame', 'cluster']]
      for i in range(len(segmentation_df)):
        cluster = int(segmentation_df.iloc[i]['cluster'])
        if cluster == -1:
          break
        if cluster in to_exclude:
          continue
        cluster_frequency_CTRL[mouse - 1, cluster] += 1
      for cluster in range(num_of_clusters):
        cluster_frequency_CTRL[mouse - 1, cluster] /= len(segmentation_df)

    cluster_list, normalized_frequency_list = [], []
    for mouse in range(num_of_mice):
      _normalized_table = []
      for cluster in range(num_of_clusters):
        if cluster in to_exclude:
          continue
        _normalized_table.append((cluster, cluster_frequency_CUMS[mouse, cluster]))
      _normalized_table = sorted(_normalized_table, key = lambda x : np.sum([cluster_frequency_CUMS[i, x[0]] / (cluster_frequency_CUMS_0wk[i, x[0]] if cluster_frequency_CUMS_0wk[i, x[0]] > 0 else np.mean(cluster_frequency_CUMS_0wk[:, x[0]])) for i in range(num_of_mice)]) / np.sum([cluster_frequency_CTRL[i, x[0]] / (cluster_frequency_CTRL_0wk[i, x[0]] if cluster_frequency_CTRL_0wk[i, x[0]] > 0 else np.mean(cluster_frequency_CTRL_0wk[:, x[0]])) for i in range(num_of_mice)]))
      temp_normalized_frequency_list = []
      flag = 0
      if len(cluster_list) == 0:
        flag = 1
      for cluster, normalized_frequency in _normalized_table:
        if flag:
          cluster_list.append(cluster)
        temp_normalized_frequency_list.append(normalized_frequency / (cluster_frequency_CUMS_0wk[mouse, cluster] if cluster_frequency_CUMS_0wk[mouse, cluster] > 0 else np.mean(cluster_frequency_CUMS_0wk[:, cluster])))
      normalized_frequency_list.append(temp_normalized_frequency_list)

    averaged_normalized_table = np.zeros((len(cluster_list), ))
    for step, cluster in enumerate(cluster_list):
      for mouse in range(num_of_mice):
        averaged_normalized_table[step] += normalized_frequency_list[mouse][step]
      averaged_normalized_table[step] = averaged_normalized_table[step] / num_of_mice

    normalized_frequency_list2 = []
    for mouse in range(num_of_mice):
      _normalized_table = []
      for cluster in range(num_of_clusters):
        if cluster not in cluster_list:
          continue
        _normalized_table.append((cluster, cluster_frequency_CTRL[mouse, cluster]))
      _normalized_table = sorted(_normalized_table, key = lambda x : np.sum([cluster_frequency_CUMS[i, x[0]] / (cluster_frequency_CUMS_0wk[i, x[0]] if cluster_frequency_CUMS_0wk[i, x[0]] > 0 else np.mean(cluster_frequency_CUMS_0wk[:, x[0]])) for i in range(num_of_mice)]) / np.sum([cluster_frequency_CTRL[i, x[0]] / (cluster_frequency_CTRL_0wk[i, x[0]] if cluster_frequency_CTRL_0wk[i, x[0]] > 0 else np.mean(cluster_frequency_CTRL_0wk[:, x[0]])) for i in range(num_of_mice)]))
      temp_normalized_frequency_list = []
      for cluster, normalized_frequency in _normalized_table:
        temp_normalized_frequency_list.append(normalized_frequency / (cluster_frequency_CTRL_0wk[mouse, cluster] if cluster_frequency_CTRL_0wk[mouse, cluster] > 0 else np.mean(cluster_frequency_CTRL_0wk[:, cluster])))
      normalized_frequency_list2.append(temp_normalized_frequency_list)

    averaged_normalized_table2 = np.zeros((len(cluster_list), ))
    for step, cluster in enumerate(cluster_list):
      for mouse in range(num_of_mice):
        averaged_normalized_table2[step] += normalized_frequency_list2[mouse][step]
      averaged_normalized_table2[step] = averaged_normalized_table2[step] / num_of_mice

    normalized_table = pd.DataFrame(np.array(normalized_frequency_list).T)
    normalized_table.columns = ['Mouse ' + str(mouse) for mouse in range(1, num_of_mice + 1)]
    normalized_table.index = cluster_list

    averaged_normalized_table = pd.DataFrame(np.array(averaged_normalized_table).reshape(1, len(cluster_list)).T)
    averaged_normalized_table.columns = ['Frequency Fold Change']
    averaged_normalized_table.index = cluster_list

    ctrl_normalized_table = pd.DataFrame(np.array(normalized_frequency_list2).T)
    ctrl_normalized_table.columns = ['Mouse ' + str(mouse) for mouse in range(1, num_of_mice + 1)]
    ctrl_normalized_table.index = cluster_list

    ctrl_averaged_normalized_table = pd.DataFrame(np.array(averaged_normalized_table2).reshape(1, len(cluster_list)).T)
    ctrl_averaged_normalized_table.columns = ['Frequency Fold Change']
    ctrl_averaged_normalized_table.index = cluster_list

    for i in range(len(normalized_table)):
      for j in normalized_table.columns:
        normalized_table.iloc[i][j] /= ctrl_averaged_normalized_table.iloc[i]['Frequency Fold Change']

    for i in range(len(ctrl_normalized_table)):
      for j in ctrl_normalized_table.columns:
        ctrl_normalized_table.iloc[i][j] /= ctrl_averaged_normalized_table.iloc[i]['Frequency Fold Change']

    normalized_table.to_csv(normalized_table_save_dir)
    averaged_normalized_table.to_csv(averaged_normalized_table_save_dir)
    ctrl_normalized_table.to_csv(ctrl_normalized_table_save_dir)
    ctrl_averaged_normalized_table.to_csv(ctrl_averaged_normalized_table_save_dir)

    mean = [np.average(normalized_table.iloc[i].values) for i in range(len(normalized_table))]
    ctrl_mean = [np.average(ctrl_normalized_table.iloc[i].values) for i in range(len(ctrl_normalized_table))]
    std = [np.std(normalized_table.iloc[i].values) for i in range(len(normalized_table))]
    ctrl_std = [np.std(ctrl_normalized_table.iloc[i].values) for i in range(len(ctrl_normalized_table))]

    p_values = []
    for i in range(len(normalized_table)):
      _, p_value = stats.ttest_ind(normalized_table.iloc[i].values, ctrl_normalized_table.iloc[i].values)
      p_values.append(p_value)
    p_values_df = pd.DataFrame()
    p_values_df['cluster'] = cluster_list
    p_values_df['p_value'] = p_values
    p_values_df.to_csv(p_values_df_save_dir)

    plt.figure(figsize = (100, 5))
    plt.errorbar(list(range(len(cluster_list))), ctrl_mean, yerr = ctrl_std, fmt = '-o', color = '#627264')
    plt.errorbar(list(range(len(cluster_list))), mean, yerr = std, fmt = '-o', color = '#B4031D')
    plt.xticks(list(range(len(cluster_list))), cluster_list)
    plt.show()

    plt.figure(figsize = (100, 1))
    sns.heatmap(np.array(p_values).reshape(1, len(cluster_list)), vmin = 0.0, vmax = 0.1, annot = True, cmap = sns.color_palette("rocket_r", as_cmap=True))
    plt.xticks(list(range(len(cluster_list))), cluster_list)
    plt.show()

def show_normalized_table_by_hierarchy(
    to_exclude, 
    mean_points_df_dir, 
    embedding_dim, 
    ctrl_average_normalized_table_dir_without_extension, 
    average_normalized_table_dir_without_extension, 
    log2_foldchange_df_save_dir,
    num_of_weeks, 
    num_of_clusters
):
  print('Get the hierarchy')
  mean_points_df = pd.read_csv(mean_points_df_dir).loc[:, [str(i) for i in range(embedding_dim)] + ['cluster']]
  mean_points_df.columns = [i for i in range(embedding_dim)] + ['cluster']
  hierarchy = find_hierarchy(mean_points_df, embedding_dim, num_of_clusters, "", flag = 0)

  print('get the normalized table by hierarchy')
  log2_foldchange = np.zeros((len([i for i in range(num_of_clusters) if i not in to_exclude]), 2 * num_of_weeks - 2))
  cluster_dict = dict()
  idx = 0
  for cluster in sorted([i for i in range(num_of_clusters) if i not in to_exclude], key = lambda x : hierarchy[x]):
    if cluster in to_exclude:
      continue
    cluster_dict[cluster] = idx
    idx += 1

  for week in range(1, num_of_weeks):
    ctrl_average_normalized_table = pd.read_csv(ctrl_average_normalized_table_dir_without_extension + '_' + str(week) + 'wk.csv')
    ctrl_average_normalized_table.columns = ['Cluster', 'Frequency Fold Change']

    average_normalized_table = pd.read_csv(average_normalized_table_dir_without_extension + '_' + str(week) + 'wk.csv')
    average_normalized_table.columns = ['Cluster', 'Frequency Fold Change']

    for i in range(len(ctrl_average_normalized_table)):
      if int(ctrl_average_normalized_table.iloc[i]['Cluster']) not in to_exclude:
        log2_foldchange[cluster_dict[int(ctrl_average_normalized_table.iloc[i]['Cluster'])], week - 1] = ctrl_average_normalized_table.iloc[i]['Frequency Fold Change']
      if int(average_normalized_table.iloc[i]['Cluster']) not in to_exclude:
        log2_foldchange[cluster_dict[int(average_normalized_table.iloc[i]['Cluster'])], num_of_weeks - 2 + week] = average_normalized_table.iloc[i]['Frequency Fold Change'] 

  log2_foldchange = np.log2(log2_foldchange)
  log2_foldchange_df = pd.DataFrame(log2_foldchange)
  log2_foldchange_df.index = sorted([i for i in range(num_of_clusters) if i not in to_exclude], key = lambda x : hierarchy[x])
  log2_foldchange_df.columns = ['CTRL Week ' + str(week) for week in range(1, num_of_weeks)] + ['CUMS Week ' + str(week) for week in range(1, num_of_weeks)]
  log2_foldchange_df.to_csv(log2_foldchange_df_save_dir)

  plt.figure(figsize = (2, 20))
  sns.heatmap(log2_foldchange, cmap = sns.color_palette("vlag", as_cmap=True))
  plt.xticks(list(range(2 * num_of_weeks - 2)), ['CTRL ' + str(week) for week in range(1, num_of_weeks)] + ['CUMS ' + str(week) for week in range(1, num_of_weeks)], rotation = 90)
  plt.yticks(list(range(log2_foldchange.shape[0])), log2_foldchange_df.index)
  plt.show()
