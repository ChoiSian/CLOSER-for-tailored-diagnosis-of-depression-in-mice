import numpy as np
import pandas as pd
from tqdm import tqdm 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

def linear_regression(
  segmentation_df_dir_without_extension,
  num_of_weeks,
  num_of_mice, 
  exclude_mice, 
  significantly_changing_clusters, 
  TST_CUMS, 
  FST_CUMS, 
  SPT_CUMS,
  save_dir_without_extension 
): 
  ctrl_4wk, cums_4wk = [], []
  week = num_of_weeks - 1 
  for mouse in tqdm(range(1, num_of_mice + 1)):
    if mouse in exclude_mice: 
      continue 
    cums_segmentation_df = pd.read_csv(segmentation_df_dir_without_extension + '_' + str(week) + 'wk_mouse_' + str(mouse) + '.csv')
    tmp = [0] * len(significantly_changing_clusters)
    for i in range(len(cums_segmentation_df)):
      cluster = cums_segmentation_df.iloc[i]['cluster']
      if cluster in significantly_changing_clusters:
        tmp[significantly_changing_clusters.index(cluster)] += 1/len(cums_segmentation_df)
    cums_4wk.append(tmp)

  target_names = ['TST', 'FST', 'SPT']
  for step, arr_CUMS in enumerate([TST_CUMS, FST_CUMS, SPT_CUMS]):
    X, y = [], []
  
    for i in range(len(cums_4wk)):
      X.append(cums_4wk[i])
      y.append(arr_CUMS[i])
    X, y = np.array(X), np.array(y)
  
    reg = LinearRegression()
    reg.fit(X, y)
    predicted_targets = reg.predict(X)
  
    df = pd.DataFrame()
    df['actual'] = y
    df['predicted'] = predicted_targets
    df.to_csv(save_dir_without_extension + '_' + target_names[step] + '.csv', index = False)
  
    plt.figure(figsize = (8, 6))
    plt.scatter(y, predicted_targets, alpha = 0.7)
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'Actual vs Predicted Values with r2_score : %.4f'%(r2_score(y, predicted_targets)))
    min_val = min(y.min(), predicted_targets.min())
    max_val = max(y.max(), predicted_targets.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.show()
