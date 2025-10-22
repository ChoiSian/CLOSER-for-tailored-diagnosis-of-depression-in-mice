import pandas as pd 
import numpy as np 

NUM_MICE_PER_GROUP = 5
NUM_CLUSTERS = 50 
MALE_SEGMENTATION_DF_DIR = '...' 
FEMALE_SEGMENTATION_DF_DIR = '...' 
FREQ_HEATMAP_SAVE_DIR = '...'

cluster_freq = np.zeros((NUM_MICE_PER_GROUP * 3, NUM_CLUSTERS))

for mouse in range(1, NUM_MICE_PER_GROUP + 1):
  segmentation_df = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_0wk_ctrl_mouse_' + str(mouse) + '.csv')
  for i in range(len(segmentation_df)):
    cluster = segmentation_df.iloc[i]['cluster']
    cluster_freq[mouse - 1][cluster] += 1/len(segmentation_df)

for mouse in range(1, NUM_MICE_PER_GROUP + 1):
  segmentation_df = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_1wk_ctrl_mouse_' + str(mouse) + '.csv')
  for i in range(len(segmentation_df)):
    cluster = segmentation_df.iloc[i]['cluster']
    cluster_freq[5 + mouse - 1][cluster] += 1/len(segmentation_df)

for mouse in range(1, NUM_MICE_PER_GROUP + 1):
  segmentation_df = pd.read_csv(FEMALE_SEGMENTATION_DF_DIR + '_1wk_ctrl_mouse_' + str(mouse) + '.csv')
  for i in range(len(segmentation_df)):
    cluster = segmentation_df.iloc[i]['cluster']
    cluster_freq[10 + mouse - 1][cluster] += 1/len(segmentation_df)

freq_heatmap = np.zeros((NUM_MICE_PER_GROUP * 3, NUM_CLUSTERS))
for i in range(NUM_CLUSTERS):
  s = sum([cluster_freq[j][i] for j in range(NUM_MICE_PER_GROUP * 3)])
  for j in range(NUM_MICE_PER_GROUP * 3):
    freq_heatmap[j][i] = cluster_freq[j][i] / s

freq_heatmap = pd.DataFrame(freq_heatmap)
freq_heatmap.index = ['male_0wk_mouse_' + str(i) for i in range(1, NUM_MICE_PER_GROUP + 1)] + ['male_1wk_mouse_' + str(i) for i in range(1, NUM_MICE_PER_GROUP + 1)] + ['female_1wk_mouse_' + str(i) for i in range(1, NUM_MICE_PER_GROUP + 1)]
freq_heatmap.columns = ['Cluster ' + str(i) for i in range(1, NUM_CLUSTERS + 1)]
freq_heatmap.to_csv(FREQ_HEATMAP_SAVE_DIR)
print(freq_heatmap.head())
