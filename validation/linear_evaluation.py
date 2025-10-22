import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.backends.cudnn as cudnn
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (PrecisionRecallDisplay, ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, precision_score, recall_score, roc_auc_score, f1_score)

NUM_JOINTS = 7
JOINT_SIZE = 2
INPUT_LENGTH = 10
STRIDE = 10

def evaluate_model(X, y, n_splits, y_min, y_max, model = 'knn', num_of_clusters = 0, labels = None, feature_importance_df_save_dir = None):
  torch.manual_seed(0)
  torch.cuda.manual_seed(0)
  torch.cuda.manual_seed_all(0)
  np.random.seed(0)
  cudnn.benchmark = False
  cudnn.deterministic = True
  random.seed(0)

  if model == 'random_forest':
    random_forest_classifier = RandomForestClassifier(random_state = 0)

  k_fold = StratifiedKFold(n_splits = n_splits, shuffle = True, random_state = 0)

  predicted_probas = []
  predicted_targets = np.array([])
  actual_targets = np.array([])

  precision_list = []
  recall_list = []
  f1_list = []

  importances = np.array([])
  stds = np.array([])

  for train_ix, test_ix in k_fold.split(X, y):
    train_x, train_y, test_x, test_y = X[train_ix], y[train_ix], X[test_ix], y[test_ix]
    if model == 'random_forest':
      random_forest_classifier = random_forest_classifier.fit(train_x, train_y)
      predicted_labels = random_forest_classifier.predict(test_x)
    elif model == 'mlp':
      mlp_classifier = MLPClassifier(max_iter = 1000, random_state = 0).fit(train_x, train_y)
      predicted_probas.append(mlp_classifier.predict_proba(test_x))
      predicted_labels = mlp_classifier.predict(test_x)
    elif model == 'knn':
      knn_classifier = KNeighborsClassifier().fit(train_x, train_y)
      predicted_labels = knn_classifier.predict(test_x)
    elif model == 'logistic_regression':
      logistic_regression_classifier = LogisticRegression(random_state = 0).fit(train_x, train_y)
      predicted_labels = logistic_regression_classifier.predict(test_x)

    predicted_targets = np.append(predicted_targets, predicted_labels)
    actual_targets = np.append(actual_targets, test_y)

    precision_list.append(precision_score(test_y, predicted_labels, average='macro'))
    recall_list.append(recall_score(test_y, predicted_labels, average='macro'))
    f1_list.append(f1_score(test_y, predicted_labels, average='macro'))

  print(precision_list)
  print(recall_list)
  print(f1_list)

  precision_mean, precision_std = np.mean(precision_list), np.std(precision_list)
  recall_mean, recall_std = np.mean(recall_list), np.std(recall_list)
  f1_mean, f1_std = np.mean(f1_list), np.std(f1_list)

  fig, ax = plt.subplots()
  metrics = ['Precision', 'Recall', 'F1']
  means = [precision_mean, recall_mean, f1_mean]
  stds = [precision_std, recall_std, f1_std]

  x_positions = np.arange(len(metrics))
  ax.bar(x_positions, means, yerr=stds, align='center', alpha=0.7, ecolor='black', capsize=10)
  ax.set_ylim(y_min, y_max)
  ax.set_xticks(x_positions)
  ax.set_xticklabels(metrics)
  ax.yaxis.grid(True)

  plt.tight_layout()
  plt.show()

  if model == 'random_forest':
    return predicted_targets, actual_targets
  elif model == 'mlp':
    predicted_probas = np.concatenate(predicted_probas, axis = 0)
    return predicted_probas, predicted_targets, actual_targets
  elif model == 'knn':
    return predicted_targets, actual_targets
  elif model == 'logistic_regression':
    return predicted_targets, actual_targets


def make_train_and_test_data(annotation_df_dir, embedding_dir, embedding_dim, start_frame = None, end_frame = None):
  annotation_df = pd.read_csv(annotation_df_dir)
  annotation_df.columns = ['start_frame', 'end_frame', 'cluster']
  # annotation_df = annotation_df.iloc[start_frame:end_frame]
  embedding = pd.read_csv(embedding_dir)
  embedding = embedding.loc[:, [str(i) for i in range(embedding_dim)]]

  X, y = [], []

  for i in range(len(annotation_df)):
    start_frame = int(annotation_df.iloc[i]['start_frame'])
    end_frame = int(annotation_df.iloc[i]['end_frame'])
    cluster = int(annotation_df.iloc[i]['cluster'])

    if end_frame - start_frame + 1 < INPUT_LENGTH:
      continue

    for j in range(max(0, start_frame - 900), end_frame - 900 - INPUT_LENGTH + 1, STRIDE):
      X.append(embedding.iloc[j].values)
      y.append(cluster - 1)

  X, y = np.array(X), np.array(y)
  return X, y

def confusion_matrix_with_linear_evaluation(
    annotation_df_dir,
    num_of_clusters,
    embedding_dir,
    embedding_dim,
    y_min,
    y_max,
    confusion_matrix_save_dir
):
  X, y = make_train_and_test_data(annotation_df_dir, embedding_dir, embedding_dim)
  predicted_targets, actual_targets = evaluate_model(X, y, 5, y_min, y_max)

  confusion_matrix = np.zeros((num_of_clusters, num_of_clusters))
  for i in range(len(predicted_targets)):
    confusion_matrix[int(actual_targets[i])][int(predicted_targets[i])] += 1
  for i in range(num_of_clusters):
    s = 0
    for j in range(num_of_clusters):
      s += confusion_matrix[i][j]
    for j in range(num_of_clusters):
      confusion_matrix[i][j] /= s
  pd.DataFrame(confusion_matrix).to_csv(confusion_matrix_save_dir)

  fig, ax = plt.subplots(figsize = (10, 10))
  ConfusionMatrixDisplay.from_predictions(actual_targets, predicted_targets, normalize = 'true', include_values = False, ax = ax, cmap = sns.cubehelix_palette(as_cmap = True))
  ax.xaxis.set_ticklabels([str(i) for i in range(num_of_clusters)])
  ax.yaxis.set_ticklabels([str(i) for i in range(num_of_clusters)])
  _ = ax.set_title("Top 1 Accuracy : %.2f, Balanced Accuracy : %.2f"%
                   (accuracy_score(actual_targets, predicted_targets),
                    balanced_accuracy_score(actual_targets, predicted_targets)))
  plt.show()
