# CLOSER: Contrastive Learning-based Observer-free analysis of Spontaneous behavior for Ethogram Representation

We introduce **CLOSER (Contrastive Learning-based Observer-free analysis of Spontaneous behavior for Ethogram Representation)** for tailored diagnosis of depression in mice. CLOSER enables the segmentation of motion sequences into behavioral syllables, followed by comprehensive analysis. 

## Contents 

- [Installation Guide](#Installation-Guide)
- [Hands-on Tutorial via Google Colab](#Hands-on-Tutorial-via-Google-Colab)
- [Train and Test Encoder in CLOSER Framework](#Train-and-Test-Encoder-in-CLOSER-Framework)
- [Get Embedding with CLOSER Framework](#Get-Embedding-with-CLOSER-Framework)
- [Segment Motion Sequences into Behavioral Syllables with CLOSER Framework](#Segment-Motion-Sequences-into-Behavioral-Syllables-with-CLOSER-Framework)
- [Validate Trained Encoder in CLOSER Framework](#Validate-Trained-Encoder-in-CLOSER-Framework)
- [Comparison with Other Models](#Comparison-with-Other-Models)
- [Validate Augmentation Strategies](#Validate-Augmentation-Strategies)
- [Analyze Behavioral Phenotypes with CLOSER Framework](#Analyze-Behavioral-Phenotypes-with-CLOSER-Framework)

## Installation Guide 

### 1. Navigate to the Package Directory 
Open a terminal (or Google Colab) and navigate to the directory where the package's `setup.py` file is located:

```python
cd /path/to/package
```
Here, `/path/to/package` means where you saved the package, `CLOSER_code`. 

### 2. Install the Package 
Run the following command to install the package locally: 

```python
pip install .
```

### 3. Time for Installation 
Since the package size is small, the installation should complete in less than 5 minutes. 

### 4. Verification 
Once the package is installed, you can verify the installation by listing installed packages: 

```python
pip list
```

## Hands-on Tutorial via Google Colab 

To maximize accessibility and facilitate the effortless reproduction of our key findings, we offer a comprehensive tutorial in the form of a Google Colab notebook, `CLOSER_demo.ipynb`. 

## Train and Test Encoder in CLOSER Framework

CLOSER is based on contrastive-learning framework, which utilizeds **spatio-temporal graph convolutional neural network** as encoders. It gets both fixed and posed motion sequences as inputs and outputs well-structured embedding for each 10-frame-length behavioral segment by distillation between joint and motion modalities. 

We applied four augmentation modules, **Scale**, **ChangeStartPoint**, **ChangeAngle**, and **ChannelMask**. You can check the architecture of CLOSER in modules defined in `/model` and specific implementation of each augmentation module in `/augmentation/augmentation`. 

To train and test the encoder in the CLOSER framework, first import the `train_and_test` module from the model:

```python
from model.train_and_test import *
```

The `train_and_test` function requires lists of addresses of fixed and posed data as inputs. You need to specify where your motion sequences are stored.

Note: The CLOSER framework assumes that motion sequence data was collected over multiple weeks with multiple mice. Therefore, provide lists ordered by the mouse ID first and then by the week.

```python
fixposed_data_dir = []
for mouse in range(1, 13):
    for week in range(0, 5):
        if mouse < 10:
            fixposed_data_dir.append('/data/CUMS_' + str(week) + 'wk_#0' + str(mouse) + '.mp4.txt.csv_fix.csv')
            fixposed_data_dir.append('/data/CTRL_' + str(week) + 'wk_#0' + str(mouse) + '.mp4.txt.csv_fix.csv')
        else:
            fixposed_data_dir.append('/data/CUMS_' + str(week) + 'wk_#' + str(mouse) + '.mp4.txt.csv_fix.csv')
            fixposed_data_dir.append('/data/CTRL_' + str(week) + 'wk_#' + str(mouse) + '.mp4.txt.csv_fix.csv')
```

```python
posed_data_dir = []
for mouse in range(1, 13):
    for week in range(0, 5):
        if mouse < 10:
            posed_data_dir.append('/data/CUMS_' + str(week) + 'wk_#0' + str(mouse) + '.mp4.txt.csv')
            posed_data_dir.append('/data/CTRL_' + str(week) + 'wk_#0' + str(mouse) + '.mp4.txt.csv')
        else:
            posed_data_dir.append('/data/CUMS_' + str(week) + 'wk_#' + str(mouse) + '.mp4.txt.csv')
            posed_data_dir.append('/data/CTRL_' + str(week) + 'wk_#' + str(mouse) + '.mp4.txt.csv')
```

### Parameters

You need to specify the following parameters.

| Parameter         | Description                                                       |
|-------------------|-------------------------------------------------------------------|
| total_frames      | Total frames of each motion sequence                              |
| erase_time        | How many frames you will ignore from the beginning and end         |
| stride            | The stride to create 10-frame-length behavioral segments as inputs |
| train_ratio       | Portion of behavioral segments used for training                  |
| validation_ratio  | Portion of behavioral segments used for validation                |
| augmentation_angle| Maximum possible distortion angle for ChangeAngle augmentation     |
| train_epochs      | Number of epochs to train the encoder                             |
| batch_size        | Number of behavioral segments fed into the encoder at the same time|
| learning_rate     | The rate at which the weight of the encoder is adjusted           |

### Training and Testing the Encoder

```python
train_and_test(fixposed_data_dir,
               posed_data_dir,
               save_dir,
               total_frames = 36000,
               erase_time = 900,
               stride = 1,
               train_ratio = 0.6,
               validation_ratio = 0.2,
               augmentation_angle = 0.524,
               train_epochs = 20,
               batch_size = 4096,
               learning_rate = 1e-3)
```

> **Note:** Fixed and posed motion sequences were tracked by the AVATAR system, proposed by D. Kim et al. (2022). You can modify the graph structure in `model/ST_GCN.py` if using other pose estimation methods.

```python
inward = [(0, 1), (1, 3), (2, 3), (6, 3), (7, 3), (4, 2), (5, 2), (8, 2)]
```

## Get Embedding with CLOSER Framework

To extract embeddings from motion sequences, first import the `extract_embedding` module from the model:

```python
from model.extract_embedding import *
```

Call the `extract_embedding` function. You can specify the stride to create 10-frame-length behavioral segments (recommended value: `1`). The following code generates embeddings and saves them to `save_dir`.

```python
model_dir = '/data/weight.pt'
save_dir = '/results/embedding.csv'

extract_embedding(
    fixposed_data_dir,
    model_dir, 
    save_dir, 
    stride=1,
    total_frames=36000, 
    erase_time=900
)
```

## Segment Motion Sequences into Behavioral Syllables with CLOSER Framework

CLOSER first divides given motion sequences into 10-frame-length behavioral segments with 1-frame stride. The trained encoder from joint modality infers embedding for it. In 128-dimensional embedding space, CLOSER performs k-means clustering with 50 clusters and assign a label to each behavioral segment. Each frame belongs to at most 10 behavioral segments and its label is assigned by majority voting strategy. We treat consecutive frames with the same label as a unit of behavior, **behavioral syllable**, and used for subsequent analyses.

To segment motion sequences into behavioral syllables, import the `segmentation` module:

```python
from segmentation.segmentation import *
```

### Parameters

You need to specify the following parameters:

| Parameter                            | Description                                                              |
|--------------------------------------|--------------------------------------------------------------------------|
| embedding_dir                        | The path where the extracted embedding is stored                         |
| clustering_df_save_dir               | The path to save `clustering_df.csv`                                      |
| frame_level_clustering_df_save_dir   | The path to save `frame_level_clustering_df.csv`                          |
| segmentation_df_save_dir             | The path to save `segmentation_df.csv`                                    |
| mean_points_save_dir                 | The path to save `mean_points.csv`                                        |
| hierarchy_save_dir                   | The path to save `hierarchy.jpeg`                                         |
| num_of_clusters                      | Number of clusters for k-means clustering in the embedding space          |
| num_of_weeks                         | Number of weeks for motion sequence data collection                       |
| num_of_mice                          | Number of mice for motion sequence data collection                        |

Call the `segmentation` function:

```python
segmentation(
    embedding_dir = '/data/embedding.csv',
    clustering_df_save_dir = '/results/clustering_df.csv',
    frame_level_clustering_df_save_dir_without_extension = '/results/frame_level_clustering_df',
    segmentation_df_save_dir_without_extension = '/results/segmentation_df',
    mean_points_save_dir = '/results/mean_points.csv',
    hierarchy_save_dir = '/results/hierarchy.jpeg',
    total_frames = 36000,
    erase_time = 900,
    stride = 1,
    num_of_clusters = 50,
    num_of_weeks = 5,
    num_of_mice = 12
)
```

## Validate Trained Encoder in CLOSER Framework

Validation of the trained encoder is divided into three parts: linear evaluation, linear discriminant analysis (LDA), and inspection of some clusters.

### Linear Evaluation

To assess the discriminative quality and utility of the latent embeddings generated by our model, we performed a linear evaluation. Specifically, we performed k-nearest neighbor probing. 

#### 1. Data Preparation for Classification 

The initial step involves preparing the dataset for the classification task. This is handled by the `make_train_and_test_data` function. It processes:  
* Pre-computed embedding vectors (from `embedding_dir`)
* Human annotations detailing behavioral segments, including start frames, end frames and their corresponding cluster labels (from `annotation_df_dir`)

The function aligns these two sources to extract feature vectors (**X**, the embeddings for annotated segments) and their associated ground-truth labels (**y**, the behavior cluster IDs). 

#### 2. Model Training and Cross-Validated Evaluation 

Once the feature set and labels are prepared, the `evaluate_model` function is used to train and assess classifier performance. Key aspects of this stage include: 
* **Stratified k-Fold Cross-Validation** : To ensure that performance estimates are robust and generalize well, a stratified 5-fold cross-validation is implemented. This maintains the proportion of samples for each class across all folds. 
* **Performance Metrics** : For each fold, macro-averaged Precision, Recall, and F1-score are calculated. 

#### 3. Comprehensive Performance Summary and Confusion Matrix 

The entire evaluation pipeline, from data loading to final performance reporting, is orchestrated by the `confusion_matrix_with_linear_evaluation` function. This function: 

1. Call `make_train_and_test_data` to prepare the features and labels. 
2. Invokes `evaluate_model` to train the k-nearest neighbor classifier and gather predictions. 
3. Computes a normalized confusion matrix based on the actual and predicted labels from the cross-validation. This matrix is saved to a CSV file. 

This linear evaluation framework provides quantitative insights into the separability and structure of the learned embedding space concerning known behavioral categories. The explanation to execute these functionalities are detailed below. 

To perform linear evaluation, first import `linear_evaluation` from `validation` : 

```python 
from validation.linear_evaluation import *
```

Specify the following parameters: 

| Parameter                   | Description                                                                                                                               |
|-----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------|
| `annotation_df_dir`         | Path to the CSV file containing human-annotated behavioral segments |
| `num_of_clusters`           | The total number of unique behavioral clusters or classes being evaluated.  |
| `embedding_dir`             | Path to the CSV file containing the pre-computed embedding vectors. |
| `embedding_dim`             | The dimensionality of each embedding vector.                                                                |
| `y_min`                     | The minimum value for the y-axis on the bar plot that displays performance metrics  |
| `y_max`                     | The maximum value for the y-axis on the bar plot displaying performance metrics |
| `confusion_matrix_save_dir` | The full file path where the calculated and normalized confusion matrix will be saved as a CSV file. |

Call the `confusion_matrix_with_linear_evaluation` function: 

```python 
confusion_matrix_with_linear_evaluation(
    annotation_df_dir = '/data/...',
    num_of_clusters = 13,
    embedding_dir = '/data/...',
    embedding_dim = 128,
    y_min = 0.4,
    y_max = 0.7,
    confusion_matrix_save_dir = '/results/...'
)
```

### Linear Discriminant Analysis (LDA)

LDA is used to project the embedding space into a plane to inspect whether coarse-grained labels can be separated. To perform LDA, first import `lda_analysis_with_annotation` from `validation`:

```python
from validation.lda_analysis_with_annotation import *
```

You may need to group fine-grained labels using a dictionary:

```python
d = dict()
d[1] = d[2] = d[3] = 0
d[4] = d[5] = 1
d[6] = d[7] = 2
d[8] = d[9] = 3
d[10] = d[11] = 4
d[12] = d[13] = 5
```

Specify the following parameters:

| Parameter                      | Description                                                |
|---------------------------------|------------------------------------------------------------|
| lda_df_behavior_save_dir        | Address to save `lda_behavior_df_with_coarse_labels.csv`    |
| lda_behavior_figure_save_dir    | Address to save `lda_behavior_figure_with_coarse_labels.jpeg` |
| cluster_dict                    | Mapping from fine-grained labels to coarse-grained labels  |
| colors                          | Color of points for each coarse-grained label              |

Call the `lda_analysis_with_annotation` function to generate a 2D projection of the embedding space, with differently colored points for each coarse-grained label:

```python
lda_analysis_with_annotation(
    annotation_df_dir='/data/human_annotation.csv',
    embedding_dir='/data/embedding.csv',
    embedding_dim=128,
    lda_df_behavior_save_dir='/results/lda_behavior_df_with_coarse_labels.csv',
    lda_behavior_figure_save_dir='/results/lda_behavior_figure_with_coarse_labels.jpeg',
    start_frame=33,
    end_frame=969,
    erase_time=900,
    cluster_dict=d,
    num_of_clusters=6,
    colors=['#ae3c60', '#df473c', '#f3c33c', '#255379', '#267778', '#82b4bb'],
    figure=False
)
```

### Inspection of Some Clusters

To inspect whether each behavioral syllable consists of consistent behaviors, select syllables for walking, turning, rearing, and falling. Each instance is divided into 10 time bins, and statistics like moved distance, body angle, and body height are calculated. First, import `inspection_of_some_clusters` from `validation`:

```python
from validation.inspection_of_some_clusters import *
```

Specify the following parameters:

| Parameter                     | Description                                              |
|-------------------------------|----------------------------------------------------------|
| walking_df_save_dir            | Address to save `walking_df.csv`                         |
| rearing_df_save_dir            | Address to save `rearing_df.csv`                         |
| falling_df_save_dir            | Address to save `falling_df.csv`                         |
| turning_df_save_dir            | Address to save `turning_df.csv`                         |
| comparison_matrix_save_dir     | Address to save `comparison_matrix.csv`                  |
| walking_clusters               | Behavioral syllable IDs for walking                      |
| rearing_clusters               | Behavioral syllable IDs for rearing                      |
| falling_clusters               | Behavioral syllable IDs for falling                      |
| turning_clusters               | Behavioral syllable IDs for turning                      |
| num_of_fractions               | Number of bins into which each instance will be divided  |

Call the `inspection_of_some_clusters` function:

```python
inspection_of_some_clusters(
    segmentation_df_dir_without_extension='/data/segmentation_df',
    pose_data_dir=posed_data_dir,
    ctrl_pose_data_dir=ctrl_posed_data_dir,
    annotation_df_dir='/data/human_annotation.csv',
    start_frame=33,
    end_frame=969,
    num_of_clusters_annotation=13,
    frame_level_clustering_df_dir='/data/frame_level_clustering_df_0wk_mouse_1.csv',
    total_frames=36000,
    erase_time=900,
    walking_df_save_dir='/results/walking_df.csv',
    rearing_df_save_dir='/results/rearing_df.csv',
    falling_df_save_dir='/results/falling_df.csv',
    turning_df_save_dir='/results/turning_df.csv',
    comparison_matrix_save_dir='/results/comparison_matrix.csv',
    walking_clusters=[17, 9, 2],
    rearing_clusters=[42, 30, 6],
    falling_clusters=[26, 49, 5],
    turning_clusters=[15, 16, 10],
    num_of_fractions=10,
    num_of_weeks=5,
    num_of_mice=12
)
```

### UMAP for Dimensionality Reduction

To check the robustness of k-means clustering in the 128-dimensional CLOSER embedding space, project the embedding into 2D using Uniform Manifold Approximation and Projection (UMAP). First, import the UMAP module:

```python
from validation.UMAP import *
```

Call the `umap_visualization` function to generate a UMAP plot:

```python
umap_visualization(
  embedding_dir='/results/embedding.csv',
  embedding_dim=128,
  segmentation_df_dir_without_extension='/data/segmentation_df',
  num_of_mice=12,
  num_of_weeks=4,
  num_of_clusters=50,
  save_dir='/results/umap_visualization.jpeg'
)
```

### Linear Regression

To evaluate whether open-field assays can replace conventional behavioral tests like tail suspension test (TST), forced swim test (FST), and sugar preference test (SPT), fit a linear regression model. First, import the `linear_regression` module:

```python
from validation.linear_regression import *
```

Specify the parameters and call the `linear_regression` function:

```python
linear_regression(
  segmentation_df_dir_without_extension='/data/segmentation_df_male',
  num_of_weeks=2,
  num_of_mice=22,
  exclude_mice=[22],
  significantly_changing_clusters=[22, 7, 36, 32, 35, 5, 23, 40, 1, 24, 43, 29],
  TST_CUMS=[143, 231, 215, 167, 199, 225, 157, 195, 200, 202, 214, 218, 233, 217, 230, 207, 134, 149, 219, 187, 134, 148],
  FST_CUMS=[195, 195, 158, 204, 138, 147, 201, 211, 150, 184, 194, 197, 208, 198, 198, 175, 209, 227, 188, 212, 206, 206],
  SPT_CUMS=[87.00, 91.25, 89.01, 94.92, 85.54, 87.67, 88.54, 85.95, 89.53, 78.51, 94.23, 88.89, 90.28, 88.46, 92.06, 75.00, 91.23, 90.38, 91.95, 95.00, 92.41, 91.55],
  save_dir_without_extension='/results/regression_male'
)
```

## Comparison with Other Models

### VAME with PyTorch 

We have re-implemented the original VAME model to ensure compatibility with both the PyTorch environment and the AVATAR 3D motion capture system. The code for this implementation is available in our repository under `/VAME` 

### Inter- and Intra-Cluster Correlation for Human Annotated Behaviors

To quantitatively assess our model's ability to effectively separate distinct behavioral categories, we performed a detailed correlation analysis on the learned embedding space. Specifically, for 13 human-annotated behaviors, we computed both intra-cluster correlations, measuring similarity within the same behavioral class, and inter-cluster correlations, measuring similarity between different behavioral classes. This approach allows us to guage the distinctiveness of the learned representations for each behavior. 

The code snippet below defines and executes the core logic for this analysis, primarily through the `intra_and_inter_cluster_correlation` function. To perform this correlation analysis, the function is structured to accept several key parameters. 

| Parameter           | Description  |
|---------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `embedding_dir`     | Path to the CSV file containing the pre-computed embedding vectors.|
| `embedding_dim`     | The dimensionality of each embedding vector.|
| `annotation_df_dir` | Path to the CSV file containing the human-annotated behavioral segments |
| `save_dir`        | Base path used for saving the primary outputs of the correlation analysis.|

```python 
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

def intra_and_inter_cluster_correlation(
    embedding_dir,
    embedding_dim,
    annotation_df_dir,
    save_dir,
    n_classes = 13
    erase_time = 900, 
    segment_length = 10
):
    embedding_df = pd.read_csv(embedding_dir)
    embedding_df = embedding_df.loc[:, [str(i) for i in range(embedding_dim)]]
    annotation_df = pd.read_csv(annotation_df_dir)
    annotation_df.columns = ['start_frame', 'end_frame', 'cluster']

    reduced_embedding_df_list_temp = []
    annotated_cluster_list = []

    for i in range(len(annotation_df)):
        start_frame = int(annotation_df.iloc[i]['start_frame'])
        end_frame = int(annotation_df.iloc[i]['end_frame'])
        annotated_cluster = int(annotation_df.iloc[i]['cluster'])

        if end_frame - start_frame + 1 < segment_length:
            continue
        for j in range(max(0, start_frame - erase_time), end_frame - erase_time - segment_length + 1, segment_length):
            reduced_embedding_df_list_temp.append(embedding_df.iloc[j].values)
            annotated_cluster_list.append(annotated_cluster - 1)

    reduced_embedding_df = pd.DataFrame(np.array(reduced_embedding_df_list_temp).reshape(len(reduced_embedding_df_list_temp), -1))
    reduced_embedding_df['Annotated Cluster'] = annotated_cluster_list

    reduced_embedding_df.columns = ['Embedding Dimension ' + str(i) for i in range(1, embedding_dim + 1)] + ['Annotated Cluster']
    print(reduced_embedding_df.head())

    embedding_columns = [col for col in reduced_embedding_df.columns if col != 'Cluster']

    def compute_pairwise_correlation(X, Y):
        X = torch.from_numpy(X).cuda()
        Y = torch.from_numpy(Y).cuda()

        X_centered = X - torch.mean(X, dim = 1, keepdim = True)
        Y_centered = Y - torch.mean(Y, dim = 1, keepdim = True)

        X_norms = torch.linalg.norm(X_centered, dim = 1, keepdim = True)
        Y_norms = torch.linalg.norm(Y_centered, dim = 1, keepdim = True)

        X_norms[X_norms == 0] = 1
        Y_norms[Y_norms == 0] = 1

        corr_matrix = (X_centered @ Y_centered.T) / (X_norms * Y_norms.T)
        corr_matrix = corr_matrix.detach().cpu().numpy()
        return corr_matrix

    def process_class(class_idx):
        class_data = reduced_embedding_df.loc[reduced_embedding_df['Annotated Cluster'] == class_idx]
        class_embeddings = class_data[embedding_columns].values
        intra_corr_values = []
        intra_labels = []
        inter_corr_values = []
        inter_labels = []

        if class_embeddings.shape[0] > 1:
            corr_matrix = compute_pairwise_correlation(class_embeddings, class_embeddings)
            n_samples = class_embeddings.shape[0]
            upper_tri_indices = np.triu_indices(n_samples, k=1)
            corr_values = corr_matrix[upper_tri_indices]
            intra_corr_values.extend(corr_values)
            intra_labels.extend([f'Class {class_idx+1}'] * len(corr_values))

        other_class_data = reduced_embedding_df.loc[reduced_embedding_df['Annotated Cluster'] != class_idx]
        other_embeddings = other_class_data[embedding_columns].values
        if class_embeddings.shape[0] > 0 and other_embeddings.shape[0] > 0:
            corr_matrix = compute_pairwise_correlation(class_embeddings, other_embeddings)
            corr_values = corr_matrix.flatten()
            inter_corr_values.extend(corr_values)
            inter_labels.extend([f'Class {class_idx+1}'] * len(corr_values))

        return intra_corr_values, intra_labels, inter_corr_values, inter_labels

    intra_class_correlations = []
    class_labels_intra = []
    inter_class_correlations = []
    class_labels_inter = []

    for class_idx in tqdm(range(n_classes)):
        intra_corr_values, intra_labels, inter_corr_values, inter_labels_from_func = process_class(class_idx)
        intra_class_correlations.extend(intra_corr_values)
        class_labels_intra.extend(intra_labels)
        inter_class_correlations.extend(inter_corr_values)
        class_labels_inter.extend(inter_labels_from_func)

    data_intra = pd.DataFrame({
        'Class': class_labels_intra,
        'Correlation': intra_class_correlations,
        'Type': 'Intra'
    })

    data_inter = pd.DataFrame({
        'Class': class_labels_inter,
        'Correlation': inter_class_correlations,
        'Type': 'Inter'
    })

    data = pd.concat([data_intra, data_inter])

    data = data.rename(columns={'Class': 'Cluster'})

    summary_stats = data.groupby(['Cluster', 'Type'])['Correlation'].agg(['mean', 'std']).unstack()
    summary_stats.columns = [f'{corr_type}_{stat}' for stat, corr_type in summary_stats.columns]
    summary_stats.reset_index(inplace=True)

    excel_save_path = save_dir.replace('.jpeg', '_stats.xlsx')
    summary_stats.to_excel(excel_save_path, index=False)

    raw_data_save_path = save_dir.replace('.jpeg', '_raw_points.xlsx')

    with pd.ExcelWriter(raw_data_save_path, engine='openpyxl') as writer:
        unique_clusters = data['Cluster'].unique()
        for cluster in unique_clusters:
            cluster_data = data[data['Cluster'] == cluster]
            intra_series = cluster_data[cluster_data['Type'] == 'Intra']['Correlation'].reset_index(drop=True)
            inter_series = cluster_data[cluster_data['Type'] == 'Inter']['Correlation'].reset_index(drop=True)
            df_split = pd.concat([intra_series, inter_series], axis=1)
            df_split.columns = ['Intra', 'Inter']
            sheet_name = cluster.replace(" ", "")
            df_split.to_excel(writer, sheet_name=sheet_name, index=False)
```
The complete implementation can be found in the `/validation/correlation` section of our repository. 

## Validate Augmentation Strategies

Augmentation strategies were initially evaluated using linear evaluation and by analyzing the intra- and inter-cluster correlation of human-annotated behaviors. This section describes additional analyses performed, with a particular focus on validating the `Scale` augmentation module. 

### Heatmap 

One of the reviewers requested that we explicitly plot the balances for weight, sex, and individual mice across all behaviors. For this purpose, we selected the first five mice from the control male groups at 0 weeks and 4 weeks, as well as the first five mice from the control female group at 4 weeks. The following snippet demonstrates how we generate a heatmap to visualize the balance across these attributes. This code can also be found in the `/augmentation/validation` Section of our repository. 

```python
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
```

### Correlation Analysis 

One of the reviewers asked us to repeat our correlation analysis across all behaviors, specifically comparing conditions where these variables were matched. To achieve this, we calculated three types of correlation coefficients for each behavioral syllable: 

1. **intra-mouse, intra-cluster** : Mouse #1 vs. Mouse #1 (within `Cluster i`).
2. **Inter-mouse, intra-cluster** : Mouse #1 vs. Mouse #2 (within `Cluster i`).
3. **Intra-mouse, Inter-cluster** : Mouse #1 (from `Cluster i`) vs. Mouse #1 (from other clusters).

The code snippet below illustrate this correlation analysis, demonstrated with the **weight** variable. The full code is also available in our repository under `/corrleation_analysis`. 

```python 
import numpy as np
import pandas as pd
import torch

def compute_pairwise_correlation(X, Y):
  X = torch.from_numpy(X).cuda()
  Y = torch.from_numpy(Y).cuda()

  X_centered = X - torch.mean(X, dim=1, keepdim=True)
  Y_centered = Y - torch.mean(Y, dim=1, keepdim=True)

  X_norms = torch.linalg.norm(X_centered, dim=1, keepdim=True)
  Y_norms = torch.linalg.norm(Y_centered, dim=1, keepdim=True)

  X_norms[X_norms == 0] = 1
  Y_norms[Y_norms == 0] = 1

  corr_matrix = (X_centered @ Y_centered.T) / (X_norms * Y_norms.T)
  return corr_matrix.detach().cpu().numpy()

def rowwise_correlation_inter(A, B):
  A = np.array(A)
  B = np.array(B)
  corr_matrix = compute_pairwise_correlation(A, B)
  return corr_matrix.reshape(-1)

def rowwise_correlation_intra(A, B): 
  A = np.array(A)
  B = np.array(B)
  corr_matrix = compute_pairwise_correlation(A, B)
  n_samples = class_embeddings.shape[0]
  upper_tri_indices = np.triu_indices(n_samples, k=1)
  corr_values = corr_matrix[upper_tri_indices]
  return corr_values.reshape(-1)

NUM_CLUSTERS = 50 
EXCEL_OUTPUT_PATH = '...' 
MALE_SEGMENTATION_DF_DIR = '...'
MALE_EMBEDDING_DF_DIR = '...' 
EMBEDDING_DIM = 128 
NUM_MALE_MICE = 22 

embedding_df_male = pd.read_csv(MALE_EMBEDDING_DIF_DIR)
embedding_df_male = embedding_df_male.loc[:, [str(i) for i in range(EMBEDDING_DIM)]]
PER_MOUSE_MALE = len(embedding_df_male) // (2 * 2 * MALE_NUM_MICE)

with pd.ExcelWriter(EXCEL_OUTPUT_PATH, engine = 'openpyxl') as writer: 
    for target_cluster in range(NUM_CLUSTERS): 
        segmentation_df_1 = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_4wk_ctrl_mouse_1.csv')
        segmentation_df_2 = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_0wk_ctrl_mouse_1.csv')
        base1 = PER_MOUSE_MALE * 3
        base2 = PER_MOUSE_MALE  

        lst_1, lst_2, lst_3 = [], [], []

        for i in range(len(segmentation_df_1)): 
            start_frame = int(segmentation_df_1.iloc[i]['start_frame'])
            end_frame = int(segmentation_df_1.iloc[i]['end_frame'])
            cluster = int(segmentation_df_1.iloc[i]['cluster'])

            if cluster == target_cluster: 
                for j in range(start_frame, end_frame - 10 + 1, 10): 
                    lst_1.append(embeddign_df_male.iloc[base_1 + j]) 
            else: 
                for j in range(start_frame, end_frame - 10 + 1, 10): 
                    lst_3.apped(embedding_df_male.iloc[base_1 + j]) 
        
        for i in range(len(segmentation_df_2)): 
            start_frame = int(segmentation_df_2.iloc[i]['start_frame'])
            end_frame = int(segmentation_df_2.iloc[i]['end_frame'])
            cluster = int(segmentation_df_2.iloc[i]['cluster])

            if cluster == target_cluster: 
                for j in range(start_frame, end_frame - 10 + 1, 10): 
                    lst_2.append(embedding_df_male.iloc[base_2 + j])
        
        corr_1 = rowwise_correlation_intra(lst_1, lst_1) 
        corr_2 = rowwise_correlation_inter(lst_1, lst_2) 
        corr_3 = rowwise_correlation_inter(lst_1, lst_3) 

        cluster_results_df = pd.DataFrame({
            'corr_1' : pd.Series(corr_1, dtype = 'float64'), 
            'corr_2' : pd.Series(corr_2, dtype = 'float64'), 
            'corr_3' : pd.Series(corr_3, dtype = 'float64')
        })

        sheet_name = f'Cluster_{target_cluster + 1}' 
        cluster_results_df.to_excel(write, sheet_name = sheet_name, index = False) 
```

### Decoding Analysis 

Following a reviwer's request, we performed a decoding analysis to assess whether weight, sex, or individual identity could be predicted from the embedding space. We trained a k-nearest neighbors classifier (`n_neighbors = 5`) to distinguish between all clusters. Additionally, for each cluster, the classifier was trained to differentiate between two states, such as the same group at different time points (weeks). We observed that discrimination based on behavioral syllables (clusters) was more robust than discrimination based on different weeks (states). The following code demonstrates our decoding analysis procedure and is also available in the `/decoding_analysis` section of our repository. 

```python 
import numpy as np
import pandas as pd
import random 
import torch 
import torch.backends.cudnn as cudnn 
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

NUM_CLUSTERS = 50 
MALE_SEGMENTATION_DF_DIR = '...'
MALE_EMBEDDING_DF_DIR = '...'
EMBEDDING_DIM = 128 
NUM_MALE_MICE = 22 
NUM_MALE_MICE_USED = 5

embedding_df_male = pd.read_csv(MALE_EMBEDDING_DF_DIR) 
embedding_df_male = embedding_df_male.loc[:, [str(i) for i in range(EMBEDDING_DIM)]]
PER_MOUSE_MALE = len(embedding_df_male) // (2 * 2 * NUM_MALE_MICE)

X_all_embeddings, y_composite_labels = [], [] 
for i in range(NUM_MALE_MICE_USED):
    base = PER_MOUSE_MALE * (4*i + 1) 
    segmentation_df = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_0wk_ctrl_mouse_' + str(i + 1) + '.csv')
    for j in range(len(segmentation_df)): 
        start_frame = int(segmentation_df.iloc[j]['start_frame'])
        end_frame = int(segmentation_df.iloc[j]['end_frame'])
        cluster = int(segmentation_df.iloc[j]['cluster'])
        for k in range(start_frame, end_frame - 10 + 1, 10): 
            X_all_embeddings.append(embedding_df_male.iloc[base + k].values) 
            y_composite_labels.append(2*cluster) 
    base = PER_MOUSE_MALE * (4*i + 1) 
    segmentation_df = pd.read_csv(MALE_SEGMENTATION_DF_DIR + '_4wk_ctrl_mouse_' + str(i + 1) + '.csv')
    for j in range(len(segmentation_df)):
    start_frame = int(segmentation_df.iloc[j]['start_frame'])
    end_frame = int(segmentation_df.iloc[j]['end_frame'])
    cluster = int(segmentation_df.iloc[j]['cluster'])
    for k in range(start_frame, end_frame - 10 + 1, 10):
      X_all_embeddings.append(embedding_df_male.iloc[base + k].values)
      y_composite_labels.append(2*cluster + 1)
X_all_embeddings, y_composite_labels = np.array(X_all_embeddings), np.array(y_composite_labels)
```

```python 
EXCEL_OUTPUT_PATH = '...' 
N_TOTAL_CLASSES = 100
NUM_CONDITIONS = 2
N_ORIGINAL_CLUSTERS = 50

def get_mean_cv_accuracy_for_binary_task(X_task, y_task, n_splits=5, random_state_cv=42, knn_model_params=None):
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    np.random.seed(0)
    cudnn.benchmark = False
    cudnn.deterministic = True
    random.seed(0)

    actual_knn_params = knn_model_params if knn_model_params is not None else {}
    model = KNeighborsClassifier(**actual_knn_params)

    cv_splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state_cv)

    fold_accuracies_list = []
    for train_idx, test_idx in cv_splitter.split(X_task, y_task):
        X_train, X_test = X_task[train_idx], X_task[test_idx]
        y_train_fold, y_test_fold = y_task[train_idx], y_task[test_idx]

        model.fit(X_train, y_train_fold)
        y_pred_fold = model.predict(X_test)
        fold_accuracies_list.append(accuracy_score(y_test_fold, y_pred_fold))

    return np.mean(fold_accuracies_list)

skf_100cls = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
all_y_true_100cls = []
all_y_pred_100cls = []
for train_idx, test_idx in skf_100cls.split(X_all_embeddings, y_composite_labels):
    X_train_f, X_test_f = X_all_embeddings[train_idx], X_all_embeddings[test_idx]
    y_train_f, y_test_f = y_composite_labels[train_idx], y_composite_labels[test_idx]
    scaler_100cls = StandardScaler().fit(X_train_f)
    X_train_f_sc = scaler_100cls.transform(X_train_f)
    X_test_f_sc = scaler_100cls.transform(X_test_f)
    knn_100cls = KNeighborsClassifier().fit(X_train_f_sc, y_train_f)
    y_pred_f = knn_100cls.predict(X_test_f_sc)
    all_y_true_100cls.extend(y_test_f)
    all_y_pred_100cls.extend(y_pred_f)
cm_overall = confusion_matrix(all_y_true_100cls, all_y_pred_100cls, labels=np.arange(N_TOTAL_CLASSES))
accuracy_100cls = accuracy_score(all_y_true_100cls, all_y_pred_100cls)

excel_writer = pd.ExcelWriter(EXEL_OUTPUT_PATH, engine='openpyxl')

cm_100_labels_row = [f"True_Cl{i//NUM_CONDITIONS}_Cond{i%NUM_CONDITIONS}" for i in range(N_TOTAL_CLASSES)]
cm_100_labels_col = [f"Pred_Cl{i//NUM_CONDITIONS}_Cond{i%NUM_CONDITIONS}" for i in range(N_TOTAL_CLASSES)]
cm_overall_df = pd.DataFrame(cm_overall, index=cm_100_labels_row, columns=cm_100_labels_col)
cm_overall_df.to_excel(excel_writer, sheet_name='100_Class_Overall_CM')

accuracies_table = np.zeros((2, N_ORIGINAL_CLUSTERS))

for i in range(N_ORIGINAL_CLUSTERS):
    target_original_cluster_id = i
    
    y_task1 = (y_composite_labels // NUM_CONDITIONS == target_original_cluster_id).astype(int)

    acc = get_mean_cv_accuracy_for_binary_task(X_all_embeddings, y_task1)
    accuracies_table[0, i] = acc

for i in range(N_ORIGINAL_CLUSTERS):
    target_original_cluster_id = i

    mask_cluster_i = (y_composite_labels // NUM_CONDITIONS == target_original_cluster_id)
    X_cluster_i = X_all_embeddings[mask_cluster_i]
    y_composite_cluster_i = y_composite_labels[mask_cluster_i]

    y_task2 = (y_composite_cluster_i % NUM_CONDITIONS).astype(int) 

    acc = get_mean_cv_accuracy_for_binary_task(X_cluster_i, y_task2)
    accuracies_table[1, i] = acc

table_row_names = ["Cluster_vs_Others_Acc", "Within_Cluster_Cond0_vs_Cond1_Acc"]
table_col_names = [f"Cluster_{i}" for i in range(N_ORIGINAL_CLUSTERS)]
accuracies_df = pd.DataFrame(accuracies_table, index=table_row_names, columns=table_col_names)

accuracies_df.to_excel(excel_writer, sheet_name='Cluster_Accuracy_Summary_2x50')
excel_writer.close()
```

### Rationale for Single Scaling Factor

One of the reviewers expressed concern regarding the `Scale` augmentation, specifically whether applying a single scaling factor uniformly across the x, y, and z coordinates of a smaller mouse could adequately represent the keypoints of a larger mouse. To validate this isotropic scaling approach, we analyzed the distribution of normalized growth ratios for all body segments within our male and female mouse groups. The observation that these distributions are tightly concenrated around 1.0 suggests that body segments generally grow proportionally, thereby supporting our use of a single scaling factor. The code snippet below demonstrates our analysis of these body segment growth ratios. The complete code is available in the `/augmentation/validation` section of our repository. 

```python 
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt

excel_file_path = '...'
BASE_PATH_MALE = '...'
BASE_PATH_FEMALE = '...'

NUM_MALE_MICE = 22
NUM_FEMALE_MICE = 24
WEEKS = ['pre', 'post']
SEXES = ['male', 'female']

KEYPOINT_INDICES_FOR_SEGMENTS = [(0, 1), (1, 3), (2, 3), (3, 6), (3, 7), (2, 4), (2, 5), (2, 8)]
NUM_SEGMENTS = len(KEYPOINT_INDICES_FOR_SEGMENTS)
NEW_SEGMENT_NAMES = [
    "nose-head",
    "head-body_center",
    "body_center-anus",
    "body_center-left_forelimb",
    "body_center-right_forelimb",
    "anus-left_hindlimb",
    "anus-right_hindlimb",
    "anus-tail"
]

REF_SEGMENT_NAME = "body_center-anus"
REF_SEGMENT_IDX = NEW_SEGMENT_NAMES.index(REF_SEGMENT_NAME)

SEGMENT_NAMES = NEW_SEGMENT_NAMES[:]
SEGMENT_NAMES[REF_SEGMENT_IDX] += "_REF"

all_lengths = [[ [[] for _ in range(NUM_SEGMENTS)] for _ in range(len(WEEKS))] for _ in range(len(SEXES))]

for sex_idx, sex_label in enumerate(SEXES):
    num_mice = NUM_MALE_MICE if sex_label == 'male' else NUM_FEMALE_MICE
    base_path = BASE_PATH_MALE if sex_label == 'male' else BASE_PATH_FEMALE
    ctrl_label = "Male_CTRL" if sex_label == 'male' else "Female_CTRL"

    for week_idx, week_label in enumerate(WEEKS):
        for mouse_num in range(1, num_mice + 1):
            file_name = f"{week_label}_{ctrl_label} ({mouse_num}).csv"
            file_path = os.path.join(base_path, file_name)
            motion_df = pd.read_csv(file_path, header=None)
            data_df = motion_df.iloc[1:]

            segmentation_file_path  = f"..._{sex_label}_" + ('0' if week_label == 'pre' else '1') + f"wk_ctrl_mouse_{mouse_num}.csv"
            segmentation_df = pd.read_csv(segmentation_file_path)

            cluster_1_bouts = segmentation_df[segmentation_df['cluster'] == 1]
          
            offset = 900
            valid_indices = []
            for _, row in cluster_1_bouts.iterrows():
                start_frame_with_offset = int(row['start_frame']) + offset
                end_frame_with_offset = int(row['end_frame']) + offset
                valid_indices.extend(range(start_frame_with_offset, end_frame_with_offset + 1))
            
            final_indices_to_use = sorted(list(set(valid_indices)))
            final_indices_to_use = [i for i in final_indices_to_use if i in data_df.index]

            filtered_data_df = data_df.loc[final_indices_to_use]

            mouse_segment_lengths_all_frames_list = []
            for kp_pair in KEYPOINT_INDICES_FOR_SEGMENTS:
                j1, j2 = kp_pair
                x1_coords = filtered_data_df.iloc[:, 3*j1].values.astype(float)
                y1_coords = filtered_data_df.iloc[:, 3*j1 + 1].values.astype(float)
                z1_coords = filtered_data_df.iloc[:, 3*j1 + 2].values.astype(float)
                x2_coords = filtered_data_df.iloc[:, 3*j2].values.astype(float)
                y2_coords = filtered_data_df.iloc[:, 3*j2 + 1].values.astype(float)
                z2_coords = filtered_data_df.iloc[:, 3*j2 + 2].values.astype(float)
                segment_lengths = np.sqrt(
                    (x1_coords - x2_coords)**2 +
                    (y1_coords - y2_coords)**2 +
                    (z1_coords - z2_coords)**2
                )
                mouse_segment_lengths_all_frames_list.append(segment_lengths)

            mouse_frames_data_array = np.array(mouse_segment_lengths_all_frames_list).T
            mean_lengths_for_mouse = np.nanmean(mouse_frames_data_array, axis=0)

            for seg_idx in range(NUM_SEGMENTS):
                all_lengths[sex_idx][week_idx][seg_idx].append(mean_lengths_for_mouse[seg_idx])

normalized_growth_ratios = [[[] for _ in range(NUM_SEGMENTS)] for _ in range(len(SEXES))]

for sex_idx, sex_label in enumerate(SEXES):
    num_mice_in_sex = 0
    num_mice_in_sex = len(all_lengths[sex_idx][0][0])

    for mouse_idx in range(num_mice_in_sex):
        ref_seg_pre = all_lengths[sex_idx][0][REF_SEGMENT_IDX][mouse_idx]
        ref_seg_post = all_lengths[sex_idx][1][REF_SEGMENT_IDX][mouse_idx]
        growth_ratio_ref_seg = ref_seg_post / ref_seg_pre

        for seg_idx in range(NUM_SEGMENTS):
            seg_j_pre = all_lengths[sex_idx][0][seg_idx][mouse_idx]
            seg_j_post = all_lengths[sex_idx][1][seg_idx][mouse_idx]
            growth_ratio_seg_j = seg_j_post / seg_j_pre
            normalized_growth_ratios[sex_idx][seg_idx].append(growth_ratio_seg_j / growth_ratio_ref_seg)

with pd.ExcelWriter(excel_file_path) as writer:
    for seg_idx, original_seg_name_in_SEGMENT_NAMES in enumerate(SEGMENT_NAMES):
        seg_name_clean = NEW_SEGMENT_NAMES[seg_idx]

        for sex_idx, sex_label in enumerate(SEXES):
            segment_data_for_this_sex = []
            current_num_mice_this_sex = NUM_MALE_MICE if sex_label == 'male' else NUM_FEMALE_MICE

            for mouse_idx_in_sex_group in range(current_num_mice_this_sex):
                mouse_id = f"{sex_label}_mouse_{mouse_idx_in_sex_group+1}"
                len_pre = all_lengths[sex_idx][0][seg_idx][mouse_idx_in_sex_group]
                len_post = all_lengths[sex_idx][1][seg_idx][mouse_idx_in_sex_group]
                growth_ratio_individual = len_post / len_pre
                norm_growth_ratio = normalized_growth_ratios[sex_idx][seg_idx][mouse_idx_in_sex_group]
                segment_data_for_this_sex.append({
                    'Mouse_ID': mouse_id,
                    'Segment': seg_name_clean,
                    'Pre_Length': len_pre,
                    'Post_Length': len_post,
                    'Segment_Growth_Ratio': growth_ratio_individual,
                    'Normalized_Growth_Ratio': norm_growth_ratio
                })

            if segment_data_for_this_sex:
                df_sex_segment = pd.DataFrame(segment_data_for_this_sex)
                sheet_name_prefix = sex_label
                clean_seg_part_for_sheet = seg_name_clean.replace("/", "-").replace("\\", "-")
                sheet_name = f"{sheet_name_prefix}_{clean_seg_part_for_sheet}"
                sheet_name = sheet_name[:31]
                df_sex_segment.to_excel(writer, sheet_name=sheet_name, index=False)

    raw_lengths_data_long_format = []
    for sex_idx, sex_label in enumerate(SEXES):
        current_num_mice_this_sex = NUM_MALE_MICE if sex_idx == 0 else NUM_FEMALE_MICE
        for mouse_num_overall in range(current_num_mice_this_sex):
            mouse_id = f"{sex_label}_mouse_{mouse_num_overall+1}"
            for week_idx, week_label in enumerate(WEEKS):
                for seg_idx_raw, seg_name_clean_raw in enumerate(NEW_SEGMENT_NAMES):
                    length = all_lengths[sex_idx][week_idx][seg_idx_raw][mouse_num_overall]
                    raw_lengths_data_long_format.append({
                        'Mouse_ID': mouse_id,
                        'Sex': sex_label,
                        'Week': week_label,
                        'Segment': seg_name_clean_raw,
                        'Length': length
                    })
    df_raw_lengths_long = pd.DataFrame(raw_lengths_data_long_format)
    df_raw_lengths_long.to_excel(writer, sheet_name='all_raw_lengths_long_format', index=False)
```

## Analyze Behavioral Phenotypes with CLOSER Framework

Behavioral phenotypes in CLOSER are represented as syllable usage frequencies and transition probabilities.

### Frequency

For the analysis of behavioral syllable usage frequencies, first, import the `frequency` module:

```python
from analysis.frequency import *
```

This module identifies down- and up-regulated behavioral syllables after treatments. Three functions are defined within this module.

#### 1. `draw_histogram`

This function divides each motion sequence into 5-minute-long time bins and analyzes the alteration in behavioral syllable usage frequency in each bin. The following dictionary specifies the clusters to be analyzed:

```python
target_clusters_list = [
    [],
    [[30], [6], [25], [0], [16], [31]],
    [[46], [24], [16], [7], [41]],
    [[29], [24], [16], [36], [11], [20], [37], [49], [7], [42], [27], [41], [25]],
    [[20], [45]]
]
```

Call `draw_histogram` for each week:

```python
for week in range(1, 5):
    draw_histogram(
        segmentation_df_dir_without_extension='/data/segmentation_df',
        num_of_mice=12,
        target_week=week,
        target_clusters=target_clusters_list[week],
        num_of_bins=4,
        CTRL_save_dir=f'/results/histograms_{week}wk_clusters_ctrl.csv',
        CUMS_save_dir=f'/results/histograms_{week}wk_clusters_cums.csv',
        p_value_save_dir=f'/results/p_values_{week}wk_clusters.csv'
    )
```

#### 2. `show_normalized_table_by_frequency_with_normalization`

This function normalizes the fold changes of behavioral syllable usage by the control group values. The normalized values will help identify up- or down-regulated syllables. Specify the parameters:

| Parameter                         | Description                                            |
|-----------------------------------|--------------------------------------------------------|
| normalized_table_save_dir         | Path to save the normalized table (`normalized_table.csv`) |
| averaged_normalized_table_save_dir| Path to save the averaged normalized table             |
| p_values_df_save_dir              | Path to save the p-values file                         |

Call the function:

```python
for week in range(1, 5):
    show_normalized_table_by_frequency_with_normalization(
        segmentation_df_dir_without_extension='/data/segmentation_df',
        normalized_table_save_dir=f'/results/normalized_table_{week}wk.csv',
        averaged_normalized_table_save_dir=f'/results/averaged_normalized_table_{week}wk.csv',
        ctrl_normalized_table_save_dir=f'/results/ctrl_normalized_table_{week}wk.csv',
        ctrl_averaged_normalized_table_save_dir=f'/results/ctrl_averaged_normalized_table_{week}wk.csv',
        p_values_df_save_dir=f'/results/p_values_{week}wk.csv',
        to_exclude=[1],
        num_of_clusters=50,
        week=week,
        num_of_mice=12
    )
```

### Transition Analysis

To analyze differences in transition probabilities between syllables, first import the `transition` module:

```python
from analysis.transition import *
```

Use the following function to inspect transition differences between two weeks, generating a graph where red edges show increased transitions and blue edges show decreased transitions:

```python
inspect_transition_between_clusters_two_weeks(
    graph_save_dir='/results/transition_graph_CTRL_vs_CUMS_wk4.jpeg',
    segmentation_df_dir_without_extension='/data/segmentation_df',
    mean_points_df_dir='/data/mean_points.csv',
    embedding_dim=128,
    num_of_weeks=5,
    num_of_mice=12,
    num_of_clusters=50,
    week1=4,
    week2=4,
    ctrl1=True,
    ctrl2=False
)
```

### SHAP Analysis

To perform SHAP (SHapley Additive exPlanations) analysis, import the SHAP module:

```python
from analysis.SHAP import *
```

SHAP provides two visualization options: summary and beeswarm plots.

#### 1. SHAP Summary Plot

```python
get_SHAP_summary_plot(
  data_generating_function=make_data_for_classification_between_CTRL_and_CUMS_without_stride_with_segment_with_0wk,
  segmentation_df_dir_without_extension='/data/segmentation_df', 
  num_of_weeks=5,
  num_of_mice=12,
  num_of_clusters=50, 
  num_of_bins=4,
  group_labels=['CTRL ' + str(week) for week in range(1, 5)] + ['CUMS ' + str(week) for week in range(1, 5)],
  save_dir='/results/SHAP_analysis_summary_plot_by_frequency.jpeg'
)
```

#### 2. SHAP Beeswarm Plot

```python
get_SHAP_beeswarm_plot(
  data_generating_function=make_data_for_classification_between_CTRL_and_CUMS_without_stride_with_segment_with_0wk,
  segmentation_df_dir_without_extension='/data/segmentation_df', 
  num_of_weeks=5,
  num_of_mice=12,
  num_of_clusters=50, 
  num_of_bins=4,
  group_labels=['CTRL ' + str(week) for week in range(1, 5)] + ['CUMS ' + str(week) for week in range(1, 5)],
  save_dir_without_extension='/results/SHAP_analysis_beeswarm_plot_by_frequency'
)
```

### Kinematics Analysis

CLOSER allows kinematic feature extraction as it processes motion sequences. First, import the kinematics module:

```python
from analysis.kinematics import *
```

Three functions are defined for kinematic feature extraction:

#### 1. Extract Features of Each Cluster

This function calculates speed, average body height, and distance to the center for each behavioral syllable:

```python
extract_features_of_each_cluster(
    mean_points_df_dir='/data/mean_points.csv',
    embedding_dim=128,
    pose_data_dir=pose_data_dir,
    ctrl_pose_data_dir=ctrl_pose_data_dir,
    total_frames=36000,
    erase_time=900,
    frame_level_clustering_df_dir_without_extension='/data/frame_level_clustering_df',
    feature_df_save_dir='/results/feature_df.csv',
    num_of_weeks=5,
    num_of_mice=12,
    num_of_clusters=50
)
```

#### 2. Find Distribution of State Duration

This function calculates the average length (in frames) of each behavioral syllable:

```python
find_distribution_of_state_duration(
    num_of_weeks=5,
    num_of_mice=12,
    segmentation_df_dir_without_extension='/data/segmentation_df',
    state_duration_save_dir='/results/state_duration_df.csv'
)
```
