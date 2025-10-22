import numpy as np 
import pandas as pd
import random 
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import Dataset
from tqdm import tqdm

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

NUM_JOINTS = 9
JOINT_SIZE = 3
INPUT_LENGTH = 10

class CustomDataset(Dataset):
    def __init__(self, fixposed_data, posed_data, stride = 1):
        self.data = []
        for df1, df2 in zip(fixposed_data, posed_data):
            assert len(df1) == len(df2)
            for i in range(0, len(df1), stride):
                if i + INPUT_LENGTH > len(df1):
                    break
                x1 = df1.iloc[i:i + INPUT_LENGTH].values
                x2 = df2.iloc[i:i + INPUT_LENGTH].values
                self.data.append(np.concatenate((x1, x2), axis=0))
        self.data = torch.tensor(self.data, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def read_data(
        data_dir, 
        total_frames = 36000, 
        erase_time = 900):
  data = []
  for dir in tqdm(data_dir): 
    df = pd.read_csv(dir)
    df = df.iloc[erase_time : total_frames - erase_time]
    data.append(df)
  return data

def process_posed_data_only(
    posed_data, 
    stride = 1
):
    X = []
    for df in posed_data:
        for i in range(0, len(df), stride):
            if i + INPUT_LENGTH > len(df):
                break
            x = df.iloc[i:i + INPUT_LENGTH].values
            X.append(x)
    X = np.array(X)
    return X

def process_data(
        fixposed_data, 
        posed_data, 
        stride = 1, 
        train_ratio = 0.6, 
        validation_ratio = 0.2):
    
    torch.manual_seed(0)
    torch.cuda.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    random.seed(0)
    cudnn.benchmark = False
    cudnn.deterministic = True

    dataset = CustomDataset(fixposed_data, posed_data, stride)

    total_size = len(dataset)
    indices = torch.randperm(total_size).tolist()
    train_size = int(train_ratio * total_size)
    validation_size = int(validation_ratio * total_size)

    train_dataset = torch.utils.data.Subset(dataset, indices[:train_size])
    validation_dataset = torch.utils.data.Subset(dataset, indices[train_size:train_size + validation_size])
    test_dataset = torch.utils.data.Subset(dataset, indices[train_size + validation_size:])

    print(f'train_set_size : {len(train_dataset)}, validation_set_size : {len(validation_dataset)}, test_set_size : {len(test_dataset)}')
    return dataset.data, train_dataset, validation_dataset, test_dataset
