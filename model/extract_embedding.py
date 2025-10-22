from model.read_data import * 
from model.MoCo import * 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

NUM_JOINTS = 9
JOINT_SIZE = 3
INPUT_LENGTH = 10

def _extract_embedding(X, model):
  res = []
  loader = torch.utils.data.DataLoader(X, batch_size = 4096, shuffle = False)
  model.eval()
  for input in tqdm(loader):
    embedding = model.encoder_q(input.float().to(device))
    res.append(embedding.detach().cpu())
  res = torch.cat(res, dim = 0)
  res = np.array(res)
  print(res.shape)
  return res

def extract_embedding(
    data_dir, 
    model_dir, 
    save_dir, 
    stride = 1, 
    total_frames = 36000, 
    erase_time = 900):
      
  print('Read the data from the given directory') 
  data = read_data(data_dir, total_frames, erase_time)
  X = []
  for df in tqdm(data):
    for i in range(0, len(df), stride):
      if i + INPUT_LENGTH > len(df):
        break
      X.append(df.iloc[i:i + INPUT_LENGTH].values)
  X = np.array(X)
  
  moco_model = MoCo().to(device) 
  moco_model.load_state_dict(torch.load(model_dir, weights_only = True))

  print('Extract embedding from the given motion sequence') 
  embedding = _extract_embedding(X, moco_model)
  embedding = pd.DataFrame(embedding)
  embedding.to_csv(save_dir)
  print(embedding.head())
  
