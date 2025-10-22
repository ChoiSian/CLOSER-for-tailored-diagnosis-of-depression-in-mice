from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from augmentation.augmentation import * 
from model.read_data import * 
from model.MoCo import * 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

NUM_JOINTS = 9
JOINT_SIZE = 3
INPUT_LENGTH = 10

class EarlyStopping:
  def __init__(self, path, patience = 5, verbose = True, delta = 0):
    self.patience = patience
    self.verbose = verbose
    self.counter = 0
    self.best_score = None
    self.early_stop = False
    self.val_loss_min = np.inf
    self.delta = delta
    self.path = path

  def __call__(self, val_loss, model):
    score = -val_loss
    if self.best_score is None:
      self.best_score = score
      self.save_checkpoint(val_loss, model)
    elif score < self.best_score + self.delta:
      self.counter += 1
      print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
      if self.counter >= self.patience:
        self.early_stop = True
    else:
      self.best_score = score
      self.save_checkpoint(val_loss, model)
      self.counter = 0

  def save_checkpoint(self, val_loss, model):
    if self.verbose:
      print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model ...')
    torch.save(model.state_dict(), self.path)
    self.val_loss_min = val_loss

class AverageMeter(object):
  def __init__(self, name, fmt = ':f'):
    self.name = name
    self.fmt = fmt
    self.reset()
  def reset(self):
    self.val = 0
    self.avg = 0
    self.sum = 0
    self.count = 0
  def update(self, val, n = 1):
    self.val = val
    self.sum += val * n
    self.count += n
    self.avg = self.sum / self.count
  def _str__(self):
    fmstr = '{name} {val' + self.fmt + '} ({avg' + self.fmt + '})'
    return fmstr.format(**self.__dict__)

def train_one_epoch_for_moco_model(train_loader, augmentation, model, criterion, optimizer):
  train_loss = AverageMeter('Loss', ':.4e')
  train_loss_list = []
  model.train()
  for input in tqdm(train_loader):
    input = input.float().to(device)
    input1 = augmentation(input)
    input2 = augmentation(input)

    output1, output2, target, cmd_loss = model(input1.float().to(device), input2.float().to(device))
    model.update_ptr(output1.shape[0])
    loss = criterion(output1, target) + criterion(output2, target) + cmd_loss

    batch_size = input.shape[0]
    train_loss.update(loss.item(), batch_size)
    train_loss_list.append(loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

  return train_loss, train_loss_list

def train_for_moco_model(train_loader, validation_loader, train_epochs, augmentation, model, criterion, optimizer, save_dir):
  train_loss_list = []
  train_avg_loss_list, validation_avg_loss_list = [], []

  early_stopping = EarlyStopping(path = save_dir)

  for epoch in range(train_epochs):
    print('epoch %d'%(epoch + 1))

    train_loss, _train_loss_list = train_one_epoch_for_moco_model(train_loader, augmentation,  model, criterion, optimizer)
    for _train_loss in _train_loss_list:
      train_loss_list.append(_train_loss)
    train_avg_loss_list.append(train_loss.avg)

    validation_loss = AverageMeter('Loss', ':.4e')
    model.eval()
    with torch.no_grad():
      for input in tqdm(validation_loader):
        input = input.float().to(device)
        input1 = augmentation(input)
        input2 = augmentation(input)

        output1, output2, target, cmd_loss = model(input1.float().to(device), input2.float().to(device))
        loss = criterion(output1, target) + criterion(output2, target) + cmd_loss

        batch_size = input.shape[0]
        validation_loss.update(loss.item(), batch_size)

    validation_avg_loss_list.append(validation_loss.avg)

    print('train_loss : %.4f, validation_loss : %.4f'%(train_loss.avg, validation_loss.avg))

    plt.plot(train_loss_list)
    plt.show()

    early_stopping(validation_loss.avg, model)
    if early_stopping.early_stop:
      print('Early stopping')
      break

  plt.plot(train_avg_loss_list)
  plt.plot(validation_avg_loss_list)
  plt.show()

  model.load_state_dict(torch.load(early_stopping.path))

def test_for_moco_model(test_loader, augmentation, model, criterion):
  test_loss = AverageMeter('Loss', ':.4e')
  test_loss_list = []

  model.eval()
  with torch.no_grad():
    for input in tqdm(test_loader):
      input = input.float().to(device)
      input1 = augmentation(input)
      input2 = augmentation(input)

      output1, output2, target, cmd_loss = model(input1.float().to(device), input2.float().to(device))
      loss = criterion(output1, target) + criterion(output2, target) + cmd_loss

      test_loss_list.append(loss.item())

      batch_size = input.shape[0]
      test_loss.update(loss.item(), batch_size)

  sns.displot(test_loss_list)
  plt.show
  print('test_loss : %.4f'%test_loss.avg)

def train_and_test(fixposed_data_dir,
                   posed_data_dir,
                   save_dir, 
                   total_frames = 36000, 
                   erase_time = 900, 
                   stride = 1,
                   train_ratio = 0.6, 
                   validation_ratio = 0.2, 
                   augmentation_angle = 1.75,
                   train_epochs = 20,
                   batch_size = 4096,
                   learning_rate = 1e-3
                   ): 
                     
  print('Read the data from the given directory') 
  fixposed_data = read_data(fixposed_data_dir, total_frames, erase_time)
  posed_data = read_data(posed_data_dir, total_frames, erase_time)                   
  X, X_train, X_validation, X_test = process_data(fixposed_data, posed_data, stride = stride, train_ratio = train_ratio, validation_ratio = validation_ratio)
  print() 
                     
  print('Train the CLOSER model') 
  torch.manual_seed(0)
  torch.cuda.manual_seed(0)
  torch.cuda.manual_seed_all(0)
  np.random.seed(0)
  cudnn.benchmark = False
  cudnn.deterministic = True
  random.seed(0)
  
  moco_model = MoCo().to(device)
  augmentation = Augmentation(augmentation_angle = augmentation_angle).to(device)
  criterion = torch.nn.CrossEntropyLoss().to(device)
  optimizer = torch.optim.AdamW(moco_model.parameters(), lr = learning_rate)
  
  train_loader = torch.utils.data.DataLoader(X_train, batch_size = batch_size, shuffle = True, drop_last = True)
  validation_loader = torch.utils.data.DataLoader(X_validation, batch_size = batch_size, shuffle = True, drop_last = True)
  
  train_for_moco_model(train_loader, validation_loader, train_epochs, augmentation, moco_model, criterion, optimizer, save_dir)
  print()
  
  print('Test the CLOSER model') 
  test_loader = torch.utils.data.DataLoader(X_test, batch_size = batch_size, shuffle = True, drop_last = True)
  test_for_moco_model(test_loader, augmentation, moco_model, criterion)
  
  
