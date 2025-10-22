import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns

RECON_LENGTH = 10
PRED_LENGTH = 5
INPUT_LENGTH = RECON_LENGTH + PRED_LENGTH
NUM_JOINTS = 9
JOINT_SIZE = 3

class Encoder(torch.nn.Module):
  def __init__(self, NUM_FEATURES, hidden_size_layer_1, hidden_size_layer_2, dropout_encoder):
    super().__init__()

    self.input_size = NUM_FEATURES
    self.hidden_size = hidden_size_layer_1
    self.hidden_size_2 = hidden_size_layer_2
    self.n_layers = 2
    self.dropout = dropout_encoder
    self.bidirectional = True

    self.encoder_rnn = torch.nn.GRU(input_size = self.input_size, hidden_size = self.hidden_size, num_layers = self.n_layers,
                                    bias = True, batch_first = True, dropout = self.dropout, bidirectional = self.bidirectional)

    self.hidden_factor = (2 if self.bidirectional else 1) * self.n_layers

  def forward(self, inputs):
    outputs_1, hidden_1 = self.encoder_rnn(inputs)
    hidden = torch.cat(([hidden_1[0,...], hidden_1[1,...], hidden_1[2,...], hidden_1[3,...]]), 1)
    return hidden

class Lambda(torch.nn.Module):
  def __init__(self, ZDIMS, hidden_size_layer_1, hidden_size_layer_2, softplus):
    super().__init__()

    self.hid_dim = hidden_size_layer_1 * 4
    self.latent_length = ZDIMS
    self.softplus = softplus

    self.hidden_to_mean = torch.nn.Linear(self.hid_dim, self.latent_length)
    self.hidden_to_logvar = torch.nn.Linear(self.hid_dim, self.latent_length)

    if self.softplus == True:
      self.softplus_fn = torch.nn.Softplus()

  def forward(self, hidden):
    self.mean = self.hidden_to_mean(hidden)
    if self.softplus == True:
      self.logvar = self.softplus_fn(self.hidden_to_logvar(hidden))
    else:
      self.logvar = self.hidden_to_logvar(hidden)

    if self.training:
      std = torch.exp(0.5 * self.logvar)
      eps = torch.randn_like(std)
      return eps.mul(std).add_(self.mean), self.mean, self.logvar
    else:
      return self.mean, self.mean, self.logvar

class Decoder(torch.nn.Module):
  def __init__(self, TEMPORAL_WINDOW, ZDIMS, NUM_FEATURES, hidden_size_rec, dropout_rec):
    super().__init__()

    self.num_features = NUM_FEATURES
    self.sequence_length = TEMPORAL_WINDOW
    self.hidden_size = hidden_size_rec
    self.latent_length = ZDIMS
    self.n_layers = 1
    self.dropout = dropout_rec
    self.bidirectional = True

    self.rnn_rec = torch.nn.GRU(self.latent_length, hidden_size = self.hidden_size, num_layers = self.n_layers,
                                bias = True, batch_first = True, dropout = self.dropout, bidirectional = self.bidirectional)

    self.hidden_factor = (2 if self.bidirectional else 1) * self.n_layers

    self.latent_to_hidden = torch.nn.Linear(self.latent_length, self.hidden_size * self.hidden_factor)
    self.hidden_to_output = torch.nn.Linear(self.hidden_size * (2 if self.bidirectional else 1), self.num_features)

  def forward(self, inputs, z):
    batch_size = inputs.shape[0]

    hidden = self.latent_to_hidden(z)

    hidden = hidden.view(self.hidden_factor, batch_size, self.hidden_size)

    decoder_output, _ = self.rnn_rec(inputs, hidden)
    prediction = self.hidden_to_output(decoder_output)

    return prediction

class Decoder_Future(torch.nn.Module):
  def __init__(self, TEMPORAL_WINDOW, ZDIMS, NUM_FEATURES, FUTURE_STEPS, hidden_size_pred, dropout_pred):
    super().__init__()

    self.num_features = NUM_FEATURES
    self.future_steps = FUTURE_STEPS
    self.sequence_length = TEMPORAL_WINDOW
    self.hidden_size = hidden_size_pred
    self.latent_length = ZDIMS
    self.n_layers = 1
    self.dropout = dropout_pred
    self.bidirectional = True

    self.rnn_pred = torch.nn.GRU(self.latent_length, hidden_size = self.hidden_size, num_layers = self.n_layers,
                                 bias = True, batch_first = True, dropout = self.dropout, bidirectional = self.bidirectional)

    self.hidden_factor = (2 if self.bidirectional else 1) * self.n_layers

    self.latent_to_hidden = torch.nn.Linear(self.latent_length, self.hidden_size * self.hidden_factor)
    self.hidden_to_output = torch.nn.Linear(self.hidden_size * 2, self.num_features)

  def forward(self, inputs, z):
    batch_size = inputs.shape[0]

    hidden = self.latent_to_hidden(z)
    hidden = hidden.view(self.hidden_factor, batch_size, self.hidden_size)

    inputs = inputs[:, :self.future_steps, :]
    decoder_output, _ = self.rnn_pred(inputs, hidden)

    prediction = self.hidden_to_output(decoder_output)

    return prediction

class RNN_VAE(torch.nn.Module):
  def __init__(self,
               TEMPORAL_WINDOW = 10,
               ZDIMS = 4 * 27,
               NUM_FEATURES = 27,
               FUTURE_DECODER = True,
               FUTURE_STEPS = 5,
               hidden_size_layer_1 = 256,
               hidden_size_layer_2 = 256,
               hidden_size_rec = 256,
               hidden_size_pred = 256,
               dropout_encoder = 0,
               dropout_rec = 0,
               dropout_pred = 0,
               softplus = False):
    super().__init__()

    self.FUTURE_DECODER = FUTURE_DECODER
    self.seq_len = TEMPORAL_WINDOW
    self.encoder = Encoder(NUM_FEATURES, hidden_size_layer_1, hidden_size_layer_2, dropout_encoder)
    self.lmbda = Lambda(ZDIMS, hidden_size_layer_1, hidden_size_layer_2, softplus)
    self.decoder = Decoder(self.seq_len, ZDIMS, NUM_FEATURES, hidden_size_rec, dropout_rec)
    if FUTURE_DECODER:
      self.decoder_future = Decoder_Future(self.seq_len, ZDIMS, NUM_FEATURES, FUTURE_STEPS, hidden_size_pred, dropout_pred)

  def forward(self, seq):
    h_n = self.encoder(seq)

    z, mu, logvar = self.lmbda(h_n)
    ins = z.unsqueeze(2).repeat(1, 1, self.seq_len)
    ins = ins.permute(0, 2, 1)

    prediction = self.decoder(ins, z)

    if self.FUTURE_DECODER:
      future = self.decoder_future(ins, z)
      return prediction, future, z, mu, logvar
    else:
      return prediction, z, mu, logvar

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

def reconstruction_loss(x, x_tilde, reduction):
  mse_loss = torch.nn.MSELoss(reduction=reduction)
  rec_loss = mse_loss(x_tilde,x)
  return rec_loss

def future_reconstruction_loss(x, x_tilde, reduction):
  mse_loss = torch.nn.MSELoss(reduction=reduction)
  rec_loss = mse_loss(x_tilde,x)
  return rec_loss

def kullback_leibler_loss(mu, logvar):
  KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
  return KLD

def train_one_epoch_for_vae_model(train_loader, model, optimizer):
  train_loss = AverageMeter('Loss', ':.4e')
  train_loss_list = []
  model.train()
  for input in tqdm(train_loader):
    input = input.float().to(device)

    recon_images, pred_images, latent, mu, logvar = model(input[:, :10, :])
    rec_loss = reconstruction_loss(input[:, :10, :], recon_images, 'sum')
    pred_loss = future_reconstruction_loss(input[:, 10:, :], pred_images, 'sum')
    kl_loss = kullback_leibler_loss(mu, logvar)
    loss = rec_loss + pred_loss + kl_loss

    batch_size = input.shape[0]
    train_loss.update(loss.item(), batch_size)
    train_loss_list.append(loss.item())

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

  return train_loss, train_loss_list

def train_for_vae_model(train_loader, validation_loader, model, optimizer, date, early_stopping_path):
  train_loss_list = []
  train_avg_loss_list, validation_avg_loss_list = [], []

  early_stopping = EarlyStopping(path = ealry_stopping_path + date + '.pt')

  for epoch in range(20):
    print('epoch %d'%(epoch + 1))

    train_loss, _train_loss_list = train_one_epoch_for_vae_model(train_loader, model, optimizer)
    for _train_loss in _train_loss_list:
      train_loss_list.append(_train_loss)
    train_avg_loss_list.append(train_loss.avg)

    validation_loss = AverageMeter('Loss', ':.4e')
    model.eval()
    with torch.no_grad():
      for input in tqdm(validation_loader):
        input = input.float().to(device)

        recon_images, pred_images, latent, mu, logvar = model(input[:, :10, :])
        rec_loss = reconstruction_loss(input[:, :10, :], recon_images, 'sum')
        pred_loss = future_reconstruction_loss(input[:, 10:, :], pred_images, 'sum')
        kl_loss = kullback_leibler_loss(mu, logvar)
        loss = rec_loss + pred_loss + kl_loss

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

def test_for_vae_model(test_loader, model):
  test_loss = AverageMeter('Loss', ':.4e')
  test_loss_list = []

  model.eval()
  with torch.no_grad():
    for input in tqdm(test_loader):
      input = input.float().to(device)

      recon_images, pred_images, latent, mu, logvar = model(input[:, :10, :])
      rec_loss = reconstruction_loss(input[:, :10, :], recon_images, 'sum')
      pred_loss = future_reconstruction_loss(input[:, 10:, :], pred_images, 'sum')
      kl_loss = kullback_leibler_loss(mu, logvar)
      loss = rec_loss + pred_loss + kl_loss

      test_loss_list.append(loss.item())

      batch_size = input.shape[0]
      test_loss.update(loss.item(), batch_size)

  sns.displot(test_loss_list)
  plt.show
  print('test_loss : %.4f'%test_loss.avg)

def same_parameterization(files, latent_vector_files, states):
  labels = []
  latent_vector_cat = np.concatenate(latent_vector_files, axis = 0)
  start_time = time.time()
  hmm_model = hmm.GaussianHMM(n_components = states, covariance_type = 'full', n_iter = 100, verbose = True)
  hmm_model.fit(latent_vector_cat)
  label = hmm_model.predict(latent_vector_cat)

  idx = 0
  for i, file in enumerate(files):
    file_len = latent_vector_files[i].shape[0]
    labels.append(label[idx:idx+file_len])
    idx += file_len
  return labels

def pose_segmentation(files, vame_labels_save_dir, num_clusters = 50):
  model = load_model()
  latent_vectors = embedd_latent_vectors(files, model)
  labels = same_parameterization(files, latent_vectors, num_clusters)
  for idx, file in enumerate(files):
    vame_labels = pd.DataFrame(labels[idx])
    vame_labels.to_csv(vame_labels_save_dir + str(idx + 1) + '.csv')
