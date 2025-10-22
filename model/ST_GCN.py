import numpy as np 
import torch 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

NUM_JOINTS = 9
JOINT_SIZE = 3
INPUT_LENGTH = 10

num_node = 9
self_link = [(i, i) for i in range(num_node)]
inward = [(0, 1), (1, 3), (2, 3), (6, 3), (7, 3), (4, 2), (5, 2), (8, 2)]
outward = [(j, i) for (i, j) in inward]
neighbor = inward + outward

class MakeGraph(torch.nn.Module):
  def __init__(self, labeling_mode = 'spatial'):
    super().__init__()
    self.A = self.get_adjacency_matrix(labeling_mode)
    self.num_node = num_node
    self.self_link = self_link
    self.inward = inward
    self.outward = outward
    self.neighbor = neighbor
  def edge2mat(self, link, num_node):
    A = np.zeros((num_node, num_node))
    for i, j in link:
      A[j, i] = 1
    return A
  def normalize_digraph(self, A):
    D1 = np.sum(A, 0)
    h, w = A.shape
    Dn = np.zeros((w, w))
    for i in range(w):
      if D1[i] > 0:
        Dn[i, i] = D1[i] ** (-1)
    AD = np.dot(A, Dn)
    return AD
  def get_spatial_graph(self, num_node, self_link, inward, outward):
    I = self.edge2mat(self_link, num_node)
    In = self.normalize_digraph(self.edge2mat(inward, num_node))
    Out = self.normalize_digraph(self.edge2mat(outward, num_node))
    A = np.stack((I, In, Out))
    return A
  def get_adjacency_matrix(self, labeling_mode = None):
    if labeling_mode is None:
      return self.A
    if labeling_mode == 'spatial':
      A =  self.get_spatial_graph(num_node, self_link, inward, outward)
    return A

def conv_branch_init(conv, branches):
  weight = conv.weight
  n, k1, k2 = weight.size(0), weight.size(1), weight.size(2)
  torch.nn.init.normal_(weight, 0, (2. / (n * k1 * k2 * branches))**(1/2))
  torch.nn.init.constant_(conv.bias, 0)

def conv_init(conv):
  torch.nn.init.kaiming_normal_(conv.weight, mode = 'fan_out')
  torch.nn.init.constant_(conv.bias, 0)

def bn_init(bn, scale):
  torch.nn.init.constant_(bn.weight, scale)
  torch.nn.init.constant_(bn.bias, 0)

class unit_tcn(torch.nn.Module):
  def __init__(self, in_channels, out_channels, kernel_size = 9, stride = 1):
    super().__init__()
    pad = (kernel_size - 1)//2
    self.conv = torch.nn.Conv2d(in_channels, out_channels, kernel_size = (kernel_size, 1), padding = (pad, 0), stride = (stride, 1))
    self.bn = torch.nn.BatchNorm2d(out_channels)
    self.relu = torch.nn.ReLU()
    conv_init(self.conv)
    bn_init(self.bn, 1)
  def forward(self, x):
    x = self.bn(self.conv(x))
    return self.relu(x)

class unit_gcn(torch.nn.Module):
  def __init__(self, in_channels, out_channels, A, coff_embedding = 4, num_subset = 3):
    super().__init__()
    inter_channels = out_channels // coff_embedding
    self.inter_c = inter_channels
    self.PA = torch.nn.Parameter(torch.from_numpy(A.astype(np.float32)))
    torch.nn.init.constant_(self.PA, 1e-6)
    self.A = torch.autograd.Variable(torch.from_numpy(A.astype(np.float32)), requires_grad = False)
    self.num_subset = num_subset

    self.conv_a = torch.nn.ModuleList()
    self.conv_b = torch.nn.ModuleList()
    self.conv_d = torch.nn.ModuleList()
    for i in range(self.num_subset):
      self.conv_a.append(torch.nn.Conv2d(in_channels, inter_channels, 1))
      self.conv_b.append(torch.nn.Conv2d(in_channels, inter_channels, 1))
      self.conv_d.append(torch.nn.Conv2d(in_channels, out_channels, 1))

    if in_channels != out_channels:
      self.down = torch.nn.Sequential(
          torch.nn.Conv2d(in_channels, out_channels, 1),
          torch.nn.BatchNorm2d(out_channels)
      )
    else:
      self.down = torch.nn.Identity()

    self.bn = torch.nn.BatchNorm2d(out_channels)
    self.soft = torch.nn.Softmax(-2)
    self.relu = torch.nn.ReLU()

    for m in self.modules():
      if isinstance(m, torch.nn.Conv2d):
        conv_init(m)
      elif isinstance(m, torch.nn.BatchNorm2d):
        bn_init(m, 1)
    for i in range(self.num_subset):
      conv_branch_init(self.conv_d[i], self.num_subset)

  def forward(self, x):
    n_batch, channels, frames, points = x.shape
    A = self.A.cuda(x.device)
    A = A + self.PA

    y = None
    for i in range(self.num_subset):
      A1 = self.conv_a[i](x).permute(0, 3, 1, 2).contiguous().view(n_batch, points, self.inter_c * frames)
      A2 = self.conv_b[i](x).view(n_batch, self.inter_c * frames, points)
      A1 = self.soft(torch.matmul(A1, A2) / A1.size(-1))
      A1 = A1 + A[i] 
      A2 = x.view(n_batch, channels * frames, points)
      z = self.conv_d[i](torch.matmul(A2, A1).view(n_batch, channels, frames, points))
      y = z + y if y is not None else z

    y = self.bn(y)
    y += self.down(x)
    return self.relu(y)

class TCN_GCN_unit(torch.nn.Module):
  def __init__(self, in_channels, out_channels, A, stride = 1, residual = True):
    super().__init__()
    self.residual = residual
    self.gcn1 = unit_gcn(in_channels, out_channels, A)
    self.tcn1 = unit_tcn(out_channels, out_channels, stride = stride)
    self.relu = torch.nn.ReLU()
    if not residual:
      pass
    elif (in_channels == out_channels) and (stride == 1):
      self.residual = torch.nn.Identity()
    else:
      self.residual = unit_tcn(in_channels, out_channels, kernel_size = 1, stride = stride)

  def forward(self, x):
    if not self.residual:
      x = self.tcn1(self.gcn1(x))
    else:
      x = self.tcn1(self.gcn1(x)) + self.residual(x)
    return self.relu(x)

class AGCNModel(torch.nn.Module):
  def __init__(self, num_point=NUM_JOINTS, in_channels=JOINT_SIZE):
    super().__init__()

    self.graph = MakeGraph()
    A = self.graph.A

    self.data_bn = torch.nn.BatchNorm1d(in_channels * num_point)
    bn_init(self.data_bn, 1)

    self.layers = torch.nn.Sequential(
        TCN_GCN_unit(JOINT_SIZE, 32, A, residual=False),
        TCN_GCN_unit(32, 32, A),
        TCN_GCN_unit(32, 32, A),
        TCN_GCN_unit(32, 32, A),
        TCN_GCN_unit(32, 64, A, stride=2),
        TCN_GCN_unit(64, 64, A),
        TCN_GCN_unit(64, 64, A),
        TCN_GCN_unit(64, 128, A, stride=2),
        TCN_GCN_unit(128, 128, A),
        TCN_GCN_unit(128, 128, A),
    )

  def forward(self, x):
    n_batch = x.shape[0]

    x = x.permute(0, 2, 1)
    x = self.data_bn(x)
    x = x.reshape(n_batch, NUM_JOINTS, JOINT_SIZE, INPUT_LENGTH)
    x = x.permute(0, 2, 3, 1)
    x = self.layers(x)

    x = torch.nn.functional.avg_pool2d(x, x.size()[2:])
    x = x.view(n_batch, 1, -1).mean(dim = 1)

    return x
