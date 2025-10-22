import numpy as np 
import torch 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

NUM_JOINTS = 9
JOINT_SIZE = 3
INPUT_LENGTH = 10

class Scale(torch.nn.Module):
  def __init__(self):
    super().__init__()

  def forward(self, x):
    n_batch = x.shape[0]
    scaling_matrix = torch.rand(n_batch, 1, 1).to(device) + 0.5
    x = x * scaling_matrix
    return x

class ChangeStartPoint(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.cropped_length = int(0.6 * INPUT_LENGTH)

  def forward(self, x):
    n_batch = x.shape[0]
    start_point = torch.randint(0, INPUT_LENGTH - self.cropped_length, (n_batch, 1))
    cropped_idx = (start_point + torch.arange(self.cropped_length).view(1, self.cropped_length)).to(device)
    x = x[torch.arange(n_batch).unsqueeze(1), cropped_idx]
    res = torch.nn.functional.interpolate(x.permute(0, 2, 1), INPUT_LENGTH, mode = 'linear').permute(0, 2, 1)
    return res

class ChangeAngle(torch.nn.Module):
  def __init__(self, augmentation_angle):
    super().__init__()
    self.BATCH_SIZE = 4096
    self.CHANGE_NUM = 3
    self.JOINTS = [0, 4, 5, 6, 7, 8]
    self.PARENTS = [(3, 1), (3, 2), (3, 2), (2, 3), (2, 3), (2, 3)]
    self.augmentation_angle = augmentation_angle 
    self.make_list_of_all_permutations()

  def make_list_of_all_permutations(self):
    res1, res2, res3 = [], [], []
    for i in range(6):
      for j in range(i+1, 6):
        for k in range(j+1, 6):
          res1.append([3*i + j for i in [self.JOINTS[i], self.JOINTS[j], self.JOINTS[k]] for j in range(3)])
          res2.append([3*i + j for i in [self.PARENTS[i][0], self.PARENTS[j][0], self.PARENTS[k][0]] for j in range(3)])
          res3.append([3*i + j for i in [self.PARENTS[i][1], self.PARENTS[j][1], self.PARENTS[k][1]] for j in range(3)])
    self.ALL_PERMUTATIONS_JOINTS = torch.from_numpy(np.array(res1)).expand(self.BATCH_SIZE, INPUT_LENGTH, 20, self.CHANGE_NUM * JOINT_SIZE).to(device)
    self.ALL_PERMUTATIONS_PARENTS1 = torch.from_numpy(np.array(res2)).expand(self.BATCH_SIZE, INPUT_LENGTH, 20, self.CHANGE_NUM * JOINT_SIZE).to(device)
    self.ALL_PERMUTATIONS_PARENTS2 = torch.from_numpy(np.array(res3)).expand(self.BATCH_SIZE, INPUT_LENGTH, 20, self.CHANGE_NUM * JOINT_SIZE).to(device)

  def forward(self, x):
    n_batch = x.shape[0]

    idx = torch.randint(0, 20, (n_batch, 1, 1)).expand(n_batch, INPUT_LENGTH, 1).to(device)
    joint_idx = self.ALL_PERMUTATIONS_JOINTS[torch.arange(n_batch).view(n_batch, 1, 1), torch.arange(INPUT_LENGTH).view(1, INPUT_LENGTH, 1), idx].view(n_batch, INPUT_LENGTH, self.CHANGE_NUM * JOINT_SIZE)
    parent_idx1 = self.ALL_PERMUTATIONS_PARENTS1[torch.arange(n_batch).view(n_batch, 1, 1), torch.arange(INPUT_LENGTH).view(1, INPUT_LENGTH, 1), idx].view(n_batch, INPUT_LENGTH, self.CHANGE_NUM * JOINT_SIZE)
    parent_idx2 = self.ALL_PERMUTATIONS_PARENTS2[torch.arange(n_batch).view(n_batch, 1, 1), torch.arange(INPUT_LENGTH).view(1, INPUT_LENGTH, 1), idx].view(n_batch, INPUT_LENGTH, self.CHANGE_NUM * JOINT_SIZE)

    joint = x[torch.arange(n_batch).view(n_batch, 1, 1), torch.arange(INPUT_LENGTH).view(1, INPUT_LENGTH, 1), joint_idx].view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, JOINT_SIZE)
    p1 = x[torch.arange(n_batch).view(n_batch, 1, 1), torch.arange(INPUT_LENGTH).view(1, INPUT_LENGTH, 1), parent_idx1].view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, JOINT_SIZE)
    p2 = x[torch.arange(n_batch).view(n_batch, 1, 1), torch.arange(INPUT_LENGTH).view(1, INPUT_LENGTH, 1), parent_idx2].view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, JOINT_SIZE)

    v1 = p1 - p2
    v2 = joint - p2

    n = torch.cross(v1, v2, dim = 3)
    d = torch.sum(n * joint, dim = 3, keepdim = True)

    angle = torch.acos(torch.sum(v1 * v2, dim = 3, keepdim = True) / (torch.norm(v1, dim = 3, keepdim = True) * torch.norm(v2, dim = 3, keepdim = True)))
    new_angle = angle + self.augmentation_angle * torch.rand(1).to(device) - self.augmentation_angle / 2

    A = torch.cat([n.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, JOINT_SIZE),
                   v1.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, JOINT_SIZE),
                   v2.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, JOINT_SIZE)], dim = 3)
    b = torch.cat([d.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, 1),
                   (torch.sum(v1 * p2, dim = 3, keepdim = True) + torch.norm(v1, dim = 3, keepdim = True) * torch.norm(v2, dim = 3, keepdim = True) * torch.cos(new_angle)).unsqueeze(-1),
                   (torch.sum(v2 * p2, dim = 3, keepdim = True) + torch.norm(v2, dim = 3, keepdim = True) * torch.norm(v2, dim = 3, keepdim = True) * torch.cos(new_angle - angle)).unsqueeze(-1)], dim = 3)
    coord = torch.linalg.solve(A, b).reshape(n_batch, INPUT_LENGTH, self.CHANGE_NUM, JOINT_SIZE)

    v3 = coord - p2

    n2 = torch.cross(v3, n, dim = 3)
    d2 = torch.sum(n2 * coord, dim = 3, keepdim = True)

    angle2 = self.augmentation_angle / 2 * torch.rand(n_batch, 1, self.CHANGE_NUM, 1).to(device) - self.augmentation_angle / 4
    angle2 = torch.cat([angle2 for i in range(INPUT_LENGTH)], dim = 1)

    A2 = torch.cat([n2.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, JOINT_SIZE),
                    v3.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, JOINT_SIZE),
                    n.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, JOINT_SIZE)], dim = 3)
    b2 = torch.cat([d2.view(n_batch, INPUT_LENGTH, self.CHANGE_NUM, 1, 1),
                   (torch.sum(v3 * p2, dim = 3, keepdim = True) + torch.norm(v3, dim = 3, keepdim = True) * torch.norm(v2, dim = 3, keepdim = True) * torch.cos(angle2)).unsqueeze(-1),
                   (torch.sum(n * p2, dim = 3, keepdim = True) + torch.norm(n, dim = 3, keepdim = True) * torch.norm(v2, dim = 3, keepdim = True) * torch.cos(1.57 - angle2)).unsqueeze(-1)], dim = 3)
    coord2 = torch.linalg.solve(A2, b2).reshape(n_batch, INPUT_LENGTH, self.CHANGE_NUM * JOINT_SIZE)

    res = x.clone()
    res[torch.arange(n_batch).view(n_batch, 1, 1), torch.arange(INPUT_LENGTH).view(1, INPUT_LENGTH, 1), joint_idx] = coord2
    res = res.view(n_batch, INPUT_LENGTH, NUM_JOINTS, JOINT_SIZE)
    nan_mask = torch.cat([torch.sum(torch.isnan(res), dim = 3, keepdim = True) for i in range(3)], dim = 3)
    res[nan_mask > 0] = x.view(n_batch, INPUT_LENGTH, NUM_JOINTS, JOINT_SIZE)[nan_mask > 0]

    return res.view(n_batch, INPUT_LENGTH, NUM_JOINTS * JOINT_SIZE)

class ChannelMask(torch.nn.Module):
  def __init__(self):
    super().__init__()

  def forward(self, x):
    n_batch = x.shape[0]
    mask_factor = torch.rand(n_batch)
    x[mask_factor < 0.25, :, ::JOINT_SIZE] = 0
    x[mask_factor > 0.75, :, 1::JOINT_SIZE] = 0
    return x

class Augmentation(torch.nn.Module):
  def __init__(self, augmentation_angle):
    super().__init__()
    self.augmentation = torch.nn.Sequential(
        Scale(),
        ChangeStartPoint(),
        ChangeAngle(augmentation_angle),
        ChannelMask()
    )

  def forward(self, x):
    return torch.cat((self.augmentation(x[:, :INPUT_LENGTH, :]), self.augmentation(x[:, INPUT_LENGTH:, :])), 1)
