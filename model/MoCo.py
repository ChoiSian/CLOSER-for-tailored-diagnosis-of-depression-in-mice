from model.ST_GCN import * 

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

NUM_JOINTS = 9
JOINT_SIZE = 3
INPUT_LENGTH = 10

class ProjectionHead(torch.nn.Module):
  def __init__(self, input_dim = 128):
    super().__init__()
    self.linear = torch.nn.Linear(input_dim, input_dim)

  def forward(self, x):
    return self.linear(x)

def loss_kld(inputs, targets):
  inputs = torch.nn.functional.log_softmax(inputs, dim=1)
  targets = torch.nn.functional.softmax(targets, dim=1)
  return torch.nn.functional.kl_div(inputs, targets, reduction = 'batchmean')

class MoCo(torch.nn.Module):
  def __init__(self, K = 16384, dim = 128, m = 0.999, T = 0.07, teacher_T = 0.05, student_T = 0.1, cmd_weight = 1.0, topk = 1024):
    super().__init__()

    self.K = K
    self.m = m
    self.T = T
    self.teacher_T = teacher_T
    self.student_T = student_T
    self.cmd_weight = cmd_weight
    self.topk = topk

    self.encoder_q = AGCNModel()
    self.encoder_k = AGCNModel()
    self.encoder_q_motion = AGCNModel()
    self.encoder_k_motion = AGCNModel()

    self.projection_head_q = ProjectionHead()
    self.projection_head_k = ProjectionHead()
    self.projection_head_q_motion = ProjectionHead()
    self.projection_head_k_motion = ProjectionHead()

    for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
      param_k.data.copy_(param_q.data)
      param_k.requires_grad = False

    for param_q, param_k in zip(self.encoder_q_motion.parameters(), self.encoder_k_motion.parameters()):
      param_k.data.copy_(param_q.data)
      param_k.requires_grad = False

    for param_q, param_k in zip(self.projection_head_q.parameters(), self.projection_head_k.parameters()):
      param_k.data.copy_(param_q.data)
      param_k.requires_grad = False

    for param_q, param_k in zip(self.projection_head_q_motion.parameters(), self.projection_head_k_motion.parameters()):
      param_k.data.copy_(param_q.data)
      param_k.requires_grad = False

    self.register_buffer('queue', torch.randn(dim, K))
    self.queue = torch.nn.functional.normalize(self.queue, dim = 0)
    self.register_buffer('queue_ptr', torch.zeros(1, dtype = torch.long))

    self.register_buffer('queue_motion', torch.randn(dim, K))
    self.queue = torch.nn.functional.normalize(self.queue, dim = 0)
    self.register_buffer('queue_ptr_motion', torch.zeros(1, dtype = torch.long))

  @torch.no_grad()
  def _momentum_update_key_encoder(self):
    for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
      param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    for param_q, param_k in zip(self.encoder_q_motion.parameters(), self.encoder_k_motion.parameters()):
      param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    for param_q, param_k in zip(self.projection_head_q.parameters(), self.projection_head_k.parameters()):
      param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

    for param_q, param_k in zip(self.projection_head_q_motion.parameters(), self.projection_head_k_motion.parameters()):
      param_k.data = param_k.data * self.m + param_q.data * (1. - self.m)

  @torch.no_grad()
  def _dequeue_and_enqueue(self, keys, keys_motion):
    batch_size = keys.shape[0]

    ptr = int(self.queue_ptr)
    self.queue[:, ptr : ptr + batch_size] = keys.T

    ptr_motion = int(self.queue_ptr_motion)
    self.queue_motion[:, ptr_motion : ptr_motion + batch_size] = keys_motion.T

  @torch.no_grad()
  def update_ptr(self, batch_size):
    assert self.K % batch_size == 0
    self.queue_ptr[0] = (self.queue_ptr[0] + batch_size) % self.K
    self.queue_ptr_motion[0] = (self.queue_ptr_motion[0] + batch_size) % self.K

  def forward(self, input1, input2):
    input1_motion = torch.zeros_like(input1[:, :INPUT_LENGTH, :])
    input1_motion[:, :-1, :] = input1[:, INPUT_LENGTH + 1:, :] - input1[:, INPUT_LENGTH:-1, :]

    input2_motion = torch.zeros_like(input2[:, :INPUT_LENGTH, :])
    input2_motion[:, :-1, :] = input2[:, INPUT_LENGTH + 1:, :] - input2[:, INPUT_LENGTH:-1, :]

    input1 = input1[:, :INPUT_LENGTH, :] 
    input2 = input2[:, :INPUT_LENGTH, :] 
    
    q = self.encoder_q(input1)
    q = self.projection_head_q(q)
    q = torch.nn.functional.normalize(q, dim = 1)

    q_motion = self.encoder_q_motion(input1_motion)
    q_motion = self.projection_head_q_motion(q_motion)
    q_motion = torch.nn.functional.normalize(q_motion, dim = 1)

    with torch.no_grad():
      if self.training:
        self._momentum_update_key_encoder()

      k = self.encoder_k(input2)
      k = self.projection_head_k(k)
      k = torch.nn.functional.normalize(k, dim = 1)

      k_motion = self.encoder_k_motion(input2_motion)
      k_motion = self.projection_head_k_motion(k_motion)
      k_motion = torch.nn.functional.normalize(k_motion, dim = 1)

    l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
    l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])

    l_pos_motion = torch.einsum('nc,nc->n', [q_motion, k_motion]).unsqueeze(-1)
    l_neg_motion = torch.einsum('nc,ck->nk', [q_motion, self.queue_motion.clone().detach()])

    lk_neg = torch.einsum('nc,ck->nk', [k, self.queue.clone().detach()])
    lk_neg_motion = torch.einsum('nc,ck->nk', [k_motion, self.queue_motion.clone().detach()])

    lk_neg_topk, topk_idx = torch.topk(lk_neg, self.topk, dim = -1)
    lk_neg_motion_topk, motion_topk_idx = torch.topk(lk_neg_motion, self.topk, dim = -1)

    loss_cmd = loss_kld(torch.gather(l_neg_motion, -1, topk_idx) / self.student_T, lk_neg_topk / self.teacher_T) + \
               loss_kld(torch.gather(l_neg, -1, motion_topk_idx) / self.student_T, lk_neg_motion_topk / self.teacher_T)

    logits = torch.cat([l_pos, l_neg], dim = 1)
    logits_motion = torch.cat([l_pos_motion, l_neg_motion], dim = 1)

    logits /= self.T
    logits_motion /= self.T

    labels = torch.zeros(logits.shape[0], dtype = torch.long).to(device)

    if self.training:
      self._dequeue_and_enqueue(k, k_motion)

    return logits, logits_motion, labels, loss_cmd * self.cmd_weight
