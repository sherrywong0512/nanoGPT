# Small, reproducible CPU baseline for the Learning Lab.
# nanoGPT's train.py fixes torch.manual_seed at 1337 for single-process runs.

eval_interval = 10
eval_iters = 10
log_interval = 1
always_save_checkpoint = True

wandb_log = False

dataset = "shakespeare_char"
gradient_accumulation_steps = 1
batch_size = 8
block_size = 64

n_layer = 2
n_head = 2
n_embd = 64
dropout = 0.0
bias = False

learning_rate = 1e-3
max_iters = 30
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0

decay_lr = True
warmup_iters = 5
lr_decay_iters = 30
min_lr = 1e-4

device = "cpu"
dtype = "float32"
compile = False

