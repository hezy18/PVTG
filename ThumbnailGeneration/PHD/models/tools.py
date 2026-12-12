import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

def init_module(module):
    if hasattr(module, "init_weight"):
        return
    if isinstance(module, (nn.Linear, nn.Embedding)):
        # module.weight.data.normal_(mean=0.0, std=cfg["initializer_range"])
        nn.init.xavier_uniform_(module.weight.data)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)
    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()

def clones(module, N):
    modules = nn.ModuleList([copy.deepcopy(module) for _ in range(N)])
    for module in modules:
        module.apply(init_module)
    return modules

def get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    if activation == "prelu":
        return nn.PReLU()
    if activation == "selu":
        return F.selu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")

class MLP(nn.Module):
    def __init__(self, dims, activation="relu", dropout=0.1) -> None:
        super().__init__()
        # assert num_layers > 1, "this class is intended for multiple linear layers"
        # dims = dims
        num_layers = len(dims) - 1
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)])
        self.activation = get_activation_fn(activation)
        self.do = nn.Dropout(dropout)

    def forward(self, x):
        for idx, layer in enumerate(self.layers):
            x = layer(x)
            if idx != len(self.layers) - 1:
                x = self.activation(x)
                x = self.do(x)
        return x

class InteractionAggregation(nn.Module):
	def __init__(self, x_dim, y_dim, output_dim=1, num_heads=1):
		super(InteractionAggregation, self).__init__()
		
		self.num_heads = num_heads
		self.output_dim = output_dim
		self.w_x = nn.Linear(x_dim, output_dim)
		self.w_y = nn.Linear(y_dim, output_dim)
		self.w_x.apply(init_module)
		self.w_y.apply(init_module)
		if num_heads>0:
			assert x_dim % num_heads == 0 and y_dim % num_heads == 0, \
                "Input dim must be divisible by num_heads!"
			self.head_x_dim = x_dim // num_heads
			self.head_y_dim = y_dim // num_heads
			self.w_xy = nn.Parameter(torch.Tensor(num_heads * self.head_x_dim * self.head_y_dim, 
												output_dim))
			nn.init.xavier_normal_(self.w_xy)

	def forward(self, x, y):
		batch_size, item_num = x.shape[0], x.shape[1]
		output = self.w_x(x) + self.w_y(y)
		if self.num_heads>0:
			head_x = x.view(batch_size, item_num, self.num_heads, self.head_x_dim).flatten(start_dim=0,end_dim=1)
			head_y = y.view(batch_size, item_num, self.num_heads, self.head_y_dim).flatten(start_dim=0,end_dim=1)
			xy = torch.matmul(torch.matmul(head_x.unsqueeze(2), 
                                        self.w_xy.view(self.num_heads, self.head_x_dim, -1)) \
                                .view(-1, self.num_heads, self.output_dim, self.head_y_dim),
                            head_y.unsqueeze(-1)).squeeze(-1)
			xy_reshape = xy.sum(dim=1).view(batch_size,item_num,-1)
			output += xy_reshape
		return output.squeeze(-1)