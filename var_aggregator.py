import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GraphAggregation(nn.Module):
    def __init__(self, hidden_dim, f_adj, b_adj, order=2):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.f_adj = nn.Parameter(f_adj, requires_grad=True)
        self.b_adj = nn.Parameter(b_adj, requires_grad=True)

        self.param_attn = ParameterAttentionLayer(self.hidden_dim, 64)
        self.graph_conv = GraphConv(self.hidden_dim, order)
        self.graph_attn = ParameterAttentionLayer(self.hidden_dim, 64)

    def forward(self, x):
        # Apply softmax along dim 0 so that columns sum to 1
        f_adj = F.softmax(self.f_adj, dim=0)
        b_adj = F.softmax(self.b_adj, dim=0)

        # Apply parameter attention on the C channel
        # Expect the coming tensor to be [B, V, Node, Hidden_dim]
        x = self.param_attn(x)
        x = self.graph_conv(x, f_adj, b_adj)

        # From [B, 2, H*W, C, D] to [B, 2, H*W*C*D] to [B, H*W, C, D]
        x = x.permute(0, 2, 3, 1, 4)
        x = self.graph_attn(x).sum(axis=-2)
        return x

class ParameterAttentionLayer(nn.Module):
    def __init__(self, in_features, k=64):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Linear(in_features, k),
            nn.LeakyReLU()
        )
        self.layer2 = nn.Linear(k, 1)

    def forward(self, inputs):
        """
        inputs: Tensor of shape (..., N, in_features)
        """
        # Pass through the linear layers
        alpha = self.layer2(self.layer1(inputs))
        
        # Softmax along axis -2 (equivalent to axis=-2 in TF)
        alpha = F.softmax(alpha, dim=-2)
        
        # Element-wise multiplication with broadcasting
        outputs = inputs * alpha
        return outputs

class GraphConv(nn.Module):
    def __init__(self, hidden_dim, order=2):
        super().__init__()

        self.dgcn_1 = DGCN(hidden_dim, hidden_dim, order=order)
        self.dgcn_2 = DGCN(hidden_dim, hidden_dim, order=order)

    def forward(self, x, f_adj, b_adj):
        # Incoming [B, H*W, C, D]
        x1 = self.dgcn_1(x, f_adj, b_adj)
        x2 = self.dgcn_2(x + x1, f_adj, b_adj)
        x = torch.cat([x1.unsqueeze(1), x2.unsqueeze(1)], dim=1)
        return x
        
class DGCN(nn.Module):
    """
    Neural network block that applies a diffusion graph convolution to sampled location
    """
    def __init__(self, in_channels, out_channels, order, activation = 'relu'):
        """
        :param in_channels: Number of time step.
        :param out_channels: Desired number of output features at each node in
        each time step.
        :param order: The diffusion steps.
        """
        super().__init__()
        self.order = order
        self.activation = activation
        self.num_matrices = 2 * self.order + 1
        self.Theta1 = nn.Parameter(torch.FloatTensor(in_channels * self.num_matrices, out_channels))
        self.bias = nn.Parameter(torch.FloatTensor(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.Theta1.shape[1])
        self.Theta1.data.uniform_(-stdv, stdv)
        stdv1 = 1. / math.sqrt(self.bias.shape[0])
        self.bias.data.uniform_(-stdv1, stdv1)

    def _concat(self, x, x_):
        x_ = x_.unsqueeze(0)
        return torch.cat([x, x_], dim=0)

    def forward(self, x, f_adj, b_adj):
        supports = []
        supports.append(f_adj)
        supports.append(b_adj)

        B, V, C, D = x.shape # Record the original shape
        x = x.reshape([-1, C, D])
        batch_size, num_node, input_size = x.shape
        x0 = x.permute(1, 2, 0).reshape([num_node, input_size * batch_size])
        x = torch.unsqueeze(x0, 0)
        for support in supports:
            x1 = torch.mm(support, x0)
            x = self._concat(x, x1)
            for k in range(2, self.order + 1):
                x2 = 2 * torch.mm(support, x1) - x0
                x = self._concat(x, x2)
                x1, x0 = x2, x1

        x = x.reshape([self.num_matrices, num_node, input_size, batch_size]).permute(3, 1, 2, 0).reshape([batch_size, num_node, input_size * self.num_matrices])
        x = torch.matmul(x, self.Theta1) + self.bias # ([B*, C, D*M] -> [B*, C, D])

        # Reshape back
        x = x.reshape([B, V, C, D])

        return x