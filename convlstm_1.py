import torch
import torch.nn as nn

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super().__init__()
        self.hidden_dim = hidden_dim
        padding = kernel_size // 2

        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=padding, bias=True)

        # Peephole connections
        self.Wci = nn.Parameter(torch.zeros(1, hidden_dim, 1, 1))
        self.Wcf = nn.Parameter(torch.zeros(1, hidden_dim, 1, 1))
        self.Wco = nn.Parameter(torch.zeros(1, hidden_dim, 1, 1))

        # Initialize forget gate bias to 1
        with torch.no_grad():
            self.conv.bias[hidden_dim:2 * hidden_dim].fill_(1.0)

    def forward(self, x, h, c):
        """
        x : (B, Cin, H, W)
        h : (B, hidden_dim, H, W)
        c : (B, hidden_dim, H, W)
        """

        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.chunk(gates, 4, dim=1)

        # Peephole gates
        i = torch.sigmoid(i + self.Wci * c)
        f = torch.sigmoid(f + self.Wcf * c)
        g = torch.tanh(g)
        c_next = f * c + i * g
        o = torch.sigmoid(o + self.Wco * c_next)
        h_next = o * torch.tanh(c_next)

        return h_next, c_next


    def init_hidden(self, batch_size, height, width, device):
        h = torch.zeros(batch_size, self.hidden_dim, height, width, device=device)
        c = torch.zeros_like(h)

        return h, c

class EncoderConvLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dims):
        super().__init__()
        self.layers = nn.ModuleList()

        for i, hidden in enumerate(hidden_dims):
            in_dim = (input_dim if i==0 else hidden_dims[i-1])
            self.layers.append(ConvLSTMCell(in_dim, hidden))

    def forward(self, x):
        B, T, C, H, W = x.shape
        h_states, c_states = [], []
        current = x

        for layer in self.layers:
            h,c = layer.init_hidden(B, H, W, x.device)
            outputs=[]
            for t in range(T):
                h,c = layer(current[:,t], h, c)
                outputs.append(h)
            current=torch.stack(outputs, dim=1)
            h_states.append(h)
            c_states.append(c)

        return h_states,c_states

class DecoderConvLSTM(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.cell = ConvLSTMCell(hidden_dim, hidden_dim)

    def forward(self, h, c):
        B, C, H, W = h.shape
        x = torch.zeros_like(h)

        h,c = self.cell(x, h, c)

        return h

class ResidualHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.out = nn.Conv2d(channels, 1, 1)
        self.act = nn.ReLU(inplace=True)

    def forward(self,x):
        residual=x
        x=self.conv1(x)
        x=self.norm1(x)
        x=self.act(x)
        x=self.conv2(x)
        x=self.norm2(x)
        x=self.act(x + residual)
        x=self.out(x)

        return x

class SSTConvLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        self.encoder = EncoderConvLSTM(input_dim=32, hidden_dims=[256, 256, 256])

        # Decoder
        self.decoder = DecoderConvLSTM(hidden_dim=256)

        # Prediction head
        self.head = ResidualHead(256)

    def forward(self,x):
        """
        x: B, 6, 32, 73, 144
        output: B, 1, 73, 144
        """
        h_states, c_states = self.encoder(x)

        # last encoder state
        h = h_states[-1]
        c = c_states[-1]

        # decoder one step
        h = self.decoder(h, c)
        y = self.head(h)

        return y