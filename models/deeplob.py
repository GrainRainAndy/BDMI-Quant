import torch
import torch.nn as nn

class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(TemporalAttention, self).__init__()
        self.fc = nn.Linear(hidden_dim, 1)
        
    def forward(self, x):
        # x: (Batch, SeqLen, HiddenDim)
        # Calculate attention scores
        scores = self.fc(torch.tanh(x)) # (Batch, SeqLen, 1)
        weights = torch.softmax(scores, dim=1) # (Batch, SeqLen, 1)
        
        # Weighted sum
        context = torch.sum(x * weights, dim=1) # (Batch, HiddenDim)
        return context

class DeepLOB(nn.Module):
    def __init__(self, input_dim=25, num_classes=3, hidden_dim=64, num_layers=1, use_attention=True, dropout=0.1):
        super(DeepLOB, self).__init__()
        self.use_attention = use_attention
        self.hidden_dim = hidden_dim
        
        # 适配版 DeepLOB: 
        # 我们不强行重塑为 (10, 2) 的图像，因为我们有额外的特征
        # 我们使用 1D CNN 在时间维度上提取特征，同时通道数 = input_dim
        
        # Conv Block 1
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels=input_dim, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool1d(2), # 100 -> 50
            nn.Dropout(dropout)
        )
        
        # Conv Block 2
        self.conv2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool1d(2), # 50 -> 25
            nn.Dropout(dropout)
        )
        
        # Conv Block 3
        self.conv3 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.01),
            nn.MaxPool1d(2), # 25 -> 12
            nn.Dropout(dropout)
        )
        
        # Inception Module (简化版)
        # 这里的输入是 (Batch, 64, 12)
        self.inception = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=1, padding=0),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Dropout(dropout)
        )
        
        # LSTM
        # 输入序列长度为 12，特征维度 64
        # 增加 hidden_dim 和 num_layers 参数支持
        self.lstm = nn.LSTM(input_size=64, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if dropout > 0 else 0)
        
        # Attention
        if self.use_attention:
            self.attention = TemporalAttention(hidden_dim=hidden_dim)
        
        # Output Heads (5个头)
        self.heads = nn.ModuleList([
            nn.Linear(hidden_dim, num_classes) for _ in range(5)
        ])
        
    def forward(self, x):
        # x shape: (Batch, 100, Features)
        # Conv1d 需要 (Batch, Channels, Length)
        x = x.permute(0, 2, 1) # -> (Batch, Features, 100)
        
        x = self.conv1(x) # -> (Batch, 16, 50)
        x = self.conv2(x) # -> (Batch, 32, 25)
        x = self.conv3(x) # -> (Batch, 64, 12)
        
        x = self.inception(x) # -> (Batch, 64, 12)
        
        # LSTM 需要 (Batch, Length, Features)
        x = x.permute(0, 2, 1) # -> (Batch, 12, 64)
        
        out, _ = self.lstm(x) # out: (Batch, 12, HiddenDim)
        
        if self.use_attention:
            # 使用 Attention 聚合所有时间步的信息
            feature_vector = self.attention(out) # (Batch, HiddenDim)
        else:
            # 取最后一个时间步
            feature_vector = out[:, -1, :] # (Batch, HiddenDim)
        
        # Heads
        outputs = []
        for head in self.heads:
            outputs.append(head(feature_vector))
            
        return torch.stack(outputs, dim=1)

if __name__ == '__main__':
    model = DeepLOB(input_dim=25)
    x = torch.randn(32, 100, 25)
    y = model(x)
    print(f"Input: {x.shape}")
    print(f"Output: {y.shape}") # (32, 5, 3)
