import torch
import torch.nn as nn

class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.5):
        super(GRUModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Bidirectional GRU
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        # 5个独立的分类头，分别对应 5, 10, 20, 40, 60 tick 的预测
        # 输入是 hidden_dim * 2 (因为是双向)
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 3) # 3 classes: 0(Down), 1(Flat), 2(Up)
            ) for _ in range(5)
        ])
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        
        # GRU output: (batch_size, seq_len, hidden_dim * 2)
        out, _ = self.gru(x)
        
        # 取最后一个时间步的输出
        last_step = out[:, -1, :] # (batch_size, hidden_dim * 2)
        
        # 通过5个头
        outputs = []
        for head in self.heads:
            outputs.append(head(last_step))
            
        # Stack results: (batch_size, 5, 3)
        return torch.stack(outputs, dim=1)

if __name__ == '__main__':
    # 测试模型
    model = GRUModel(input_dim=25)
    x = torch.randn(32, 100, 25)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}") # Should be (32, 5, 3)
