import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool

class EGCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_dim):
        super().__init__(aggr='mean')
        self.lin = nn.Linear(in_channels + edge_dim, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)
        nn.init.kaiming_normal_(self.lin.weight, mode='fan_out', nonlinearity='leaky_relu')

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_j, edge_attr):
        msg = torch.cat([x_j, edge_attr], dim=1)
        return F.leaky_relu(self.lin(msg), 0.1)

class LightGNN(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, edge_dim):
        super().__init__()
        self.conv1 = EGCNConv(in_features, hidden_features, edge_dim)
        self.conv2 = EGCNConv(hidden_features, hidden_features, edge_dim)
        self.conv3 = EGCNConv(hidden_features, hidden_features, edge_dim)
        self.conv4 = EGCNConv(hidden_features, hidden_features, edge_dim)
        self.fc = nn.Sequential(
            nn.Linear(hidden_features, hidden_features),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(hidden_features, out_features)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                nn.init.constant_(m.bias, 0)

    def forward(self, x, edge_index, edge_attr, batch):
        x = self.conv1(x, edge_index, edge_attr)
        x = self.conv1.bn(x)
        x = F.leaky_relu(x, 0.1)
        
        x = self.conv2(x, edge_index, edge_attr)
        x = self.conv2.bn(x)
        x = F.leaky_relu(x, 0.1)
        
        x = self.conv3(x, edge_index, edge_attr)
        x = self.conv3.bn(x)
        x = F.leaky_relu(x, 0.1)

        x = self.conv4(x, edge_index, edge_attr)
        x = self.conv4.bn(x)
        x = F.leaky_relu(x, 0.1)
        
        x = global_mean_pool(x, batch)
        return self.fc(x)
