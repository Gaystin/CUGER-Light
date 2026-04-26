import os
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader


from models.EGCN import LightGNN
import utils
from dataset import BuildingDataset, preprocess

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

root_dir = "example"
prep_dir = "data/prep"

save_dir = "data/train"
os.makedirs(save_dir, exist_ok=True)

preprocess (root_dir, prep_dir)

dataset = BuildingDataset(prep_dir)

total_len = len(dataset)
train_size = int(0.7 * total_len)
val_size = int(0.15 * total_len)
test_size = total_len - train_size - val_size

train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
    dataset, [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

test_indices = test_dataset.indices

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=16)
test_loader = DataLoader(test_dataset, batch_size=16)

model = LightGNN(
    in_features=9,
    hidden_features=128,
    out_features=1,
    edge_dim=1
).to(device)

epoch = 100

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
loss_fn = nn.HuberLoss(delta=1.0).to(device)  

best_model = utils.train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    loss_fn,
    device,
    num_epochs=100,
    save_dir=save_dir
)

test_metrics = utils.test_model(
    model,
    test_loader,
    dataset.df_scaler,
    device,
    best_model,
)
