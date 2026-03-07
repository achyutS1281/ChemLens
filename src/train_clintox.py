import torch
import torch.nn.functional as F
import AtmoSightMPNN
import DataLoader
device = torch.device('cuda')
dataset_name = 'ClinTox'
dataset, train_loader, test_loader = DataLoader.load_data(dataset_name)
model = AtmoSightMPNN.AtmoSight(node_in=dataset.num_node_features, edge_in=dataset.num_edge_features).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.01, amsgrad=True)
#Smooths out ground truth to reduce overconfidence when outputting etreme confidence results (1.00 confidence results in a loss of 0.05)
def smooth_binary_cross_entropy(outputs, targets, smoothing=0.1):
    smoothed_targets = targets * (1 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy(outputs, smoothed_targets)
#1 Epoch of training
def train_epoch():
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        data.x = data.x.float()
        data.edge_attr = data.edge_attr.float()
        pred_fda, pred_tox = model(data)
        loss_tox = smooth_binary_cross_entropy(pred_tox, data.y[:, 0].view(-1, 1).float())
        loss_fda = smooth_binary_cross_entropy(pred_fda, data.y[:, 1].view(-1, 1).float())
        loss = loss_tox + loss_fda
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        data.x = data.x + (torch.randn_like(data.x) * 0.01)
    return total_loss / len(train_loader)

def evaluate_real_performance():
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            data.x = data.x.float()
            data.edge_attr = data.edge_attr.float()

            p_fda, p_tox = model(data)

            loss_tox = F.binary_cross_entropy(p_tox, data.y[:, 0].view(-1, 1).float())
            loss_fda = F.binary_cross_entropy(p_fda, data.y[:, 1].view(-1, 1).float())
            test_loss += (loss_tox + loss_fda).item()

    print(f"Validation Loss: {test_loss / len(test_loader):.4f}")
def train():
    print("Starting MPNN Training...")
    for epoch in range(1, 301):
        loss = train_epoch()
        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Total Loss: {loss:.4f}")
            print()

    torch.save(model.state_dict(), 'models/AtomoSight_MPNN.pth')
    evaluate_real_performance()
train()