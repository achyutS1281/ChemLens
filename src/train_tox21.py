import torch
import torch.nn.functional as F
import AtmoSightMPNN
import DataLoader
device = torch.device('cuda')
dataset_name = 'Tox21'
dataset, train_loader, test_loader = DataLoader.load_data(dataset_name)
model = AtmoSightMPNN.AtmoSight(node_in=dataset.num_node_features, edge_in=dataset.num_edge_features).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, amsgrad=True)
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
        pred_fda, pred_tox = model(data)
        target_tox = data.y[:, 0].view(-1, 1).float()
        mask_tox = ~torch.isnan(target_tox)
        loss_tox = smooth_binary_cross_entropy(pred_tox[mask_tox], target_tox[mask_tox])
        target_fda = data.y[:, 1].view(-1, 1).float()
        mask_fda = ~torch.isnan(target_fda)
        loss_fda = smooth_binary_cross_entropy(pred_fda[mask_fda], target_fda[mask_fda])
        total_batch_loss = loss_tox + loss_fda
        total_batch_loss.backward()

        optimizer.step()
        total_loss += total_batch_loss.item()
    return total_loss / len(train_loader)

def evaluate_real_performance():
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            pred_fda, pred_tox = model(data)

            # 1. Handle Toxicity NaNs (NR-AR assay)
            target_tox = data.y[:, 0].view(-1, 1).float()
            mask_tox = ~torch.isnan(target_tox)

            # 2. Handle FDA NaNs (If they exist in Tox21)
            target_fda = data.y[:, 1].view(-1, 1).float()  # Assuming FDA is col 1
            mask_fda = ~torch.isnan(target_fda)

            # 3. Calculate losses ONLY on valid entries
            loss_tox = 0
            if mask_tox.any():
                loss_tox = F.binary_cross_entropy(pred_tox[mask_tox], target_tox[mask_tox])

            loss_fda = 0
            if mask_fda.any():
                loss_fda = F.binary_cross_entropy(pred_fda[mask_fda], target_fda[mask_fda])

            # Check if loss_tox or loss_fda are tensors before calling .item()
            # This prevents the specific crash on line 43
            t_loss = (getattr(loss_tox, 'item', lambda: 0)() +
                      getattr(loss_fda, 'item', lambda: 0)())

            test_loss += t_loss

    return test_loss / len(test_loader)
def train():
    print("Starting MPNN Training...")

    for epoch in range(1, 301):
        loss = train_epoch()
        if loss < 0.004:
            break
        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Total Loss: {loss:.4f}")
            print()
    torch.save(model.state_dict(), '../models/AtmoSight_MPNN_Tox21.pth')
    print(evaluate_real_performance())
model.load_state_dict(torch.load('../models/atmoSight_MPNN_Tox21.pth', map_location=device))
print(evaluate_real_performance())
train()