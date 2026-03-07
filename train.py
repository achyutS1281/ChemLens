from captum.attr import Saliency


def explain_molecule(model, data):
    model.eval()
    saliency = Saliency(model)
    # Target=1 because we want to see what caused the "Toxicity" prediction
    # We attribute the prediction to the node features 'x'
    attribution = saliency.attribute(data.x, target=1,
                                     additional_forward_args=(data.edge_index, data.edge_attr, data.batch))

    # Return importance score for each atom
    return attribution.abs().sum(dim=1)

import torch
import torch.nn.functional as F
import AtmoSightMPNN
import DataLoader
device = torch.device('cuda')
dataset, train_loader, test_loader = DataLoader.load_data()
model = AtmoSightMPNN.AtmoSightUltra(node_in=dataset.num_node_features, edge_in=dataset.num_edge_features).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0009, weight_decay=0.01, amsgrad=True)

def smooth_binary_cross_entropy(outputs, targets, smoothing=0.1):
    smoothed_targets = targets * (1 - smoothing) + 0.5 * smoothing
    return F.binary_cross_entropy(outputs, smoothed_targets)
def train_step():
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



# Start training before you leave!
print("Starting MPNN Training...")
for epoch in range(1, 301):
    loss = train_step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch:03d} | Total Loss: {loss:.4f}")
        print()

# Critical: Save the model for your club demo
torch.save(model.state_dict(), 'models/AtomoSight_MPNN.pth')
evaluate_real_performance()