import torch
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
#Manual atom features getter. (No longer in use)
def get_atom_features(atom):
    return torch.tensor([
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetHybridization().numerator,
        atom.GetIsAromatic(),
        atom.GetMass(),
        atom.GetNoImplicit(),
        atom.GetExplicitValence(),
        atom.GetImplicitValence()
    ], dtype=torch.float)
def load_data(dataset_name='ClinTox'):
    torch.manual_seed(42)
    #ClinTox dataset (Automatic download & processing)
    dataset = MoleculeNet(root='data', name=dataset_name)
    if dataset._data.edge_attr is None:
        print("No bond data")
    else:
        print("Bond data loaded")
    # Train-Test Split
    dataset = dataset.shuffle()
    train_dataset = dataset[:int(len(dataset)*0.8)]
    test_dataset = dataset[int(len(dataset)*0.8):]
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    print(f"Dataset loaded: {len(dataset)} molecules")
    return dataset, train_loader, test_loader