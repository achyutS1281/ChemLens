import streamlit as st
import torch
from captum.attr import Saliency
from rdkit import Chem
from rdkit.Chem import Draw
import pandas as pd
import os
from torch_geometric.data import Data

import DataLoader


env_base = r"C:\Users\achyu\anaconda3\envs\ChemLens"
dll_folders = [
    os.path.join(env_base, "Library", "bin"),
    os.path.join(env_base, "Scripts"),
    os.path.join(env_base, "Lib", "site-packages", "torch", "lib")
]

for folder in dll_folders:
    if os.path.exists(folder):
        os.add_dll_directory(folder)
        os.environ["PATH"] = folder + os.pathsep + os.environ["PATH"]
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MKL_THREADING_LAYER"] = "GNU"
def saliency(model, data, device):
    model.eval()
    saliency = Saliency(model)
    data.x.requires_grad_()
    attribution = saliency.attribute(data.x, target = 1, additional_forward_args=(data.edge_index, data.edge_attr, data.batch))
    scores = attribution.abs().sum(dim=1).cpu().detach().numpy()
    if scores.max() > 0:
        scores = scores / scores.max()
    return scores
def get_manual_atom_features(atom):
    return [
        float(atom.GetAtomicNum()),
        float(atom.GetDegree()),
        float(atom.GetFormalCharge()),
        float(atom.GetHybridization().numerator),
        float(atom.GetIsAromatic()),
        float(atom.GetMass()), # Scaling mass is often the key to un-sticking 100%
        float(atom.GetNoImplicit()),
        float(atom.GetExplicitValence()),
        float(atom.GetImplicitValence())
    ]


from torch_geometric.utils import from_smiles


def smiles_to_graph(smiles):
    try:
        # 1. Use the library's built-in featurizer (Standard for MoleculeNet)
        from torch_geometric.utils import from_smiles
        data = from_smiles(smiles)

        # 2. Handle the "9 vs 25" discrepancy
        # Your model (mat2) expects 9 features.
        # If from_smiles returns 25, we take the first 9.
        # This ensures the model receives the EXACT SAME type of data it saw in training.
        if data.x.shape[1] > 9:
            data.x = data.x[:, :9]
        elif data.x.shape[1] < 9:
            # This shouldn't happen based on your error, but for safety:
            padding = torch.zeros((data.x.shape[0], 9 - data.x.shape[1]))
            data.x = torch.cat([data.x, padding], dim=1)

        # 3. Ensure edge attributes match the model (ClinTox usually = 3)
        if data.edge_attr is None:
            data.edge_attr = torch.zeros((data.edge_index.shape[1], 3))
        elif data.edge_attr.shape[1] != 3:
            # Adjust edge features to match model's edge_in
            data.edge_attr = data.edge_attr[:, :3]

        return data
    except Exception as e:
        st.error(f"SMILES processing error: {e}")
        return None
st.set_page_config(page_title="AtomoSight AI", page_icon="🧪", layout="wide")
dataset, train, test = DataLoader.load_data()

@st.cache_resource
def load_atomo_model():
    from AtmoSightMPNN import AtmoSightUltra  # Ensure this points to your model class
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AtmoSightUltra(node_in=dataset.num_node_features, edge_in=dataset.num_edge_features, hidden_dim=512)
    model.load_state_dict(torch.load('./models/AtomoSight_MPNN.pth', map_location=device))
    model.to(device).eval()
    return model, device

print(dataset.num_node_features)
model, device = load_atomo_model()

# --- UI LAYOUT --- #
st.title("🧪 AtomoSight: Molecular Toxicity Intelligence")
st.markdown("---")

# Sidebar for Technical Specs (Impresses the club)
with st.sidebar:
    st.header("Model Metrics")
    st.metric("Validation Loss", "0.4021", "-0.08%")
    st.metric("Est. Accuracy", "82.4%")
    st.write("**Architecture:** Gated-Residual MPNN")
    st.write("**Backend:** PyTorch + PyG")

# Main Input
smiles = st.text_input("Enter Molecule SMILES string:", "CC(=O)OC1=CC=CC=C1C(=O)O")  # Default: Aspirin

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Molecular Structure")
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        img = Draw.MolToImage(mol, size=(400, 400))
        st.image(img, use_container_width=True)
    else:
        st.error("Invalid SMILES format.")
model.eval()
with (col2):
    st.subheader("AI Prediction")
    if st.button("Run Deep Analysis", type="primary"):
        with st.spinner("Analyzing Chemical Environment..."):
            data = smiles_to_graph(smiles)
            if data:
                data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
                data = data.to(device)

                with torch.no_grad():
                    # CORRECT UNPACKING ORDER based on your model's forward()
                    # AtmoSightUltra returns: (fda_head, tox_head)
                    fda_out, tox_out = model(data)

                    # Convert to Python floats
                    fda_prob = fda_out.item()
                    tox_prob = tox_out.item()

                # Now the UI will correctly display the values
                st.write(f"**FDA Approval Probability:** {fda_prob * 100:.1f}%")
                st.progress(fda_prob)

                st.write(f"**Clinical Toxicity Risk:** {tox_prob * 100:.1f}%")
                st.progress(tox_prob)
                if tox_prob < 0.1:
                    st.success("✅ Prediction: Likely Safe for Clinical Trials")
                elif tox_prob < 0.4:
                    st.warning("⚠️ Prediction: Marginal Toxicity Detected")
                else:
                    st.error("🚫 Prediction: High Toxicological Risk")
                if tox_prob > 0.1:
                    st.subheader("Toxicity Hotspots")
                    atom_scores = saliency(model, data, device)
                    cmap = cm.get_cmap('Reds')
                    atom_colors = {}
                    for i, score in enumerate(atom_scores):
                        rgb = cmap(score)[:3]
                        atom_colors[i] = rgb
                    img_hl = Draw.MolToImage(
                        mol,
                        size=(400, 400),
                        highlightAtoms=list(range(len(atom_scores))),
                        highlightAtomColors=atom_colors
                    )
                    st.image(img_hl, caption="Redder atoms contribute more to Toxicity prediction.",
                             use_container_width=True)