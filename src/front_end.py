#Imports
import streamlit as st
import torch
from captum.attr import Saliency
from rdkit import Chem
from rdkit.Chem import Draw
import os
from torch_geometric.data import Data
import matplotlib.cm as cm
import DataLoader
#Add .dll files to syystem path (troubleshooting step that worked)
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
#Highlight delta for each atom modified to highlight key atoms in toxicity rating
def saliency(model, data, device):
    model.eval()
    data.x = data.x.float().to(device)
    edge_index = data.edge_index.to(device)
    edge_attr = data.edge_attr.float().to(device)
    batch = data.batch.to(device)
    def send_to_model(x_tensor):
        temp = Data(x=x_tensor, edge_index=edge_index, edge_attr=edge_attr, batch = batch)
        _, tox_logit = model(data)
        return tox_logit
    saliency = Saliency(send_to_model)
    attribution = saliency.attribute(data.x, target = 0)
    scores = attribution.abs().sum(dim=1).cpu().detach().numpy()
    if scores.max() > 0:
        scores = scores / scores.max()
    return scores
#Convert smiles tet to molecule and graph of nodes and bonds
def smiles_to_graph(smiles):
    try:
        from torch_geometric.utils import from_smiles
        data = from_smiles(smiles)
        if data.x.shape[1] > 9:
            data.x = data.x[:, :9]
        elif data.x.shape[1] < 9:
            padding = torch.zeros((data.x.shape[0], 9 - data.x.shape[1]))
            data.x = torch.cat([data.x, padding], dim=1)
        if data.edge_attr is None:
            data.edge_attr = torch.zeros((data.edge_index.shape[1], 3))
        elif data.edge_attr.shape[1] != 3:
            data.edge_attr = data.edge_attr[:, :3]

        return data
    except Exception as e:
        st.error(f"SMILES processing error: {e}")
        return None
#Load data
dataset, train, test = DataLoader.load_data()
#Load AtmoSight
@st.cache_resource
def load_atmo_model():
    from AtmoSightMPNN import AtmoSight
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = AtmoSight(node_in=dataset.num_node_features, edge_in=dataset.num_edge_features, hidden_dim=512)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    model_path = os.path.join(project_root, "..", "models", "atmoSight_MPNN.pth")
    print(model_path)
    if not os.path.exists(model_path):
        print("looking elsewhere...")
        model_path = os.path.join(current_dir, "models", "atmoSight_MPNN.pth")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device).eval()
    return model, device

print(dataset.num_node_features)
model, device = load_atmo_model()

#Title and Sidebar
st.set_page_config(page_title="atmoSight AI", page_icon="🧪", layout="wide")
st.title("AtmoSight: Molecular Toxicity Intelligence")
st.markdown("---")
with st.sidebar:
    st.header("Model Metrics (Static from Personal Training")
    st.metric("Current Validation Loss", "0.4021")
    st.metric("Est. Accuracy", "82.4%")
    st.write("**Architecture:** Gated-Residual MPNN")
    st.write("**Backend:** PyTorch + PyG")
#Input
smiles = st.text_input("Enter Molecule SMILES string:", "CC(=O)OC1=CC=CC=C1C(=O)O")
col1, col2 = st.columns([1, 1])
#UI for current Molecule loaded
with col1:
    st.subheader("Molecular Structure")
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        img = Draw.MolToImage(mol, size=(400, 400))
        st.image(img, use_container_width=True)
    else:
        st.error("Invalid SMILES format.")
model.eval()
# Actual Ui to handle the model forward pass
with (col2):
    st.subheader("AI Prediction")
    if st.button("Run Deep Analysis", type="primary"):
        with st.spinner("Analyzing Chemical Environment..."):
            data = smiles_to_graph(smiles)
            if data:
                data.batch = torch.zeros(data.x.shape[0], dtype=torch.long)
                data = data.to(device)

                with torch.no_grad():
                    fda_out, tox_out = model(data)
                    fda_prob = fda_out.item()
                    tox_prob = tox_out.item()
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