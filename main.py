import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import logging
from tqdm import tqdm
from argparse import ArgumentParser
import yaml
from pydantic import BaseModel
from functools import partial
from rdkit import Chem
from biopandas.pdb import PandasPdb
import random
from rdkit import rdBase
rdBase.DisableLog('rdApp.warning')
from rdkit import Chem

parser = ArgumentParser()
parser.add_argument('--config', type=str, required=True, help='Path to configuration file')
parser.add_argument('--hp_search', action='store_true')
args = parser.parse_args()

with open(args.config, 'r') as f:
	cfg_dict = yaml.safe_load(f)

class Config(BaseModel):
	CSV_PATH: str
	MODEL_SAVE_PATH: str
	BATCH_SIZE: int
	LR: float
	EPOCHS: int
	DROPOUT: float
	PROT_DIM: int
	LIG_DIM: int 
	HIDDEN_DIM: int
	NUM_HEADS: int
	MAX_DOMAINS: int
	model_type: str
	GEARNET_PATH: str
	ESM_PATH: str
	GEARNET_CKPT: str
	NUM_WORKERS: int
	inter_domain: bool = False
	seed: int = 42

Config = Config(**cfg_dict)

def seed_everything(seed=42):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
			torch.cuda.manual_seed(seed)
			torch.cuda.manual_seed_all(seed)
	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False

seed_everything(Config.seed)

os.makedirs(Config.MODEL_SAVE_PATH, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

import sys
if os.path.join(os.path.dirname(os.getcwd()), Config.GEARNET_PATH) not in sys.path: 
	sys.path.append(os.path.join(os.path.dirname(os.getcwd()), Config.GEARNET_PATH))

from torchdrug import data, layers, models
from gearnet.model import FusionNetwork


class FeatureExtractor:
	def __init__(self, gearnet_weights, esm_path):
		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
		
		self.gearnet = FusionNetwork(
			sequence_model=models.ESM(path=esm_path, model='ESM-2-650M'),
			structure_model=models.GearNet(
				input_dim=1280,
				hidden_dims=[512, 512, 512, 512, 512, 512],
				batch_norm=True,
				concat_hidden=True,
				short_cut=True,
				readout='sum',
				num_relation=7
			),
		)
		weights = torch.load(gearnet_weights, map_location='cpu')
		self.gearnet.load_state_dict(weights)
		self.gearnet = self.gearnet.to(self.device)
		self.gearnet.eval()

		self.gearnet_graph_construction = layers.GraphConstruction(
				node_layers=[layers.geometry.AlphaCarbonNode()],
				edge_layers=[
					layers.geometry.SequentialEdge(max_distance=2),
					layers.geometry.SpatialEdge(radius=10.0, min_distance=5),
					layers.geometry.KNNEdge(k=10, min_distance=5)
				]
			)

	def extract_protein_features(self, proteins, cfg=Config):
		try:
			proteins = data.Protein.pack(proteins).to(device='cuda')
			if hasattr(proteins, 'residue_feature'):
				proteins.residue_feature = proteins.residue_feature.to_dense()
			graphs = self.gearnet_graph_construction(proteins)
			with torch.no_grad():
				pred = self.gearnet(graphs, graphs.node_feature.float())['node_feature'].cpu()
				batch_outs = torch.split(pred, graphs.num_atoms.tolist())
				seqs = ["".join(s.split('.')) for s in proteins.to_sequence()]
				assert all(out.shape[0] == len(seq) for out, seq in zip(batch_outs, seqs))
			return batch_outs
		except Exception as e:
			print(f"GearNet Error: {e}")
			return None


class MDPDataset(Dataset):
	def __init__(self, metadata_df, cfg=Config):
		self.data = metadata_df.reset_index(drop=True)

	def __len__(self):
		return len(self.data)

	def _load_item(self, idx):
		row = self.data.iloc[idx]
		try:
			data = torch.load(row['feature_file'], weights_only=False)
			lig_emb = torch.as_tensor(data['ligand_embed']).float()
			if lig_emb.dim() == 1:
				lig_emb = lig_emb.unsqueeze(0)
			domain_mask = data['domain_mask']
			subset_pdb_name = f"data/curated_dataset/temp_pdb/temp_{row['pdb_id']}_subset.pdb"
			ppdb = PandasPdb().read_pdb(subset_pdb_name)
			df = ppdb.df['ATOM']
			ca_df = df[df['atom_name'] == 'CA']
			ca_coords = torch.tensor(ca_df[['x_coord', 'y_coord', 'z_coord']].to_numpy(), dtype=torch.float32)

			return {
				'protein': data['protein'],
				'ca_coords': ca_coords,
				'ligand_embed': lig_emb,
				'domain_mask': domain_mask,
				'y': torch.tensor(float(row['affinity']), dtype=torch.float32),
				'type': row['type'],
				'pdb_id': row['pdb_id']                
			}
		except Exception as e:
			logging.error(f"Error loading {row['pdb_id']}: {e}")
			return None

	def __getitem__(self, idx):
		return self._load_item(idx)

def collate_fn(batch):
	batch = [b for b in batch if b is not None]
	if len(batch) == 0: return None
	
	proteins = [b['protein'] for b in batch]
	domain_masks = [b['domain_mask'] for b in batch]
	ca_coords = [b['ca_coords'] for b in batch]
	ca_coords = pad_sequence(ca_coords, batch_first=True, padding_value=0.0)

	domain_padded = pad_sequence(domain_masks, batch_first=True, padding_value=0)

	attention_mask = (domain_padded != 0)

	lig_seqs = [b['ligand_embed'] for b in batch]
	lig_padded = pad_sequence(lig_seqs, batch_first=True, padding_value=0)
	
	return {
		'proteins': proteins,
		'ca_coords': ca_coords,
		'ligand_embed': lig_padded,
		'domain_mask': domain_padded,
		'mask': attention_mask,
		'y': torch.stack([b['y'] for b in batch]),
		'types': [b['type'] for b in batch]
	}


class InterDomainGNN(nn.Module):
	def __init__(self, hidden_dim, distance_threshold=8.0):
		super().__init__()
		self.threshold = distance_threshold

		self.message_proj = nn.Linear(hidden_dim, hidden_dim)
		self.update_gate = nn.GRUCell(hidden_dim, hidden_dim)
		self.norm = nn.LayerNorm(hidden_dim)
	
	def forward(self, nodes, coords, domain_mask, padding_mask):
		B, L, _ = nodes.shape

		dists = torch.cdist(coords, coords)

		spatial_adj = (dists < self.threshold).float()

		dom_i = domain_mask.unsqueeze(-1)
		dom_j = domain_mask.unsqueeze(1)
		diff_domain = (dom_i != dom_j).float()

		valid_domain = (dom_i != 0) & (dom_j != 0) & (dom_i != 1) & (dom_j != 1)
		adj = spatial_adj * diff_domain * valid_domain.float()

		messages = self.message_proj(nodes)

		degree = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
		agg_messages = torch.bmm(adj, messages) / degree

		nodes_flat = nodes.reshape(-1, nodes.size(-1))
		msg_flat = agg_messages.reshape(-1, agg_messages.size(-1))

		updated_flat = self.update_gate(msg_flat, nodes_flat)
		updated_nodes = updated_flat.reshape(B, L, -1)

		return self.norm(nodes + updated_nodes)


class DomainAwareAttention(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.prot_proj = nn.Linear(cfg.PROT_DIM, cfg.HIDDEN_DIM)
		self.lig_proj = nn.Linear(cfg.LIG_DIM, cfg.HIDDEN_DIM)
		
		self.domain_embedding = nn.Embedding(cfg.MAX_DOMAINS, cfg.HIDDEN_DIM, padding_idx=0)
		
		self.cross_attn = nn.MultiheadAttention(
			embed_dim=cfg.HIDDEN_DIM, 
			num_heads=cfg.NUM_HEADS, 
			batch_first=True,
			dropout=cfg.DROPOUT
		)
		
		self.regressor = nn.Sequential(
			nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM // 2),
			nn.ReLU(),
			nn.Dropout(cfg.DROPOUT),
			nn.Linear(cfg.HIDDEN_DIM // 2, 1)
		)

		if cfg.inter_domain:
			self.inter_domain_gnn = InterDomainGNN(cfg.HIDDEN_DIM)

	def forward(self, prot_emb, lig_emb, domain_mask, mask, ca_coords=None):
		h_prot = self.prot_proj(prot_emb)
		h_lig = self.lig_proj(lig_emb)
		
		domain_feat = self.domain_embedding(domain_mask)
		h_prot = h_prot + domain_feat
		
		if hasattr(self, 'inter_domain_gnn'):
			h_prot = self.inter_domain_gnn(h_prot, ca_coords, domain_mask, mask)

		attn_out, attn_weights = self.cross_attn(
			query=h_lig, 
			key=h_prot, 
			value=h_prot, 
			key_padding_mask=~mask 
		)
		
		context = torch.mean(attn_out, dim=1) # (B, H)
		
		pred = self.regressor(context).squeeze(-1)
		return pred, attn_weights


class BaselineModel(nn.Module):
	def __init__(self, cfg):
		super().__init__()
		self.prot_proj = nn.Linear(cfg.PROT_DIM, cfg.HIDDEN_DIM)
		self.lig_proj = nn.Linear(cfg.LIG_DIM, cfg.HIDDEN_DIM)
				
		self.cross_attn = nn.MultiheadAttention(
			embed_dim=cfg.HIDDEN_DIM, 
			num_heads=cfg.NUM_HEADS, 
			batch_first=True,
			dropout=cfg.DROPOUT
		)
		
		self.regressor = nn.Sequential(
			nn.Linear(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM // 2),
			nn.ReLU(),
			nn.Dropout(cfg.DROPOUT),
			nn.Linear(cfg.HIDDEN_DIM // 2, 1)
		)

	def forward(self, prot_emb, lig_emb, domain_mask, mask, ca_coords=None):
		h_prot = self.prot_proj(prot_emb)
		h_lig = self.lig_proj(lig_emb)

		attn_out, attn_weights = self.cross_attn(
			query=h_lig, 
			key=h_prot, 
			value=h_prot, 
			key_padding_mask=~mask 
		)
		
		context = torch.mean(attn_out, dim=1) # (B, H)
		
		pred = self.regressor(context).squeeze(-1)
		return pred, attn_weights
	
def train_one_epoch(model, feature_extractor, loader, optimizer, mse_criterion, device):
	model.train()
	total_loss = 0
	for batch in tqdm(loader, total=len(loader)):
		if batch is None: continue
		prot_emb = feature_extractor.extract_protein_features(batch['proteins'])
		prot_emb = pad_sequence(prot_emb, batch_first=True, padding_value=0)
		prot_emb = prot_emb.to(device, non_blocking=True)
		ca_coords = batch['ca_coords'].to(device, non_blocking=True)
		lig_emb = batch['ligand_embed'].to(device, non_blocking=True)
		domain_mask = batch['domain_mask'].to(device, non_blocking=True)
		mask = batch['mask'].to(device, non_blocking=True)
		y = batch['y'].to(device, non_blocking=True)
		
		optimizer.zero_grad(set_to_none=True)
		preds, _ = model(prot_emb, lig_emb, domain_mask, mask, ca_coords)
		mse_loss = mse_criterion(preds, y)
		loss = mse_loss
		loss.backward()
		torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
		optimizer.step()
		total_loss += loss.item()
	return total_loss / len(loader)

def evaluate(model, feature_extractor, loader, mse_criterion, device, is_test=False):
	model.eval()
	preds_all, y_all = [], []
	types_res = {'Single-Domain-Binder': {'preds': [], 'y': []},
	             'Single-Domain': {'preds': [], 'y': []},
	             'Linker-Binder': {'preds': [], 'y': []},
	             'Interface-Binder': {'preds': [], 'y': []}}
	total_loss = 0
	
	with torch.no_grad():
		for batch in loader:
			if batch is None: continue
			
			prot_emb = feature_extractor.extract_protein_features(batch['proteins'])
			prot_emb = pad_sequence(prot_emb, batch_first=True, padding_value=0)
			prot_emb = prot_emb.to(device, non_blocking=True)
			ca_coords = batch['ca_coords'].to(device, non_blocking=True)
			lig_emb = batch['ligand_embed'].to(device)
			domain_mask = batch['domain_mask'].to(device)
			mask = batch['mask'].to(device)
			y = batch['y'].to(device)
			
			preds, _ = model(prot_emb, lig_emb, domain_mask, mask, ca_coords)
			mse_loss = mse_criterion(preds, y)
			loss = mse_loss
			total_loss += loss.item()
			
			preds_all.extend(preds.cpu().numpy())
			y_all.extend(y.cpu().numpy())

			if is_test:
				for t, p, true in zip(batch['types'], preds.cpu().numpy(), y.cpu().numpy()):
					types_res[t]['preds'].append(p)
					types_res[t]['y'].append(true)
	
	mse = mean_squared_error(y_all, preds_all)
	rmse = np.sqrt(mean_squared_error(y_all, preds_all))
	rp, _ = pearsonr(y_all, preds_all)
	rs, _ = spearmanr(y_all, preds_all)
	cindex = get_cindex(np.array(y_all), np.array(preds_all))
	if is_test:
			for t, res in types_res.items():
				type_mse = mean_squared_error(res['y'], res['preds'])
				type_rmse = np.sqrt(type_mse)
				type_rp, _ = pearsonr(res['y'], res['preds'])
				type_rs, _ = spearmanr(res['y'], res['preds'])
				type_cindex = get_cindex(np.array(res['y']), np.array(res['preds']))
				print(f"Type: {t} | MSE: {type_mse:.4f} | RMSE: {type_rmse:.4f} | Pearson: {type_rp:.4f} | Spearman: {type_rs:.4f} | C-index: {type_cindex:.4f}")
				
	return total_loss / len(loader), mse, rmse, rp, rs, cindex

def get_cindex(Y, P):
	P = P[:,np.newaxis] - P
	P = np.float32(P==0) * 0.5 + np.float32(P>0)

	Y = Y[:,np.newaxis] - Y
	Y = np.tril(np.float32(Y>0), 0)

	P_sum = np.sum(P*Y)
	Y_sum = np.sum(Y)

	if Y_sum==0:
		return 0
	else:
		return P_sum/Y_sum

def main():
	df = pd.read_csv(Config.CSV_PATH)
	
	feature_extractor = FeatureExtractor(
		gearnet_weights=Config.GEARNET_CKPT,
		esm_path=Config.ESM_PATH
	)
	train_idx = df[df['split'] == 'train'].index.tolist()
	val_idx = df[df['split'] == 'val'].index.tolist()
	test_idx = df[df['split'] == 'test'].index.tolist()

	train_set = MDPDataset(df.loc[train_idx], cfg=Config)
	val_set = MDPDataset(df.loc[val_idx], cfg=Config)
	test_set = MDPDataset(df.loc[test_idx], cfg=Config)
	
	train_loader = DataLoader(train_set, batch_size=Config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=Config.NUM_WORKERS, pin_memory=True, persistent_workers=Config.NUM_WORKERS > 0, prefetch_factor=Config.NUM_WORKERS if Config.NUM_WORKERS > 0 else None)
	val_loader = DataLoader(val_set, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=Config.NUM_WORKERS, pin_memory=True)
	test_loader = DataLoader(test_set, batch_size=Config.BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=Config.NUM_WORKERS, pin_memory=True)

	sanity_check_loader = DataLoader(MDPDataset(df.loc[train_idx][:4]), batch_size=4, shuffle=True, collate_fn=collate_fn, num_workers=Config.NUM_WORKERS, pin_memory=True, persistent_workers=Config.NUM_WORKERS > 0, prefetch_factor=Config.NUM_WORKERS if Config.NUM_WORKERS > 0 else None)

	device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

	if Config.model_type == 'dagml':
		model = DomainAwareAttention(Config).to(device)
	elif Config.model_type == 'basic':
		model = BaselineModel(Config).to(device)
	else:
		raise ValueError(f"Unknown model type: {Config.model_type}")
	optimizer = torch.optim.Adam(model.parameters(), lr=Config.LR)
	mse_criterion = nn.MSELoss()
	
	logging.info(f"\n=== Sanity Check ===")
	_ = train_one_epoch(model, feature_extractor, sanity_check_loader, optimizer, mse_criterion, device)
	_, _, _, _, _, _ = evaluate(model, feature_extractor, sanity_check_loader, mse_criterion, device)
	logging.info(f"=== Sanity Check Completed! ===")	

	best_rmse = float('inf')
	patience = 5
	epochs_no_improve = 0
	best_val_loss = float('inf')
	logging.info(f"Starting training on {len(train_set)} samples...")

	for epoch in range(Config.EPOCHS):
		train_loss = train_one_epoch(model, feature_extractor, train_loader, optimizer, mse_criterion, device)
		val_loss, val_mse, val_rmse, val_rp, val_rs, val_cindex = evaluate(model, feature_extractor, val_loader, mse_criterion, device)
		
		logging.info(f"Epoch {epoch+1:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val MSE: {val_mse:.4f} | Val RMSE: {val_rmse:.4f} | Val Pearson: {val_rp:.4f} | Val Spearman: {val_rs:.4f} | Val C-index: {val_cindex:.4f}")
		torch.save(model.state_dict(), os.path.join(Config.MODEL_SAVE_PATH, f"epoch_{epoch+1:03d}.pth"))
		
		if val_loss < best_val_loss:
			best_val_loss = val_loss
			torch.save(model.state_dict(), os.path.join(Config.MODEL_SAVE_PATH, "best.pth"))
			epochs_no_improve = 0
		else:
			epochs_no_improve += 1

		if epochs_no_improve >= patience:
			logging.info(f"No improvement for {patience} epochs, stopping early.")
			break
	
	logging.info("\nLoading best model for Final Testing...")
	model.load_state_dict(torch.load(os.path.join(Config.MODEL_SAVE_PATH, "best.pth")))
	_, test_mse, test_rmse, test_rp, test_rs, test_cindex = evaluate(model, feature_extractor, test_loader, mse_criterion, device, is_test=True)
	
	print(f"\n=== Final Test Results ===")
	print(f"Global | MSE: {test_mse:.4f} | RMSE: {test_rmse:.4f} | Pearson: {test_rp:.4f} | Spearman: {test_rs:.4f} | C-index: {test_cindex:.4f}")


if __name__ == "__main__":
	main()