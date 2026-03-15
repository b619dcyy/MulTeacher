#!/usr/bin/env python3
import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import random
import argparse
import pickle
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import dgl
from dgl.nn import PNAConv
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, RobertaForMaskedLM
from tqdm import tqdm

from chemberta_md_recipe_recon_mlm_weakreg_stage1 import (
    MODEL_ID,
    load_electrolyte_excel,
    build_component_vocab,
    ElectrolyteRecipeDataset,
    SmilesMLMDataset,
    recipe_collate_fn,
    make_mlm_collate,
    aggregate_formula_latent,
    RecipeReconstructor,
    FormulaRegressor,
    soft_ce_loss,
)


KG_FEATURE_NAMES = [
    "fsp3",
    "logp",
    "mol_weight",
    "tpsa",
    "num_rb",
    "formal_charge",
    "hba",
    "hbd",
    "rings",
    "aromatic",
    "mol_refractivity",
]


def banner(msg: str):
    line = "=" * 80
    print(f"\n{line}\n{msg}\n{line}")


def load_addpyh_graph_resources(addpyh_dir: str):
    kg_path = os.path.join(addpyh_dir, "kg_graph.bin")
    dict_path = os.path.join(addpyh_dir, "smiles_graph_dict.pkl")
    if not os.path.exists(kg_path) or not os.path.exists(dict_path):
        raise FileNotFoundError(f"Missing add_pyh graph resources: {kg_path} / {dict_path}")

    graphs, _ = dgl.load_graphs(kg_path)
    kg = graphs[0]
    with open(dict_path, "rb") as f:
        smiles_graph_dict = pickle.load(f)

    # value format from add_pyh: [kg_index, dgl_graph]
    lookup = {}
    for smi, val in smiles_graph_dict.items():
        kg_idx = int(val[0])
        mol_graph = val[1]
        lookup[str(smi).strip()] = (kg_idx, mol_graph)
    return kg, lookup


class GraphStatsEncoder(nn.Module):
    """
    add_pyh-aligned molecular graph encoder (per-molecule):
    - build bidirectional + self-loop bond graph
    - conv1 on atom graph
    - add a virtual node (molecule token)
    - conv2 and readout virtual-node embedding
    """
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.out_dim = out_dim
        self.atom_dim = 138
        self.edge_dim = 5
        self.conv1 = PNAConv(
            self.atom_dim,
            self.atom_dim,
            ["mean", "max", "sum"],
            ["identity", "amplification"],
            self.edge_dim,
        )
        self.dist_network = nn.Linear(in_features=self.atom_dim, out_features=1)
        self.conv2 = PNAConv(
            self.atom_dim,
            out_dim,
            ["mean", "max", "sum"],
            ["identity", "amplification"],
            self.edge_dim,
        )
        self.dropout = nn.Dropout(0.2)
        self.register_buffer("self_loop_bond_type", torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32))
        self.register_buffer("virtual_bond_type", torch.ones(self.edge_dim, dtype=torch.float32))

    def _safe_feature_tensor(self, x: torch.Tensor, target_dim: int):
        x = x.float()
        if x.dim() == 1:
            x = x.unsqueeze(1)
        if x.size(1) == target_dim:
            return x
        if x.size(1) > target_dim:
            return x[:, :target_dim]
        pad = torch.zeros((x.size(0), target_dim - x.size(1)), dtype=x.dtype, device=x.device)
        return torch.cat([x, pad], dim=1)

    def _prepare_graph_like_addpyh(self, g: dgl.DGLGraph):
        g = g.clone()
        dev = next(self.parameters()).device
        n_nodes = g.num_nodes()

        if "n_feat" in g.ndata:
            g.ndata["n_feat"] = self._safe_feature_tensor(g.ndata["n_feat"], self.atom_dim).to(dev)
        else:
            g.ndata["n_feat"] = torch.zeros((n_nodes, self.atom_dim), dtype=torch.float32, device=dev)

        if n_nodes == 0:
            g_empty = dgl.graph((torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int64)), num_nodes=0).to(dev)
            g_empty.ndata["n_feat"] = torch.zeros((0, self.atom_dim), dtype=torch.float32, device=dev)
            g_empty.edata["bond_type"] = torch.zeros((0, self.edge_dim), dtype=torch.float32, device=dev)
            return g_empty

        if g.num_edges() == 0:
            node_ids = torch.arange(n_nodes, device=dev)
            g = dgl.graph((node_ids, node_ids), num_nodes=n_nodes).to(dev)
            g.ndata["n_feat"] = self._safe_feature_tensor(g.ndata["n_feat"], self.atom_dim) if "n_feat" in g.ndata else torch.zeros((n_nodes, self.atom_dim), dtype=torch.float32, device=dev)
            g.edata["bond_type"] = self.self_loop_bond_type.unsqueeze(0).repeat(n_nodes, 1).to(dev)
            return g

        if "bond_type" not in g.edata:
            g.edata["bond_type"] = self.virtual_bond_type.unsqueeze(0).repeat(g.num_edges(), 1).to(dev)
        else:
            g.edata["bond_type"] = self._safe_feature_tensor(g.edata["bond_type"], self.edge_dim).to(dev)

        # add_pyh: remove existing self-loop marker edges, then add reverse edges and self-loops
        target = self.self_loop_bond_type.to(dev)
        mask = torch.all(g.edata["bond_type"] == target.unsqueeze(0), dim=1)
        remove_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        if remove_idx.numel() > 0:
            g = dgl.remove_edges(g, remove_idx)
            if "bond_type" not in g.edata:
                g.edata["bond_type"] = self.virtual_bond_type.unsqueeze(0).repeat(g.num_edges(), 1).to(dev)
            else:
                g.edata["bond_type"] = self._safe_feature_tensor(g.edata["bond_type"], self.edge_dim).to(dev)

        src, dst = g.edges()
        reverse_feat = g.edata["bond_type"].clone()
        g.add_edges(dst, src, data={"bond_type": reverse_feat})

        node_ids = torch.arange(n_nodes, device=dev)
        self_loop_feat = target.unsqueeze(0).repeat(n_nodes, 1)
        g.add_edges(node_ids, node_ids, data={"bond_type": self_loop_feat})
        # 按当前实验策略：边作用统一为 1，不区分 LJ/Coulomb/键型差异。
        g.edata["bond_type"] = torch.ones((g.num_edges(), self.edge_dim), dtype=torch.float32, device=dev)
        return g.to(dev)

    def _add_virtual_node(self, g: dgl.DGLGraph):
        g2 = g.clone()
        dev = g2.ndata["n_feat"].device
        num_nodes = g2.num_nodes()
        g2.add_nodes(1, data={"n_feat": torch.zeros((1, self.atom_dim), dtype=torch.float32, device=dev)})
        new_id = torch.tensor([num_nodes], device=dev)
        old_ids = torch.arange(num_nodes, device=dev)
        bond_feat = self.virtual_bond_type.unsqueeze(0).repeat(num_nodes, 1).to(dev)
        g2.add_edges(new_id.repeat(num_nodes), old_ids, data={"bond_type": bond_feat})
        g2.add_edges(old_ids, new_id.repeat(num_nodes), data={"bond_type": bond_feat})
        return g2

    def _build_phys_edge_feat(self, graph: dgl.DGLGraph, node_feat: torch.Tensor):
        """
        边特征 = bond_type * edge_r。
        默认 edge_r=1；若调用前已设 graph.edata['edge_r'] 则使用该值，便于之后替换为 LJ/统计等数据。
        """
        dev = node_feat.device
        if graph.num_edges() == 0:
            graph.edata["edge_r"] = torch.zeros((0,), dtype=torch.float32, device=dev)
            return torch.zeros((0, self.edge_dim), dtype=torch.float32, device=dev)
        if "edge_r" not in graph.edata:
            graph.edata["edge_r"] = torch.ones(graph.num_edges(), dtype=torch.float32, device=dev)
        edge_r = graph.edata["edge_r"].float()
        if edge_r.dim() == 1:
            edge_r = edge_r.unsqueeze(1)
        base = graph.edata["bond_type"].float()
        if base.size(1) != self.edge_dim:
            base = self._safe_feature_tensor(base, self.edge_dim)
        return base * edge_r

    def forward(self, g: dgl.DGLGraph):
        g0 = self._prepare_graph_like_addpyh(g)
        h0 = g0.ndata["n_feat"]
        e0 = self._build_phys_edge_feat(g0, h0)
        h1 = torch.relu(self.conv1(g0, h0, e0))
        _ = torch.nn.functional.softplus(self.dist_network(h1)) + 0.001

        g1 = self._add_virtual_node(g0)
        g1.ndata["n_feat"][:-1] = h1
        e1 = self._build_phys_edge_feat(g1, g1.ndata["n_feat"])
        h2 = torch.relu(self.conv2(g1, g1.ndata["n_feat"], e1))
        h2 = self.dropout(h2)
        return h2[-1]


class MultiModalComponentFuser(nn.Module):
    """
    Component-level fusion:
    ChemBERTa cls + graph embedding + KG node features -> fused component embedding (H)
    """
    def __init__(self, hidden_size: int, graph_dim: int = 128, kg_dim: int = 11):
        super().__init__()
        self.graph_encoder = GraphStatsEncoder(out_dim=graph_dim)
        self.kg_proj = nn.Sequential(
            nn.Linear(kg_dim, 64),
            nn.ReLU(),
            nn.Linear(64, graph_dim),
            nn.ReLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_size + graph_dim + graph_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, cls_embed: torch.Tensor, graph_embed: torch.Tensor, kg_embed: torch.Tensor):
        x = torch.cat([cls_embed, graph_embed, kg_embed], dim=1)
        return self.fuse(x)


def extract_kg_feat(kg, kg_idx: int):
    vals = []
    for name in KG_FEATURE_NAMES:
        vals.append(float(kg.ndata[name][kg_idx]))
    return torch.tensor(vals, dtype=torch.float32)


def precompute_graph_embeddings(
    mm_fuser: MultiModalComponentFuser,
    smiles_lookup: Dict[str, Tuple[int, dgl.DGLGraph]],
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, torch.Tensor]:
    """预计算所有 add_pyh 分子的图 embedding，用于加速训练（每个 epoch 开始时调用一次）"""
    encoder = mm_fuser.graph_encoder
    encoder.eval()
    keys = list(smiles_lookup.keys())
    cache = {}
    with torch.no_grad():
        for i in range(0, len(keys), batch_size):
            batch_keys = keys[i : i + batch_size]
            graphs = [smiles_lookup[k][1] for k in batch_keys]
            for k, g in zip(batch_keys, graphs):
                emb = encoder(g.clone().to(device))
                cache[k] = emb.detach()
    encoder.train()
    return cache


def precompute_kg_embeddings(
    kg,
    smiles_lookup: Dict[str, Tuple[int, dgl.DGLGraph]],
    mm_fuser: MultiModalComponentFuser,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """预计算 KG 特征（静态，整个训练只需一次）"""
    cache = {}
    for key, (kg_idx, _) in smiles_lookup.items():
        feat = extract_kg_feat(kg, kg_idx).to(device)
        cache[key] = mm_fuser.kg_proj(feat.unsqueeze(0)).squeeze(0).detach()
    return cache


def build_component_multimodal_embedding(
    cls: torch.Tensor,
    flat_smiles: List[str],
    mm_fuser: MultiModalComponentFuser,
    kg,
    smiles_lookup: Dict[str, Tuple[int, dgl.DGLGraph]],
    device: torch.device,
    graph_cache: Dict[str, torch.Tensor] = None,
    kg_cache: Dict[str, torch.Tensor] = None,
):
    """批内按唯一 smiles 编码一次，再按原顺序回填，减少重复图/KG前向。"""
    graph_dim = mm_fuser.graph_encoder.out_dim
    kg_dim = len(KG_FEATURE_NAMES)
    zero_graph = torch.zeros(graph_dim, device=device)
    zero_kg = torch.zeros(kg_dim, device=device)
    zero_kg_proj = mm_fuser.kg_proj(zero_kg.unsqueeze(0)).squeeze(0)

    keys = [str(s).strip() for s in flat_smiles]
    unique_keys = list(dict.fromkeys(keys))
    uniq_graph: Dict[str, torch.Tensor] = {}
    uniq_kg: Dict[str, torch.Tensor] = {}

    graph_dev = next(mm_fuser.graph_encoder.parameters()).device
    for key in unique_keys:
        if key not in smiles_lookup:
            uniq_graph[key] = zero_graph
            uniq_kg[key] = zero_kg_proj
            continue

        kg_idx, mol_graph = smiles_lookup[key]
        if graph_cache is not None and key in graph_cache:
            gv = graph_cache[key]
        elif graph_cache is None:
            g_in = mol_graph.clone().to(graph_dev) if graph_dev.type == "cuda" else mol_graph.clone()
            gv = mm_fuser.graph_encoder(g_in).to(device)
        else:
            gv = zero_graph
        uniq_graph[key] = gv

        if kg_cache is not None and key in kg_cache:
            kv = kg_cache[key]
        else:
            kv = mm_fuser.kg_proj(extract_kg_feat(kg, kg_idx).unsqueeze(0).to(device)).squeeze(0)
        uniq_kg[key] = kv

    graph_embed = torch.stack([uniq_graph[k] for k in keys], dim=0)
    kg_embed = torch.stack([uniq_kg[k] for k in keys], dim=0)
    return mm_fuser(cls, graph_embed, kg_embed)


def save_teacher_multimodal(
    output_dir: str,
    tokenizer,
    model_mlm: RobertaForMaskedLM,
    recon_head: RecipeReconstructor,
    reg_head: FormulaRegressor,
    mm_fuser: MultiModalComponentFuser,
    smiles2idx: Dict[str, int],
    idx2smiles: List[str],
    addpyh_dir: str,
):
    os.makedirs(output_dir, exist_ok=True)
    tokenizer.save_pretrained(output_dir)
    model_mlm.save_pretrained(output_dir)
    pack = {
        "recon_head_state": recon_head.state_dict(),
        "reg_head_state": reg_head.state_dict(),
        "mm_fuser_state": mm_fuser.state_dict(),
        "recon_head_config": {"hidden_size": model_mlm.config.hidden_size, "num_components": len(idx2smiles)},
        "reg_head_config": {"hidden_size": model_mlm.config.hidden_size},
        "mm_fuser_config": {"hidden_size": model_mlm.config.hidden_size, "graph_dim": 128, "kg_dim": len(KG_FEATURE_NAMES)},
        "smiles2idx": smiles2idx,
        "idx2smiles": idx2smiles,
        "addpyh_dir": addpyh_dir,
    }
    torch.save(pack, os.path.join(output_dir, "teacher_heads.pt"))
    with open(os.path.join(output_dir, "component_vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"idx2smiles": idx2smiles}, f, ensure_ascii=False, indent=2)
    print(f"\n[Saved] multimodal teacher saved to: {output_dir}")


def train_stage1_multimodal(
    excel_path: str,
    sheet_name: str,
    label_col: str,
    addpyh_dir: str,
    output_dir: str,
    test_size: float,
    seed: int,
    epochs: int,
    lr: float,
    batch_size_recipe: int,
    batch_size_mlm: int,
    mlm_prob: float,
    max_length: int,
    lambda_label: float,
    lambda_mlm: float,
    reg_loss_type: str,
    steps_per_epoch_mlm: int,
    detailed_log: bool,
    log_interval_mlm: int,
    log_interval_mm: int,
):
    def ts() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    banner(f"Device: {device}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    banner("Load data")
    formula_smiles, formula_molpct, y, temps, all_component_smiles = load_electrolyte_excel(excel_path, sheet_name, label_col)
    if len(y) == 0:
        raise ValueError(f"0 usable samples for sheet={sheet_name}, label_col={label_col}")
    smiles2idx, idx2smiles = build_component_vocab(formula_smiles)
    idx = np.arange(len(y))
    np.random.shuffle(idx)
    cut = int(len(idx) * (1 - test_size))
    tr_idx, te_idx = idx[:cut], idx[cut:]
    print(f"sheet={sheet_name}, label={label_col}, train={len(tr_idx)}, test={len(te_idx)}")

    train_ds = ElectrolyteRecipeDataset([formula_smiles[i] for i in tr_idx], [formula_molpct[i] for i in tr_idx], y[tr_idx], temps[tr_idx], smiles2idx)
    test_ds = ElectrolyteRecipeDataset([formula_smiles[i] for i in te_idx], [formula_molpct[i] for i in te_idx], y[te_idx], temps[te_idx], smiles2idx)
    mlm_ds = SmilesMLMDataset(all_component_smiles)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model_mlm = RobertaForMaskedLM.from_pretrained(MODEL_ID).to(device)
    model_mlm.gradient_checkpointing_enable()  # 降低 MLM 显存占用
    hidden_size = model_mlm.config.hidden_size
    recon_head = RecipeReconstructor(hidden_size=hidden_size, num_components=len(idx2smiles)).to(device)
    reg_head = FormulaRegressor(hidden_size=hidden_size).to(device)
    mm_fuser = MultiModalComponentFuser(hidden_size=hidden_size, graph_dim=128, kg_dim=len(KG_FEATURE_NAMES)).to(device)

    banner("Load add_pyh graph resources")
    kg, smiles_lookup = load_addpyh_graph_resources(addpyh_dir)
    print(f"add_pyh molecules: {len(smiles_lookup)}")
    # DGL 若为 CPU 版则 graph encoder 保持在 CPU，graph 不 .to(device)
    try:
        _ = kg.to(device)
        mm_fuser.graph_encoder = mm_fuser.graph_encoder.to(device)
        _dgl_cuda = True
    except Exception:
        mm_fuser.graph_encoder = mm_fuser.graph_encoder.cpu()
        _dgl_cuda = False

    def precompute_graph_kg_cache(enc, kg_data, kg_proj, lookup, dev, dgl_cuda):
        """每个 epoch 开始时预计算所有分子的 graph embedding 和 KG 特征"""
        graph_cache = {}
        kg_cache = {}
        enc.eval()
        with torch.no_grad():
            for key, (kg_idx, mol_graph) in list(lookup.items()):
                g = mol_graph.to(dev) if dgl_cuda else mol_graph
                graph_cache[key] = enc(g).to(dev)
                raw_kg = extract_kg_feat(kg_data, kg_idx).to(dev).unsqueeze(0)
                kg_cache[key] = kg_proj(raw_kg).squeeze(0)
        enc.train()
        return graph_cache, kg_cache

    recipe_loader_train = DataLoader(
        train_ds, batch_size=batch_size_recipe, shuffle=True, collate_fn=recipe_collate_fn,
        num_workers=8, pin_memory=torch.cuda.is_available(),
        persistent_workers=True, prefetch_factor=4,
    )
    recipe_loader_test = DataLoader(
        test_ds, batch_size=batch_size_recipe, shuffle=False, collate_fn=recipe_collate_fn,
        num_workers=4, pin_memory=torch.cuda.is_available(),
        persistent_workers=True, prefetch_factor=4,
    )
    mlm_collate = make_mlm_collate(tokenizer, mlm_prob=mlm_prob, max_length=max_length)
    mlm_loader = DataLoader(mlm_ds, batch_size=batch_size_mlm, shuffle=True, collate_fn=mlm_collate)
    mlm_iter = iter(mlm_loader)

    reg_loss_fn = nn.SmoothL1Loss(beta=0.2) if reg_loss_type.lower() == "huber" else nn.MSELoss()
    optimizer = torch.optim.AdamW(
        list(model_mlm.parameters()) + list(recon_head.parameters()) + list(reg_head.parameters()) + list(mm_fuser.parameters()),
        lr=lr,
    )
    amp_enabled = (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    def eval_recipe_and_reg(graph_cache, kg_cache):
        model_mlm.eval()
        recon_head.eval()
        reg_head.eval()
        mm_fuser.eval()
        preds, gts, recon_losses = [], [], []
        with torch.no_grad():
            for b in recipe_loader_test:
                enc = tokenizer(b.flat_smiles, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
                out_enc = model_mlm.roberta(**enc)
                cls = out_enc.last_hidden_state[:, 0, :]
                mm_comp = build_component_multimodal_embedding(cls, b.flat_smiles, mm_fuser, kg, smiles_lookup, device, graph_cache=graph_cache, kg_cache=kg_cache)
                formula_latent = aggregate_formula_latent(mm_comp, b.flat_owner, b.flat_weight, b.temp.size(0))
                logits = recon_head(formula_latent)
                loss_recon = soft_ce_loss(logits, b.target_dist.to(device))
                recon_losses.append(float(loss_recon.detach().cpu()))
                yhat = reg_head(formula_latent, b.temp.to(device))
                preds.append(yhat.detach().cpu())
                gts.append(b.y.cpu())
        preds = torch.cat(preds).numpy()
        gts = torch.cat(gts).numpy()
        mse = float(np.mean((preds - gts) ** 2))
        mae = float(np.mean(np.abs(preds - gts)))
        ss_res = float(np.sum((preds - gts) ** 2))
        ss_tot = float(np.sum((gts - np.mean(gts)) ** 2) + 1e-12)
        r2 = 1.0 - ss_res / ss_tot
        return float(np.mean(recon_losses)), mse, mae, r2

    best_r2 = -1e18
    best_recon = 1e18
    best_r2_dir = os.path.join(output_dir, "best_r2")
    best_recon_dir = os.path.join(output_dir, "best_recon")
    last_dir = os.path.join(output_dir, "last")
    os.makedirs(output_dir, exist_ok=True)

    banner("Joint training: multimodal recon + weak reg + MLM stage")
    for ep in range(1, epochs + 1):
        model_mlm.train()
        recon_head.train()
        reg_head.train()
        mm_fuser.train()

        mlm_loss_avg = 0.0
        pbar_mlm = tqdm(range(steps_per_epoch_mlm), desc=f"Epoch {ep}/{epochs} [MLM]", ncols=120)
        for step_idx in pbar_mlm:
            try:
                batch = next(mlm_iter)
            except StopIteration:
                mlm_iter = iter(mlm_loader)
                batch = next(mlm_iter)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                out = model_mlm(**batch)
                loss_mlm = out.loss * lambda_mlm
            scaler.scale(loss_mlm).backward()
            scaler.step(optimizer)
            scaler.update()
            mlm_loss_avg += float(loss_mlm.detach().cpu())
            loss_mlm_val = float(loss_mlm.detach().cpu())
            pbar_mlm.set_postfix(loss_mlm=loss_mlm_val)
            if detailed_log and (
                (step_idx + 1) == 1
                or ((step_idx + 1) % max(1, log_interval_mlm) == 0)
                or ((step_idx + 1) == steps_per_epoch_mlm)
            ):
                tqdm.write(
                    f"[{ts()}][Detail][Epoch {ep}][MLM {step_idx + 1}/{steps_per_epoch_mlm}] "
                    f"loss_mlm={loss_mlm_val:.6f}"
                )
        mlm_loss_avg /= max(1, steps_per_epoch_mlm)

        recon_loss_avg = 0.0
        reg_loss_avg = 0.0
        # 训练阶段不使 cache：需梯度流向 graph_encoder/kg_proj；GPU 上实时编码已足够快
        pbar_recipe = tqdm(recipe_loader_train, desc=f"Epoch {ep}/{epochs} [MM_RECON+REG]", ncols=120)
        total_recipe_steps = len(recipe_loader_train)
        for step_idx, b in enumerate(pbar_recipe, start=1):
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                enc = tokenizer(b.flat_smiles, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
                out_enc = model_mlm.roberta(**enc)
                cls = out_enc.last_hidden_state[:, 0, :]
                mm_comp = build_component_multimodal_embedding(cls, b.flat_smiles, mm_fuser, kg, smiles_lookup, device)
                formula_latent = aggregate_formula_latent(mm_comp, b.flat_owner, b.flat_weight, b.temp.size(0))

                logits = recon_head(formula_latent)
                loss_recon = soft_ce_loss(logits, b.target_dist.to(device))
                yhat = reg_head(formula_latent, b.temp.to(device))
                loss_reg = reg_loss_fn(yhat, b.y.to(device))
                loss_total = loss_recon + (lambda_label * loss_reg)

            scaler.scale(loss_total).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_recon_val = float(loss_recon.detach().cpu())
            loss_reg_val = float(loss_reg.detach().cpu())
            loss_total_val = float(loss_total.detach().cpu())
            recon_loss_avg += loss_recon_val
            reg_loss_avg += loss_reg_val
            pbar_recipe.set_postfix(loss_recon=loss_recon_val, loss_reg=loss_reg_val, loss_total=loss_total_val)
            if detailed_log and (
                step_idx == 1
                or (step_idx % max(1, log_interval_mm) == 0)
                or (step_idx == total_recipe_steps)
            ):
                tqdm.write(
                    f"[{ts()}][Detail][Epoch {ep}][MM {step_idx}/{total_recipe_steps}] "
                    f"loss_recon={loss_recon_val:.6f} loss_reg={loss_reg_val:.6f} loss_total={loss_total_val:.6f}"
                )

        recon_loss_avg /= max(1, len(recipe_loader_train))
        reg_loss_avg /= max(1, len(recipe_loader_train))
        graph_cache_eval, kg_cache_eval = precompute_graph_kg_cache(mm_fuser.graph_encoder, kg, mm_fuser.kg_proj, smiles_lookup, device, _dgl_cuda)
        recon_eval, mse, mae, r2 = eval_recipe_and_reg(graph_cache_eval, kg_cache_eval)

        if r2 > best_r2:
            best_r2 = r2
            save_teacher_multimodal(best_r2_dir, tokenizer, model_mlm, recon_head, reg_head, mm_fuser, smiles2idx, idx2smiles, addpyh_dir)
        if recon_eval < best_recon:
            best_recon = recon_eval
            save_teacher_multimodal(best_recon_dir, tokenizer, model_mlm, recon_head, reg_head, mm_fuser, smiles2idx, idx2smiles, addpyh_dir)

        save_teacher_multimodal(last_dir, tokenizer, model_mlm, recon_head, reg_head, mm_fuser, smiles2idx, idx2smiles, addpyh_dir)
        print(
            f"[Epoch {ep}] MLM={mlm_loss_avg:.4f} | RECON={recon_loss_avg:.4f} (val {recon_eval:.4f}) | "
            f"REG={reg_loss_avg:.4f} | test MSE={mse:.4f} MAE={mae:.4f} R2={r2:.4f} | "
            f"bestR2={best_r2:.4f} bestRecon={best_recon:.4f}"
        )


def main():
    ap = argparse.ArgumentParser("ChemBERTa multimodal teacher: text + add_pyh graph modality")
    ap.add_argument("--excel_path", type=str, required=True)
    ap.add_argument("--sheet_name", type=str, required=True)
    ap.add_argument("--label_col", type=str, required=True)
    ap.add_argument("--addpyh_dir", type=str, default="/home/featurize/work/MulTeacher/add_pyh")
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size_recipe", type=int, default=128)
    ap.add_argument("--batch_size_mlm", type=int, default=128)
    ap.add_argument("--mlm_prob", type=float, default=0.15)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--lambda_label", type=float, default=0.3)
    ap.add_argument("--lambda_mlm", type=float, default=1.0)
    ap.add_argument("--reg_loss_type", type=str, default="huber", choices=["huber", "mse"])
    ap.add_argument("--steps_per_epoch_mlm", type=int, default=300)
    ap.add_argument("--detailed_log", action="store_true", help="print per-step detailed logs for MLM and MM stages")
    ap.add_argument("--log_interval_mlm", type=int, default=20, help="detailed log interval for MLM steps")
    ap.add_argument("--log_interval_mm", type=int, default=10, help="detailed log interval for MM steps")
    args = ap.parse_args()

    train_stage1_multimodal(
        excel_path=args.excel_path,
        sheet_name=args.sheet_name,
        label_col=args.label_col,
        addpyh_dir=args.addpyh_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        batch_size_recipe=args.batch_size_recipe,
        batch_size_mlm=args.batch_size_mlm,
        mlm_prob=args.mlm_prob,
        max_length=args.max_length,
        lambda_label=args.lambda_label,
        lambda_mlm=args.lambda_mlm,
        reg_loss_type=args.reg_loss_type,
        steps_per_epoch_mlm=args.steps_per_epoch_mlm,
        detailed_log=args.detailed_log,
        log_interval_mlm=args.log_interval_mlm,
        log_interval_mm=args.log_interval_mm,
    )


if __name__ == "__main__":
    main()
