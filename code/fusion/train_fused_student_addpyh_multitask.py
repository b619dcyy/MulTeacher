#!/usr/bin/env python3
import os
import json
import math
import random
import argparse
import pickle
import copy
from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from transformers import AutoTokenizer, RobertaModel
from tqdm import tqdm


MODEL_ID = "seyonec/ChemBERTa-zinc-base-v1"
SMILES_COLS = [f"Solvents Smiles {i}" for i in range(1, 9)] + [f"Salt Smiles {i}" for i in range(1, 4)]
COMP_COLS = [f"Mol % {i}" for i in range(1, 12)]
TEMP_COL = "Temperature(°C )"

TARGET_PRESETS = {
    # 兼容历史6任务配置
    "default6": [
        ("字节_实验数据", "Conductivity"),
        ("Liquid_Cond(来自Polymer)", "Conductivity (S/cm)"),
        ("Quasi-solid_Cond(来自Polymer)", "Conductivity (S/cm)"),
        ("LCE", "LCE"),
        ("离子迁移数", "t+"),
        ("黏度", "viscosity(cP)"),
    ],
    # 本次需求：1教师+3学生对应的4任务
    "teacher1_student3_4tasks": [
        ("字节_计算数据", "Anion Ratio"),
        ("字节_实验数据", "Conductivity"),
        ("离子迁移数", "t+"),
        ("黏度", "viscosity(cP)"),
    ],
}

DEFAULT_STUDENT_DIRS = [
    "student_distilled_v5_4teacher_字节_实验数据",
    "student_distilled_v5_4teacher_Liquid_Cond_来自Polymer",
    "student_distilled_v5_4teacher_Quasi_solid_Cond_来自Polymer",
    "student_distilled_v5_4teacher_LCE",
    "student_distilled_v5_4teacher_离子迁移数",
    "student_distilled_v5_4teacher_黏度",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_targets(preset: str) -> List[Tuple[str, str]]:
    if preset not in TARGET_PRESETS:
        raise ValueError(f"Unknown --targets_preset={preset}, valid={list(TARGET_PRESETS.keys())}")
    return TARGET_PRESETS[preset]


def aggregate_formula_latent(
    cls_per_component: torch.Tensor,
    owner: torch.LongTensor,
    weight: torch.FloatTensor,
    batch_size: int,
) -> torch.Tensor:
    device = cls_per_component.device
    owner = owner.to(device)
    weight = weight.to(device)
    hidden = cls_per_component.size(1)
    out = torch.zeros(batch_size, hidden, device=device)
    denom = torch.zeros(batch_size, device=device)
    out.index_add_(0, owner, cls_per_component * weight.unsqueeze(1))
    denom.index_add_(0, owner, weight)
    denom = torch.clamp(denom, min=1e-8)
    return out / denom.unsqueeze(1)


def component_summary_features(
    cls_per_component: torch.Tensor,
    owner: torch.LongTensor,
    weight: torch.FloatTensor,
    batch_size: int,
) -> torch.Tensor:
    device = cls_per_component.device
    owner = owner.to(device)
    weight = torch.clamp(weight.to(device), min=0.0)
    hidden = cls_per_component.size(1)

    wsum = torch.zeros(batch_size, device=device)
    wsum.index_add_(0, owner, weight)
    wsum = torch.clamp(wsum, min=1e-8)

    mean = torch.zeros(batch_size, hidden, device=device)
    mean.index_add_(0, owner, cls_per_component * weight.unsqueeze(1))
    mean = mean / wsum.unsqueeze(1)

    var = torch.zeros(batch_size, hidden, device=device)
    centered = (cls_per_component - mean[owner]) ** 2
    var.index_add_(0, owner, centered * weight.unsqueeze(1))
    var = var / wsum.unsqueeze(1)
    std = torch.sqrt(torch.clamp(var, min=1e-8))

    maxv = torch.full((batch_size, hidden), -1e9, device=device)
    for i in range(cls_per_component.size(0)):
        idx = int(owner[i].item())
        maxv[idx] = torch.maximum(maxv[idx], cls_per_component[i])

    return torch.cat([mean, std, maxv], dim=1)


def prop_stats(molpct: List[float]) -> List[float]:
    arr = np.asarray([float(x) for x in molpct], dtype=np.float32)
    if arr.size == 0:
        return [0.0] * 7
    s = float(arr.sum())
    p = arr / (s + 1e-12)
    entropy = float(-(p * np.log(p + 1e-12)).sum())
    return [
        float(arr.size),
        s,
        float(arr.mean()),
        float(arr.std()),
        float(arr.max()),
        float(arr.min()),
        entropy,
    ]


@dataclass
class Sample:
    smiles: List[str]
    molpct: List[float]
    temp: float
    task_id: int
    y: float
    task_name: str
    kg_feat: List[float]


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


def load_addpyh_kg_features(addpyh_dir: str) -> Dict[str, np.ndarray]:
    try:
        import dgl
    except Exception as e:
        raise RuntimeError("dgl is required to load uploaded add_pyh graph files.") from e

    kg_path = os.path.join(addpyh_dir, "kg_graph.bin")
    dict_path = os.path.join(addpyh_dir, "smiles_graph_dict.pkl")
    if not (os.path.exists(kg_path) and os.path.exists(dict_path)):
        raise FileNotFoundError(f"Missing add_pyh resources: {kg_path} or {dict_path}")

    graphs, _ = dgl.load_graphs(kg_path)
    kg = graphs[0]
    with open(dict_path, "rb") as f:
        smiles_graph_dict = pickle.load(f)

    out = {}
    for smi, val in smiles_graph_dict.items():
        idx = int(val[0])
        feats = []
        for name in KG_FEATURE_NAMES:
            feats.append(float(kg.ndata[name][idx]))
        out[smi] = np.asarray(feats, dtype=np.float32)
    return out


def load_multitask_samples(
    excel_path: str,
    kg_map: Dict[str, np.ndarray],
    targets: List[Tuple[str, str]],
    task_max_samples: Dict[int, int],
    max_samples: int = 0,
) -> List[Sample]:
    out = []
    for task_id, (sheet, label_col) in enumerate(targets):
        df = pd.read_excel(excel_path, sheet_name=sheet)
        task_samples = []
        for _, row in df.iterrows():
            smiles, molpct = [], []
            for s_col, c_col in zip(SMILES_COLS, COMP_COLS):
                s = row.get(s_col)
                c = row.get(c_col)
                if pd.notna(s):
                    smiles.append(str(s).strip())
                    molpct.append(float(c) if pd.notna(c) else 0.0)
            if not smiles:
                continue
            y = row.get(label_col)
            if pd.isna(y):
                continue
            temp = row.get(TEMP_COL)
            temp = float(temp) if pd.notna(temp) else 25.0
            w = np.asarray(molpct, dtype=np.float32)
            w = w / (w.sum() + 1e-12)
            kg_acc = np.zeros(len(KG_FEATURE_NAMES), dtype=np.float32)
            for smi, wi in zip(smiles, w):
                if smi in kg_map:
                    kg_acc += wi * kg_map[smi]
            task_samples.append(
                Sample(
                    smiles=smiles,
                    molpct=molpct,
                    temp=temp,
                    task_id=task_id,
                    y=float(y),
                    task_name=sheet,
                    kg_feat=kg_acc.tolist(),
                )
            )
        cap = int(task_max_samples.get(task_id, 0))
        if cap > 0 and len(task_samples) > cap:
            random.shuffle(task_samples)
            task_samples = task_samples[:cap]
        out.extend(task_samples)
    if max_samples > 0 and len(out) > max_samples:
        random.shuffle(out)
        out = out[:max_samples]
    return out


def parse_task_max_samples(spec: str) -> Dict[int, int]:
    """
    Parse "task_id:cap,task_id:cap" into dict.
    Example: "0:1000,3:500"
    """
    out: Dict[int, int] = {}
    spec = (spec or "").strip()
    if not spec:
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid --task_max_samples token: {tok}")
        k, v = tok.split(":", 1)
        tid = int(k.strip())
        cap = int(v.strip())
        if tid < 0 or cap < 0:
            raise ValueError(f"Invalid task_max_samples pair: {tok}")
        out[tid] = cap
    return out


class MultiTaskFormulaDataset(Dataset):
    def __init__(self, samples: List[Sample]):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            "smiles": s.smiles,
            "molpct": s.molpct,
            "temp": s.temp,
            "task_id": s.task_id,
            "y": s.y,
            "prop_feat": prop_stats(s.molpct),
            "kg_feat": s.kg_feat,
        }


def collate_formula(items):
    flat_smiles, owner, weight = [], [], []
    for i, it in enumerate(items):
        for smi, w in zip(it["smiles"], it["molpct"]):
            flat_smiles.append(smi)
            owner.append(i)
            weight.append(float(w))
    return {
        "flat_smiles": flat_smiles,
        "owner": torch.tensor(owner, dtype=torch.long),
        "weight": torch.tensor(weight, dtype=torch.float32),
        "temp": torch.tensor([it["temp"] for it in items], dtype=torch.float32),
        "task_id": torch.tensor([it["task_id"] for it in items], dtype=torch.long),
        "y": torch.tensor([it["y"] for it in items], dtype=torch.float32),
        "prop_feat": torch.tensor([it["prop_feat"] for it in items], dtype=torch.float32),
        "kg_feat": torch.tensor([it["kg_feat"] for it in items], dtype=torch.float32),
    }


class AddPyhStyleRegressor(nn.Module):
    """
    轻量 add_pyh 风格回归分支：
    - 输入：组分级表示统计(summary) + 配比统计 + 温度
    - 输出：回归值 + 中间表示 h_pyh
    """
    def __init__(self, in_dim: int, rep_dim: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, rep_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(rep_dim, 1)

    def forward(self, x):
        h = self.backbone(x)
        y = self.head(h).squeeze(1)
        return y, h


class FusionMultiTaskModel(nn.Module):
    class ResidualBlock(nn.Module):
        def __init__(self, dim: int, dropout: float = 0.1):
            super().__init__()
            self.ln = nn.LayerNorm(dim)
            self.ff = nn.Sequential(
                nn.Linear(dim, dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(dim * 2, dim),
                nn.Dropout(dropout),
            )

        def forward(self, x):
            return x + self.ff(self.ln(x))

    def __init__(
        self,
        in_dim: int,
        num_tasks: int,
        hidden: int = 256,
        rep_dim: int = 128,
        decoder_variant: str = "a",
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, rep_dim),
            nn.GELU(),
        )
        self.shared_blocks = nn.Sequential(
            self.ResidualBlock(rep_dim, dropout=0.1),
            self.ResidualBlock(rep_dim, dropout=0.1),
            self.ResidualBlock(rep_dim, dropout=0.1),
        )
        self.task_embedding = nn.Embedding(num_tasks, 64)
        self.task_film = nn.Sequential(
            nn.Linear(64, rep_dim * 2),
            nn.GELU(),
            nn.Linear(rep_dim * 2, rep_dim * 2),
        )
        self.decoder_variant = decoder_variant

        def build_decoder():
            if decoder_variant == "b":
                # Option B: deeper per-task decoder with LayerNorm + wider hidden dims
                return nn.Sequential(
                    nn.Linear(rep_dim, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(512, 256),
                    nn.LayerNorm(256),
                    nn.GELU(),
                    nn.Dropout(0.10),
                    nn.Linear(256, 128),
                    nn.GELU(),
                    nn.Linear(128, 1),
                )
            return nn.Sequential(
                nn.Linear(rep_dim, 256),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )

        self.decoders = nn.ModuleList([build_decoder() for _ in range(num_tasks)])

    def forward(self, x, task_id):
        z = self.input_proj(x)
        z = self.shared_blocks(z)
        t_emb = self.task_embedding(task_id)
        gamma_beta = self.task_film(t_emb)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)
        z = z * (1.0 + 0.1 * torch.tanh(gamma)) + 0.1 * beta
        out = torch.zeros(x.size(0), device=x.device)
        for tid, dec in enumerate(self.decoders):
            mask = (task_id == tid)
            if mask.any():
                out[mask] = dec(z[mask]).squeeze(1)
        return out, z


def build_student_encoders(project_dir: str, student_dirs: List[str], device: torch.device):
    abs_dirs = [d if os.path.isabs(d) else os.path.join(project_dir, d) for d in student_dirs]
    for d in abs_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"student dir not found: {d}")
    tokenizer = AutoTokenizer.from_pretrained(abs_dirs[0])
    encoders = []
    for d in abs_dirs:
        m = RobertaModel.from_pretrained(d).to(device)
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
        encoders.append(m)
    return tokenizer, encoders, abs_dirs


def precompute_features(
    loader: DataLoader,
    tokenizer,
    encoders: List[RobertaModel],
    device: torch.device,
    max_length: int = 128,
):
    all_student, all_summary, all_prop, all_temp, all_task, all_y, all_kg = [], [], [], [], [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Precompute student/addpyh inputs"):
            enc = tokenizer(
                batch["flat_smiles"],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            owner = batch["owner"].to(device)
            weight = batch["weight"].to(device)
            bsz = batch["temp"].size(0)

            z_list = []
            first_cls = None
            for i, model in enumerate(encoders):
                out = model(**enc)
                cls = out.last_hidden_state[:, 0, :]
                if i == 0:
                    first_cls = cls
                z = aggregate_formula_latent(cls, owner, weight, bsz)
                z_list.append(z)

            student_repr = torch.stack(z_list, dim=1).cpu()  # [B, 6, H]
            summary = component_summary_features(first_cls, owner, weight, bsz).cpu()  # [B, 3H]

            all_student.append(student_repr)
            all_summary.append(summary)
            all_prop.append(batch["prop_feat"])
            all_temp.append(batch["temp"].unsqueeze(1))
            all_task.append(batch["task_id"])
            all_y.append(batch["y"])
            all_kg.append(batch["kg_feat"])

    return {
        "student_repr": torch.cat(all_student, dim=0),
        "summary_feat": torch.cat(all_summary, dim=0),
        "prop_feat": torch.cat(all_prop, dim=0),
        "temp": torch.cat(all_temp, dim=0),
        "task_id": torch.cat(all_task, dim=0),
        "y": torch.cat(all_y, dim=0),
        "kg_feat": torch.cat(all_kg, dim=0),
    }


def _transform_task_target(y: torch.Tensor, task_idx: int, log1p_task_ids: set):
    if task_idx in log1p_task_ids:
        return torch.log1p(torch.clamp(y, min=0.0))
    return y


def _inverse_task_target(y: np.ndarray, task_idx: int, transform: str):
    if transform == "log1p":
        return np.expm1(y)
    return y


def fit_task_normalizer(y: torch.Tensor, task_id: torch.Tensor, num_tasks: int, log1p_task_ids: set):
    stats = {}
    y_norm = torch.zeros_like(y)
    for t in range(num_tasks):
        mask = (task_id == t)
        if mask.any():
            y_t = _transform_task_target(y[mask], t, log1p_task_ids)
            mu = y_t.mean()
            std = y_t.std().clamp(min=1e-6)
        else:
            mu = torch.tensor(0.0, dtype=y.dtype)
            std = torch.tensor(1.0, dtype=y.dtype)
        transform = "log1p" if t in log1p_task_ids else "none"
        stats[t] = {"mean": float(mu), "std": float(std), "transform": transform}
        if mask.any():
            y_norm[mask] = (_transform_task_target(y[mask], t, log1p_task_ids) - mu) / std
    return y_norm, stats


def inverse_task_norm(y_norm: np.ndarray, task_id: np.ndarray, stats: Dict[int, Dict[str, float]]):
    out = np.zeros_like(y_norm)
    for t in np.unique(task_id):
        mask = task_id == t
        mu = stats[int(t)]["mean"]
        std = stats[int(t)]["std"]
        transform = stats[int(t)].get("transform", "none")
        y_t = y_norm[mask] * std + mu
        out[mask] = _inverse_task_target(y_t, int(t), transform)
    return out


def clone_state_dict_to_cpu(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def main():
    ap = argparse.ArgumentParser("Fuse multi-encoder representations for multi-task decoding")
    ap.add_argument("--project_dir", type=str, default="/home/featurize/work/MulTeacher")
    ap.add_argument("--excel_path", type=str, default="/home/featurize/work/MulTeacher/Electrolyte_summary_3.5.xlsx")
    ap.add_argument("--student_dirs", type=str, default=",".join(DEFAULT_STUDENT_DIRS))
    ap.add_argument(
        "--targets_preset",
        type=str,
        default="default6",
        choices=list(TARGET_PRESETS.keys()),
        help="Target-task preset: default6 or teacher1_student3_4tasks",
    )
    ap.add_argument("--pyh_task_id", type=int, default=0, help="Task id used for Stage A add_pyh-style single-task training")
    ap.add_argument("--addpyh_dir", type=str, default="/home/featurize/work/MulTeacher/add_pyh")
    ap.add_argument("--output_dir", type=str, default="/home/featurize/work/MulTeacher/fused_student_addpyh_multitask")
    ap.add_argument("--max_samples", type=int, default=4096, help="0 for all")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--pyh_epochs", type=int, default=15)
    ap.add_argument("--fusion_epochs", type=int, default=30)
    ap.add_argument("--fusion_rep_dim", type=int, default=896, help="shared fusion encoder output dim")
    ap.add_argument(
        "--decoder_variant",
        type=str,
        default="a",
        choices=["a", "b"],
        help="Per-task decoder variant: a=baseline, b=deeper decoder",
    )
    ap.add_argument(
        "--fusion_input_mode",
        type=str,
        default="with_addpyh",
        choices=["with_addpyh", "encoder_only"],
        help="with_addpyh: 4*768 + add_pyh branch; encoder_only: only 4*768",
    )
    ap.add_argument("--use_task_balanced_loss", type=int, default=1, help="1 to average loss across tasks in batch")
    ap.add_argument("--use_balanced_sampling", type=int, default=0, help="1 to use per-task balanced sampling for fusion training")
    ap.add_argument(
        "--dynamic_weight_mode",
        type=str,
        default="none",
        choices=["none", "dwa"],
        help="Dynamic task weight mode for fusion loss",
    )
    ap.add_argument("--dwa_temperature", type=float, default=2.0, help="DWA temperature")
    ap.add_argument(
        "--task_max_samples",
        type=str,
        default="",
        help='Per-task sample cap, format "task_id:cap,task_id:cap" (e.g. "0:1000")',
    )
    ap.add_argument("--log1p_task_ids", type=str, default="5", help="comma-separated task ids for log1p target transform")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] {device}")
    targets = resolve_targets(args.targets_preset)
    print(f"[Targets preset] {args.targets_preset} -> {targets}")
    task_max_samples = parse_task_max_samples(args.task_max_samples)
    if task_max_samples:
        print(f"[Task Sample Cap] {task_max_samples}")

    student_dirs = [s.strip() for s in args.student_dirs.split(",") if s.strip()]
    tokenizer, encoders, abs_student_dirs = build_student_encoders(args.project_dir, student_dirs, device)
    print(f"[Students] loaded {len(encoders)} encoders")

    if args.fusion_input_mode == "with_addpyh":
        kg_map = load_addpyh_kg_features(args.addpyh_dir)
        print(f"[add_pyh files] loaded KG features for {len(kg_map)} molecules from {args.addpyh_dir}")
    else:
        kg_map = {}
        print("[add_pyh] disabled by fusion_input_mode=encoder_only")
    samples = load_multitask_samples(
        args.excel_path,
        kg_map=kg_map,
        targets=targets,
        task_max_samples=task_max_samples,
        max_samples=args.max_samples,
    )
    print(f"[Samples] total={len(samples)}")
    ds = MultiTaskFormulaDataset(samples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_formula, num_workers=0)

    feat = precompute_features(loader, tokenizer, encoders, device, max_length=args.max_length)
    N = feat["y"].shape[0]
    print(f"[Precompute] N={N}, student_repr={tuple(feat['student_repr'].shape)}")

    idx = np.arange(N)
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=args.seed, stratify=feat["task_id"].numpy())
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    test_idx = torch.tensor(test_idx, dtype=torch.long)

    y_train = feat["y"][train_idx].clone()
    task_train = feat["task_id"][train_idx]
    log1p_task_ids = set()
    for tok in args.log1p_task_ids.split(","):
        tok = tok.strip()
        if tok:
            log1p_task_ids.add(int(tok))
    y_train_norm, task_stats = fit_task_normalizer(
        y_train, task_train, num_tasks=len(targets), log1p_task_ids=log1p_task_ids
    )
    y_all_norm = torch.zeros_like(feat["y"])
    y_all_norm[train_idx] = y_train_norm
    for t in range(len(targets)):
        mask = (feat["task_id"][test_idx] == t)
        if mask.any():
            mu = task_stats[t]["mean"]
            std = task_stats[t]["std"]
            y_test_t = feat["y"][test_idx[mask]]
            if task_stats[t].get("transform", "none") == "log1p":
                y_test_t = torch.log1p(torch.clamp(y_test_t, min=0.0))
            y_all_norm[test_idx[mask]] = (y_test_t - mu) / std

    mse = nn.MSELoss()
    pyh_eval = {"enabled": False}
    pyh_repr = torch.empty((N, 0), dtype=feat["student_repr"].dtype)
    pyh_model = None
    add_mu = None
    add_std = None
    add_task_id = None

    if args.fusion_input_mode == "with_addpyh":
        summary_input = torch.cat([feat["summary_feat"], feat["prop_feat"], feat["kg_feat"], feat["temp"]], dim=1)
        pyh_model = AddPyhStyleRegressor(in_dim=summary_input.shape[1], rep_dim=128).to(device)
        opt_pyh = torch.optim.AdamW(pyh_model.parameters(), lr=args.lr)

        add_task_id = int(args.pyh_task_id)
        if add_task_id < 0 or add_task_id >= len(targets):
            raise ValueError(f"--pyh_task_id out of range: {add_task_id}, valid [0, {len(targets)-1}]")
        add_train_mask = feat["task_id"][train_idx] == add_task_id
        add_test_mask = feat["task_id"][test_idx] == add_task_id
        add_train_idx = train_idx[add_train_mask]
        add_test_idx = test_idx[add_test_mask]
        if add_train_idx.numel() == 0:
            raise RuntimeError(f"No training samples for add_pyh task_id={add_task_id} ({targets[add_task_id][0]}).")

        y_add_train = feat["y"][add_train_idx]
        add_mu = y_add_train.mean()
        add_std = y_add_train.std().clamp(min=1e-6)

        print(f"[Train] add_pyh model (single task: {targets[add_task_id][0]})")
        for ep in range(1, args.pyh_epochs + 1):
            pyh_model.train()
            perm = add_train_idx[torch.randperm(add_train_idx.shape[0])]
            losses = []
            for i in range(0, perm.shape[0], args.batch_size):
                bidx = perm[i:i + args.batch_size]
                x = summary_input[bidx].to(device)
                yb = ((feat["y"][bidx] - add_mu) / add_std).to(device)
                pred, _ = pyh_model(x)
                loss = mse(pred, yb)
                opt_pyh.zero_grad()
                loss.backward()
                opt_pyh.step()
                losses.append(float(loss.item()))
            print(f"  [Pyh Epoch {ep}/{args.pyh_epochs}] loss={np.mean(losses):.6f}")

        pyh_eval = {"enabled": True, "task_name": targets[add_task_id][0]}
        if add_test_idx.numel() > 0:
            pyh_model.eval()
            with torch.no_grad():
                pred_add_norm, _ = pyh_model(summary_input[add_test_idx].to(device))
            pred_add = (pred_add_norm.cpu() * add_std + add_mu).numpy()
            y_add = feat["y"][add_test_idx].cpu().numpy()
            pyh_eval.update({
                "test_mse": float(mean_squared_error(y_add, pred_add)),
                "test_mae": float(mean_absolute_error(y_add, pred_add)),
                "test_r2": float(r2_score(y_add, pred_add)),
                "train_samples": int(add_train_idx.numel()),
                "test_samples": int(add_test_idx.numel()),
            })
            print(
                f"[add_pyh eval] r2={pyh_eval['test_r2']:.4f} "
                f"mse={pyh_eval['test_mse']:.6f} mae={pyh_eval['test_mae']:.6f}"
            )

        pyh_model.eval()
        with torch.no_grad():
            _, pyh_repr = pyh_model(summary_input.to(device))
        pyh_repr = pyh_repr.cpu()

    # ---- Stage B: fusion encoder + per-task decoder ----
    student_flat = feat["student_repr"].reshape(N, -1)  # [N, num_encoder*H]
    if args.fusion_input_mode == "with_addpyh":
        fusion_input = torch.cat([student_flat, pyh_repr], dim=1)
    else:
        fusion_input = student_flat
    fusion_model = FusionMultiTaskModel(
        in_dim=fusion_input.shape[1],
        num_tasks=len(targets),
        hidden=512,
        rep_dim=args.fusion_rep_dim,
        decoder_variant=args.decoder_variant,
    ).to(device)
    print(
        "[Fusion Shape] "
        f"student_flat={tuple(student_flat.shape)}, "
        f"pyh_repr={tuple(pyh_repr.shape)}, "
        f"fusion_input={tuple(fusion_input.shape)}, "
        f"fusion_rep_dim={args.fusion_rep_dim}, "
        f"decoder_variant={args.decoder_variant}"
    )
    opt_fuse = torch.optim.AdamW(fusion_model.parameters(), lr=args.lr)

    print(f"[Train] fusion encoder + {len(targets)} decoders")
    print(
        "[Train Config] "
        f"use_task_balanced_loss={bool(args.use_task_balanced_loss)}, "
        f"use_balanced_sampling={bool(args.use_balanced_sampling)}, "
        f"dynamic_weight_mode={args.dynamic_weight_mode}, "
        f"dwa_temperature={args.dwa_temperature}, "
        f"log1p_task_ids={sorted(log1p_task_ids)}"
    )
    best_r2 = -1e9
    best_state = None
    history = []
    task_loss_history = []

    task_train_indices = {}
    for t in range(len(targets)):
        idx_t = train_idx[(feat["task_id"][train_idx] == t)]
        if idx_t.numel() == 0:
            raise RuntimeError(f"No training samples for task_id={t} ({targets[t][0]})")
        task_train_indices[t] = idx_t

    for ep in range(1, args.fusion_epochs + 1):
        fusion_model.train()
        if args.dynamic_weight_mode == "dwa" and len(task_loss_history) >= 2:
            prev = task_loss_history[-1]
            prev2 = task_loss_history[-2]
            ratio = prev / np.clip(prev2, 1e-8, None)
            ratio = np.clip(ratio, 1e-4, 1e4)
            ex = np.exp(ratio / float(args.dwa_temperature))
            task_weights_np = len(targets) * ex / (np.sum(ex) + 1e-12)
        else:
            task_weights_np = np.ones(len(targets), dtype=np.float32)
        task_weights = torch.tensor(task_weights_np, dtype=torch.float32, device=device)
        print(
            f"[Epoch {ep}] task_weights="
            + ", ".join([f"{targets[i][0]}:{task_weights_np[i]:.4f}" for i in range(len(targets))])
        )

        perm = train_idx[torch.randperm(train_idx.shape[0])]
        epoch_steps = int(math.ceil(train_idx.shape[0] / args.batch_size))
        train_losses = []
        epoch_task_loss_sum = np.zeros(len(targets), dtype=np.float64)
        epoch_task_loss_cnt = np.zeros(len(targets), dtype=np.int64)
        for i in range(epoch_steps):
            if args.use_balanced_sampling:
                sampled_task = torch.randint(0, len(targets), (args.batch_size,))
                bidx = torch.empty(args.batch_size, dtype=torch.long)
                for t in range(len(targets)):
                    m = (sampled_task == t)
                    c = int(m.sum().item())
                    if c > 0:
                        pool = task_train_indices[t]
                        ridx = torch.randint(0, pool.shape[0], (c,))
                        bidx[m] = pool[ridx]
            else:
                bidx = perm[i * args.batch_size:(i + 1) * args.batch_size]
                if bidx.numel() == 0:
                    continue
            x = fusion_input[bidx].to(device)
            tid = feat["task_id"][bidx].to(device)
            yb = y_all_norm[bidx].to(device)
            pred, _ = fusion_model(x, tid)

            sq = (pred - yb) ** 2
            task_losses = []
            active_tasks = []
            for t in range(len(targets)):
                m = (tid == t)
                if m.any():
                    lt = sq[m].mean()
                    task_losses.append(lt)
                    active_tasks.append(t)
                    epoch_task_loss_sum[t] += float(lt.detach().cpu())
                    epoch_task_loss_cnt[t] += 1

            if args.dynamic_weight_mode == "none":
                if args.use_task_balanced_loss:
                    loss = torch.stack(task_losses).mean()
                else:
                    loss = mse(pred, yb)
            else:
                if args.use_task_balanced_loss:
                    weighted_sum = torch.tensor(0.0, device=device)
                    weight_den = torch.tensor(0.0, device=device)
                    for t, lt in zip(active_tasks, task_losses):
                        weighted_sum = weighted_sum + task_weights[t] * lt
                        weight_den = weight_den + task_weights[t]
                    loss = weighted_sum / torch.clamp(weight_den, min=1e-8)
                else:
                    sample_w = task_weights[tid]
                    loss = torch.mean(sq * sample_w)

            opt_fuse.zero_grad()
            loss.backward()
            opt_fuse.step()
            train_losses.append(float(loss.item()))

        fusion_model.eval()
        with torch.no_grad():
            x_te = fusion_input[test_idx].to(device)
            tid_te = feat["task_id"][test_idx].to(device)
            pred_te_norm, _ = fusion_model(x_te, tid_te)
        pred_te_norm = pred_te_norm.cpu().numpy()
        y_te_norm = y_all_norm[test_idx].numpy()
        tid_np = feat["task_id"][test_idx].numpy()
        pred_te = inverse_task_norm(pred_te_norm, tid_np, task_stats)
        y_te = inverse_task_norm(y_te_norm, tid_np, task_stats)
        test_r2 = r2_score(y_te, pred_te)
        test_mse = mean_squared_error(y_te, pred_te)
        test_mae = mean_absolute_error(y_te, pred_te)

        history.append({
            "epoch": ep,
            "train_loss": float(np.mean(train_losses)),
            "test_r2": float(test_r2),
            "test_mse": float(test_mse),
            "test_mae": float(test_mae),
        })
        epoch_task_loss_mean = epoch_task_loss_sum / np.clip(epoch_task_loss_cnt.astype(np.float64), 1, None)
        task_loss_history.append(epoch_task_loss_mean)
        print(
            f"  [Fusion Epoch {ep}/{args.fusion_epochs}] "
            f"train_loss={np.mean(train_losses):.6f} test_r2={test_r2:.4f} test_mse={test_mse:.6f}"
        )
        print(
            f"  [Fusion Epoch {ep}] per_task_train_loss="
            + ", ".join([f"{targets[i][0]}:{epoch_task_loss_mean[i]:.6f}" for i in range(len(targets))])
        )
        if test_r2 > best_r2:
            best_r2 = test_r2
            best_state = {"fusion_model": clone_state_dict_to_cpu(fusion_model.state_dict())}
            if pyh_model is not None:
                best_state["pyh_model"] = clone_state_dict_to_cpu(pyh_model.state_dict())

    # save artifacts
    torch.save(best_state, os.path.join(args.output_dir, "best_fused_multitask.pt"))
    if pyh_model is not None:
        torch.save(
            {
                "pyh_model_state": pyh_model.state_dict(),
                "input_dim": int(summary_input.shape[1]),
                "rep_dim": 128,
                "task_id": int(add_task_id),
                "task_name": targets[add_task_id][0],
                "norm_mean": float(add_mu),
                "norm_std": float(add_std),
                "eval": pyh_eval,
            },
            os.path.join(args.output_dir, "addpyh_model_single_task.pt"),
        )
    torch.save(
        {
            "student_repr": feat["student_repr"],
            "summary_feat": feat["summary_feat"],
            "prop_feat": feat["prop_feat"],
            "temp": feat["temp"],
            "task_id": feat["task_id"],
            "y": feat["y"],
            "pyh_repr": pyh_repr,
        },
        os.path.join(args.output_dir, "cached_features.pt"),
    )
    report = {
        "excel_path": args.excel_path,
        "student_dirs": abs_student_dirs,
        "num_samples": int(N),
        "train_size": int(train_idx.shape[0]),
        "test_size": int(test_idx.shape[0]),
        "best_test_r2": float(best_r2),
        "addpyh_single_task_eval": pyh_eval,
        "history": history,
        "task_mapping": {str(i): targets[i][0] for i in range(len(targets))},
        "task_target_col": {str(i): targets[i][1] for i in range(len(targets))},
        "log1p_task_ids": sorted(list(log1p_task_ids)),
        "use_task_balanced_loss": bool(args.use_task_balanced_loss),
        "use_balanced_sampling": bool(args.use_balanced_sampling),
        "dynamic_weight_mode": args.dynamic_weight_mode,
        "dwa_temperature": args.dwa_temperature,
        "task_max_samples": task_max_samples,
        "task_norm_stats": task_stats,
        "targets_preset": args.targets_preset,
        "fusion_input_mode": args.fusion_input_mode,
        "final_task_weights": task_weights_np.tolist(),
        "decoder_variant": args.decoder_variant,
    }
    with open(os.path.join(args.output_dir, "fusion_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"[Saved] {args.output_dir}")
    print(f"[Best Test R2] {best_r2:.6f}")


if __name__ == "__main__":
    main()
