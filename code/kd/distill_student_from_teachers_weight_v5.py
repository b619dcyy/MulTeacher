import os
import json
import math
import random
import argparse
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, RobertaModel, RobertaForMaskedLM
from tqdm import tqdm

MODEL_ID = "seyonec/ChemBERTa-zinc-base-v1"
SHEET_MD_DEFAULT = "字节_计算数据"
SHEET_EXP_DEFAULT = "字节_实验数据"
DEFAULT_COND_COL = "Conductivity"

SMILES_COLS = [f"Solvents Smiles {i}" for i in range(1, 9)] + [f"Salt Smiles {i}" for i in range(1, 4)]
COMP_COLS = [f"Mol % {i}" for i in range(1, 12)]
TEMP_COL = "Temperature(°C )"
LABEL_COL = "Anion Ratio"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_md_data(excel_path: str, sheet_name: str):
    print(f"[Load KD data] {excel_path} | sheet={sheet_name}")
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    print(f"[KD rows] {len(df)}")

    formula_smiles, formula_molpct, labels, temps = [], [], [], []
    for _, row in df.iterrows():
        smi_list, mol_list = [], []
        for s_col, c_col in zip(SMILES_COLS, COMP_COLS):
            s = row.get(s_col)
            c = row.get(c_col)
            if pd.notna(s):
                smi_list.append(str(s).strip())
                mol_list.append(float(c) if pd.notna(c) else 0.0)

        y = row.get(LABEL_COL)
        if pd.isna(y):
            continue

        t = row.get(TEMP_COL)
        t = float(t) if pd.notna(t) else 25.0

        formula_smiles.append(smi_list)
        formula_molpct.append(mol_list)
        labels.append(float(y))
        temps.append(t)

    print(f"[KD usable samples] {len(labels)}")
    return formula_smiles, formula_molpct, np.array(labels, np.float32), np.array(temps, np.float32)


def load_exp_data(excel_path: str, sheet_name: str, cond_col: str):
    print(f"[Load Task data] {excel_path} | sheet={sheet_name}")
    df = pd.read_excel(excel_path, sheet_name=sheet_name)
    print(f"[Task rows] {len(df)}")

    formula_smiles, formula_molpct, ylog, temps = [], [], [], []
    for _, row in df.iterrows():
        smi_list, mol_list = [], []
        for s_col, c_col in zip(SMILES_COLS, COMP_COLS):
            s = row.get(s_col)
            c = row.get(c_col)
            if pd.notna(s):
                smi_list.append(str(s).strip())
                mol_list.append(float(c) if pd.notna(c) else 0.0)

        y = row.get(cond_col)
        if pd.isna(y):
            continue

        y = float(y)
        y_log = math.log(y + 1e-12)

        t = row.get(TEMP_COL)
        t = float(t) if pd.notna(t) else 25.0

        formula_smiles.append(smi_list)
        formula_molpct.append(mol_list)
        ylog.append(y_log)
        temps.append(t)

    print(f"[Task usable samples] {len(ylog)}")
    return formula_smiles, formula_molpct, np.array(ylog, np.float32), np.array(temps, np.float32)


def aggregate_formula_latent(cls_per_component: torch.Tensor,
                             owner: torch.LongTensor,
                             weight: torch.FloatTensor,
                             batch_size: int) -> torch.Tensor:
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


def compute_wasserstein_distance(p_student: torch.Tensor, p_teacher: torch.Tensor) -> float:
    p_s = p_student.detach().float()
    p_t = p_teacher.detach().float()

    p_s = torch.clamp(p_s, min=0.0)
    p_t = torch.clamp(p_t, min=0.0)
    p_s = p_s / (p_s.sum() + 1e-12)
    p_t = p_t / (p_t.sum() + 1e-12)

    cdf_s = torch.cumsum(p_s, dim=0)
    cdf_t = torch.cumsum(p_t, dim=0)
    wd1 = torch.sum(torch.abs(cdf_s - cdf_t))
    return float(wd1.cpu())


def compute_mean_deviance(logits: torch.Tensor, num_samples: int = 100) -> float:
    probs_samples = []
    with torch.no_grad():
        for _ in range(num_samples):
            noisy_logits = logits + torch.randn_like(logits) * 0.1
            probs = F.softmax(noisy_logits, dim=-1)
            probs_samples.append(probs)

        probs_samples = torch.stack(probs_samples)
        deviances = []
        for probs in probs_samples:
            dev = -2 * torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
            deviances.append(dev)
        deviances = torch.stack(deviances)
        mean_dev = torch.mean(deviances)
    return float(mean_dev.cpu())


class TeacherWeightCalculator:
    """V5沿用V4动态教师权重：可靠性 + 多层WKD-F + Progress-WKD-L"""

    def __init__(self,
                 num_teachers: int,
                 alpha: float = 0.5,
                 beta: float = 1.0,
                 kappa_f: float = 1.0,
                 progress_interval: int = 200,
                 progress_ema: float = 0.8,
                 progress_eta: float = 5.0,
                 compat_phi: float = 0.35,
                 layer_w_smiles: float = 0.5,
                 layer_w_formula: float = 0.5):
        self.num_teachers = num_teachers
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.kappa_f = float(kappa_f)

        self.progress_interval = int(progress_interval)
        self.progress_ema = float(progress_ema)
        self.progress_eta = float(progress_eta)
        self.compat_phi = float(compat_phi)

        s = float(layer_w_smiles) + float(layer_w_formula) + 1e-12
        self.layer_w_smiles = float(layer_w_smiles) / s
        self.layer_w_formula = float(layer_w_formula) / s

        self.reliability_scores = [[] for _ in range(num_teachers)]
        self.compatibility_scores = [[] for _ in range(num_teachers)]
        self.progress_scores = [[] for _ in range(num_teachers)]
        self.weights_history = [[] for _ in range(num_teachers)]

        self._ema_wkd_l = [None for _ in range(num_teachers)]
        self._prev_ema_wkd_l = [None for _ in range(num_teachers)]
        self._latest_progress = np.zeros(num_teachers, dtype=np.float32)

    @staticmethod
    def _diag_stats(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu = torch.mean(x, dim=0)
        var = torch.var(x, dim=0, unbiased=False)
        sigma = torch.sqrt(var + 1e-6)
        return mu, sigma

    def _wkdf_multilayer(self,
                         student_smiles: torch.Tensor,
                         student_formula: torch.Tensor,
                         teacher_smiles: torch.Tensor,
                         teacher_formula: torch.Tensor) -> float:
        mu_ss, sig_ss = self._diag_stats(student_smiles)
        mu_sf, sig_sf = self._diag_stats(student_formula)
        mu_ts, sig_ts = self._diag_stats(teacher_smiles)
        mu_tf, sig_tf = self._diag_stats(teacher_formula)

        wd_smiles = torch.sqrt(torch.sum((mu_ss - mu_ts) ** 2) + torch.sum((sig_ss - sig_ts) ** 2))
        wd_formula = torch.sqrt(torch.sum((mu_sf - mu_tf) ** 2) + torch.sum((sig_sf - sig_tf) ** 2))
        return float((self.layer_w_smiles * wd_smiles + self.layer_w_formula * wd_formula).detach().cpu())

    def _compute_progress_if_needed(self,
                                    global_step: int,
                                    student_logits: torch.Tensor,
                                    teacher_logits_list: List[torch.Tensor]) -> None:
        if global_step % self.progress_interval != 0:
            return

        with torch.no_grad():
            p_s = F.softmax(student_logits, dim=-1)
            Ds = []
            for t_logits in teacher_logits_list:
                p_t = F.softmax(t_logits, dim=-1)
                wd_list = []
                for j in range(p_s.size(0)):
                    wd_list.append(compute_wasserstein_distance(p_s[j], p_t[j]))
                Ds.append(float(np.mean(wd_list)))

            v = []
            for i, D in enumerate(Ds):
                if self._ema_wkd_l[i] is None:
                    self._ema_wkd_l[i] = D
                    self._prev_ema_wkd_l[i] = D
                else:
                    self._prev_ema_wkd_l[i] = self._ema_wkd_l[i]
                    self._ema_wkd_l[i] = self.progress_ema * self._ema_wkd_l[i] + (1.0 - self.progress_ema) * D
                speed = (self._prev_ema_wkd_l[i] - self._ema_wkd_l[i]) / float(self.progress_interval)
                v.append(speed)

            v = np.array(v, dtype=np.float32)
            v_norm = (v - v.mean()) / (v.std() + 1e-8)
            ex = np.exp(self.progress_eta * v_norm)
            P = ex / (ex.sum() + 1e-12)

            self._latest_progress = P.astype(np.float32)
            for i in range(self.num_teachers):
                self.progress_scores[i].append(float(self._latest_progress[i]))

    def compute_weights(self,
                        global_step: int,
                        student_smiles_features: torch.Tensor,
                        student_formula_features: torch.Tensor,
                        student_logits: torch.Tensor,
                        teacher_smiles_features: List[torch.Tensor],
                        teacher_formula_features: List[torch.Tensor],
                        teacher_logits: List[torch.Tensor]) -> torch.Tensor:
        self._compute_progress_if_needed(global_step, student_logits, teacher_logits)

        reliability = []
        compat = []
        for i in range(self.num_teachers):
            mean_dev = compute_mean_deviance(teacher_logits[i])
            R_i = float(np.exp(-self.beta * mean_dev))
            reliability.append(R_i)
            self.reliability_scores[i].append(R_i)

            wd_f = self._wkdf_multilayer(
                student_smiles_features, student_formula_features,
                teacher_smiles_features[i], teacher_formula_features[i]
            )
            C_feat_i = float(np.exp(-self.kappa_f * wd_f))
            P_i = float(self._latest_progress[i])
            C_i = (1.0 - self.compat_phi) * C_feat_i + self.compat_phi * P_i
            compat.append(C_i)
            self.compatibility_scores[i].append(C_i)

        R = np.array(reliability, dtype=np.float32)
        C = np.array(compat, dtype=np.float32)
        R = R / (R.sum() + 1e-12)
        C = C / (C.sum() + 1e-12)

        combined = self.alpha * R + (1.0 - self.alpha) * C
        w = np.exp(combined) / (np.exp(combined).sum() + 1e-12)

        for i in range(self.num_teachers):
            self.weights_history[i].append(float(w[i]))
        return torch.tensor(w, dtype=torch.float32)

    def get_average_weights(self) -> Dict[str, np.ndarray]:
        avg_reliability = np.array([np.mean(s) if len(s) else 0.0 for s in self.reliability_scores], dtype=np.float32)
        avg_compat = np.array([np.mean(s) if len(s) else 0.0 for s in self.compatibility_scores], dtype=np.float32)
        avg_progress = np.array([np.mean(s) if len(s) else 0.0 for s in self.progress_scores], dtype=np.float32)
        avg_weight = np.array([np.mean(s) if len(s) else 0.0 for s in self.weights_history], dtype=np.float32)
        return {
            "reliability": avg_reliability,
            "compatibility": avg_compat,
            "progress": avg_progress,
            "combined": avg_weight,
        }


class DistillDataset(Dataset):
    def __init__(self, smiles, molpct, temps):
        self.smiles = smiles
        self.molpct = molpct
        self.temps = temps

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        return {
            "smiles": self.smiles[idx],
            "molpct": self.molpct[idx],
            "temp": float(self.temps[idx]),
        }


class TaskDataset(Dataset):
    def __init__(self, smiles, molpct, ylog, temps):
        self.smiles = smiles
        self.molpct = molpct
        self.ylog = ylog
        self.temps = temps

    def __len__(self):
        return len(self.ylog)

    def __getitem__(self, idx):
        return {
            "smiles": self.smiles[idx],
            "molpct": self.molpct[idx],
            "ylog": float(self.ylog[idx]),
            "temp": float(self.temps[idx]),
        }


def collate_md(items):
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
    }


def collate_task(items):
    out = collate_md(items)
    out["ylog"] = torch.tensor([it["ylog"] for it in items], dtype=torch.float32)
    return out


class StudentV5(nn.Module):
    def __init__(self, base_model_id: str = MODEL_ID, num_layers: int = 6):
        super().__init__()
        base = RobertaModel.from_pretrained(base_model_id)
        config = base.config
        config.num_hidden_layers = num_layers

        self.encoder = RobertaModel(config)
        self.encoder.embeddings.load_state_dict(base.embeddings.state_dict())
        for i in range(num_layers):
            self.encoder.encoder.layer[i].load_state_dict(base.encoder.layer[i].state_dict())

        hidden = self.encoder.config.hidden_size
        self.task_head = nn.Sequential(
            nn.Linear(hidden + 1, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def encode_formula(self, input_ids, attention_mask, owner, weight, batch_size):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        z = aggregate_formula_latent(cls, owner, weight, batch_size)
        return cls, z

    def predict_task(self, z, temp):
        x = torch.cat([z, temp.unsqueeze(1)], dim=1)
        return self.task_head(x).squeeze(1)


def parse_teacher_dirs(s: str):
    dirs = [x.strip() for x in s.split(",") if x.strip()]
    resolved = []
    for d in dirs:
        d2 = os.path.abspath(os.path.expanduser(d))
        if not os.path.isdir(d2):
            raise FileNotFoundError(f"[Teacher path not found] {d2}")
        resolved.append(d2)
    return resolved


def load_teacher_encoder(local_dir: str, device: str):
    local_dir = os.path.abspath(os.path.expanduser(local_dir))
    print(f"[Load Teacher] {local_dir}")
    m = RobertaForMaskedLM.from_pretrained(local_dir, local_files_only=True).to(device)
    m.eval()
    return m.roberta


def weighted_kd_loss(student_logits: torch.Tensor,
                     teacher_logits_list: List[torch.Tensor],
                     weights: torch.Tensor,
                     temperature: float = 2.0) -> torch.Tensor:
    weights = weights.to(student_logits.device)
    p_t_weighted = torch.zeros_like(student_logits)
    for i, t_logits in enumerate(teacher_logits_list):
        p_t = F.softmax(t_logits / temperature, dim=-1)
        p_t_weighted += weights[i] * p_t
    return F.kl_div(
        F.log_softmax(student_logits / temperature, dim=-1),
        p_t_weighted,
        reduction="batchmean",
    ) * (temperature ** 2)


def weighted_multilayer_feature_loss(student_smiles_features: torch.Tensor,
                                     student_formula_features: torch.Tensor,
                                     teacher_smiles_list: List[torch.Tensor],
                                     teacher_formula_list: List[torch.Tensor],
                                     weights: torch.Tensor,
                                     gamma: float = 2.0,
                                     layer_w_smiles: float = 0.5,
                                     layer_w_formula: float = 0.5) -> torch.Tensor:
    device = student_formula_features.device
    weights = weights.to(device)

    s = float(layer_w_smiles) + float(layer_w_formula) + 1e-12
    w_smi = float(layer_w_smiles) / s
    w_for = float(layer_w_formula) / s

    def stats(x: torch.Tensor):
        mu = torch.mean(x, dim=0)
        var = torch.var(x, dim=0, unbiased=False)
        sigma = torch.sqrt(var + 1e-6)
        return mu, sigma

    mu_ss, sig_ss = stats(student_smiles_features)
    mu_sf, sig_sf = stats(student_formula_features)

    total = torch.tensor(0.0, device=device)
    for i in range(len(teacher_formula_list)):
        mu_ts, sig_ts = stats(teacher_smiles_list[i])
        mu_tf, sig_tf = stats(teacher_formula_list[i])

        mean_dist_s = torch.sum((mu_ss - mu_ts) ** 2)
        cov_dist_s = torch.sum((sig_ss - sig_ts) ** 2)
        mean_dist_f = torch.sum((mu_sf - mu_tf) ** 2)
        cov_dist_f = torch.sum((sig_sf - sig_tf) ** 2)

        loss_i = (w_smi * (gamma * mean_dist_s + cov_dist_s) +
                  w_for * (gamma * mean_dist_f + cov_dist_f))
        total = total + weights[i] * loss_i
    return total


def cycle_next(it, loader):
    try:
        batch = next(it)
        return batch, it
    except StopIteration:
        it = iter(loader)
        batch = next(it)
        return batch, it


def lambda_task_schedule(global_step: int,
                         stage1_steps: int,
                         stage2_steps: int,
                         lambda_task_max: float) -> float:
    if global_step < stage1_steps:
        return 0.0
    if stage2_steps <= 0:
        return float(lambda_task_max)
    step_in_stage2 = min(global_step - stage1_steps + 1, stage2_steps)
    return float(lambda_task_max) * float(step_in_stage2) / float(stage2_steps)


def format_seconds(seconds: float) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "--:--:--"
    seconds = max(0, int(seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def train_distill_v5(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Device] {device}")
    set_seed(args.seed)

    md_smiles, md_molpct, md_labels, md_temps = load_md_data(args.excel_path, args.sheet_md)
    if len(md_labels) == 0:
        raise RuntimeError("0 usable KD samples")
    kd_ds = DistillDataset(md_smiles, md_molpct, md_temps)
    kd_loader = DataLoader(kd_ds, batch_size=args.batch_size_kd, shuffle=True, collate_fn=collate_md, drop_last=False)
    print(f"[KD Dataloader] batches/epoch = {len(kd_loader)}")

    task_loader = None
    if args.use_task_data:
        exp_smiles, exp_molpct, exp_ylog, exp_temps = load_exp_data(args.excel_path, args.sheet_exp, args.cond_col)
        if len(exp_ylog) == 0:
            raise RuntimeError("0 usable Task samples while --use_task_data is enabled")
        task_ds = TaskDataset(exp_smiles, exp_molpct, exp_ylog, exp_temps)
        task_loader = DataLoader(task_ds, batch_size=args.batch_size_task, shuffle=True, collate_fn=collate_task, drop_last=False)
        print(f"[Task Dataloader] batches/epoch = {len(task_loader)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    teacher_dirs = parse_teacher_dirs(args.teacher_dirs)
    teachers = [load_teacher_encoder(td, device) for td in teacher_dirs]
    num_teachers = len(teachers)
    print(f"[Teachers] loaded = {num_teachers}")

    student = StudentV5(MODEL_ID, num_layers=6).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr)

    weight_calc = TeacherWeightCalculator(
        num_teachers=num_teachers,
        alpha=args.alpha,
        beta=args.beta,
        kappa_f=args.kappa_f,
        progress_interval=args.progress_interval,
        progress_ema=args.progress_ema,
        progress_eta=args.progress_eta,
        compat_phi=args.compat_phi,
        layer_w_smiles=args.layer_w_smiles,
        layer_w_formula=args.layer_w_formula,
    )

    steps_per_epoch = max(len(kd_loader), len(task_loader) if task_loader is not None else 0)
    total_epochs = args.epochs_stage1 + args.epochs_stage2 + args.epochs_stage3
    if total_epochs <= 0:
        raise ValueError("Sum of epochs_stage1/2/3 must be > 0")

    default_total_steps = total_epochs * steps_per_epoch
    total_train_steps = args.max_train_steps if args.max_train_steps > 0 else default_total_steps

    stage_units = args.epochs_stage1 + args.epochs_stage2 + args.epochs_stage3
    if args.max_train_steps > 0:
        # Keep staged behavior under a fixed global step budget.
        stage1_steps = int(round(total_train_steps * (args.epochs_stage1 / float(stage_units))))
        stage2_steps = int(round(total_train_steps * (args.epochs_stage2 / float(stage_units))))
        stage1_steps = max(0, min(stage1_steps, total_train_steps))
        stage2_steps = max(0, min(stage2_steps, total_train_steps - stage1_steps))
    else:
        stage1_steps = args.epochs_stage1 * steps_per_epoch
        stage2_steps = args.epochs_stage2 * steps_per_epoch

    global_step = 0
    mse_loss = nn.MSELoss()
    uniform_teacher_weights = torch.full(
        (num_teachers,), 1.0 / float(num_teachers), dtype=torch.float32, device=device
    )

    print(
        "[Mode] "
        f"ablate_teacher_weight_uniform={args.ablate_teacher_weight_uniform}, "
        f"ablate_task_injection_constant={args.ablate_task_injection_constant}"
    )
    print(
        "[Schedule] "
        f"steps_per_epoch={steps_per_epoch}, total_train_steps={total_train_steps}, "
        f"stage1_steps={stage1_steps}, stage2_steps={stage2_steps}"
    )

    for ep in range(1, total_epochs + 1):
        if global_step >= total_train_steps:
            break
        student.train()
        kd_meter, task_meter, total_meter = [], [], []
        epoch_target_steps = min(steps_per_epoch, total_train_steps - global_step)
        pbar = tqdm(
            range(epoch_target_steps),
            ncols=160,
            mininterval=1.0,
            desc=f"Epoch {ep}/{total_epochs}",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
        )

        kd_it = iter(kd_loader)
        task_it = iter(task_loader) if task_loader is not None else None

        for _ in pbar:
            batch_kd, kd_it = cycle_next(kd_it, kd_loader)

            enc_kd = tokenizer(
                batch_kd["flat_smiles"],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)

            owner_kd = batch_kd["owner"].to(device)
            weight_kd = batch_kd["weight"].to(device)
            B_kd = batch_kd["temp"].size(0)

            cls_s_kd, z_s_kd = student.encode_formula(
                enc_kd["input_ids"], enc_kd["attention_mask"], owner_kd, weight_kd, B_kd
            )

            teacher_cls_list = []
            teacher_z_list = []
            with torch.no_grad():
                for teacher in teachers:
                    out_t = teacher(**enc_kd)
                    cls_t = out_t.last_hidden_state[:, 0, :]
                    z_t = aggregate_formula_latent(cls_t, owner_kd, weight_kd, B_kd)
                    teacher_cls_list.append(cls_t)
                    teacher_z_list.append(z_t)

            if args.ablate_teacher_weight_uniform:
                weights = uniform_teacher_weights
            else:
                weights = weight_calc.compute_weights(
                    global_step=global_step,
                    student_smiles_features=cls_s_kd,
                    student_formula_features=z_s_kd,
                    student_logits=z_s_kd,
                    teacher_smiles_features=teacher_cls_list,
                    teacher_formula_features=teacher_z_list,
                    teacher_logits=teacher_z_list,
                ).to(device)

            loss_kd_logit = weighted_kd_loss(z_s_kd, teacher_z_list, weights, temperature=args.temperature)
            loss_kd_feat = weighted_multilayer_feature_loss(
                student_smiles_features=cls_s_kd,
                student_formula_features=z_s_kd,
                teacher_smiles_list=teacher_cls_list,
                teacher_formula_list=teacher_z_list,
                weights=weights,
                gamma=args.gamma,
                layer_w_smiles=args.layer_w_smiles,
                layer_w_formula=args.layer_w_formula,
            )
            loss_kd = args.lambda_logit * loss_kd_logit + args.lambda_feature * loss_kd_feat

            loss_task = torch.tensor(0.0, device=device)
            if task_loader is not None:
                batch_task, task_it = cycle_next(task_it, task_loader)
                enc_task = tokenizer(
                    batch_task["flat_smiles"],
                    padding=True,
                    truncation=True,
                    max_length=args.max_length,
                    return_tensors="pt",
                ).to(device)

                owner_task = batch_task["owner"].to(device)
                weight_task = batch_task["weight"].to(device)
                temp_task = batch_task["temp"].to(device)
                y_task = batch_task["ylog"].to(device)
                B_task = temp_task.size(0)

                _, z_s_task = student.encode_formula(
                    enc_task["input_ids"], enc_task["attention_mask"], owner_task, weight_task, B_task
                )
                pred_task = student.predict_task(z_s_task, temp_task)
                loss_task = mse_loss(pred_task, y_task)

            if task_loader is None:
                lambda_task = 0.0
            elif args.ablate_task_injection_constant:
                lambda_task = float(args.lambda_task_max)
            else:
                lambda_task = lambda_task_schedule(global_step, stage1_steps, stage2_steps, args.lambda_task_max)

            loss = loss_kd + lambda_task * loss_task

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            global_step += 1

            kd_meter.append(float(loss_kd.detach().cpu()))
            task_meter.append(float(loss_task.detach().cpu()))
            total_meter.append(float(loss.detach().cpu()))

            fd = pbar.format_dict
            rate = fd.get("rate", None)
            n_done = fd.get("n", 0)
            total_n = fd.get("total", epoch_target_steps)
            eta_sec = (total_n - n_done) / rate if rate and rate > 0 else float("inf")

            pbar.set_postfix(
                kd=f"{np.mean(kd_meter):.4f}",
                task=f"{np.mean(task_meter):.4f}",
                lam_task=f"{lambda_task:.4f}",
                total=f"{np.mean(total_meter):.4f}",
                eta=format_seconds(eta_sec),
            )

        print(
            f"[Epoch {ep}] total={np.mean(total_meter):.6f} "
            f"kd={np.mean(kd_meter):.6f} task={np.mean(task_meter):.6f}"
        )
        if ep % 5 == 0:
            avg_weights = weight_calc.get_average_weights()
            print(f"[Weights] Reliability: {avg_weights['reliability']}")
            print(f"[Weights] Compatibility: {avg_weights['compatibility']}")
            print(f"[Weights] Progress: {avg_weights['progress']}")
            print(f"[Weights] Combined: {avg_weights['combined']}")

        if global_step >= total_train_steps:
            break

    os.makedirs(args.output_dir, exist_ok=True)
    student.encoder.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    torch.save(student.task_head.state_dict(), os.path.join(args.output_dir, "cond_head.pt"))

    final_weights = weight_calc.get_average_weights()
    if args.ablate_teacher_weight_uniform:
        uniform = np.ones(num_teachers, dtype=np.float32) / float(num_teachers)
        final_weights["combined"] = uniform
        # In teacher-weight ablation mode, dynamic stats are intentionally disabled.
        final_weights["reliability"] = uniform
        final_weights["compatibility"] = uniform
        final_weights["progress"] = uniform
    with open(os.path.join(args.output_dir, "teacher_weights.json"), "w") as f:
        json.dump({k: v.tolist() for k, v in final_weights.items()}, f, indent=2)

    with open(os.path.join(args.output_dir, "distill_config.json"), "w") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    print(f"[Saved] student encoder + task head -> {args.output_dir}")
    print(f"[Final Weights] {final_weights['combined']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser("V5: Dynamic multi-teacher distillation with task injection")
    ap.add_argument("--excel_path", type=str, required=True)
    ap.add_argument("--sheet_md", type=str, default=SHEET_MD_DEFAULT)
    ap.add_argument("--sheet_exp", type=str, default=SHEET_EXP_DEFAULT)
    ap.add_argument("--cond_col", type=str, default=DEFAULT_COND_COL)
    ap.add_argument("--teacher_dirs", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)

    ap.add_argument("--use_task_data", action="store_true",
                    help="Enable target-task data injection using experimental sheet")
    ap.add_argument("--epochs_stage1", type=int, default=4,
                    help="KD only")
    ap.add_argument("--epochs_stage2", type=int, default=3,
                    help="KD + ramp-up task loss")
    ap.add_argument("--epochs_stage3", type=int, default=3,
                    help="KD + fixed task loss")

    ap.add_argument("--batch_size_kd", type=int, default=32)
    ap.add_argument("--batch_size_task", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--max_train_steps", type=int, default=0,
                    help="If >0, stop after this many global update steps")

    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--kappa_f", type=float, default=1.0)
    ap.add_argument("--layer_w_smiles", type=float, default=0.5)
    ap.add_argument("--layer_w_formula", type=float, default=0.5)
    ap.add_argument("--progress_interval", type=int, default=200)
    ap.add_argument("--progress_ema", type=float, default=0.8)
    ap.add_argument("--progress_eta", type=float, default=5.0)
    ap.add_argument("--compat_phi", type=float, default=0.35)

    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--lambda_logit", type=float, default=1.0)
    ap.add_argument("--lambda_feature", type=float, default=0.02)
    ap.add_argument("--lambda_task_max", type=float, default=1.0)
    ap.add_argument("--ablate_teacher_weight_uniform", action="store_true",
                    help="Ablation: replace dynamic teacher weights with uniform weights")
    ap.add_argument("--ablate_task_injection_constant", action="store_true",
                    help="Ablation: replace staged task-injection schedule with constant lambda_task_max")

    args = ap.parse_args()
    train_distill_v5(args)
