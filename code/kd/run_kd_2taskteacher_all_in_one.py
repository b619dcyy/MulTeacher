#!/usr/bin/env python3
import csv
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone


PROJECT_DIR = "/home/featurize/work/MulTeacher"
TRAIN_PY = os.path.join(PROJECT_DIR, "distill_student_from_teachers_weight_v5.py")
EVAL_PY = os.path.join(PROJECT_DIR, "evaluate_student_v5.py")
EXCEL_PATH = os.path.join(PROJECT_DIR, "Electrolyte_summary_3.5.xlsx")
SUMMARY_CSV = os.path.join(PROJECT_DIR, "kd_4teacher_ep20_summary.csv")
LOG_PATH = os.path.join(PROJECT_DIR, "run_kd_4teacher_ep20_all_in_one.log")
PROCESS_LOG_PATH = os.path.join(PROJECT_DIR, "logs", "run_kd_4teacher_ep20_all_in_one.process.log")

# 4 ep20 teachers requested by user:
TEACHER_DIRS = ",".join([
    os.path.join(PROJECT_DIR, "teacher_stage1_mm_md_lambda_0.3_ep20", "best_r2"),
    os.path.join(PROJECT_DIR, "teacher_stage1_mm_md_lambda_0.7_ep20", "best_r2"),
    os.path.join(PROJECT_DIR, "teacher_stage1_mm_diffmx_lambda_0.3_ep20", "best_r2"),
    os.path.join(PROJECT_DIR, "teacher_stage1_mm_diffmx_lambda_0.7_ep20", "best_r2"),
])

# Same KD parameters as baseline_v5_no_stage1_2epoch_tuned_stage_ratio_8003seedbest
BASE_CFG = {
    "sheet_md": "字节_计算数据",
    "epochs_stage1": 0,
    "epochs_stage2": 2,
    "epochs_stage3": 1,
    "batch_size_kd": 64,
    "batch_size_task": 64,
    "lr": 2e-5,
    "max_length": 128,
    "seed": 100,
    "alpha": 0.5,
    "beta": 1.0,
    "kappa_f": 1.0,
    "layer_w_smiles": 0.5,
    "layer_w_formula": 0.5,
    "progress_interval": 200,
    "progress_ema": 0.8,
    "progress_eta": 5.0,
    "compat_phi": 0.35,
    "temperature": 2.0,
    "gamma": 2.0,
    "lambda_logit": 1.0,
    "lambda_feature": 0.02,
    "lambda_task_max": 1.0,
}

TARGETS = [
    ("字节_实验数据", "Conductivity"),
    ("Liquid_Cond(来自Polymer)", "Conductivity (S/cm)"),
    ("Quasi-solid_Cond(来自Polymer)", "Conductivity (S/cm)"),
    ("LCE", "LCE"),
    ("离子迁移数", "t+"),
    ("黏度", "viscosity(cP)"),
]


def slug(s: str) -> str:
    out = []
    for ch in s:
        if ch.isalnum() or ("\u4e00" <= ch <= "\u9fff"):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_")


def log(msg: str):
    line = f"[{datetime.now().isoformat()}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, phase_name: str = ""):
    prefix = f"[{phase_name}] " if phase_name else ""
    log(prefix + "RUN: " + " ".join(cmd))
    with open(PROCESS_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"\n# {datetime.now().isoformat()} {prefix}COMMAND\n")
        f.write(" ".join(cmd) + "\n")
        subprocess.run(cmd, check=True, stdout=f, stderr=subprocess.STDOUT)


def load_test_metrics(report_path: str):
    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["metrics_log_space"]["test"]


def append_summary(row):
    header = [
        "experiment", "output_dir", "excel_path", "sheet_md", "sheet_exp", "cond_col",
        "teacher_dirs", "test_mse", "test_mae", "test_r2"
    ]
    rows = []
    if os.path.exists(SUMMARY_CSV):
        with open(SUMMARY_CSV, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

    updated = False
    for i, r in enumerate(rows):
        if r.get("experiment") == row["experiment"]:
            rows[i] = row
            updated = True
            break
    if not updated:
        rows.append(row)

    with open(SUMMARY_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def save_repro(out_dir, exp_name, train_cmd, eval_cmd, report_path):
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy2(TRAIN_PY, os.path.join(out_dir, f"train_code_{exp_name}.py"))
    shutil.copy2(EVAL_PY, os.path.join(out_dir, "evaluate_student_v5.py"))
    train_sh = os.path.join(out_dir, f"run_train_{exp_name}.sh")
    eval_sh = os.path.join(out_dir, f"run_eval_{exp_name}.sh")
    with open(train_sh, "w", encoding="utf-8") as f:
        f.write("#!/usr/bin/env bash\nset -euo pipefail\n")
        f.write(" ".join(train_cmd) + "\n")
    with open(eval_sh, "w", encoding="utf-8") as f:
        f.write("#!/usr/bin/env bash\nset -euo pipefail\n")
        f.write(" ".join(eval_cmd) + "\n")
    os.chmod(train_sh, 0o755)
    os.chmod(eval_sh, 0o755)

    manifest = {
        "experiment_name": exp_name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "excel_path": EXCEL_PATH,
        "sheet_md": BASE_CFG["sheet_md"],
        "teacher_dirs": TEACHER_DIRS,
        "report_path": report_path,
        "train_script": os.path.basename(train_sh),
        "eval_script": os.path.basename(eval_sh),
    }
    with open(os.path.join(out_dir, f"experiment_manifest_{exp_name}.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def main():
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        f.write("")
    os.makedirs(os.path.dirname(PROCESS_LOG_PATH), exist_ok=True)
    with open(PROCESS_LOG_PATH, "w", encoding="utf-8") as f:
        f.write("")
    log("Start all-in-one KD workflow for 4-teacher setup")
    log(f"Summary file: {SUMMARY_CSV}")
    log(f"Process log: {PROCESS_LOG_PATH}")

    for idx, (sheet_exp, cond_col) in enumerate(TARGETS, start=1):
        exp_slug = slug(sheet_exp)
        exp_name = f"kd_4teacher_ep20_target_{exp_slug}"
        out_dir = os.path.join(PROJECT_DIR, f"student_distilled_v5_4teacher_ep20_{exp_slug}")
        report_path = os.path.join(out_dir, f"eval_report_{exp_slug}.json")
        log(f"[{idx}/{len(TARGETS)}] {exp_name} | sheet={sheet_exp} | cond_col={cond_col}")

        train_cmd = [
            "python", "-u", TRAIN_PY,
            "--excel_path", EXCEL_PATH,
            "--sheet_md", BASE_CFG["sheet_md"],
            "--sheet_exp", sheet_exp,
            "--cond_col", cond_col,
            "--teacher_dirs", TEACHER_DIRS,
            "--output_dir", out_dir,
            "--use_task_data",
            "--epochs_stage1", str(BASE_CFG["epochs_stage1"]),
            "--epochs_stage2", str(BASE_CFG["epochs_stage2"]),
            "--epochs_stage3", str(BASE_CFG["epochs_stage3"]),
            "--batch_size_kd", str(BASE_CFG["batch_size_kd"]),
            "--batch_size_task", str(BASE_CFG["batch_size_task"]),
            "--lr", str(BASE_CFG["lr"]),
            "--max_length", str(BASE_CFG["max_length"]),
            "--seed", str(BASE_CFG["seed"]),
            "--alpha", str(BASE_CFG["alpha"]),
            "--beta", str(BASE_CFG["beta"]),
            "--kappa_f", str(BASE_CFG["kappa_f"]),
            "--layer_w_smiles", str(BASE_CFG["layer_w_smiles"]),
            "--layer_w_formula", str(BASE_CFG["layer_w_formula"]),
            "--progress_interval", str(BASE_CFG["progress_interval"]),
            "--progress_ema", str(BASE_CFG["progress_ema"]),
            "--progress_eta", str(BASE_CFG["progress_eta"]),
            "--compat_phi", str(BASE_CFG["compat_phi"]),
            "--temperature", str(BASE_CFG["temperature"]),
            "--gamma", str(BASE_CFG["gamma"]),
            "--lambda_logit", str(BASE_CFG["lambda_logit"]),
            "--lambda_feature", str(BASE_CFG["lambda_feature"]),
            "--lambda_task_max", str(BASE_CFG["lambda_task_max"]),
        ]
        run(train_cmd, phase_name=f"{exp_name} TRAIN")

        eval_cmd = [
            "python", EVAL_PY,
            "--excel_path", EXCEL_PATH,
            "--sheet_name", sheet_exp,
            "--cond_col", cond_col,
            "--student_dir", out_dir,
            "--report_path", report_path,
            "--test_size", "0.2",
            "--seed", str(BASE_CFG["seed"]),
            "--batch_size", "256",
            "--max_length", str(BASE_CFG["max_length"]),
        ]
        run(eval_cmd, phase_name=f"{exp_name} EVAL")

        metrics = load_test_metrics(report_path)
        log(f"Metrics test: {metrics}")

        row = {
            "experiment": exp_name,
            "output_dir": out_dir,
            "excel_path": EXCEL_PATH,
            "sheet_md": BASE_CFG["sheet_md"],
            "sheet_exp": sheet_exp,
            "cond_col": cond_col,
            "teacher_dirs": TEACHER_DIRS,
            "test_mse": str(metrics["mse"]),
            "test_mae": str(metrics["mae"]),
            "test_r2": str(metrics["r2"]),
        }
        append_summary(row)
        save_repro(out_dir, exp_name, train_cmd, eval_cmd, report_path)
        log(f"Finished {exp_name}")

    log("All targets finished.")


if __name__ == "__main__":
    main()
