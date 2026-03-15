#!/usr/bin/env python3
import os
import subprocess
from datetime import datetime
from typing import List


PYTHON_BIN = "/environment/miniconda3/bin/python"
TRAIN_SCRIPT = "/home/featurize/work/MulTeacher/chemberta_md_recipe_recon_mlm_weakreg_stage1_multimodal.py"
EXCEL_PATH = "/home/featurize/work/MulTeacher/Electrolyte_summary_3.5.xlsx"
ADDPYH_DIR = "/home/featurize/work/MulTeacher/add_pyh"
LOG_DIR = "/home/featurize/work/MulTeacher/logs"
OUT_ROOT = "/home/featurize/work/MulTeacher"
TRAIN_PROC_KEY = "chemberta_md_recipe_recon_mlm_weakreg_stage1_multimodal.py"


def run(cmd, log_file):
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w", encoding="utf-8") as f:
        f.write(f"[START] {datetime.now().isoformat()}\n")
        f.write("COMMAND: " + " ".join(cmd) + "\n\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"\n[END] {datetime.now().isoformat()} exit_code={p.returncode}\n")
    return p.returncode


def read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def is_oom_log(log_file: str) -> bool:
    txt = read_text(log_file)
    keys = [
        "OutOfMemoryError",
        "CUDA out of memory",
        "CUBLAS_STATUS_ALLOC_FAILED",
        "CUDA error: out of memory",
    ]
    return any(k in txt for k in keys)


def cleanup_stale_train_procs():
    # 某些异常（如 OOM）后 dataloader worker 可能残留，统一清理
    subprocess.run(
        ["/usr/bin/bash", "-lc", f"pgrep -f '{TRAIN_PROC_KEY}' | xargs -r kill -9"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def main():
    tasks = [
        ("字节_计算数据", "Anion Ratio", 0.3, os.path.join(OUT_ROOT, "teacher_stage1_mm_md_lambda_0.3")),
        ("字节_计算数据", "Anion Ratio", 0.7, os.path.join(OUT_ROOT, "teacher_stage1_mm_md_lambda_0.7")),
        ("Diffmx_计算数据", "Conductivity", 0.3, os.path.join(OUT_ROOT, "teacher_stage1_mm_diffmx_lambda_0.3")),
        ("Diffmx_计算数据", "Conductivity", 0.7, os.path.join(OUT_ROOT, "teacher_stage1_mm_diffmx_lambda_0.7")),
    ]

    batch_candidates: List[int] = [192, 160, 128, 112, 96, 80, 64, 48, 32]
    success_batch = None

    for bs in batch_candidates:
        print(f"\n=== Try unified batch_size_recipe=batch_size_mlm={bs} ===")
        all_ok = True
        oom_happened = False

        for i, (sheet, label_col, lam, out_dir) in enumerate(tasks, start=1):
            tag = f"{sheet}_lambda{lam}"
            log_file = os.path.join(LOG_DIR, f"run_teacher_stage1_multimodal_{i}_{tag}.log")
            cmd = [
                PYTHON_BIN, "-u", TRAIN_SCRIPT,
                "--excel_path", EXCEL_PATH,
                "--sheet_name", sheet,
                "--label_col", label_col,
                "--addpyh_dir", ADDPYH_DIR,
                "--output_dir", out_dir,
                "--epochs", "10",
                "--lr", "2e-5",
                "--batch_size_recipe", str(bs),
                "--batch_size_mlm", str(bs),
                "--max_length", "256",
                "--lambda_label", str(lam),
                "--lambda_mlm", "1.0",
                "--reg_loss_type", "huber",
                "--steps_per_epoch_mlm", "300",
                "--seed", "100",
            ]
            print(f"[{i}/4] {tag} -> {out_dir}")
            print(f"log: {log_file}")
            code = run(cmd, log_file)
            print(f"exit_code={code}")

            if code != 0:
                if is_oom_log(log_file):
                    print(f"OOM detected at batch={bs}, fallback to smaller batch.")
                    oom_happened = True
                    all_ok = False
                    cleanup_stale_train_procs()
                    break
                print("Non-OOM failure detected. Stop and inspect logs.")
                return

        if all_ok:
            success_batch = bs
            print(f"\nSUCCESS: unified highest feasible batch={bs} for all 4 teachers.")
            break

        if not oom_happened:
            # 非 OOM 且未 all_ok 的情况已 return；这里仅保护分支
            return

    if success_batch is None:
        print("\nNo feasible batch found in candidates:", batch_candidates)


if __name__ == "__main__":
    main()
