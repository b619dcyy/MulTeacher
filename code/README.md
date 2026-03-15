# MulTeacher Workflow Code Package

This folder keeps only the files needed for the requested workflow:

1. Train 4 teacher models from two computational-data sheets.
2. Distill 6 task-specific students from those 4 teachers.
3. Fuse 1 teacher + 3 students into one fusion encoder with 4 decoders.

## Folder layout

- `teacher/`: teacher training core script + runner/daemon scripts.
- `kd/`: KD core script + runner/daemon scripts for 6 students.
- `fusion/`: fusion training core script + runner/daemon scripts.
- `fusion_model/`: final fusion artifacts for GitHub upload.

## Included fusion artifacts

- `fusion_model/best_fused_multitask.pt.part-000`
- `fusion_model/best_fused_multitask.pt.part-001`
- `fusion_model/best_fused_multitask.sha256`
- `fusion_model/fusion_report.json`
- `fusion_model/train_args.json`

Model parts are split to satisfy GitHub single-file size limits.

## Restore full model

Run inside `code/fusion_model/`:

```bash
bash restore_fused_model.sh
```

It reconstructs `best_fused_multitask.pt` and verifies SHA256.
