# AGENTS.md

## Cursor Cloud specific instructions

### Project Overview

MulTeacher is a multi-teacher knowledge distillation pipeline for electrolyte property prediction.
It has 3 stages: teacher training, knowledge distillation, and fusion. See `code/README.md` for the folder layout.

### Python Dependencies

Compatible version set (CPU, no GPU required for inference/dev):

- `torch==2.2.1+cpu` (from `https://download.pytorch.org/whl/cpu`)
- `dgl==2.1.0` (from `https://data.dgl.ai/wheels/repo.html`)
- `torchdata==0.7.1` (required by DGL; newer versions break `torchdata.datapipes`)
- `transformers<5` (v5+ requires PyTorch ≥ 2.4, which breaks DGL 2.1.0)
- `numpy<2` (PyTorch 2.2 was compiled against NumPy 1.x)
- `pydantic` (required by DGL's graphbolt)
- `pandas`, `openpyxl`, `scikit-learn`, `tqdm`

### Key Gotchas

- **DGL + PyTorch version lock**: DGL 2.1.0 ships `libgraphbolt` only for PyTorch ≤ 2.2.x. Using PyTorch 2.3+ causes `FileNotFoundError` on import.
- **NumPy 2.x incompatibility**: PyTorch 2.2 was built against NumPy 1.x; using NumPy 2.x causes `_ARRAY_API not found`.
- **torchdata version**: DGL requires `torchdata.datapipes.iter.IterDataPipe`, which was removed in `torchdata>=0.10`. Use `torchdata==0.7.1`.
- **No `requirements.txt`/`setup.py`**: Dependencies are not declared in the repo; they must be installed manually.
- **Hardcoded paths**: Runner scripts (`run_*.py`, `run_*.sh`) reference `/home/featurize/work/MulTeacher/` and `/environment/miniconda3/`. These are the original author's paths and must be adjusted if running those scripts directly.
- **Missing data files**: Training requires `Electrolyte_summary_3.5.xlsx` and `add_pyh/` graph resources, neither of which are in the repo.

### Restore Fusion Model

The pre-trained fusion model is split into parts for GitHub. Restore it:
```bash
cd code/fusion_model && bash restore_fused_model.sh
```

### Verifying the Environment

To verify all imports and model loading:
```python
import torch, dgl, transformers, pandas, numpy, openpyxl, sklearn, tqdm
from dgl.nn import PNAConv
from transformers import AutoTokenizer, RobertaModel, RobertaForMaskedLM
```

To load and run the fusion model:
```python
import sys, torch, json
sys.path.insert(0, 'code/fusion')
from train_fused_student_addpyh_multitask import FusionMultiTaskModel
checkpoint = torch.load('code/fusion_model/best_fused_multitask.pt', map_location='cpu')
# See code/fusion_model/train_args.json for model hyperparameters
```
