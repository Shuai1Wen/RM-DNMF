# RM-DNMF

Two-layer deep nonnegative matrix factorization for spatial transcriptomics.
The model learns a low-dimensional vector for each tissue spot from nonnegative
gene expression and spatial coordinates. It runs on the CPU with NumPy and SciPy.

## Quick start

Run these commands from the folder containing `run.py` in a Python environment
(tested with Python 3.12, NumPy 1.26.4 and SciPy 1.13.1).

```sh
python -m pip install -r requirements.txt
python run.py --demo
python -m unittest -v
```

The demo generates 64 spots and 80 genes in memory. It uses ranks 12 and 4
and 50 pretraining steps per layer. Expect a 64 by 4 spot embedding and
a 4 by 80 coefficient matrix. No download, account or input file is needed.
The demo tests the training pipeline and does not reproduce a paper figure.

## Train on your data

Prepare a NumPy archive with two dense numeric arrays in **the same spot order**.

| Key | Shape | Meaning |
| --- | --- | --- |
| `X` | spots × genes | Finite nonnegative expression values with some positive signal |
| `coords` | spots × dimensions | Finite spatial coordinates, typically two columns |

For an existing AnnData object named `adata`, the following example uses
its current expression matrix and spatial coordinates. Preprocessing and
gene selection are up to the caller. Avoid centered or z-scored data.

```python
import numpy as np
from scipy.sparse import issparse

x = adata.X.toarray() if issparse(adata.X) else np.asarray(adata.X)
xy = np.asarray(adata.obsm["spatial"])
np.savez_compressed("input.npz", X=x, coords=xy)
```

```sh
python run.py --input input.npz --ranks 150 5 --output results/fit.npz
python run.py --help
```

Choose ranks so that 1 ≤ output rank ≤ hidden rank ≤ min(spots, genes).
Training defaults to ranks 150 and 5, seed 50, 1000 pretraining steps per
layer and at most 200 joint updates. Training stops when the relative change
in the objective drops below 0.0001 or after five iterations without improvement.
The Gaussian kernel width (`--sigma`, default 1) uses the same units as
the coordinates. Large distances relative to this width suppress interactions
between spots. The program does not rescale coordinates.

Without `--output`, the command only prints a summary. With it, the program
creates a new archive and refuses to overwrite an existing file.

| Output | Interpretation |
| --- | --- |
| `Z` | Spot embedding, one row per input spot, suitable for downstream clustering |
| `V` | Final coefficients, one column per input gene |
| `objective` | One objective value per joint update |

The reconstruction is `Z @ V`. Keep spot and gene identifiers separately.
The output contains numeric arrays only. Keep input data and fitted results private.

## Python API

```python
import numpy as np
from rm_dnmf import fit

with np.load("input.npz", allow_pickle=False) as data:
    z, v, history = fit(data["X"], data["coords"], ranks=(150, 5), seed=50)
```

The API also exposes the regularization weights, Renyi order and stopping
parameters. See `fit` in `rm_dnmf.py` for defaults. The implementation uses
factored products for the gene graph and a numerically stable softmax.
It avoids a dense genes-by-genes graph but still uses dense expression arrays
and a spots-by-spots kernel. Check available memory before converting large
sparse matrices. This repository covers model fitting only.
