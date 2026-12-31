# RM-DNMF

[简体中文](#简体中文) · [English](#english)

## 简体中文

RM-DNMF 是用于空间转录组分析的双层深度非负矩阵分解模型。它结合非负基因表达矩阵和空间坐标，为每个组织采样点（spot）学习一个低维向量，可用于后续聚类。模型使用 NumPy 和 SciPy 在 CPU 上运行。

### 快速开始

在包含 `run.py` 的目录中，依次安装依赖、运行演示并执行单元测试。项目已在 Python 3.12、NumPy 1.26.4 和 SciPy 1.13.1 环境下测试。

```sh
python -m pip install -r requirements.txt
python run.py --demo
python -m unittest -v
```

演示会在内存中生成包含 64 个采样点和 80 个基因的模拟数据，无需账号、输入文件或额外下载数据。两层的秩分别为 12 和 4，每层预训练 50 步。运行后，终端应显示 `Z (64, 4)` 和 `V (4, 80)`，分别表示采样点的低维表示和基因系数矩阵的形状。演示用于验证训练流程，不复现论文图表。

### 使用自己的数据训练

准备一个 NumPy 压缩文件（`.npz`），其中包含两个稠密数值数组。**两个数组的第 i 行必须对应同一个采样点。**

| 数组名 | 形状 | 要求 |
| --- | --- | --- |
| `X` | 采样点数 × 基因数 | 表达值均为有限的非负数，且至少有一个值大于零 |
| `coords` | 采样点数 × 空间维数 | 坐标值均为有限数，通常有两列 |

如果已有名为 `adata` 的 AnnData 对象，可以用下列代码导出当前表达矩阵和空间坐标。请先完成数据预处理和基因筛选，避免使用经过中心化或 Z 分数标准化的表达矩阵。

```python
import numpy as np
from scipy.sparse import issparse

x = adata.X.toarray() if issparse(adata.X) else np.asarray(adata.X)
xy = np.asarray(adata.obsm["spatial"])
np.savez_compressed("input.npz", X=x, coords=xy)
```

在 `input.npz` 所在的项目目录中运行训练。第二条命令可查看所有命令行选项。

```sh
python run.py --input input.npz --ranks 150 5 --output results/fit.npz
python run.py --help
```

选择两层的秩时，需满足 **1 ≤ 输出层秩 ≤ 隐藏层秩 ≤ min(采样点数, 基因数)**。

- 默认隐藏层秩为 150，输出层秩为 5，随机种子为 50。每层预训练 1000 步，随后最多进行 200 次联合更新。
- 当目标函数值的相对变化小于 0.0001，或连续 5 次更新未取得更低的目标函数值时，训练提前停止。
- 高斯核宽度 `--sigma` 默认为 1，单位与空间坐标相同。程序不会自动缩放坐标。当采样点间距远大于核宽度时，采样点之间的相互影响会很弱。

省略 `--output` 时，程序只打印训练摘要。指定该参数后，程序会新建一个 `.npz` 文件，若目标文件已存在则拒绝覆盖。

| 输出数组 | 含义 |
| --- | --- |
| `Z` | 采样点的低维表示，每行对应一个输入采样点，可用于后续聚类 |
| `V` | 最终系数矩阵，每列对应一个输入基因 |
| `objective` | 目标函数值序列，每次联合更新记录一个值 |

用矩阵乘法 `Z @ V` 可重构表达矩阵。输出文件仅包含数值数组，请另行保存采样点和基因的标识符。请勿将输入数据和拟合结果上传到公开仓库。

### 在 Python 中调用模型

```python
import numpy as np
from rm_dnmf import fit

with np.load("input.npz", allow_pickle=False) as data:
    z, v, history = fit(data["X"], data["coords"], ranks=(150, 5), seed=50)
```

还可以通过 [`rm_dnmf.py`](rm_dnmf.py) 中的 `fit` 函数设置正则化权重、Rényi 熵的阶数和停止条件，默认值见函数定义。

实现采用数值稳定的 softmax，并通过分解后的矩阵乘积计算基因图相关项，避免显式构建稠密的基因间关系矩阵。训练仍需存储稠密表达矩阵和采样点之间的核矩阵。将大型稀疏矩阵转为稠密矩阵前，请先检查可用内存。本项目仅涵盖模型拟合。

[返回顶部](#rm-dnmf) · [English](#english)

---

## English

Two-layer deep nonnegative matrix factorization for spatial transcriptomics.
The model learns a low-dimensional vector for each tissue spot from nonnegative
gene expression and spatial coordinates. It runs on the CPU with NumPy and SciPy.

### Quick start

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

### Train on your data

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

### Python API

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

[Back to top](#rm-dnmf) · [简体中文](#简体中文)
