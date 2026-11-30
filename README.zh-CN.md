# zdime — 基于 Milne–Eddington 大气的 ZDI 正演（PyTorch 实现）

[English](README.md) | **中文**

`zdime` 在 [CuSP](https://github.com/gychen-NJU/CuSP) 的 Unno–Rachkovsky 解析解之上，构建**塞曼–多普勒成像（ZDI）正演模型**：球谐磁场、天球投影、自转几何与盘面积分全部用 PyTorch 实现，因此同一套代码既可用于正演，也可用于梯度反演。

## 功能

- **势场球谐**（ZDIpy `potential` 约定：`beta = alpha`、`gamma = 0`），场严格等于 `-∇Φ`（无旋无散，数值验证 8e-10）。
- **自转几何**：ZDIpy 式视向量、可见性、`mu`、临边昏暗、视向速度（相位 0 满足 `v_eq sin i sinθ sinφ`）。
- **盘面积分**：IQUV 四分量，权重 `A·μ·LD(μ)`，全像素共用同一偏振基。
- **GPU 批量合成**：调用 CuSP `MEForward`（8 个 ME 参数），float32 计算、float64 累加。
- **可微反演骨架**：实参数 α（自由度 `L(L+2)`）+ 全局大气参数，χ²+正则化，AdamW / LBFGS 驱动。

## 安装

```bash
git clone https://github.com/gychen-NJU/zdime.git
cd zdime
pip install -e .
```

依赖：Python ≥ 3.10、`torch ≥ 1.13`、`numpy`、`scipy`、`matplotlib`、`astropy`。CuSP 可用同级目录，或设置：

```bash
export ZDIME_CUSP_SRC=/path/to/CuSP/src
```

## 快速开始（正演）

```python
import numpy as np
from zdime.config import StarConfig, LineConfig, AtmosphereConfig, ForwardConfig, GridConfig
from zdime.model import ZDIMEForward

model = ZDIMEForward(
    star=StarConfig(radius_m=6.96e8, period_s=5*86400, inc_deg=60),
    line=LineConfig(lambda0_nm=630.25, lande_g=2.5, n_lambda=128),
    atm=AtmosphereConfig(eta0=10.0, S10=1.0, a_damp=0.5),
    fc=ForwardConfig(lmax=10, phases=tuple(i/200 for i in range(200)), device="cuda:0"),
    grid=GridConfig(n_theta=60),
)
alpha = np.load("sh_lmax10.npz")["alpha"]      # 复数 (nlm,)，单位 G
out = model.synthesize(alpha)
out["spectra"].shape                            # (200, 4, 128) = I, Q, U, V
```

`alpha` 可为复数系数（ZDIpy 顺序：`l=1..L`，每个 `l` 内 `m=0..l`），或长度为 `L(L+2)` 的实参数向量（全部实部 + `m>0` 的虚部）。

## 球谐拟合

```python
from zdime.io import read_hmi_synoptic, sample_synoptic
from zdime.grid import equal_area_grid
from zdime.sphharm import build_basis, fit_br, params_to_alpha

smap = read_hmi_synoptic("hmi.synoptic.fits")
g = equal_area_grid(60)
br = sample_synoptic(smap, g.clat, g.lon)
basis = build_basis(lmax=10, clat=g.clat, lon=g.lon)
params, stats = fit_br(br, basis)
alpha = params_to_alpha(params, lmax=10)
```

## 反演骨架

目标函数：

```text
chi2 = < ((S_model - D) / sigma)^2 >  +  lambda * <q^2>  +  先验
```

用法：

```python
from zdime.inverse import Inverter
inv = Inverter(model)
q = torch.zeros(inv.n_dof, requires_grad=True)   # alpha / 10
loss, chi2, spectra = inv.loss(q, atm, data, sig, [3])   # [3]=仅 V；[0,1,2,3]=IQUV
```

## 物理约定

| 量 | 约定 |
| --- | --- |
| 磁场 | 势场：`Br=Re(ΣαY)`、`Bθ=-Re(ΣαZ)`、`Bφ=-Re(ΣαX)` |
| 视向量 | `(sin i cos(-2π phase), sin i sin(-2π phase), cos i)`，指向观测者 |
| `v_los` | `-(view · Ω ẑ × r)`，正为红移 |
| `θ_B, φ_B` | 与视线夹角；方位角从投影自转轴 `e1` 起算，`e2 = view × e1` |
| 权重 | `A μ (1-η+ημ)`，`η = 0.66` |
| 归一化 | 在 `wing` 波长处取连续谱，`Σ(w s)/Σw` |

## 已验证

- 网格面积 `4π`；权重和与 `∫μ·LD dΩ` 差 0.06%；
- `v_los` 与解析式差 5e-16；势场 `-∇Φ` 误差 8e-10；
- `B=0` 无偏振；弱场线性（2 倍场强比 1.96）；
- CuSP 约定：`v_los>0` 红移，`θ=0/π` 时 V 反号、`θ=π/2` 时 V=0。

## 局限

- CuSP float32，1e-7 量级的 Q/U 接近数值噪声；
- ME 大气假设谱线形成区磁场均匀、源函数线性，非完整 NLTE；
- 当前反演是非线性全链路优化，AdamW 与 LBFGS 在测试中均停滞；ZDIpy 的线性化响应矩阵 + 最大熵是推荐的下一步；
- CuSP 仓库暂无明确代码许可证，再分发衍生代码前需与作者确认。

## 许可证

MIT（见 [LICENSE](LICENSE)）。

## 求解器接口（更新）

```python
from zdime.inverse import Inverter
inv = Inverter(model, lmax=10, lam=1e-5, prior_weight=1e-3, atm_mode="log")

# 初始化未知量：zeros / random(seed, scale) / 由给定 alpha 出发
q, atm = inv.init_params(init="random", seed=0, scale=1.0)
q, atm = inv.init_params(alpha=alpha0)

# 调用求解器
res = inv.solve(data, sig, sel=(3,), optimizer="adamw",
                iters=300, lr=2e-2, lr_atm=2e-3, scheduler="cosine",
                lbfgs_steps=0, lbfgs_inner=10, lbfgs_lr=0.5,
                init="random", seed=0, scale=1.0)
res["alpha"], res["spectra"], res["hist"], res["chi2"]
```

`Inverter` 构造参数：`model`、`lmax`（默认取模型 lmax）、`lam`（q 的 L2 强度）、`prior_weight`（大气参数先验权重）、`atm_mode`（"log" 或 "direct"）、`atm_ref`（先验参考值）。

---

## 使用说明（完整）

### 1. 构建模型

```python
from zdime.config import (StarConfig, LineConfig, AtmosphereConfig,
                          ForwardConfig, GridConfig)
from zdime.model import ZDIMEForward

model = ZDIMEForward(
    star=StarConfig(radius_m=6.96e8, period_s=5*86400, inc_deg=60),
    line=LineConfig(lambda0_nm=630.25, lande_g=2.5, n_lambda=128),
    atm=AtmosphereConfig(eta0=10.0, S10=1.0, a_damp=0.5),
    fc=ForwardConfig(lmax=10, phases=tuple(i/50 for i in range(50)), device="cuda:0"),
    grid=GridConfig(n_theta=20),
)
```

### 2. 建立反演器

```python
from zdime.inverse import Inverter
inv = Inverter(model, lmax=10, lam=1e-5, prior_weight=1e-3, atm_mode="log",
               atm_ref=dict(dld=3.4716e-3, eta0=10.0, S10=1.0, adamp=0.5))
```

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `model` | 必填 | `ZDIMEForward` 实例 |
| `lmax` | 模型值 | 分配 `L(L+2)` 个实参数的阶数（须与模型一致） |
| `lam` | `1e-5` | α 的 L2 正则强度 |
| `prior_weight` | `1e-3` | 大气参数先验权重 |
| `atm_mode` | `"log"` | `"log"`（对 dld/eta0/S10 取对数优化）或 `"direct"` |
| `atm_ref` | 见上 | 先验参考值 |

### 3. 初始化未知量

```python
q, atm = inv.init_params(init="zeros")                        # α = 0
q, atm = inv.init_params(init="random", seed=0, scale=1.0)    # α ~ N(0, 10·scale) G
q, atm = inv.init_params(alpha=alpha0)                        # 从给定球谐系数出发
```

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `init` | `"random"` | `"zeros"` 或 `"random"` |
| `seed` | `0` | 随机初值种子 |
| `scale` | `1.0` | `q` 的标准差；α ≈ 10·scale G |
| `alpha` | `None` | 复数球谐系数（优先于 `init`） |
| `atmosphere` | `None` | 覆盖 dld/eta0/S10/adamp |

### 4. 运行求解器

```python
res = inv.solve(data, sig, sel=(3,),
                optimizer="adamw", iters=300, lr=2e-2, lr_atm=2e-3,
                weight_decay=0.0, scheduler="cosine", eta_min=2e-3,
                init="random", seed=0, scale=1.0)
res["alpha"], res["spectra"], res["hist"], res["chi2"], res["atm"]
```

| 参数 | 默认 | 含义 |
| --- | --- | --- |
| `data` | 必填 | 观测谱 `(P, 4, L)` |
| `sig` | 必填 | 每 Stokes 噪声 `(1, 4, 1)` |
| `sel` | `(3,)` | 用哪些 Stokes：`(3,)` 仅 V；`(0,1,2,3)` IQUV |
| `optimizer` | `"adamw"` | `"adamw"` 或 `"lbfgs"` |
| `iters` | `300` | AdamW 迭代数 |
| `lr` | `2e-2` | α 参数学习率 |
| `lr_atm` | `2e-3` | 大气参数学习率 |
| `weight_decay` | `0.0` | AdamW 权重衰减 |
| `scheduler` | `"cosine"` | `"cosine"` 或 `None` |
| `eta_min` | `2e-3` | cosine 最小学习率 |
| `lbfgs_steps` | `0` | LBFGS 外层步数 |
| `lbfgs_inner` | `10` | 每步最大内迭代 |
| `lbfgs_lr` | `0.5` | LBFGS 步长 |
| `init` / `seed` / `scale` / `alpha` / `atmosphere` | 同上 | 传给 `init_params` |
| `callback` | `None` | 每步回调 `callback(it, loss, chi2)` |

### 5. 底层目标函数（可选）

```python
loss, chi2, spectra = inv.loss(q, atm, data, sig, sel=(0,1,2,3))
alpha = inv.alpha(q)            # 实参数 → 复系数
q = inv.q_from_alpha(alpha)     # 反向映射
```

### 注意

- `q` 有缩放：`alpha = 10 * q`（单位 G）。
- `atm_mode="log"` 时 `atm` 叶子是 log 值；`res["atm"]` 给物理值，`res["atm_raw"]` 给优化变量。
- CuSP 为 float32，1e-7 量级的 Q/U 接近数值噪声。
- AdamW 与 LBFGS 在这条非线性链上都出现过停滞；下一步推荐线性化响应矩阵 + 最大熵。
