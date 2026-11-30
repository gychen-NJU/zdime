# zdime — Milne–Eddington ZDI forward modelling in PyTorch

**English** | [中文](README.zh-CN.md)

`zdime` builds a **Zeeman–Doppler imaging (ZDI) forward model on top of
Milne–Eddington (ME) atmospheres**, using [CuSP](https://github.com/gychen-NJU/CuSP)
for the analytic Unno–Rachkovsky Stokes synthesis. It is fully differentiable:
the spherical-harmonic magnetic field, the sky-frame projection, the rotation
geometry and the disk integration are all PyTorch ops, so the same code can be
used for forward modelling and for gradient-based inversion.

## Features

- **Potential-field spherical harmonics** (ZDIpy `potential` convention:
  `beta = alpha`, `gamma = 0`), with the field being exactly `-grad(Phi)`
  (divergence- and curl-free; verified numerically to 8e-10).
- **Rotation geometry**: ZDIpy-style viewing, visibility, `mu`, limb darkening
  and line-of-sight velocity; the amplitude of `v_los` follows
  `v_eq sin i sin(theta) sin(phi)` at phase 0.
- **Disk integration** in Stokes I, Q, U, V with weights `A mu LD(mu)`,
  carrying a globally consistent polarization basis.
- **Batched GPU synthesis** via CuSP's `MEForward` (Unno–Rachkovsky, 8 ME
  parameters), float32 inside CuSP and float64 accumulation.
- **Differentiable inversion harness** (`zdime.inverse`): real alpha parameters
  (L(L+2) degrees of freedom) plus global atmosphere parameters, chi2 with
  regularisation, AdamW / LBFGS drivers.

## Installation

```bash
git clone https://github.com/gychen-NJU/zdime.git
cd zdime
pip install -e .
```

Requirements: Python >= 3.10, `torch >= 1.13`, `numpy`, `scipy`, `matplotlib`,
`astropy`. CuSP must be available either as a sibling checkout or through

```bash
export ZDIME_CUSP_SRC=/path/to/CuSP/src
```

## Quick start — forward model

```python
import numpy as np
from zdime.config import (StarConfig, LineConfig, AtmosphereConfig,
                          ForwardConfig, GridConfig)
from zdime.model import ZDIMEForward

model = ZDIMEForward(
    star=StarConfig(radius_m=6.96e8, period_s=5*86400, inc_deg=60),
    line=LineConfig(lambda0_nm=630.25, lande_g=2.5, n_lambda=128),
    atm=AtmosphereConfig(eta0=10.0, S10=1.0, a_damp=0.5),
    fc=ForwardConfig(lmax=10, phases=tuple(i/200 for i in range(200)),
                     device="cuda:0"),
    grid=GridConfig(n_theta=60),
)

alpha = np.load("sh_lmax10.npz")["alpha"]      # complex (nlm,), G
out = model.synthesize(alpha)
out["spectra"].shape                            # (200, 4, 128) = I, Q, U, V
```

`alpha` can be given either as complex coefficients (ZDIpy ordering:
`l = 1..L`, inside each `l` `m = 0..l`) or as the packed real vector of length
`L(L+2)` (real parts for all `m`, imaginary parts only for `m > 0`).

## Spherical-harmonic fitting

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

## Inversion harness

`zdime.inverse.Inverter` provides a differentiable objective

```text
chi2 = < ((S_model - D) / sigma)^2 >  +  lambda * <q^2>  +  priors
```

where `S` are the disk-integrated spectra of `model`, `D` the data and `sigma`
the per-Stokes uncertainties. Only Stokes V (`sel=[3]`) or the full IQUV
(`sel=[0,1,2,3]`) can be used.

```python
from zdime.inverse import Inverter
inv = Inverter(model)
q = torch.zeros(inv.n_dof, requires_grad=True)      # alpha / 10
atm = dict(dld=..., eta0=..., S10=..., adamp=...)
loss, chi2, spectra = inv.loss(q, atm, data, sig, [3])
```

## Physics conventions

| Quantity | Convention |
| --- | --- |
| Field | potential: `Br = Re(sum alpha Y)`, `Bt = -Re(sum alpha Z)`, `Bp = -Re(sum alpha X)` |
| View | `view = (sin i cos(-2 pi phase), sin i sin(-2 pi phase), cos i)`, pointing to the observer |
| `v_los` | `-(view . Omega z x r)`, positive = receding |
| `theta_B`, `phi_B` | angle to the line of sight and azimuth from the projected rotation axis (`e1`), `e2 = view x e1` |
| Weights | `A mu (1 - eta + eta mu)`, `eta = 0.66` |
| Normalisation | continuum at the `wing` wavelength; `sum(w s) / sum(w)` |

## Validation

`zdime` has been checked against analytic limits (see the project reports):

- grid area `4 pi`; weight sum matches `int mu LD dOmega` to 0.06%;
- `v_los` agrees with `v_eq sin i sin(theta) sin(phi)` to 5e-16;
- potential field is `-grad(Phi)` to 8e-10;
- `B = 0` gives zero polarization; weak field is linear in `|B|` (ratio 1.96 for 2x);
- CuSP conventions: `v_los > 0` redshifts, `V` flips between `theta = 0` and `pi`, vanishes at `pi/2`.

## Limitations

- CuSP computes in float32; Q/U at the 1e-7 level are close to numerical noise.
- The ME atmosphere assumes a uniform magnetic field and a linear source
  function inside the line-forming region; it is not a full NLTE model.
- The current inversion is a non-linear optimiser over the full forward chain.
  Both AdamW and LBFGS stall in tests; ZDIpy's linearised response-matrix plus
  maximum-entropy approach is the recommended next step.
- CuSP's own repository currently ships no explicit code license; check with
  the author before redistributing derivatives.

## Repository layout

```
zdime/
  config.py      StarConfig, LineConfig, AtmosphereConfig, ForwardConfig, GridConfig
  grid.py        ZDIpy-style equal-area grid
  sphharm.py     Y/Z/X basis, alpha -> (Br, Bt, Bp), Br fitting, power spectrum
  geometry.py    view vector, visibility, mu, v_los, weights
  fieldframe.py  (Br, Bt, Bp) -> (Bmag, theta_B, phi_B)
  spectral.py    wavelength grid and Doppler width
  meforward.py   thin wrapper around CuSP MEForward
  model.py       ZDIMEForward: end-to-end forward model
  inverse.py     differentiable chi2 objective and inversion helpers
  io.py          HMI synoptic maps, sampling
  plotting.py    maps, dynamic spectra, profiles
```

## Citation

If you use this code, please cite CuSP and the ME methodology:
G. Y. Chen et al., *A synergistic spectropolarimetric inversion via
gradient-bias annealing and physics-informed neural networks*,
A&A **710**, A227 (2026), DOI 10.1051/0004-6361/202659270.

## License

MIT (see [LICENSE](LICENSE)).

## Solver API (updated)

```python
from zdime.inverse import Inverter
inv = Inverter(model, lmax=10, lam=1e-5, prior_weight=1e-3, atm_mode="log")

# initialise unknowns: zeros / random(seed, scale) / from given alpha
q, atm = inv.init_params(init="random", seed=0, scale=1.0)
q, atm = inv.init_params(alpha=alpha0)            # from spherical-harmonic coefficients

# run the solver
res = inv.solve(data, sig, sel=(3,), optimizer="adamw",
                iters=300, lr=2e-2, lr_atm=2e-3, scheduler="cosine",
                lbfgs_steps=0, lbfgs_inner=10, lbfgs_lr=0.5,
                init="random", seed=0, scale=1.0)
res["alpha"], res["spectra"], res["hist"], res["chi2"]
```

`Inverter` constructor: `model, lmax (defaults to model lmax), lam (L2 on q),
prior_weight (atmosphere prior), atm_mode ("log" or "direct"), atm_ref (prior
reference values)`.

---

## Usage guide (full)

### 1. Build the model

```python
from zdime.config import (StarConfig, LineConfig, AtmosphereConfig,
                          ForwardConfig, GridConfig)
from zdime.model import ZDIMEForward

model = ZDIMEForward(
    star=StarConfig(radius_m=6.96e8, period_s=5*86400, inc_deg=60),
    line=LineConfig(lambda0_nm=630.25, lande_g=2.5, n_lambda=128),
    atm=AtmosphereConfig(eta0=10.0, S10=1.0, a_damp=0.5),
    fc=ForwardConfig(lmax=10, phases=tuple(i/50 for i in range(50)),
                     device="cuda:0"),
    grid=GridConfig(n_theta=20),
)
```

### 2. Create the inverter

```python
from zdime.inverse import Inverter
inv = Inverter(model, lmax=10, lam=1e-5, prior_weight=1e-3,
               atm_mode="log",
               atm_ref=dict(dld=3.4716e-3, eta0=10.0, S10=1.0, adamp=0.5))
```

Constructor parameters

| argument | default | meaning |
| --- | --- | --- |
| `model` | required | `ZDIMEForward` instance |
| `lmax` | `model.fc.lmax` | degree used to allocate the `L(L+2)` real parameters (must match the model) |
| `lam` | `1e-5` | L2 regularisation strength on `q` |
| `prior_weight` | `1e-3` | weight of the atmosphere prior |
| `atm_mode` | `"log"` | `"log"` (optimise log of `dld/eta0/S10`) or `"direct"` |
| `atm_ref` | see above | prior reference values |

### 3. Initialise the unknowns

```python
q, atm = inv.init_params(init="zeros")                        # alpha = 0
q, atm = inv.init_params(init="random", seed=0, scale=1.0)    # alpha ~ N(0, 10*scale) G
q, atm = inv.init_params(alpha=alpha0)                        # given spherical harmonics
```

| argument | default | meaning |
| --- | --- | --- |
| `init` | `"random"` | `"zeros"` or `"random"` |
| `seed` | `0` | RNG seed for random initialisation |
| `scale` | `1.0` | std of `q`; `alpha ~ 10*scale` G |
| `alpha` | `None` | complex coefficients to start from (overrides `init`) |
| `atmosphere` | `None` | override any of `dld/eta0/S10/adamp` |

### 4. Run the solver

```python
res = inv.solve(data, sig, sel=(3,),
                optimizer="adamw", iters=300, lr=2e-2, lr_atm=2e-3,
                weight_decay=0.0, scheduler="cosine", eta_min=2e-3,
                init="random", seed=0, scale=1.0)
res["alpha"], res["spectra"], res["hist"], res["chi2"], res["atm"]
```

| argument | default | meaning |
| --- | --- | --- |
| `data` | required | observed spectra `(P, 4, L)` |
| `sig` | required | noise per Stokes, `(1, 4, 1)`, broadcastable |
| `sel` | `(3,)` | which Stokes to fit: `(3,)` V only; `(0,1,2,3)` IQUV |
| `optimizer` | `"adamw"` | `"adamw"` or `"lbfgs"` |
| `iters` | `300` | AdamW iterations |
| `lr` | `2e-2` | learning rate for `q` (alpha) |
| `lr_atm` | `2e-3` | learning rate for atmosphere parameters |
| `weight_decay` | `0.0` | AdamW weight decay |
| `scheduler` | `"cosine"` | `"cosine"` or `None` |
| `eta_min` | `2e-3` | minimum learning rate of the cosine schedule |
| `lbfgs_steps` | `0` | LBFGS outer steps (used when `optimizer="lbfgs"`) |
| `lbfgs_inner` | `10` | max inner iterations per LBFGS step |
| `lbfgs_lr` | `0.5` | LBFGS step size |
| `init` / `seed` / `scale` / `alpha` / `atmosphere` | as in step 3 | passed to `init_params` |
| `callback` | `None` | `callback(it, loss, chi2)` after every step |

### 5. Low-level objective (optional)

```python
loss, chi2, spectra = inv.loss(q, atm, data, sig, sel=(0,1,2,3))
alpha = inv.alpha(q)            # real parameters -> complex coefficients
q = inv.q_from_alpha(alpha)     # inverse mapping
```

### Notes

- `q` is scaled: `alpha = 10 * q` (G).
- With `atm_mode="log"` the leaves in `atm` are log values; `res["atm"]` returns
  physical values while `res["atm_raw"]` returns the optimisation variables.
- CuSP computes in float32; Q/U at the 1e-7 level are close to numerical noise.
- Both AdamW and LBFGS have been observed to stall on this non-linear chain;
  the linearised response-matrix + maximum-entropy route is recommended next.
