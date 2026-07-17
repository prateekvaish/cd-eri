# cd-eri

Cholesky decomposition of electron-repulsion integrals (ERIs) and frozen
natural orbital (FNO) truncation for coupled-cluster calculations, built on
[PySCF](https://pyscf.org/).

## Modules

| File | Purpose |
| --- | --- |
| `cd_naive.py` | Dense pivoted Cholesky decomposition of the AO ERI tensor + a custom UCCSD driver from Cholesky vectors. |
| `cd_fast.py` | Chunked (integral-direct) modified Cholesky decomposition à la Motta et al., plus a custom RHF/CCSD driver. |
| `natorbs.py` | Natural-orbital construction from a CC 1-RDM and NO-basis integral transforms. |
| `fno_utils.py` | `make_fno` for unrestricted CCSD (monkey-patched onto `pyscf.cc.uccsd.UCCSD`). |
| `mock_scf.py` | Helpers that wrap custom integrals in a mock SCF object so PySCF's CC solvers can run on them. |
| `plotstyle.py` | Shared matplotlib rcParams for the figures. |

## Scripts

- `fno.py` — FNO threshold sweep and slide figure.
- `energy_sweep.py` — CCSD energy error vs. Cholesky threshold.
- `plot_q1_1.py` — natural-occupation error vs. Cholesky threshold.
- `compare_no.py` — compares natural occupations from exact vs. CD integrals.
- `test_fno_fock.py` — inspects the Fock matrix in the FNO basis.

## Requirements

PySCF, NumPy, SciPy, and matplotlib.
