import copy
import numpy
import numpy as np
from pyscf import gto, scf, cc
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

import fno_utils  # noqa: F401  (monkey-patches UCCSD.make_fno)
from plotstyle import apply_style, CHEMICAL_ACCURACY

basis = "cc-pvdz"
mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis=basis)
mf = scf.UHF(mol); mf.verbose=0; mf.kernel()
mycc = cc.UCCSD(mf); mycc.verbose=0; mycc.kernel()
e_full = mycc.e_tot
nvir_full = mycc.nmo[0]-mycc.nocc[0]
print(f"Full UCCSD E = {e_full:.10f}   nvir/spin = {nvir_full}")

thresholds = np.logspace(-2, -6, 21)
rows=[]
for t in thresholds:
    nof, noc = mycc.make_fno(thresh=t)
    mf_no = copy.copy(mf); mf_no.mo_coeff = noc
    ccno = cc.UCCSD(mf_no, frozen=nof); ccno.verbose=0; ccno.kernel()
    nkept = nvir_full - len(nof[0]); pct = 100.0*len(nof[0])/nvir_full
    err = (ccno.e_tot - e_full)*1e3
    rows.append((t,nkept,pct,err))
    print(f"thresh={t:.1e}  vir_kept={nkept:2d}  %red={pct:5.1f}  err={err:9.5f} mHa")

thr=numpy.array([r[0] for r in rows]); pct=numpy.array([r[2] for r in rows]); err=numpy.array([r[3] for r in rows])
m = err>1e-6   # drop exact-zero (full space) for log axis

CA = CHEMICAL_ACCURACY  # chemical accuracy (mHa)
apply_style()

# --- recommended threshold: loosest one still under chemical accuracy ---
under = err[m] < CA
if under.any():
    i_star = np.where(under)[0][np.argmax(thr[m][under])]  # largest thresh that passes
    t_star, pct_star, err_star = thr[m][i_star], pct[m][i_star], err[m][i_star]
    print(f"Recommended: thresh={t_star:.1e}  ({pct_star:.0f}% reduction, err={err_star:.3f} mHa)")
else:
    t_star = pct_star = None
    print("No computed threshold stays under chemical accuracy.")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)

# ---- (a) error vs threshold ----
ax[0].loglog(thr[m], err[m], 'o-', color='#c0392b',
             markerfacecolor='white', markeredgewidth=1.8)
ax[0].set_xlabel('NO occupation threshold')
ax[0].set_ylabel('Energy error (mHa)')
ax[0].invert_xaxis()
ax[0].grid(True, which='both', alpha=0.25, lw=0.6)

# ---- (b) error vs %reduction ----
ax[1].semilogy(pct[m], err[m], 's-', color='#2c3e50',
               markerfacecolor='white', markeredgewidth=1.8)
ax[1].set_xlabel('Virtual-space reduction (%)')
ax[1].grid(True, which='both', alpha=0.25, lw=0.6)

# chemical-accuracy line + shaded "good" region on both
for a in ax:
    a.axhspan(a.get_ylim()[0], CA, color='#2ecc71', alpha=0.10, zorder=0)
    a.axhline(CA, ls='--', color='#7f8c8d', lw=1.6, zorder=1)

ax[0].text(0.03, 0.97, '(a)', transform=ax[0].transAxes, va='top', weight='bold')
ax[1].text(0.03, 0.97, '(b)', transform=ax[1].transAxes, va='top', weight='bold')
ax[1].text(0.97, 0.04, 'chemical accuracy', transform=ax[1].transAxes,
           ha='right', va='bottom', color='#7f8c8d', fontsize=13)

# ---- mark the recommended point on both panels ----
if t_star is not None:
    ax[0].scatter([t_star], [err_star], s=240, facecolors='none',
                  edgecolors='#e67e22', linewidths=3, zorder=5)
    ax[1].scatter([pct_star], [err_star], s=240, facecolors='none',
                  edgecolors='#e67e22', linewidths=3, zorder=5)
    # ax[1].annotate(f'chosen: {t_star:.0e}\n{pct_star:.0f}% smaller',
    #                xy=(pct_star, err_star), xytext=(pct_star-3, err_star*10),
    #                ha='right', va='bottom', fontsize=14, color='#e67e22', weight='bold',
    #                arrowprops=dict(arrowstyle='->', color='#e67e22', lw=2))

fig.tight_layout()

# fig.savefig(f'fno_slide_{basis}.pdf')
print("done")