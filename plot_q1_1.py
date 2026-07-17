import numpy as np
import matplotlib.pyplot as plt
from pyscf import gto, scf, cc

# your functions:
from cd_naive import cholesky_decompose_eri, cholesky_to_mo, run_custom_uccsd
from plotstyle import apply_style


def occ_from_cc(cc_obj):
    """Spin-summed natural occupation numbers from a UCCSD 1-RDM (eigenvalues, 0..2)."""
    dm_a, dm_b = cc_obj.make_rdm1()
    return np.sort(np.linalg.eigvalsh(dm_a + dm_b))[::-1]


def sweep(mol, thresholds):
    mf = scf.UHF(mol).run()
    hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    eri_ao = mol.intor("int2e")
    enuc = mol.energy_nuc()
    Cmo = mf.mo_coeff[0]                      # canonical MO basis
    h1e = Cmo.conj().T @ hcore @ Cmo

    # exact reference occupations: UCCSD with exact ERIs
    occ_exact = occ_from_cc(cc.UCCSD(mf).run())

    taus, naux, dmax = [], [], []
    for tau in thresholds:
        L_ao = cholesky_decompose_eri(eri_ao, tau=tau)
        L_mo = cholesky_to_mo(L_ao, Cmo)
        occ = occ_from_cc(run_custom_uccsd(mol, h1e, L_mo, enuc))
        taus.append(tau); naux.append(L_ao.shape[0])
        dmax.append(np.max(np.abs(occ - occ_exact)))
    return np.array(taus), np.array(naux), np.array(dmax)


if __name__ == "__main__":
    basis = "cc-pvdz"
    mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
                basis=basis, verbose=0)
    thresholds = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10]
    taus, naux, dmax = sweep(mol, thresholds)
    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    ax.loglog(taus, dmax, 'o-', color='#c0392b',
              markerfacecolor='white', markeredgewidth=1.8, zorder=3)

    # label each point with its Cholesky-vector count
    for t, n, d in zip(taus, naux, dmax):
        ax.annotate(f"{n}", (t, d), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=13, color='#c0392b')

    ax.invert_xaxis()                        # accuracy improves to the right
    ax.set_xlabel(r"Cholesky threshold  $\tau$")
    ax.set_ylabel(r"max $|\Delta n_i|$")
    ax.grid(True, which='both', alpha=0.25, lw=0.6)
    # ax.text(0.97, 0.95, r"H$_2$O / 6-31g", transform=ax.transAxes,
            # ha='right', va='top', fontsize=15, color='#555')
    ax.text(0.03, 0.05, "labels = # Cholesky vectors", transform=ax.transAxes,
            ha='left', va='bottom', fontsize=12, color='#888')

    fig.tight_layout()
    # fig.savefig(f"cd_threshold_occupations_{basis}.pdf")
    # fig.savefig(f"cd_threshold_occupations_{basis}.png", dpi=200)
    print("done")
    for t, n, d in zip(taus, naux, dmax):
        print(f" tau={t:.0e}  naux={n:3d}  max|dOcc|={d:.3e}")
