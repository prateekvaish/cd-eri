import numpy as np
from pyscf import gto, scf, cc
from cd_naive import *
from natorbs import *
import matplotlib.pyplot as plt
from plotstyle import apply_style, CHEMICAL_ACCURACY

def energy_sweep(mol, thresholds):
    mf = scf.UHF(mol).run()
    hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    eri_ao = mol.intor("int2e")
    S = mol.intor_symmetric("int1e_ovlp")
    enuc = mol.energy_nuc()

    # NO basis (fixed, from exact UCCSD)
    no_cc = cc.UCCSD(mf).run()
    natocc, Cno = natural_orbitals(no_cc.make_rdm1(), mf.mo_coeff, S)
    X = Cno

    # reference: exact NO integrals (threshold-independent) -> run once
    h1e_no, eri_no = get_no_integrals(mol, hcore, eri_ao, X)
    ref = run_uccsd_no_pyscf(mol, h1e_no, eri_no, enuc)

    rows = []
    for tau in thresholds:
        h1e, chol_vecs, _ = generate_integrals_naive(mol, hcore, X, chol_cut=tau)
        test = run_custom_uccsd(mol, h1e, chol_vecs, enuc)
        rows.append((tau, chol_vecs.shape[0], ref.e_corr, test.e_corr,
                     test.e_tot, abs(ref.e_corr-test.e_corr), abs(ref.e_tot-test.e_tot)))
    return ref, rows

if __name__ == "__main__":
    basis = "cc-pvdz"
    mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis=basis, verbose=0)
    thresholds = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10]
    ref, rows = energy_sweep(mol, thresholds)
    print(f"reference (exact-NO)  E_corr={ref.e_corr:.10f}  E_tot={ref.e_tot:.10f}\n")
    print(f"{'tau':>7} {'naux':>5} {'E_corr(custom)':>16} {'E_tot(custom)':>16} "
          f"{'|dEcorr|/mHa':>13} {'|dEtot|/mHa':>12}")
    for tau,naux,ecr_ref,ecr,etot,dcorr,dtot in rows:
        print(f"{tau:7.0e} {naux:5d} {ecr:16.10f} {etot:16.10f} "
              f"{dcorr*1e3:13.3e} {dtot*1e3:12.3e}")

    # ---- unpack sweep results into arrays (mHa for energies) ----
    taus  = np.array([r[0] for r in rows])
    naux  = np.array([r[1] for r in rows])
    dcorr = np.array([r[5] for r in rows]) * 1e3
    dtot  = np.array([r[6] for r in rows]) * 1e3
    dtot_plot = np.where(dtot > 0, dtot, 1e-11)   # floor exact-zero for log axis
    CA = CHEMICAL_ACCURACY                        # chemical accuracy (mHa)

    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.0))

    ax.loglog(taus, dtot_plot, 's-', color='#2c3e50', markerfacecolor='white',
              markeredgewidth=1.8, zorder=3, label=r"$|\Delta E_{\rm tot}|$")
    ax.loglog(taus, dcorr, 'o-', color='#c0392b', markerfacecolor='white',
              markeredgewidth=1.8, zorder=3, label=r"$|\Delta E_{\rm corr}|$")

    # chemical-accuracy line + shaded region
    ax.axhspan(1e-11, CA, color='#2ecc71', alpha=0.10, zorder=0)
    ax.axhline(CA, ls='--', color='#7f8c8d', lw=1.6, zorder=1)

    # label each E_tot point with its Cholesky-vector count
    for t, n, d in zip(taus, naux, dtot_plot):
        ax.annotate(f"{n}", (t, d), textcoords="offset points",
                    xytext=(0, 11), ha="center", fontsize=13, color='#2c3e50')

    ax.invert_xaxis()                        # accuracy improves to the right
    ax.set_xlabel(r"Cholesky threshold  $\tau$")
    ax.set_ylabel(r"$|\Delta E|$  (mHa)")
    ax.grid(True, which='both', alpha=0.25, lw=0.6)
    ax.legend(frameon=False, loc='center left', fontsize=15)
    ax.text(0.97, 0.05, "chemical accuracy", transform=ax.transAxes,
            ha='right', va='bottom', fontsize=12, color='#7f8c8d')

    fig.tight_layout()
    # fig.savefig(f"cd_energy_compare_{basis}.pdf")
    # fig.savefig(f"cd_energy_compare_{basis}.png", dpi=200)
    print("done")