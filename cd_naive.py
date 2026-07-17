import numpy as np
from pyscf import gto, scf, cc
from mock_scf import build_mock_uhf

def cholesky_decompose_eri(eri, tau=1e-6, max_vec=None):
    """Compute a dense pivoted Cholesky decomposition of the ERI tensor.

    Parameters
    ----------
    eri : ndarray
        Two-electron integrals in chemist's notation with shape
        ``(n, n, n, n)`` representing ``(pq|rs)``.
    tau : float, optional
        Termination threshold for the largest residual diagonal element.
    max_vec : int or None, optional
        Maximum number of Cholesky vectors to generate. Defaults to ``n*n``.

    Returns
    -------
    ndarray
        Cholesky vectors with shape ``(naux, n, n)`` satisfying
        ``(pq|rs) ≈ sum_P L[P,p,q] * L[P,r,s]``.
    """
    n = eri.shape[0]
    N = n * n
    M = eri.reshape(N, N)
    diag = np.diag(M).copy()
    if max_vec is None:
        max_vec = N
    L = np.zeros((max_vec, N))
    nvec = 0
    while nvec < max_vec:
        p = int(np.argmax(diag))
        err = diag[p]
        if err <= tau:
            break
        col = M[:, p] - L[:nvec].T @ L[:nvec, p]
        col /= np.sqrt(err)
        L[nvec] = col
        diag -= col ** 2
        np.clip(diag, 0.0, None, out=diag)
        nvec += 1
    return L[:nvec].reshape(nvec, n, n)


def cholesky_to_mo(L_ao, X):
    """Rotate Cholesky vectors from AO basis to target basis X.

    The auxiliary index P is unchanged:
    ``L~^P_ij = sum_mn X_mi L^P_mn X_nj``.
    """
    return np.einsum('mi,Pmn,nj->Pij', X.conj(), L_ao, X, 
    optimize=True)


def generate_integrals_naive(mol, hcore, X, chol_cut=1e-6, verbose=False):
    """Generate one-electron and Cholesky-decomposed integrals naively.

    This is equivalent to ``generate_integrals`` but uses a dense Cholesky
    decomposition of the AO ERI tensor.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Molecule object used to build AO integrals.
    hcore : ndarray
        Core Hamiltonian in the AO basis.
    X : ndarray
        Transformation matrix to the target basis.
    chol_cut : float, optional
        Cholesky decomposition threshold.
    verbose : bool, optional
        If True, print progress messages.

    Returns
    -------
    h1e : ndarray
        One-electron Hamiltonian in the target basis.
    L_mo : ndarray
        Cholesky vectors in the target basis.
    enuc : float
        Nuclear repulsion energy.
    """
    h1e = X.conj().T @ hcore @ X

    if verbose:
        print(" # Naive dense Cholesky decomposition of AO ERIs.")
    eri_ao = mol.intor("int2e")                       # full (nao,nao,nao,nao)
    L_ao = cholesky_decompose_eri(eri_ao, tau=chol_cut)

    if verbose:
        print(f" # naux = {L_ao.shape[0]}; rotating AO -> target basis.")
    L_mo = cholesky_to_mo(L_ao, X)

    enuc = mol.energy_nuc()
    return h1e, L_mo, enuc


def run_custom_uccsd(mol, h1e, chol_vecs_mo, enuc, nelec_active=None):
    """Run CCSD using custom one- and two-electron integrals.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Molecule providing the default SCF setup.
    h1e : ndarray
        One-electron Hamiltonian in the working basis.
    chol_vecs_mo : ndarray
        Cholesky vectors in the working basis with shape ``(naux, nmo, nmo)``.
    enuc : float
        Nuclear repulsion energy.
    nelec_active : int or None, optional
        Optional override for the electron count.

    Returns
    -------
    pyscf.cc.ccsd.UCCSD
        Converged UCCSD object.
    """
    naux, nmo, _ = chol_vecs_mo.shape

    L_flat = chol_vecs_mo.reshape(naux, nmo * nmo)
    eri_mo = (L_flat.T @ L_flat).reshape(nmo, nmo, nmo, nmo)

    mf = build_mock_uhf(mol, h1e, eri_mo, enuc, nelec_active=nelec_active)
    mycc = cc.UCCSD(mf)
    mycc.kernel()
    return mycc





from natorbs import natural_orbitals, run_uccsd_no_pyscf, get_no_integrals

# ----------------------------------------------------------------------
# Demo + verification against native PySCF CCSD
# ----------------------------------------------------------------------
if __name__ == "__main__":
    mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
                basis="6-31g")
    mf = scf.UHF(mol).run()
    do_no = True
    if do_no:
        no_cc = cc.UCCSD(mf).run()
        rdm1_mo = no_cc.make_rdm1()
        S = mol.intor_symmetric("int1e_ovlp") # Overlap matrix in AO basis
        natocc, Cno = natural_orbitals(rdm1_mo, mf.mo_coeff, S)
        X = Cno
        print("Natural occupations:", np.round(natocc, 10))
    else:
        X = mf.mo_coeff[0]

    hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
    h1e, chol_vecs, enuc = generate_integrals_naive(
        mol, hcore, X, chol_cut=1e-6, verbose=True)
    print("Cholesky vectors shape:", chol_vecs.shape)

    print("\n---  ERI comparison ---")
    eri_cd = np.einsum("Ppq,Prs->pqrs", chol_vecs, chol_vecs, optimize=True)
    h1e_no, eri_no = get_no_integrals(mol, hcore, mol.intor("int2e"), X)

    print(f"Max absolute difference: {np.max(np.abs(eri_no - eri_cd))}")
    print(f"Normalized difference: {np.linalg.norm(eri_no - eri_cd) / np.linalg.norm(eri_no)}")


    print("\n---  PySCF UCCSD NO basis ---")
    ref_cc = run_uccsd_no_pyscf(mol, h1e_no, eri_no, enuc)

    print("\n--- custom UCCSD from naive-CD integrals ---")
    test_cc = run_custom_uccsd(mol, h1e, chol_vecs, enuc)

    print("\nE_corr  native :", ref_cc.e_corr)
    print("E_corr  custom :", test_cc.e_corr)
    print("|dE_corr|      :", abs(ref_cc.e_corr - test_cc.e_corr))
    print("|dE_tot|       :", abs(ref_cc.e_tot - test_cc.e_tot))