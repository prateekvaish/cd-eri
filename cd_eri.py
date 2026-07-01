import numpy as np
from numpy.linalg import multi_dot
from scipy.linalg import eigh
from pyscf import gto, scf, mp, ao2mo

# ----------------------------------------------------------------------
# Part 1: NOs in AO basis
# ----------------------------------------------------------------------
def natural_orbitals(rdm1_mo, mo_coeff, S):
    rdm1a, rdm1b = rdm1_mo
    Ca, Cb = mo_coeff
    Sab = multi_dot([Ca.T, S, Cb])
    rdm1 = rdm1a + multi_dot([Sab, rdm1b, Sab.T])
    rdm1 = 0.5 * (rdm1 + rdm1.T.conj())
    w, U = eigh(rdm1)
    natocc = np.flip(w)
    Cno = Ca @ np.fliplr(U)
    return natocc, Cno

# ----------------------------------------------------------------------
# Part 2a: Integral-Direct Pivoted Cholesky Decomposition
# ----------------------------------------------------------------------
def cholesky_decompose_direct(mol, tau=1e-6, max_vec=None):
    """
    Computes pivoted Cholesky decomposition of ERI matrix on-the-fly.
    Memory footprint is strictly O(N^2), avoiding the O(N^4) ERI tensor.
    """
    nao = mol.nao
    N = nao * nao
    nbas = mol.nbas
    if max_vec is None:
        max_vec = min(N, 30 * mol.nao)   # rank ~ O(nao); grow/raise if exceeded
        
    ao_loc = mol.ao_loc_nr()
    def ao2shell(i):
        """Maps a flat AO index to its parent shell index."""
        return int(np.searchsorted(ao_loc, i, side='right') - 1)

    # 1. Compute ONLY the diagonal R_pp = (mu, nu | mu, nu)
    # Evaluated shell-by-shell to bypass O(N^4) memory
    diag = np.zeros((nao, nao))
    for ish in range(nbas):
        i0, i1 = ao_loc[ish], ao_loc[ish+1]
        for jsh in range(nbas):
            j0, j1 = ao_loc[jsh], ao_loc[jsh+1]
            shls = (ish, ish+1, jsh, jsh+1, ish, ish+1, jsh, jsh+1)
            buf = mol.intor('int2e', shls_slice=shls)
            diag[i0:i1, j0:j1] = np.einsum('ijij->ij', buf)
            
    diag = diag.reshape(N).copy()
    
    L = np.zeros((max_vec, N))
    nvec = 0
    
    while nvec < max_vec:
        p = int(np.argmax(diag))
        err = diag[p]
        if err <= tau:
            break
            
        mu = p // nao
        nu = p % nao
        
        # 2. Compute ONLY the required pivot column on-the-fly
        sh_mu = ao2shell(mu)
        sh_nu = ao2shell(nu)
        
        # Generate the specific shell block (*, * | sh_mu, sh_nu)
        shls = (0, nbas, 0, nbas, sh_mu, sh_mu+1, sh_nu, sh_nu+1)
        slice_buf = mol.intor('int2e', shls_slice=shls)
        
        # Extract the exact (mu, nu) column from that shell block
        mu_offset = mu - ao_loc[sh_mu]
        nu_offset = nu - ao_loc[sh_nu]
        col = slice_buf[:, :, mu_offset, nu_offset].reshape(N)
        
        # 3. Update the residual column and diagonal
        col -= L[:nvec].T @ L[:nvec, p]
        col /= np.sqrt(err)
        
        L[nvec] = col
        diag -= col**2
        np.clip(diag, 0.0, None, out=diag)
        nvec += 1
        
    # Check whether the loop stopped because tau was reached
    # or because max_vec was exhausted.
    final_err = diag.max()

    if final_err > tau:
        raise RuntimeError(
            f"Cholesky threshold not reached. "
            f"Final residual diagonal max = {final_err:.3e}, "
            f"tau = {tau:.3e}, "
            f"nvec = {nvec}, "
            f"max_vec = {max_vec}. "
            "Increase max_vec."
        )

    return L[:nvec].reshape(nvec, nao, nao)

# ----------------------------------------------------------------------
# Part 2b: Rotate Cholesky vectors AO -> NO
# ----------------------------------------------------------------------
def cholesky_to_no(L_ao, Cno):
    return np.einsum('mi,Pmn,nj->Pij', Cno, L_ao, Cno, optimize=True)

# ----------------------------------------------------------------------
# Demo + Verification
# ----------------------------------------------------------------------
if __name__ == "__main__":
    mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g")
    mf = scf.RHF(mol).run()
    nao = mol.nao

    mymp = mp.MP2(mf).run()
    rdm1_mo = mymp.make_rdm1()
    dm_half = 0.5 * rdm1_mo
    S = mol.intor_symmetric("int1e_ovlp")
    natocc, Cno = natural_orbitals((dm_half, dm_half), (mf.mo_coeff, mf.mo_coeff), S)
    n_no = Cno.shape[1]
    print("\nnatocc:", np.round(natocc, 6))

    print("\n--- Cholesky Decomposition Tolerance Test ---")
    # Generating the full ERI here strictly for verification of accuracy!
    eri_ao_ref = mol.intor("int2e") 
    
    for tau in (1e-2, 1e-4, 1e-6, 1e-8, 1e-10):
        L_ao = cholesky_decompose_direct(mol, tau=tau)
        rec = np.einsum('Pmn,Prs->mnrs', L_ao, L_ao, optimize=True)
        print(f"tau={tau:.0e}  naux={L_ao.shape[0]:3d}  max|eri-rec|={np.abs(eri_ao_ref-rec).max():.2e}")

    print("\n--- NO Basis Rotation & Verification ---")
    L_ao_tight = cholesky_decompose_direct(mol, tau=1e-10)
    L_no = cholesky_to_no(L_ao_tight, Cno)
    eri_no_cd = np.einsum('Pij,Pkl->ijkl', L_no, L_no, optimize=True)

    eri_no_ref = ao2mo.kernel(mol, Cno, compact=False).reshape(n_no, n_no, n_no, n_no)
    print("naux:", L_ao_tight.shape[0])
    print("max|NO-ERI(CD) - NO-ERI(ao2mo)| =", np.abs(eri_no_cd - eri_no_ref).max())

    print("\n--- Frozen Natural Orbital (FNO) Truncation ---")
    keep = natocc > 1e-3
    Cno_trunc = Cno[:, keep]
    L_no_trunc = cholesky_to_no(L_ao_tight, Cno_trunc)
    print(f"Original NO Cholesky shape : {L_no.shape} (naux, n_no, n_no)")
    print(f"Truncated NO Cholesky shape: {L_no_trunc.shape} (naux, n_keep, n_keep)")