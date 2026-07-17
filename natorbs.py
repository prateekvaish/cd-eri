
from pyscf import cc, ao2mo
from scipy.linalg import eigh
from numpy.linalg import multi_dot
import numpy as np
from mock_scf import build_mock_uhf

def natural_orbitals(rdm1_mo, mo_coeff, S):
    rdm1a, rdm1b = rdm1_mo
    Ca, Cb = mo_coeff
    Sab = multi_dot([Ca.T, S, Cb]) # Overlap matrix in MO basis 
    
    rdm1 = rdm1a + multi_dot([Sab, rdm1b, Sab.T])
    rdm1 = 0.5 * (rdm1 + rdm1.T.conj())  # Make sure the 1-RDM is Hermitian

    w, U = eigh(rdm1)
    natocc = np.flip(w)  
    Cno = Ca @ np.fliplr(U)  # AO -> NO coefficients

    return natocc, Cno

def get_no_integrals(mol, h1e, eri, C_no):
    """
    Transform integrals to the natural-orbital basis.

    Parameters
    ----------
    mol : pyscf.gto.Mole
        Molecule object.
    h1e : ndarray
        One-electron integrals in the AO basis.
    eri : ndarray
        Two-electron integrals in the AO basis.
    C_no : ndarray
        Natural-orbital coefficients (AO -> NO).

    Returns
    -------
    h1e_no : ndarray
        One-electron integrals in the NO basis.
    eri_no : ndarray
        Two-electron integrals in the NO basis.
    """
    n_no = C_no.shape[1]
    h1e_no = multi_dot([C_no.T, h1e, C_no])
    eri_no = ao2mo.kernel(mol, C_no, compact=False).reshape(n_no, n_no, n_no, n_no)
    return h1e_no, eri_no

def run_uccsd_no_pyscf(mol, h1e_no, eri_no, enuc, nelec_active=None):
    fake_uhf = build_mock_uhf(mol, h1e_no, eri_no, enuc, nelec_active=nelec_active)
    mycc = cc.UCCSD(fake_uhf)
    mycc.kernel()
    return mycc