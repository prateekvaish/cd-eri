from pyscf import gto, scf, cc
import numpy as np
import numpy
import time
from mock_scf import build_mock_rhf

def chunked_cholesky(mol, max_error=1e-6, verbose=False, cmax=10):
    """Modified cholesky decomposition from pyscf eris.

    See, e.g. [Motta17]_

    Only works for molecular systems.

    Parameters
    ----------
    mol : :class:`pyscf.mol`
        pyscf mol object.
    orthoAO: :class:`numpy.ndarray`
        Orthogonalising matrix for AOs. (e.g., mo_coeff).
    delta : float
        Accuracy desired.
    verbose : bool
        If true print out convergence progress.
    cmax : int
        nchol = cmax * M, where M is the number of basis functions.
        Controls buffer size for cholesky vectors.

    Returns
    -------
    chol_vecs : :class:`numpy.ndarray`
        Matrix of cholesky vectors in AO basis.
    """
    nao = mol.nao_nr()
    diag = numpy.zeros(nao*nao)
    nchol_max = cmax * nao
    # This shape is more convenient for pauxy.
    chol_vecs = numpy.zeros((nchol_max, nao*nao))
    ndiag = 0
    dims = [0]
    nao_per_i = 0
    for i in range(0,mol.nbas):
        l = mol.bas_angular(i)
        nc = mol.bas_nctr(i)
        nao_per_i += (2*l+1)*nc
        dims.append(nao_per_i)
    # print (dims)
    for i in range(0,mol.nbas):
        shls = (i,i+1,0,mol.nbas,i,i+1,0,mol.nbas)
        buf = mol.intor('int2e_sph', shls_slice=shls)
        di, dk, dj, dl = buf.shape
        diag[ndiag:ndiag+di*nao] = buf.reshape(di*nao,di*nao).diagonal()
        ndiag += di * nao
    nu = numpy.argmax(diag)
    delta_max = diag[nu]
    if verbose:
        print(f"# Generating Cholesky decomposition of ERIs. {nchol_max}")
        print(f"# max number of cholesky vectors = {nchol_max}")
        print(f"# iteration {0:5d}: delta_max = {delta_max:f}")
    j = nu // nao
    l = nu % nao
    sj = numpy.searchsorted(dims, j)
    sl = numpy.searchsorted(dims, l)
    if dims[sj] != j and j != 0:
        sj -= 1
    if dims[sl] != l and l != 0:
        sl -= 1
    Mapprox = numpy.zeros(nao*nao)
    # ERI[:,jl]
    eri_col = mol.intor('int2e_sph',
                         shls_slice=(0,mol.nbas,0,mol.nbas,sj,sj+1,sl,sl+1))
    cj, cl = max(j-dims[sj],0), max(l-dims[sl],0)
    chol_vecs[0] = numpy.copy(eri_col[:,:,cj,cl].reshape(nao*nao)) / delta_max**0.5

    nchol = 0
    while abs(delta_max) > max_error:
        # Update cholesky vector
        start = time.time()
        # M'_ii = L_i^x L_i^x
        Mapprox += chol_vecs[nchol] * chol_vecs[nchol]
        # D_ii = M_ii - M'_ii
        delta = diag - Mapprox
        nu = numpy.argmax(numpy.abs(delta))
        delta_max = numpy.abs(delta[nu])
        # Compute ERI chunk.
        # shls_slice computes shells of integrals as determined by the angular
        # momentum of the basis function and the number of contraction
        # coefficients. Need to search for AO index within this shell indexing
        # scheme.
        # AO index.
        j = nu // nao
        l = nu % nao
        # Associated shell index.
        sj = numpy.searchsorted(dims, j)
        sl = numpy.searchsorted(dims, l)
        if dims[sj] != j and j != 0:
            sj -= 1
        if dims[sl] != l and l != 0:
            sl -= 1
        # Compute ERI chunk.
        eri_col = mol.intor('int2e_sph',
                            shls_slice=(0,mol.nbas,0,mol.nbas,sj,sj+1,sl,sl+1))
        # Select correct ERI chunk from shell.
        cj, cl = max(j-dims[sj],0), max(l-dims[sl],0)
        Munu0 = eri_col[:,:,cj,cl].reshape(nao*nao)
        # Updated residual = \sum_x L_i^x L_nu^x
        R = numpy.dot(chol_vecs[:nchol+1,nu], chol_vecs[:nchol+1,:])
        chol_vecs[nchol+1] = (Munu0 - R) / (delta_max)**0.5
        nchol += 1
        if verbose:
            step_time = time.time() - start
            info = (nchol, delta_max, step_time)
            print ("# iteration %5d: delta_max = %13.8e: time = %13.8e"%info)

    return chol_vecs[:nchol]

def generate_integrals(
    mol: gto.Mole,
    hcore: np.ndarray,
    X: np.ndarray,
    chol_cut: float = 1e-5,
    verbose: bool = False,
    cas = None,
):
    """Generate integrals from pyscf mol object.

    Parameters
    ----------
        mol : pyscf.gto.Mole
            pyscf molecule
        hcore : np.array
            core hamiltonian
        X : np.array
            basis rotation matrix
        chol_cut : float
            Cholesky cutoff
        verbose : bool
            Print some information during decomposition.
        cas : Tuple[int, int]
            Active space to specify. Optional. Deafault None.

    Returns
    -------
        h1e : np.ndarray
            One-body hamiltonian in MO basis, or basis defined by X.
        chol_vecs : np.ndarray
            Cholesky vectors. Output shape = (naux, nbasis, nbasis)
        enuc : float
            Core energy.
    """
    if len(X.shape) == 2:
        h1e = np.dot(X.T, np.dot(hcore, X))
    elif len(X.shape) == 3:
        h1e = np.dot(X[0].T, np.dot(hcore, X[0]))
    nbasis = h1e.shape[-1]
    # Step 2. Genrate Cholesky decomposed ERIs in non-orthogonal AO basis.
    if verbose:
        print(" # Performing modified Cholesky decomposition on ERI tensor.")
    chol_vecs = chunked_cholesky(mol, max_error=chol_cut, verbose=verbose)
    if verbose:
        print(" # Orthogonalising Cholesky vectors.")
    start = time.time()
    # Step 2.a Orthogonalise Cholesky vectors.
    if len(X.shape) == 2:
        ao2mo_chol(chol_vecs, X)
    elif len(X.shape) == 3:
        ao2mo_chol(chol_vecs, X[0])
    if verbose:
        print(f" # Time to orthogonalise: {time.time() - start:f}")
    enuc = mol.energy_nuc()

    return h1e, chol_vecs.reshape((-1, nbasis, nbasis)), enuc


def ao2mo_chol(eri, C, verbose=False):
    nb = C.shape[-1]
    for i, cv in enumerate(eri):
        if verbose and i % 100 == 0:
            print(f" # ao2mo cholesky % complete = {100 * float(i) / len(eri)} %")
        half = np.dot(cv.reshape(nb, nb), C)
        eri[i] = np.dot(C.conj().T, half).ravel()


def run_custom_ccsd(mol, h1e, chol_vecs_mo, enuc, nelec_active=None):
    """
    Run a PySCF CCSD calculation using custom Cholesky vectors and 1e Hamiltonian.
    
    Parameters
    ----------
    mol : pyscf.gto.Mole
        The original PySCF molecule object.
    h1e : np.ndarray
        1-electron Hamiltonian in the target basis.
    chol_vecs_mo : np.ndarray
        Cholesky vectors in the target basis (naux, nmo, nmo).
    enuc : float
        Core energy (nuclear repulsion + frozen core electronic energy).
    nelec_active : int, optional
        Number of active electrons. Required if you truncated to an active space.
    """
    naux, nmo, _ = chol_vecs_mo.shape

    print(" # Reconstructing 4-index ERIs from Cholesky vectors...")
    # (ij|kl) = \sum_P L_{P,ij} L_{P,kl}
    L_flat = chol_vecs_mo.reshape(naux, nmo * nmo)
    eri_mo = (L_flat.T @ L_flat).reshape(nmo, nmo, nmo, nmo)

    print(" # Mocking SCF object...")
    mf = build_mock_rhf(mol, h1e, eri_mo, enuc, nelec_active=nelec_active)

    # Run SCF to converge the density matrix and get canonical MO energies.
    # If 'X' was already canonical HF orbitals this converges in 1 iteration
    # and mf.mo_coeff is the identity matrix.
    mf.kernel()

    print(" # Running CCSD...")
    mycc = cc.CCSD(mf)
    mycc.kernel()

    return mycc

mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587", basis="sto-3g")
mf = scf.RHF(mol).run()
hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
h1e, chol_vecs, enuc = generate_integrals(mol, hcore, mf.mo_coeff, 
                        chol_cut=1e-6, verbose=True)
print("Cholesky vectors shape:", chol_vecs.shape)

mycc = cc.CCSD(mf).run()

# Test h1e, chol_vecs, enuc against pyscf CCSD integrals

testcc = run_custom_ccsd(mol, h1e, chol_vecs, enuc)


