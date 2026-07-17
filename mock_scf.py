"""Wrap custom integrals in a mock PySCF SCF object.

The coupled-cluster solvers in PySCF read their integrals off a converged mean-
field object. These helpers build a mean-field whose ``get_hcore``/``_eri`` etc.
are overridden with user-supplied integrals (already in an orthonormal basis),
so the CC solvers can run on arbitrary one- and two-electron Hamiltonians.
"""

import numpy as np
from pyscf import scf, ao2mo


def _restore_8fold(eri, nmo):
    """Return the 8-fold-symmetric ERIs PySCF's C backend expects."""
    return ao2mo.restore(8, np.asarray(eri).reshape(nmo, nmo, nmo, nmo), nmo)


def _override_integrals(mf, h1e, eri_8fold, enuc, nmo):
    mf.get_hcore = lambda *args: h1e
    mf.get_ovlp = lambda *args: np.eye(nmo)  # already an orthonormal basis
    mf._eri = eri_8fold
    mf.energy_nuc = lambda *args: enuc


def build_mock_uhf(mol, h1e, eri, enuc, nelec_active=None):
    """Build a mock UHF with custom integrals and populated ``mo_energy``.

    ``mo_energy`` is taken from the diagonal of the Fock matrix built at the
    aufbau density, which is what the UCCSD solver needs. SCF is *not* run.
    """
    nmo = h1e.shape[-1]
    dummy_mol = mol.copy()
    if nelec_active is not None:
        dummy_mol.nelectron = nelec_active
    nelec = dummy_mol.nelectron

    mf = scf.UHF(dummy_mol)
    _override_integrals(mf, h1e, _restore_8fold(eri, nmo), enuc, nmo)

    mf.mo_coeff = (np.eye(nmo), np.eye(nmo))
    mf.mo_occ = (np.zeros(nmo), np.zeros(nmo))
    mf.mo_occ[0][:int(nelec/2)] = 1
    mf.mo_occ[1][:int(nelec/2)] = 1

    dm = mf.make_rdm1()
    fock = mf.get_fock(dm=dm)
    mf.mo_energy = (np.diag(fock[0]), np.diag(fock[1]))
    return mf


def build_mock_rhf(mol, h1e, eri, enuc, nelec_active=None):
    """Build a mock RHF with custom integrals. The caller runs ``mf.kernel()``."""
    nmo = h1e.shape[-1]
    dummy_mol = mol.copy()
    if nelec_active is not None:
        dummy_mol.nelectron = nelec_active

    mf = scf.RHF(dummy_mol)
    _override_integrals(mf, h1e, _restore_8fold(eri, nmo), enuc, nmo)
    return mf
