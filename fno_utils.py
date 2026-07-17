"""Frozen natural orbitals for unrestricted CCSD.

PySCF ships ``make_fno`` for restricted CCSD only (checked through pyscf 2.13),
so this module provides the unrestricted version and monkey-patches it onto
``pyscf.cc.uccsd.UCCSD``. Importing this module performs the patch.
"""

import numpy
from pyscf import cc
from pyscf.mp.ump2 import _mo_splitter
from pyscf.lib import logger


def make_fno(mycc, thresh=1e-6, pct_occ=None, nvir_act=None,
             t1=None, t2=None, l1=None, l2=None, eris=None):
    r'''Frozen natural orbitals (unrestricted CCSD).

    Returns:
        frozen : length-2 list of orbitals to freeze (per spin)
        no_coeff : length-2 list of semicanonical NO coeffs in the AO basis
    '''
    mf = mycc._scf
    dmab = mycc.make_rdm1(t1=t1, t2=t2, l1=l1, l2=l2, with_frozen=False)

    masks = _mo_splitter(mycc)

    if nvir_act is not None:
        if isinstance(nvir_act, (int, numpy.integer)):
            nvir_act = [nvir_act]*2

    no_frozen = []
    no_coeff = []
    for s, dm in enumerate(dmab):
        nocc = mycc.nocc[s]
        nmo = mycc.nmo[s]
        nvir = nmo - nocc
        n, v = numpy.linalg.eigh(dm[nocc:, nocc:])
        idx = numpy.argsort(n)[::-1]
        n, v = n[idx], v[:, idx]
        n *= 2  # to match RHF when using same thresh

        if nvir_act is None:
            if pct_occ is None:
                nvir_keep = numpy.count_nonzero(n > thresh)
            else:
                cumsum = numpy.cumsum(n/numpy.sum(n))
                logger.debug(mycc, 'Sum(pct_occ): %s', cumsum)
                nvir_keep = numpy.count_nonzero(
                    [c <= pct_occ or numpy.isclose(c, pct_occ) for c in cumsum])
        else:
            nvir_keep = min(nvir, nvir_act[s])

        moeoccfrz0, moeocc, moevir, moevirfrz0 = [mf.mo_energy[s][m] for m in masks[s]]
        orboccfrz0, orbocc, orbvir, orbvirfrz0 = [mf.mo_coeff[s][:, m] for m in masks[s]]

        fvv = numpy.diag(moevir)
        fvv_no = numpy.dot(v.T, numpy.dot(fvv, v))
        _, v_canon = numpy.linalg.eigh(fvv_no[:nvir_keep, :nvir_keep])

        orbviract = numpy.dot(orbvir, numpy.dot(v[:, :nvir_keep], v_canon))
        orbvirfrz = numpy.dot(orbvir, v[:, nvir_keep:])
        no_comp = (orboccfrz0, orbocc, orbviract, orbvirfrz, orbvirfrz0)
        no_coeff.append(numpy.hstack(no_comp))
        nocc_loc = numpy.cumsum([0]+[x.shape[1] for x in no_comp]).astype(int)
        no_frozen.append(numpy.hstack((numpy.arange(nocc_loc[0], nocc_loc[1]),
                                       numpy.arange(nocc_loc[3], nocc_loc[5]))).astype(int))

    return no_frozen, no_coeff


# UCCSD has no built-in make_fno, so attach it.
cc.uccsd.UCCSD.make_fno = make_fno
