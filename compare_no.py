from pyscf import gto, scf, cc
from natorbs import natural_orbitals, run_uccsd_no_pyscf, get_no_integrals
from cd_naive import *



mol = gto.M(atom="O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587",
            basis="aug-cc-pvtz")
mf = scf.UHF(mol).run()

X = mf.mo_coeff[0]

cc_full = cc.UCCSD(mf).run()
rdm1_mo = cc_full.make_rdm1()

natocc_full, _ = natural_orbitals(rdm1_mo, mf.mo_coeff, mol.intor_symmetric("int1e_ovlp"))


hcore = mol.intor("int1e_kin") + mol.intor("int1e_nuc")
h1e, chol_vecs, enuc = generate_integrals_naive(
    mol, hcore, X, chol_cut=1e-4, verbose=True)
print("Cholesky vectors shape:", chol_vecs.shape)

cc_chol = run_custom_uccsd(mol, h1e, chol_vecs, enuc, nelec_active=None)
rdm1_chol = cc_chol.make_rdm1()
natocc_chol, _ = natural_orbitals(rdm1_chol, mf.mo_coeff, mol.intor_symmetric("int1e_ovlp"))

# Compare natural occupations differences
print("\n---  Natural occupations comparison ---")

print("Max absolute difference:", np.max(np.abs(natocc_full - natocc_chol)))
print("Normalized difference:", np.linalg.norm(natocc_full - natocc_chol    ) / np.linalg.norm(natocc_full))
