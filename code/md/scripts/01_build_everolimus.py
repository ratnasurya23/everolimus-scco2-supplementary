#!/usr/bin/env python
"""Build a 3-D starting structure of Everolimus from its PubChem isomeric SMILES.

ETKDGv3 (macrocycle torsion preferences) conformers -> MMFF94 minimisation -> lowest-energy conformer.
Writes build/everolimus.sdf, build/everolimus.mol2 (input for antechamber) and build/everolimus.pdb.
"""
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "build"
OUT.mkdir(exist_ok=True)

# PubChem CID 6442177 (Everolimus, C53H83NO14, MW 958.2)
SMILES = ("C[C@@H]1CC[C@H]2C[C@@H](/C(=C/C=C/C=C/[C@H](C[C@H](C(=O)[C@@H]([C@@H](/C(=C/[C@H](C(=O)C[C@H]"
          "(OC(=O)[C@@H]3CCCCN3C(=O)C(=O)[C@@]1(O2)O)[C@H](C)C[C@@H]4CC[C@H]([C@@H](C4)OC)OCCO)C)/C)O)OC)C)C)/C)OC")

mol = Chem.AddHs(Chem.MolFromSmiles(SMILES))
print("formula", rdMolDescriptors.CalcMolFormula(mol), "MW %.2f" % Descriptors.MolWt(mol), "atoms", mol.GetNumAtoms())

p = AllChem.ETKDGv3()
p.useMacrocycleTorsions = True
p.randomSeed = 20261126
p.pruneRmsThresh = 0.5
cids = AllChem.EmbedMultipleConfs(mol, numConfs=40, params=p)
print("embedded", len(cids))
res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=5000)
energies = [(e, cid) for cid, (conv, e) in zip(cids, res)]
energies.sort()
best = energies[0][1]
print("lowest MMFF energy %.2f kcal/mol (conf %d); spread %.1f kcal/mol" % (energies[0][0], best, energies[-1][0] - energies[0][0]))

# keep stereo check: the embedded conformer must reproduce the SMILES stereochemistry
m1 = Chem.Mol(mol, confId=best)
m1 = Chem.Mol(mol)
conf = mol.GetConformer(best)
m1.RemoveAllConformers()
m1.AddConformer(Chem.Conformer(conf), assignId=True)
Chem.AssignStereochemistryFrom3D(m1)
same = Chem.MolToSmiles(Chem.RemoveHs(m1)) == Chem.MolToSmiles(Chem.MolFromSmiles(SMILES))
print("stereochemistry preserved:", same)
assert same

m1.SetProp("_Name", "EVR")
Chem.MolToMolFile(m1, str(OUT / "everolimus.sdf"))
Chem.MolToPDBFile(m1, str(OUT / "everolimus.pdb"))
print("wrote", OUT / "everolimus.sdf")
