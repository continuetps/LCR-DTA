import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures
from torch_geometric.data import Data
from tqdm import tqdm


ATOM_TYPES = ["C", "N", "O", "F", "S", "Cl", "Br", "P", "I"]
METAL_ATOMIC_NUMBERS = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
    30, 31, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
    69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
}
HALOGEN_ATOMIC_NUMBERS = {9, 17, 35, 53}


def one_hot(value, choices):
    return [float(value == choice) for choice in choices]


def atom_feature_sets(molecule):
    factory_path = str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    feature_factory = ChemicalFeatures.BuildFeatureFactory(factory_path)
    families = {
        "Donor": set(),
        "Acceptor": set(),
        "Hydrophobe": set(),
        "NegIonizable": set(),
        "PosIonizable": set(),
    }
    for feature in feature_factory.GetFeaturesForMol(molecule):
        if feature.GetFamily() in families:
            families[feature.GetFamily()].update(feature.GetAtomIds())
    return families


def molecule_to_graph(smiles: str) -> Data:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    feature_sets = atom_feature_sets(molecule)

    node_features = []
    for atom in molecule.GetAtoms():
        atom_index = atom.GetIdx()
        atomic_number = atom.GetAtomicNum()
        features = (
            one_hot(atom.GetSymbol(), ATOM_TYPES)
            + [float(atom.GetMass()), float(atom.GetDegree()), float(atom.GetTotalNumHs())]
            + one_hot(
                atom.GetHybridization(),
                [
                    Chem.rdchem.HybridizationType.SP2,
                    Chem.rdchem.HybridizationType.SP3,
                ],
            )
            + [float(atom.IsInRing()), float(atom.GetIsAromatic())]
            + [
                float(atom_index in feature_sets["Hydrophobe"]),
                float(atomic_number in METAL_ATOMIC_NUMBERS),
                float(atomic_number in HALOGEN_ATOMIC_NUMBERS),
                float(atom_index in feature_sets["Donor"]),
                float(atom_index in feature_sets["Acceptor"]),
                float(atom_index in feature_sets["NegIonizable"]),
                float(atom_index in feature_sets["PosIonizable"]),
            ]
        )
        if len(features) != 23:
            raise RuntimeError(f"Expected 23 atom features, received {len(features)}")
        node_features.append(features)

    edges = []
    for bond in molecule.GetBonds():
        source = bond.GetBeginAtomIdx()
        target = bond.GetEndAtomIdx()
        edges.extend([(source, target), (target, source)])
    edges.extend((index, index) for index in range(molecule.GetNumAtoms()))

    return Data(
        x=torch.tensor(node_features, dtype=torch.float32),
        edge_index=torch.tensor(edges, dtype=torch.long).t().contiguous(),
    )


def morgan_fingerprint(smiles: str, radius: int = 2, size: int = 2048) -> torch.Tensor:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    bit_vector = AllChem.GetMorganFingerprintAsBitVect(
        molecule,
        radius=radius,
        nBits=size,
    )
    array = np.zeros((size,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bit_vector, array)
    return torch.from_numpy(array)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare LCR-DTA drug inputs")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--id-column", default="drug_id")
    parser.add_argument("--smiles-column", default="smiles")
    parser.add_argument("--fingerprint-radius", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    table = pd.read_csv(args.input)
    required = {args.id_column, args.smiles_column}
    if not required.issubset(table.columns):
        raise ValueError(f"Input CSV must contain columns: {sorted(required)}")

    graphs = []
    fingerprints = []
    identifiers = []
    for row in tqdm(table.itertuples(index=False), total=len(table)):
        drug_id = getattr(row, args.id_column)
        smiles = getattr(row, args.smiles_column)
        identifiers.append(str(drug_id))
        graphs.append(molecule_to_graph(smiles))
        fingerprints.append(morgan_fingerprint(smiles, args.fingerprint_radius))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "drug_graphs.pkl").open("wb") as handle:
        pickle.dump(graphs, handle)
    with (args.output_dir / "drug_fingerprints.pkl").open("wb") as handle:
        pickle.dump(fingerprints, handle)
    (args.output_dir / "drug_ids.txt").write_text(
        "\n".join(identifiers) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

