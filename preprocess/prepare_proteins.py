import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import DSSP, PDBParser
from torch_geometric.data import Data
from tqdm import tqdm


THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
SECONDARY_STRUCTURES = ["-", "B", "E", "G", "H", "S", "T"]


def one_hot(value, choices):
    return [float(value == choice) for choice in choices]


def numeric_or_zero(value, scale=1.0):
    try:
        return float(value) / scale
    except (TypeError, ValueError):
        return 0.0


def protein_to_graph(
    pdb_path: Path,
    chain_id: str,
    dssp_executable: str,
    aaphy7,
    blosum62,
    distance_cutoff: float,
) -> Data:
    structure = PDBParser(QUIET=True).get_structure(pdb_path.stem, str(pdb_path))
    model = structure[0]
    if chain_id not in model:
        raise ValueError(f"Chain {chain_id!r} not found in {pdb_path}")
    chain = model[chain_id]
    dssp = DSSP(model, str(pdb_path), dssp=dssp_executable)

    features = []
    coordinates = []
    for residue in chain:
        residue_name = THREE_TO_ONE.get(residue.get_resname())
        dssp_key = (chain_id, residue.id)
        if residue_name is None or "CA" not in residue or dssp_key not in dssp:
            continue
        dssp_row = dssp[dssp_key]
        secondary_structure = dssp_row[2] or "-"
        residue_features = (
            [
                numeric_or_zero(dssp_row[3]),
                numeric_or_zero(dssp_row[4], 180.0),
                numeric_or_zero(dssp_row[5], 180.0),
            ]
            + one_hot(secondary_structure, SECONDARY_STRUCTURES)
            + list(aaphy7[residue_name])
            + list(blosum62[residue_name])
        )
        if len(residue_features) != 40:
            raise RuntimeError(
                f"Expected 40 residue features, received {len(residue_features)}"
            )
        features.append(residue_features)
        coordinates.append(np.asarray(residue["CA"].coord, dtype=np.float32))

    if not features:
        raise ValueError(f"No usable residues found in {pdb_path}")
    node_features = torch.tensor(np.asarray(features), dtype=torch.float32)
    positions = torch.tensor(np.asarray(coordinates), dtype=torch.float32)
    distances = torch.cdist(positions, positions)
    edge_index = (distances <= distance_cutoff).nonzero(as_tuple=False).t().contiguous()
    return Data(x=node_features, edge_index=edge_index)


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare LCR-DTA protein inputs")
    parser.add_argument("--pdb-dir", type=Path, required=True)
    parser.add_argument("--protein-order", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chain", default="A")
    parser.add_argument("--dssp-executable", default="mkdssp")
    parser.add_argument("--distance-cutoff", type=float, default=6.0)
    parser.add_argument(
        "--resource-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "resources",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    protein_ids = [
        line.strip()
        for line in args.protein_order.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with (args.resource_dir / "aa_phy7.txt").open(encoding="utf-8") as handle:
        aaphy7 = json.load(handle)
    with (args.resource_dir / "BLOSUM62_dim23.txt").open(encoding="utf-8") as handle:
        blosum62 = json.load(handle)

    graphs = []
    for protein_id in tqdm(protein_ids):
        graphs.append(
            protein_to_graph(
                pdb_path=args.pdb_dir / f"{protein_id}.pdb",
                chain_id=args.chain,
                dssp_executable=args.dssp_executable,
                aaphy7=aaphy7,
                blosum62=blosum62,
                distance_cutoff=args.distance_cutoff,
            )
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "protein_graphs.pkl").open("wb") as handle:
        pickle.dump(graphs, handle)
    (args.output_dir / "protein_ids.txt").write_text(
        "\n".join(protein_ids) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

