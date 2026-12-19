"""Minimal quantum chemistry datasets and molecular featurizers built on cosmosis.dataset."""

import logging
import operator
from pathlib import Path
import random
import re
from typing import Any, Sequence

import h5py
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.io import loadmat
from scipy.spatial.distance import pdist, squareform
import torch
from torch_geometric import datasets as pgds
from torch_geometric.data import Data

from cosmosis.dataset import CDataset, Encoder

logger = logging.getLogger(__name__)


class SmileReTokenizer:
    """Regex SMILES tokenizer (Molecular Transformer pattern)."""

    PATTERN = (
        r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|"
        r"#|-|\+|\\|/|:|~|@|\?|>>?|\*|\$|%[0-9]{2}|[0-9])"
    )
    d_vocab = 591

    def __init__(self, pattern: str = PATTERN):
        self.regex = re.compile(pattern)

    def __call__(self, text: str) -> list[str]:
        return self.regex.findall(text)

    @staticmethod
    def load_vocab(vocab_file: str | Path = "./data/smileretokenizer_vocab.txt") -> dict[str, int]:
        lines = Path(vocab_file).read_text(encoding="utf-8").splitlines()
        return {token: idx for idx, token in enumerate(lines)}


_DEFAULT_TOKENIZER = SmileReTokenizer()


class Molecule:
    """Utilities and mixin for molecular representations (RDKit, distances, Coulomb matrices)."""

    vocab = {
        "hybridization": {
            "UNSPECIFIED": 1, "S": 2, "SP": 3, "SP2": 4,
            "SP3": 5, "SP3D": 6, "SP3D2": 7, "OTHER": 8, "0": 0,
        },
        "chirality": {
            "CHI_UNSPECIFIED": 1, "CHI_TETRAHEDRAL_CW": 2,
            "CHI_TETRAHEDRAL_CCW": 3, "CHI_OTHER": 4, "0": 0,
        },
        "bond_type": {"misc": 1, "SINGLE": 2, "DOUBLE": 3, "TRIPLE": 4, "AROMATIC": 5, "0": 0},
        "stereo": {
            "STEREONONE": 1, "STEREOZ": 2, "STEREOE": 3,
            "STEREOCIS": 4, "STEREOTRANS": 5, "STEREOANY": 6, "0": 0,
        },
        "atom_type": {"C": 1, "H": 2, "N": 3, "O": 4, "F": 5, "0": 0},
    }

    @staticmethod
    def rdmol_from_smile(smile: str) -> Chem.Mol:
        mol = Chem.MolFromSmiles(smile)
        if mol is None:
            raise ValueError(f"Invalid SMILES string: {smile!r}")
        return Chem.AddHs(mol)

    @staticmethod
    def embed_rdmol(rdmol: Chem.Mol, n_conformers: int) -> None:
        if n_conformers > 0:
            AllChem.EmbedMultipleConfs(
                rdmol,
                numConfs=n_conformers,
                maxAttempts=max(n_conformers, 10),
                useRandomCoords=False,
                numThreads=0,
            )

    @staticmethod
    def adjacency_from_rdmol(rdmol: Chem.Mol) -> np.ndarray:
        return AllChem.GetAdjacencyMatrix(rdmol)

    @staticmethod
    def xyz_from_rdmol(rdmol: Chem.Mol) -> np.ndarray:
        if rdmol.GetNumConformers() == 0:
            return np.empty((0, 3, 0), dtype=np.float32)
        return np.stack([c.GetPositions() for c in rdmol.GetConformers()], axis=-1).astype(np.float32)

    @staticmethod
    def distance_from_rdmol(rdmol: Chem.Mol) -> np.ndarray:
        if rdmol.GetNumConformers() == 0:
            return np.empty((0, 0, 0), dtype=np.float32)
        mats = [AllChem.Get3DDistanceMatrix(rdmol, confId=c.GetId()) for c in rdmol.GetConformers()]
        return np.stack(mats, axis=-1).astype(np.float32)

    @staticmethod
    def distance_from_xyz(xyz: np.ndarray) -> np.ndarray:
        """Compute pairwise distance matrix for shape (N, 3) or (N, 3, C)."""
        arr = np.asarray(xyz, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[:, :, None]
        mats = [squareform(pdist(arr[:, :, c])).astype(np.float32) for c in range(arr.shape[2])]
        return np.stack(mats, axis=-1)

    @staticmethod
    def sort_permute(matrix: np.ndarray, sigma: float) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1)
        order = np.argsort(np.random.normal(norms, sigma))[::-1]
        return matrix[np.ix_(order, order)]

    def create_coulomb(
        self,
        distance: np.ndarray,
        atomic_number: np.ndarray,
        sigma: float | None = 1.0,
    ) -> np.ndarray:
        """Compute Coulomb matrix: M_ij = Z_i Z_j / |R_i - R_j| (i != j), 0.5 * Z_i^2.4 (i == j)."""
        z = np.asarray(atomic_number, dtype=np.float64)
        qmat = np.outer(z, z)
        diag = 0.5 * np.power(z, 2.4)
        dist = distance[:, :, None] if distance.ndim == 2 else distance

        confs = []
        for c in range(dist.shape[2]):
            d = dist[:, :, c]
            with np.errstate(divide="ignore", invalid="ignore"):
                inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
            coul = qmat * inv_d
            np.fill_diagonal(coul, diag)
            if sigma:
                coul = self.sort_permute(coul, sigma)
            confs.append(coul)
        return np.stack(confs, axis=-1).astype(np.float32)

    def create_rdmol_data(self, rdmol: Chem.Mol) -> None:
        atoms = list(rdmol.GetAtoms())
        self.atom_type = np.asarray([a.GetSymbol() for a in atoms])
        self.atomic_number = np.asarray([a.GetAtomicNum() for a in atoms], dtype=np.float32)
        self.aromatic = np.asarray([a.GetIsAromatic() for a in atoms], dtype=np.float32)
        self.chirality = np.asarray([str(a.GetChiralTag()) for a in atoms])
        self.degree = np.asarray([a.GetTotalDegree() for a in atoms], dtype=np.float32)
        self.charge = np.asarray([a.GetFormalCharge() for a in atoms], dtype=np.float32)
        self.n_hs = np.asarray([a.GetTotalNumHs() for a in atoms], dtype=np.float32)
        self.n_rads = np.asarray([a.GetNumRadicalElectrons() for a in atoms], dtype=np.float32)
        self.hybridization = np.asarray([str(a.GetHybridization()) for a in atoms])

        bond_type, bond_stereo, bond_conj, bond_ring, edges = [], [], [], [], []
        for bond in rdmol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            bt = self.vocab["bond_type"].get(str(bond.GetBondType()), 1)
            st = self.vocab["stereo"].get(str(bond.GetStereo()), 1)
            cj = int(bond.GetIsConjugated())
            rg = int(bond.IsInRing())
            bond_type.extend((bt, bt))
            bond_stereo.extend((st, st))
            bond_conj.extend((cj, cj))
            bond_ring.extend((rg, rg))
            edges.extend(((i, j), (j, i)))

        if edges:
            self.edge_indices = np.ascontiguousarray(np.asarray(edges, dtype=np.int64).T)
        else:
            self.edge_indices = np.empty((2, 0), dtype=np.int64)

        self.bond_type = np.asarray(bond_type, dtype=np.int64)
        self.bond_stereo = np.asarray(bond_stereo, dtype=np.int64)
        self.bond_conjugated = np.asarray(bond_conj, dtype=np.float32)
        self.bond_ring = np.asarray(bond_ring, dtype=np.float32)
        self.rdmol_block = Chem.MolToMolBlock(rdmol)
        self.n_atoms = int(rdmol.GetNumAtoms())
        self.canonical_smile = Chem.MolToSmiles(rdmol)
        self.tokens = _DEFAULT_TOKENIZER(self.canonical_smile)


class QM9Mol(Molecule):
    """Single molecule parsed from a QM9 .xyz file."""

    QM9_PROPERTIES = (
        "A", "B", "C", "mu", "alpha", "homo", "lumo", "gap",
        "r2", "zpve", "U0", "U", "H", "G", "Cv",
    )
    ATOMIC_NUMBERS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "0": 0}

    def __init__(self, in_file: str | Path, n_conformers: int = 0):
        self.in_file = str(in_file)
        self._load_qm9_xyz(Path(in_file))
        self.rdmol = self.rdmol_from_smile(self.smile)
        self.create_rdmol_data(self.rdmol)
        self.embed_rdmol(self.rdmol, n_conformers)

        if n_conformers > 0 and self.rdmol.GetNumConformers() == n_conformers:
            self.xyz = self.xyz_from_rdmol(self.rdmol)
            self.distance = self.distance_from_rdmol(self.rdmol)
        else:
            self.xyz = self.qm9_xyz[:, :, None]
            self.distance = self.distance_from_xyz(self.xyz)
            self.atom_type = self.qm9_atom_type
            self.n_atoms = self.qm9_n_atoms
            self.atomic_number = self.qm9_atomic_number

        self.adjacency = self.adjacency_from_rdmol(self.rdmol)
        self.coulomb = self.create_coulomb(self.distance, self.atomic_number)

    def __repr__(self) -> str:
        return Path(self.in_file).stem

    def _load_qm9_xyz(self, path: Path) -> None:
        lines = path.read_text(encoding="utf-8").splitlines()
        self.qm9_block = lines
        n_atoms = int(lines[0].strip())
        self.qm9_n_atoms = np.array([n_atoms], dtype=np.int64)
        self.smile = lines[-2].split()[0]
        self.idx = np.asarray(int(path.stem.split("_")[-1]), dtype=np.int64)

        props = lines[1].strip().split("\t")[1:]
        for name, val in zip(self.QM9_PROPERTIES, props):
            setattr(self, name, np.array([float(val)], dtype=np.float32))

        atom_types, xyz, mulliken = [], [], []
        for line in lines[2 : n_atoms + 2]:
            parts = line.strip().split("\t")
            atom_types.append(parts[0])
            xyz.append([float(v.replace("*^", "e")) for v in parts[1:4]])
            mulliken.append(float(parts[4].replace("*^", "e")))

        self.qm9_atom_type = np.asarray(atom_types)
        self.qm9_atomic_number = np.asarray([self.ATOMIC_NUMBERS[a] for a in atom_types], dtype=np.float32)
        self.qm9_xyz = np.asarray(xyz, dtype=np.float32)
        self.mulliken = np.asarray(mulliken, dtype=np.float32)


class QDataset(CDataset):
    """Quantum chemistry base dataset with conformation selection, filtering, and PyG Data export."""

    OPERATORS = {
        "<": operator.lt,
        "<=": operator.le,
        ">": operator.gt,
        ">=": operator.ge,
        "==": operator.eq,
        "!=": operator.ne,
    }

    def __init__(
        self,
        criterion: str | None = None,
        conformation: int | str | None = None,
        dict2data: bool = False,
        **kwargs: Any,
    ):
        self.criterion = criterion
        self.conformation = conformation
        self.n_conformers = kwargs.get("n_conformers", 0)
        self.dict2data = dict2data
        super().__init__(**kwargs)

    def __getitem__(self, idx: int) -> Any:
        sample = self.ds[self.ds_idx[idx]]
        if self.input_dict is None:
            return sample

        ci = self._get_conformation_index(sample)
        out = {
            key: self._get_features(sample, features, ci)
            for key, features in self.input_dict.items()
        }
        return Data.from_dict(out) if self.dict2data else out

    def _get_features(self, sample: Any, features: list[str], ci: int = 0) -> Any:
        parts = []
        for feat in features:
            val = sample[feat] if isinstance(sample, dict) else getattr(sample, feat)
            if hasattr(val, "ndim") and val.ndim == 3:
                val = val[:, :, ci]
            for fn in self.transforms.get(feat, ()):
                val = fn(val)
            parts.append(val)

        if len(parts) == 1:
            return parts[0]
        if torch.is_tensor(parts[0]):
            return torch.cat(parts, dim=-1)
        return np.concatenate(parts, axis=-1)

    def _get_conformation_index(self, molecule: Any) -> int:
        if self.n_conformers <= 1:
            return 0
        if isinstance(self.conformation, int):
            return self.conformation

        crit_key = self.criterion or self.input_dict["y"][0]
        vals = molecule[crit_key] if isinstance(molecule, dict) else getattr(molecule, crit_key)
        mode = self.conformation or "random"
        if mode == "random":
            return random.randrange(len(vals))
        if mode == "max":
            return int(np.argmax(vals, axis=0))
        if mode == "min":
            return int(np.argmin(vals, axis=0))
        raise ValueError(f"Unsupported conformation mode: {mode!r}")

    def passes_filter(self, molecule: Any, filter_on: tuple[str, str, float] | None) -> bool:
        if filter_on is None:
            return True
        feature, op_str, target_val = filter_on
        op = self.OPERATORS.get(op_str)
        if op is None:
            raise ValueError(f"Unsupported operator: {op_str!r}")
        val = self._get_features(molecule, [feature])
        return bool(op(float(np.asarray(val).reshape(-1)[0]), float(target_val)))


class QM9(QDataset):
    """QM9 dataset loader with optional pickle caching and uncharacterized filtering."""

    LOW_CONVERGENCE = (
        21725, 87037, 59827, 117523, 128113, 129053,
        129152, 129158, 130535, 6620, 59818,
    )
    vocab = Molecule.vocab

    def load_data(
        self,
        data_dir: str | Path = "./data/qm9",
        xyz_dir: str = "dsgdb9nsd.xyz",
        n: int = 133_885,
        use_pickle: str | bool = False,
        filter_on: tuple[str, str, float] | None = None,
        n_conformers: int = 0,
    ) -> dict[int, QM9Mol]:
        base = Path(data_dir)
        pkl_path = base / use_pickle if isinstance(use_pickle, str) else None
        if pkl_path is not None and pkl_path.exists():
            return self.load_pickle(pkl_path)

        unchar = set(self.get_uncharacterized(base / "uncharacterized.txt"))
        datadic: dict[int, QM9Mol] = {}
        scanned = 0
        self.no_conformation: list[int] = []
        self.uncharacterized: list[int] = []

        for xyz_file in sorted((base / xyz_dir).glob("*.xyz")):
            mol_id = int(xyz_file.stem.split("_")[-1])
            scanned += 1
            if mol_id in unchar:
                self.uncharacterized.append(mol_id)
                continue

            mol = QM9Mol(xyz_file, n_conformers=n_conformers)
            if n_conformers > 0 and mol.rdmol.GetNumConformers() < n_conformers:
                self.no_conformation.append(mol_id)
                continue
            if not self.passes_filter(mol, filter_on):
                continue

            datadic[mol_id] = mol
            if scanned % 10_000 == 0:
                logger.info("QM9 scanned: %d | kept: %d", scanned, len(datadic))
            if len(datadic) >= n:
                break

        logger.info(
            "QM9 loaded %d molecules (scanned=%d, unchar=%d, no_conf=%d)",
            len(datadic), scanned, len(self.uncharacterized), len(self.no_conformation),
        )
        if pkl_path is not None:
            self.save_pickle(datadic, pkl_path)
        return datadic

    @staticmethod
    def get_uncharacterized(path: str | Path) -> list[int]:
        path = Path(path)
        if not path.exists():
            logger.warning("Uncharacterized file not found at %s", path)
            return []
        lines = path.read_text(encoding="utf-8").splitlines()[8:]
        return [int(tok) for line in lines for tok in line.split() if tok.isdigit()]


class QM9Seq(QM9):
    """QM9 sequence dataset returning autoregressive {'tokens', 'y', 'position'}."""

    def load_data(
        self,
        prompt: str | None = None,
        tokenizer: SmileReTokenizer | None = None,
        vocab: dict[str, int] | None = None,
        **kwargs: Any,
    ) -> Any:
        self.encoding = Encoder(vocab=vocab, pad_token="[PAD]")
        self.tokenizer = tokenizer or SmileReTokenizer()
        self.prompt = prompt
        if prompt is None:
            return super().load_data(**kwargs)
        self.ds_idx = [0]
        return {0: {"tokens": self.tokenizer(prompt)}}

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        data = super().__getitem__(idx)
        tok = torch.as_tensor(data["tokens"], dtype=torch.long)
        tokens = tok[:-1].clone()
        y = tok[1:].clone()
        pos = torch.arange(tokens.size(0), dtype=torch.long)
        return {"tokens": tokens, "y": y, "position": pos}


class ANI1x(QDataset, Molecule):
    """ANI-1x HDF5 dataset loader."""

    def _get_features(self, sample: dict[str, np.ndarray], features: list[str], ci: int = 0) -> Any:
        parts = []
        for feat in features:
            if feat == "atomic_numbers":
                val = sample[feat]
            elif feat == "distance":
                val = self.distance_from_xyz(sample["coordinates"][ci])[:, :, 0]
            elif feat == "coulomb":
                dist = self.distance_from_xyz(sample["coordinates"][ci])
                val = self.create_coulomb(dist, sample["atomic_numbers"])[:, :, 0]
            else:
                val = sample[feat][ci]

            val = np.asarray(val).reshape(-1) if np.ndim(val) == 0 else val
            for fn in self.transforms.get(feat, ()):
                val = fn(val)
            parts.append(val)

        if len(parts) == 1:
            return parts[0]
        if torch.is_tensor(parts[0]):
            return torch.cat(parts, dim=-1)
        return np.concatenate(parts, axis=-1)

    def _load_mol_features(self, group: h5py.Group, dtype: str = "float32") -> dict[str, np.ndarray] | None:
        needed: set[str] = set()
        for feats in self.input_dict.values():
            for f in feats:
                if f == "distance":
                    needed.add("coordinates")
                elif f == "coulomb":
                    needed.update(("atomic_numbers", "coordinates"))
                else:
                    needed.add(f)

        out: dict[str, np.ndarray] = {}
        for key in needed:
            arr = group[key][()]
            if np.isnan(arr).any():
                return None
            out[key] = arr.astype(dtype)
        return out

    def load_data(self, in_file: str | Path = "./data/ani1x/ani1x-release.h5", dtype: str = "float32") -> dict[str, Any]:
        datadic: dict[str, Any] = {}
        with h5py.File(in_file, "r") as f:
            for mol_key in f.keys():
                feats = self._load_mol_features(f[mol_key], dtype=dtype)
                if feats is not None:
                    datadic[mol_key] = feats
        logger.info("ANI1x loaded %d molecules", len(datadic))
        return datadic


class QM7X(QDataset, Molecule):
    """QM7-X HDF5 dataset loader."""

    SET_IDS = ("1000", "2000", "3000", "4000", "5000", "6000", "7000", "8000")
    PROPERTIES = (
        "DIP", "HLgap", "KSE", "atC6", "atNUM", "atPOL", "atXYZ", "eAT",
        "eC", "eDFTB+MBD", "eEE", "eH", "eKIN", "eKSE", "eL", "eMBD", "eNE",
        "eNN", "ePBE0", "ePBE0+MBD", "eTS", "eX", "eXC", "eXX", "hCHG",
        "hDIP", "hRAT", "hVDIP", "hVOL", "mC6", "mPOL", "mTPOL", "pbe0FOR",
        "sMIT", "sRMSD", "totFOR", "vDIP", "vEQ", "vIQ", "vTQ", "vdwFOR", "vdwR",
        "distance", "coulomb",
    )

    def __getitem__(self, idx: int) -> Any:
        confs = self.ds[self.ds_idx[idx]]
        conf_data = confs[random.choice(list(confs.keys()))]
        if self.input_dict is None:
            return conf_data
        out = {k: self._get_features(conf_data, feats) for k, feats in self.input_dict.items()}
        return Data.from_dict(out) if self.dict2data else out

    def _load_conf_features(self, group: h5py.Group, dtype: str = "float32") -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for p in self.PROPERTIES:
            if p == "distance":
                val = self.distance_from_xyz(group["atXYZ"][()])[:, :, 0]
            elif p == "coulomb":
                dist = self.distance_from_xyz(group["atXYZ"][()])
                val = self.create_coulomb(dist, group["atNUM"][()])[:, :, 0]
            else:
                val = group[p][()]
            out[p] = val.astype(dtype)
        return out

    def load_data(
        self,
        selector: str | Sequence[str] = ("opt",),
        in_dir: str | Path = "./data/qm7x",
        n: int = 6950,
    ) -> dict[int, dict[str, dict[str, np.ndarray]]]:
        patterns = [selector] if isinstance(selector, str) else list(selector)
        base = Path(in_dir)
        datadic: dict[int, dict[str, dict[str, np.ndarray]]] = {}
        total_confs = 0

        for set_id in self.SET_IDS:
            h5_path = base / f"{set_id}.hdf5"
            if not h5_path.exists():
                continue
            with h5py.File(h5_path, "r") as f:
                for idmol in f:
                    if len(datadic) >= n:
                        break
                    matched = {
                        idconf: self._load_conf_features(f[idmol][idconf])
                        for idconf in f[idmol]
                        if any(re.search(pat, idconf) for pat in patterns)
                    }
                    if matched:
                        datadic[int(idmol)] = matched
                        total_confs += len(matched)

        logger.info("QM7X loaded %d molecules (%d conformations)", len(datadic), total_confs)
        return datadic


class QM7(CDataset):
    """QM7 .mat dataset loader."""

    properties = ("coulomb", "xyz", "atoms", "ae", "distance")

    def load_data(self, in_file: str | Path = "./data/qm7/qm7.mat") -> list[dict[str, np.ndarray]]:
        ds = loadmat(str(in_file))
        n_mols, max_atoms = ds["Z"].shape
        records = []
        for i in range(n_mols):
            atoms = ds["Z"][i]
            n_real = int(np.count_nonzero(atoms))
            xyz = ds["R"][i]
            dist = squareform(pdist(xyz[:n_real])).astype(np.float32) if n_real > 0 else np.zeros((0, 0), dtype=np.float32)
            pad = max_atoms - dist.shape[0]
            dist = np.pad(dist, ((0, pad), (0, pad)))
            records.append(
                {
                    "coulomb": ds["X"][i].astype(np.float32),
                    "xyz": xyz.astype(np.float32),
                    "atoms": atoms.astype(np.float32),
                    "ae": ds["T"][:, i].astype(np.float32),
                    "distance": dist,
                }
            )
        return records


class QM7b(CDataset):
    """QM7b .mat multitask dataset loader."""

    TARGET_NAMES = (
        "E", "alpha_p", "alpha_s", "HOMO_g", "HOMO_p", "HOMO_z",
        "LUMO_g", "LUMO_p", "LUMO_z", "IP", "EA", "E1", "Emax", "Imax",
    )
    properties = TARGET_NAMES + ("coulomb",)

    def load_data(self, in_file: str | Path = "./data/qm7b/qm7b.mat") -> list[dict[str, np.ndarray]]:
        ds = loadmat(str(in_file))
        n_mols = ds["X"].shape[0]
        records = []
        for i in range(n_mols):
            rec = {"coulomb": ds["X"][i].astype(np.float32)}
            for j, name in enumerate(self.TARGET_NAMES):
                rec[name] = np.array([ds["T"][i, j]], dtype=np.float32)
            records.append(rec)
        return records


class PGDataset(CDataset):
    """Thin wrapper around torch_geometric.datasets."""

    def load_data(self, dataset: str, pg_param: dict[str, Any] | None = None) -> Any:
        logger.info("Creating PyG dataset: %s", dataset)
        return getattr(pgds, dataset)(**(pg_param or {}))