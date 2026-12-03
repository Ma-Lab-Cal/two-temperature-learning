"""Datasets with fixed splits.

MNIST: ~/.keras/datasets/mnist.npz (x_train 60000x28x28, x_test 10000x28x28). MNIST14 is the
2x2 average pool, MNIST7 the 4x4 average pool, pixels scaled to [0, 1]; `load_mnist(pool=1)` is the unpooled 28x28 image (784 features;
the 28x28 headline of task clln-e7-28x28, `experiments/fast_tier.TASKS["mnist28"]`), the same draws, split and test. The test set is the
full fixed 10k set in file order (never the historical index bug of
squaring_layer_big.py::load_mnist14). The programme's declared training subset (author, 2026-09-22: "We can do a
subsample of mnist to speed up all training. Maybe 10% of MNIST?") is `train_subset_indices`: 6000 of the 60000
training images drawn once by numpy default_rng(6000), a plain random draw, not stratified; `load_mnist_subset`
applies it on top of `load_mnist`. Since 2026-09-23 (the author: "We can make the subsample even smaller. Let's optimize on
speed everywhere to make sure we can iterate on ideas quickly") the programme has two tiers, `TIERS`: "fast" (2000 images,
numpy default_rng(2000), the discovery tier of RESEARCH_PLAN.md section 2b; the tier rule moved it from 1000 to 2000 images on
2026-09-23 because the 7x7 MLP-minus-linear gap at 1000 images was 4.8 points, under the 5-point floor) and "confirm" (the
6000-image subset above);
`tier_subset_indices(tier)` and `load_mnist_tier(tier, pool)` select them, both plain random draws without replacement from
the training images, sorted, never stratified; the fixed 10k test is the same for every tier. The loaders themselves are
unchanged. Validation split (task clln-validation-split, 2026-10-11, RESEARCH_PLAN.md section 2a): a fixed, class-balanced VALIDATION set of
6000 training images (600 per class), drawn once by numpy default_rng(VALIDATION_SEED) from the training images OUTSIDE the historical fast and
confirm draws (so every landed row trained on those tiers never saw a validation image) and listed by index in the tracked file
`clln_edges/splits/mnist_validation_6000.csv` (`validation_indices`; `draw_validation_indices` regenerates it, tests/test_validation_split.py
checks the file against the draw); the remaining 54000 images are the TRAINING POOL (`train_pool_indices`): the fast and confirm draws lie inside
it by construction and the tier "pool" is the whole pool in file order (54000 images, tag f54k in run ids), the full-data tier every new campaign
trains on. The tier "full" (all 60000, tag f60k) is kept as the label of the pre-split rows (data lever, E4 to E6) so their drivers still read their
evidence; it is not in `TRAINABLE_TIERS` and `experiments/fast_tier.py` refuses to build a training group on it. Every MNIST loader returns the legacy positional tuple plus the split as attributes (`MnistData`: `.x_val`, `.y_val`, `.val_indices`,
`.train_pool`), and `load_mnist_split(tier, pool)` returns the three sets by name. Protocol: selection (screens, rate brackets, early stopping,
the choice of a recipe) reads the validation set only; the fixed 10k test is read for the final reported row of a finished campaign and nowhere
else (`experiments/fast_tier.py --report-test`). scikit digits 8x8: sklearn load_digits, pixels/16,
stratified 80:20 split with random_state = seed (the paper's split at seed 0). XOR: the PNAS
dataset of paper_release/validation_tasks/xor/xor_circuit.py (copied).
Fashion-MNIST (task clln-second-dataset, 2026-10-14; the generalization test of the headline recipe): the Zalando idx files (Xiao, Rasul and
Vollgraf 2017, MIT licence; 60000 training and 10000 test images of 10 clothing classes, 28x28 grey levels, the same layout as MNIST) live OUTSIDE
the repository under `paths.dataset_dir("fashion_mnist")/raw` (the four `.gz` files exactly as downloaded from
https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/, their sha256 in `checksums.txt` and in that directory's
`manifest.json`; `FASHION_MD5` holds the md5 the Zalando README publishes, checked by `load_fashion_raw`). `load_images("fashion", pool)` is
`load_mnist` on those files (the same `_pool` area pooling to 14x14 and 7x7, the same scaling to [0, 1], the test set in file order), returning an
`MnistData` whose validation split is Fashion-MNIST's own: `clln_edges/splits/fashion_validation_6000.csv`, 600 per class, drawn by
`draw_validation_indices` with the SAME rule and seed as the MNIST split (numpy default_rng(54000) outside the fast and confirm index draws, which
are index draws and so are the same for both datasets); `IMAGE_DATASETS` is the registry, `validation_file`, `train_pool_indices(dataset=)`,
`load_images_tier` and `load_images_split` take the dataset name, and every MNIST function is unchanged.
The applications' datasets (task clln-e2-foundations, 2026-10-10) live in `clln_edges/data_apps.py` and are re-exported here: `load_gas_drift`
(the UCI gas sensor array drift set, 16 steady-state voltages, 6 gases, 10 batches), `load_mitbih` (MIT-BIH beat windows, 63 inputs, AAMI
N S V F) and `load_waveclus` (Wave_clus spike windows, 24 inputs, 3 units); their raw files are cached under `paths.datasets_root()`, never
in the repository, with the preprocessing, provenance and sha256 in that module's header.
"""
from __future__ import annotations

import gzip
import hashlib
import os
from collections import namedtuple
from pathlib import Path
from typing import Tuple

import numpy as np

from clln_edges.paths import dataset_dir

MNIST_PATH = Path(os.path.expanduser("~/.keras/datasets/mnist.npz"))
MNIST_N_TRAIN = 60000
TRAIN_SUBSET_SIZE = 6000     # the declared training subset (RESEARCH_PLAN.md section 2a, 2026-09-22)
TRAIN_SUBSET_SEED = 6000     # numpy default_rng seed of the one draw
FAST_SUBSET_SIZE = 2000      # the fast (discovery) tier (RESEARCH_PLAN.md section 2b, 2026-09-23): 2000 images, because the tier rule
FAST_SUBSET_SEED = 2000      # fired at 1000 (MLP minus linear 4.8 points on 7x7, docs/BENCHMARKS.md); the seed equals the size, as for 6000
# tier name -> (n_train, seed of the draw); every script names its data by the tier, and this table is the only place to change.
# "full" (task clln-data-lever, 2026-09-28): all 60000 training images in file order, no draw (the seed is None; `train_subset_indices`
# returns arange at n_train = n_total), the data lever of RESEARCH_PLAN.md E2: two passes over it cost what twenty passes over the
# confirm tier cost (120000 sample-wise updates) on the simulator and on ngspice alike.
# Validation split (task clln-validation-split, 2026-10-11): 6000 images, 600 per class, drawn once from the training images outside the historical
# fast and confirm draws by numpy default_rng(VALIDATION_SEED), listed in VALIDATION_FILE (the authoritative list; the draw is checked against it
# in tests/test_validation_split.py); the training pool is the other 54000 images, and the tier "full" is that pool in file order (it was the 60k).
VALIDATION_SIZE = 6000
VALIDATION_PER_CLASS = 600
VALIDATION_SEED = 54000      # the seed equals the training pool's size, as the tiers' seeds equal their sizes
VALIDATION_FILE = Path(__file__).resolve().parent / "splits" / "mnist_validation_6000.csv"
TRAIN_POOL_SIZE = MNIST_N_TRAIN - VALIDATION_SIZE     # 54000
# "pool" (task clln-validation-split): the 54000-image training pool in file order, the full-data tier a new campaign trains on; "full" stays the label
# of the pre-split 60k rows (reading only: not trainable, see TRAINABLE_TIERS)
TIERS = {"fast": (FAST_SUBSET_SIZE, FAST_SUBSET_SEED), "confirm": (TRAIN_SUBSET_SIZE, TRAIN_SUBSET_SEED), "full": (MNIST_N_TRAIN, None), "pool": (TRAIN_POOL_SIZE, None)}
TRAINABLE_TIERS = ("fast", "confirm", "pool")       # every tier a run may train on draws inside the 54000-image pool; "full" would train on validation images
# class counts (digits 0 to 9) of each tier's draw, recorded once (tests/test_data.py checks them against the draw)
MNIST_TRAIN_CLASS_COUNTS = [5923, 6742, 5958, 6131, 5842, 5421, 5918, 6265, 5851, 5949]
VALIDATION_CLASS_COUNTS = [VALIDATION_PER_CLASS] * 10
TIER_CLASS_COUNTS = {"fast": [208, 193, 200, 179, 184, 212, 215, 192, 210, 207],
                     "confirm": [592, 697, 601, 591, 559, 573, 610, 608, 574, 595],
                     "full": MNIST_TRAIN_CLASS_COUNTS,
                     "pool": [5323, 6142, 5358, 5531, 5242, 4821, 5318, 5665, 5251, 5349]}

# Fashion-MNIST (task clln-second-dataset): the raw Zalando idx files under the datasets root, the md5 the Zalando README publishes for each
# (https://github.com/zalandoresearch/fashion-mnist, "MD5 Checksum" table), the class names, and its own validation list drawn by the MNIST rule.
FASHION_NAME = "fashion_mnist"
FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FASHION_FILES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz", "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}
FASHION_MD5 = {"train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d", "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
               "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79", "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310"}
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
FASHION_VALIDATION_FILE = Path(__file__).resolve().parent / "splits" / "fashion_validation_6000.csv"
FASHION_TRAIN_CLASS_COUNTS = [6000] * 10          # the Zalando training set is balanced; the test set holds 1000 per class
# class counts of each tier's draw on Fashion-MNIST (the same index draws as MNIST's, different labels; tests/test_second_dataset.py checks them)
FASHION_TIER_CLASS_COUNTS = {"fast": [231, 197, 199, 179, 202, 215, 203, 191, 178, 205],
                             "confirm": [617, 582, 609, 574, 625, 599, 582, 608, 617, 587],
                             "pool": [5400] * 10}
IMAGE_DATASETS = {"mnist": dict(validation_file=VALIDATION_FILE, n_train=MNIST_N_TRAIN, classes=[str(c) for c in range(10)],
                                note="~/.keras/datasets/mnist.npz (the keras copy of LeCun's MNIST)"),
                  "fashion": dict(validation_file=FASHION_VALIDATION_FILE, n_train=MNIST_N_TRAIN, classes=FASHION_CLASSES,
                                  note=f"the Zalando idx files under {FASHION_NAME}/raw of the datasets root")}


def _pool(x: np.ndarray, k: int) -> np.ndarray:
    n, h, w = x.shape
    return x.reshape(n, h // k, k, w // k, k).mean(axis=(2, 4))


class MnistData(tuple):
    """The legacy positional tuple of a loader (unpack as before) carrying the validation split as attributes: `x_val`, `y_val` (the 6000 declared
    validation images at the loader's pool), `val_indices` (into the 60000 training images), `train_pool` (the 54000 training-pool indices)."""
    def __new__(cls, items, x_val, y_val, val_indices, train_pool):
        self = super().__new__(cls, items)
        self.x_val, self.y_val, self.val_indices, self.train_pool = x_val, y_val, val_indices, train_pool
        return self


MnistSplit = namedtuple("MnistSplit", "x_train y_train x_val y_val x_test y_test train_indices val_indices tier")


def validation_file(dataset: str = "mnist") -> Path:
    """The tracked validation list of an image dataset (`IMAGE_DATASETS`)."""
    return IMAGE_DATASETS[dataset]["validation_file"]


def _with_split(items, xtr_full, ytr_full, dataset: str = "mnist"):
    val = validation_indices(validation_file(dataset))
    return MnistData(items, xtr_full[val], ytr_full[val], val, train_pool_indices(len(xtr_full), dataset))


def read_idx_gz(path: Path) -> np.ndarray:
    """One idx file (gzip): the magic's third byte is the dtype (8 = uint8), its fourth the number of dimensions, then big-endian int32 sizes."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    assert raw[0] == 0 and raw[1] == 0 and raw[2] == 0x08, f"{path}: not an idx uint8 file"
    ndim = raw[3]
    dims = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    a = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    assert a.size == int(np.prod(dims)), f"{path}: {a.size} bytes for dims {dims}"
    return a.reshape(dims)


def fashion_raw_dir() -> Path:
    return dataset_dir(FASHION_NAME) / "raw"


def fashion_download_command() -> str:
    return "mkdir -p {d} && cd {d} && for f in {files}; do curl -sSL -o $f {url}$f; done && sha256sum *.gz > checksums.txt".format(
        d=fashion_raw_dir(), files=" ".join(FASHION_FILES.values()), url=FASHION_URL)


def load_fashion_raw(check_md5: bool = True) -> dict:
    """The four Zalando files as arrays: x_train (60000, 28, 28) uint8, y_train (60000,), x_test (10000, 28, 28), y_test (10000,), in file order;
    every file's md5 is checked against the README's (`FASHION_MD5`). Raises FileNotFoundError naming the download command when a file is absent."""
    raw = fashion_raw_dir()
    out = {}
    for key, fn in FASHION_FILES.items():
        p = raw / fn
        if not p.exists():
            raise FileNotFoundError(f"{p} not found; download Fashion-MNIST once with: {fashion_download_command()}")
        if check_md5:
            md5 = hashlib.md5(p.read_bytes()).hexdigest()
            assert md5 == FASHION_MD5[fn], f"{p}: md5 {md5} is not the Zalando README's {FASHION_MD5[fn]}"
        out[key] = read_idx_gz(p)
    assert out["x_train"].shape == (60000, 28, 28) and out["x_test"].shape == (10000, 28, 28) and out["y_train"].shape == (60000,) and out["y_test"].shape == (10000,)
    return out


def load_images(dataset: str = "mnist", pool: int = 2, path: Path | None = None, dtype=np.float32):
    """`load_mnist` for a named image dataset (`IMAGE_DATASETS`): (x_train (60000, D), y_train, x_test (10000, D), y_test) with D = (28/pool)^2,
    pixels / 255 area-pooled, an `MnistData` carrying the dataset's own validation split. "mnist" reads the keras npz (`path`), "fashion" the
    Zalando idx files (`load_fashion_raw`)."""
    if dataset == "mnist":
        z = np.load(MNIST_PATH if path is None else path)
        xtr8, ytr, xte8, yte = z["x_train"], z["y_train"], z["x_test"], z["y_test"]
    elif dataset == "fashion":
        z = load_fashion_raw()
        xtr8, ytr, xte8, yte = z["x_train"], z["y_train"], z["x_test"], z["y_test"]
    else:
        raise KeyError(f"unknown image dataset {dataset!r}; one of {list(IMAGE_DATASETS)}")
    xtr = _pool(xtr8.astype(np.float64) / 255.0, pool).reshape(len(xtr8), -1).astype(dtype)
    xte = _pool(xte8.astype(np.float64) / 255.0, pool).reshape(len(xte8), -1).astype(dtype)
    ytr = np.asarray(ytr).astype(np.int64)
    return _with_split((xtr, ytr, xte, np.asarray(yte).astype(np.int64)), xtr, ytr, dataset)


def load_mnist(pool: int = 2, path: Path = MNIST_PATH, dtype=np.float32):
    """Returns (x_train (60000, D), y_train, x_test (10000, D), y_test) with D = (28/pool)^2, an `MnistData` whose `.x_val`, `.y_val` are the
    validation images (inside x_train at `.val_indices`; training draws come from `.train_pool`)."""
    return load_images("mnist", pool, path, dtype)


def mnist_train_labels(path: Path = MNIST_PATH) -> np.ndarray:
    return np.load(path)["y_train"].astype(np.int64)


def fashion_train_labels() -> np.ndarray:
    return load_fashion_raw(check_md5=False)["y_train"].astype(np.int64)


def image_train_labels(dataset: str = "mnist") -> np.ndarray:
    return mnist_train_labels() if dataset == "mnist" else fashion_train_labels()


def historical_tier_indices() -> np.ndarray:
    """The union of the fast and confirm draws (sorted): the training images the validation draw excludes."""
    return np.union1d(train_subset_indices(MNIST_N_TRAIN, FAST_SUBSET_SIZE, FAST_SUBSET_SEED), train_subset_indices(MNIST_N_TRAIN, TRAIN_SUBSET_SIZE, TRAIN_SUBSET_SEED))


def draw_validation_indices(y_train: np.ndarray, exclude: np.ndarray | None = None, per_class: int = VALIDATION_PER_CLASS, seed: int = VALIDATION_SEED) -> np.ndarray:
    """The validation draw: `per_class` images of every class from the training images outside `exclude` (the historical tier draws by
    default), numpy default_rng(seed), classes in order, without replacement; sorted indices into the training images."""
    y = np.asarray(y_train)
    eligible = np.setdiff1d(np.arange(len(y)), historical_tier_indices() if exclude is None else np.asarray(exclude))
    rng = np.random.default_rng(seed)
    out = [rng.choice(eligible[y[eligible] == c], per_class, replace=False) for c in range(10)]
    return np.sort(np.concatenate(out))


_VAL_CACHE = {}


def validation_indices(path: Path = VALIDATION_FILE) -> np.ndarray:
    """The declared validation set: the sorted indices (into the 60000 training images) listed in the tracked file (columns index, label)."""
    key = str(path)
    if key not in _VAL_CACHE:
        rows = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64).reshape(-1, 2)
        idx = rows[:, 0]
        assert len(idx) == VALIDATION_SIZE and np.all(np.diff(idx) > 0), f"{path}: not {VALIDATION_SIZE} sorted distinct indices"
        _VAL_CACHE[key] = idx
    return _VAL_CACHE[key]


def write_validation_file(y_train: np.ndarray, path: Path = VALIDATION_FILE) -> np.ndarray:
    """Regenerates the tracked validation list from the draw (the task that declared it ran this once; a test compares file and draw)."""
    idx = draw_validation_indices(y_train)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["index,label"] + [f"{i},{int(y_train[i])}" for i in idx]
    path.write_text("\n".join(lines) + "\n")
    _VAL_CACHE.pop(str(path), None)
    return idx


def train_pool_indices(n_total: int = MNIST_N_TRAIN, dataset: str = "mnist") -> np.ndarray:
    """The training pool: every training image outside the validation set, sorted (54000 of 60000); every tier draws inside it."""
    return np.setdiff1d(np.arange(n_total), validation_indices(validation_file(dataset)))


def load_mnist_split(tier: str = "fast", pool: int = 4, **kw) -> MnistSplit:
    """The three sets of a tier by name: (x_train, y_train) the tier's draw, (x_val, y_val) the declared validation set, (x_test, y_test) the fixed
    10k test, plus the indices of the first two into the 60000 training images."""
    d = load_mnist_tier(tier, pool=pool, **kw)
    xs, ys, xte, yte, idx = d
    return MnistSplit(xs, ys, d.x_val, d.y_val, xte, yte, idx, d.val_indices, tier)


def train_subset_indices(n_total: int = MNIST_N_TRAIN, n_train: int = TRAIN_SUBSET_SIZE, seed: int = TRAIN_SUBSET_SEED) -> np.ndarray:
    """The programme's declared MNIST training subset: sorted indices into the 60000 training images (the same
    draw for 7x7 and 14x14, since both pool the same images), drawn once without replacement by
    numpy default_rng(seed). Plain random, not stratified. The fixed 10k test set is separate and untouched."""
    if n_train >= n_total:
        return np.arange(n_total)
    return np.sort(np.random.default_rng(seed).choice(n_total, n_train, replace=False))


def load_mnist_subset(pool: int = 2, n_train: int = TRAIN_SUBSET_SIZE, seed: int = TRAIN_SUBSET_SEED, dataset: str = "mnist", **kw):
    """`load_mnist(pool)` with the declared training subset selected: returns
    (x_train (n_train, D), y_train, x_test (10000, D), y_test, indices) where indices = train_subset_indices(...)."""
    d = load_images(dataset, pool=pool, **kw)
    xtr, ytr, xte, yte = d
    idx = train_pool_indices(len(xtr), dataset) if (seed is None and n_train < len(xtr)) else train_subset_indices(len(xtr), n_train, seed)
    return MnistData((xtr[idx], ytr[idx], xte, yte, idx), d.x_val, d.y_val, d.val_indices, d.train_pool)


def tier_subset_indices(tier: str = "fast", n_total: int = MNIST_N_TRAIN, dataset: str = "mnist") -> np.ndarray:
    """The declared training subset of a tier ("fast": 2000 images, "confirm": 6000, both the historical draws, which lie inside the training pool;
    "pool": the whole 54000-image training pool in file order; "full": all 60000 in file order, the pre-split label, reading only),
    `train_subset_indices` at the tier's size and seed."""
    n_train, seed = TIERS[tier]
    if seed is None and n_train < n_total:
        return train_pool_indices(n_total, dataset)
    return train_subset_indices(n_total, n_train, seed)


def load_mnist_tier(tier: str = "fast", pool: int = 4, **kw):
    """`load_mnist_subset` for a named tier: (x_train (n_tier, D), y_train, x_test (10000, D), y_test, indices) with the validation split as
    attributes (`MnistData`); pool 4 is 7x7. `load_mnist_split` returns the same sets by name."""
    n_train, seed = TIERS[tier]
    return load_mnist_subset(pool=pool, n_train=n_train, seed=seed, **kw)


def load_images_tier(dataset: str = "mnist", tier: str = "fast", pool: int = 4, **kw):
    """`load_mnist_tier` for a named image dataset (the tier's index draw is the same for every dataset of 60000 training images)."""
    return load_mnist_tier(tier, pool=pool, dataset=dataset, **kw)


def load_images_split(dataset: str = "mnist", tier: str = "fast", pool: int = 4, **kw) -> MnistSplit:
    """`load_mnist_split` for a named image dataset."""
    return load_mnist_split(tier, pool=pool, dataset=dataset, **kw)


def load_fashion(pool: int = 2, **kw):
    """Fashion-MNIST through `load_images` (pool 2 is 14x14, pool 4 is 7x7)."""
    return load_images("fashion", pool=pool, **kw)


def load_mnist14(**kw):
    return load_mnist(pool=2, **kw)


def load_mnist7(**kw):
    return load_mnist(pool=4, **kw)


def load_digits8(seed: int = 0, test_size: float = 0.2):
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split
    X, y = load_digits(return_X_y=True)
    X = (X / 16.0).astype(np.float64)
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def xor_dataset_pnas(vmax: float = 0.45, L0: float = -0.087) -> Tuple[np.ndarray, np.ndarray]:
    """(V1, V2) in {0, vmax}^2 with differential targets {0, L0}: 00 -> 0, 01 -> L0, 10 -> L0, 11 -> 0.
    Copied from paper_release/validation_tasks/xor/xor_circuit.py (read-only reference)."""
    X = np.array([[0.0, 0.0], [0.0, vmax], [vmax, 0.0], [vmax, vmax]], dtype=float)
    Y = np.array([0.0, L0, L0, 0.0], dtype=float).reshape(-1, 1)
    return X, Y


def xor_accuracy_nearest_target(preds: np.ndarray, targets: np.ndarray, L0: float) -> float:
    """Copied from xor_circuit.accuracy_nearest_target: a prediction is XOR-positive when it is
    closer to L0 than to 0."""
    p = np.asarray(preds, dtype=float).reshape(-1)
    t = np.asarray(targets, dtype=float).reshape(-1)
    pred_bits = np.where((p - L0) ** 2 < p ** 2, 1, 0)
    true_bits = np.where(np.abs(t - L0) <= 1e-6, 1, 0)
    return float(np.mean(pred_bits == true_bits))


from clln_edges.data_apps import load_gas_drift, load_mitbih, load_waveclus  # noqa: E402,F401  (the applications' loaders, task clln-e2-foundations)
