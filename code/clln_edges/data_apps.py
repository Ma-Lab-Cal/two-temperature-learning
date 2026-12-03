"""Datasets of the applications (task clln-e2-foundations, 2026-10-10): the UCI gas sensor array drift set, MIT-BIH arrhythmia beats and
the Wave_clus spike set, each with a fixed held-out test set, torch-free (numpy and scipy.io only).

The raw files are NEVER in the repository. They live under `clln_edges.paths.datasets_root()` ($CLLN_EDGES_DATASETS, else
~/clln-edges-artifacts/datasets), one folder per dataset: `<name>/raw/` holds the archives exactly as downloaded with their
sha256 in `checksums.txt`, `<name>/cache/` the compact arrays this module builds from them on first use (git-ignored, rebuilt by
`experiments/e2_foundations.py prepare`). Every loader raises FileNotFoundError naming the download command when its raw files are absent.
The inputs of every task are the sensor's own voltages, one source per feature and nothing else (the input rule of 2026-09-28):
the loaders return features in [0, 1] that a network feeds as x V_in; no difference, no per-feature standardization unless a variant says so
in its name.

UCI gas sensor array drift (`load_gas_drift`; Vergara et al., Sensors and Actuators B 2012; UCI id 224, CC BY 4.0).
  Download: https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip (9989262 bytes), saved as
  gas_drift/raw/uci224_gas_sensor_array_drift.zip, sha256 91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4 (recomputed at
  prepare time into results/e2_foundations/datasets_manifest.json; the companion set UCI id 270, the same measurements with the
  concentration in the label, is kept beside it, sha256 98fe3a30981a222dd4518fbcc3dddd45d5c0ce9b03ef6dc6fe5cf7a04cfbff5e, unused).
  Content: Dataset/batch1.dat to batch10.dat, 13910 measurements in libsvm format: the gas label 1 to 6 (ethanol, ethylene, ammonia,
  acetaldehyde, acetone, toluene) then 128 features, 8 per sensor for 16 metal-oxide sensors; feature 1 of each sensor is the steady-state
  resistance change DR (the voltage a divider reads), features 2 to 8 are transient descriptors. The loader keeps the 16 DR values only
  (columns 1, 9, 17, ..., 121). Batch sizes 445, 1244, 1586, 161, 197, 2300, 3613, 294, 470, 3600; class counts per batch in
  `GAS_BATCH_CLASS_COUNTS` (batches 3 to 5 have no toluene).
  Preprocessing (scale "global", the survey's section 5.3): f = log10(|DR| + 1) (the responses span four decades; the compression is the
  front end's and is stated), scaled once by the TRAINING rows' 1st and 99th percentiles of f over all 16 sensors to [0, 1], clipped: one gain
  for the whole array. Variant "sensor": the same per sensor (a per-sensor gain and offset, as a trimmed divider would give).
  Splits (`GAS_SPLITS`): "batch1" (within batch 1, a random 70 / 30 split by numpy default_rng(0): 311 train, 134 test, the fixed-task case);
  "train12_test<k>" for k 3 to 10 (train on batches 1 and 2, 1689 rows, test on batch k, Vergara's drift protocol); "train1to6_test<k>" for
  k 7 to 10 (train on batches 1 to 6, 5933 rows). The split of the report's companion survey (B, 80 / 20 within every batch with per-sensor
  standardization) is "batch<k>_80" with scale "sensor".

MIT-BIH arrhythmia beats (`load_mitbih`; Moody and Mark 2001, PhysioNet mitdb 1.0.0, ODC-By 1.0).
  Download: https://physionet.org/files/mitdb/1.0.0/<rec>.{atr,dat,hea} for the 48 records of RECORDS plus SHA256SUMS.txt, into
  mitdb/raw/ (90 MB); every record file is verified against SHA256SUMS.txt (sha256 b61158a96d5f2ca80edfb354a9a66a6324836c390a84e1966dcee2b907d6be43,
  the verified list copied to mitdb/raw/checksums.txt); the manifest lists every file.
  Readers: `read_hea` (the record header), `read_dat212` (format 212: two 12-bit samples in three bytes, interleaved channels; physical
  value (adc - baseline) / gain), `read_atr` (the MIT annotation format: 2-byte words, code in the high 6 bits, time increment in the low 10,
  SKIP 59 carries a 32-bit increment, NUM 60, SUB 61 and CHN 62 are modifiers, AUX 63 carries a byte string); the symbols are the WFDB
  annotation codes (`ATR_CODES`). Verified against wfdb 4.3.1 on all 48 records (results/e2_foundations/mitdb_reader_check.json).
  Preprocessing: lead MLII; the paced records 102, 104, 107, 217 excluded (44 records); AAMI EC57 classes N (N, L, R, e, j), S (A, a, J, S),
  V (V, E), F (F); Q (/, f, Q) dropped, non-beat annotations ignored. Window: 0.25 s before to 0.45 s after the annotated R peak at 360 Hz,
  decimated 4x (every 4th sample of the 252) to 63 samples at 90 Hz; beats whose window leaves the record are dropped. Gain "record": the
  record's median subtracted and the 5th to 95th percentile range of the whole record divided out (one automatic gain per record), then
  x = clip(0.5 + 0.5 w, 0, 1); gain "beat": each beat min-max scaled to [0, 1] (a labelled per-beat variant, not the compliant input).
  Splits: "inter" = de Chazal 2004, DS1 (22 records) train and DS2 (22 records) test (`MITBIH_DS1`, `MITBIH_DS2`); "intra" = the
  EKGNet-style balanced test set: the beats of all 44 records pooled in DS1 then DS2 order, per class the first min(800, n_c // 5) beats of a
  default_rng(0) shuffle held out (800 N, 556 S, 800 V, 160 F), the rest train.

Wave_clus simulated spikes (`load_waveclus`; Quiroga, Nadasdy and Ben-Shaul 2004; University of Leicester figshare 11897595, CC BY 4.0).
  Download: https://ndownloader.figshare.com/files/21819066 (Simulator.zip, 257950406 bytes, md5 52aafe7f04ec4d65ca383536970310cc as the
  figshare record states; sha256 de64fbf16d03eb4c0d3d1238dab16f91fe0c9dfb616a2fb4751617031bfe39d8), saved as waveclus/raw/Simulator.zip. Files: C_<Easy1|Easy2|Difficult1|Difficult2>_noise<005|01|02>.mat (the 12
  benchmark files) plus C_Drift_Easy2_noise015.mat (`WAVECLUS_FILES`); each 24 kHz, 60 s, `data` the trace, `spike_times` the ground-truth
  window starts, `spike_class` cell 1 the unit (1 to 3), cell 2 the overlap flag.
  Preprocessing: the spike peak is the largest |x| in samples 10 to 40 after the recorded time (the simulator's times mark the window
  start); window 0.6 ms before to 1.4 ms after the peak (14 and 33 samples), every 2nd sample, 24 values; one amplitude scale per file
  (the window matrix's 1st and 99th percentiles to [0, 1], clipped); the first 70 percent of the file's spikes (time order) train, the last
  30 percent test; the overlap flag is returned beside the labels (overlapping spikes cap every single-window classifier).
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from clln_edges.paths import dataset_dir, datasets_root

# ---------------------------------------------------------------------------------------------------------------
# shared


def sha256_of(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def raw_manifest(names=("gas_drift", "mitdb", "waveclus")) -> dict:
    """sha256 and size of every file under <dataset>/raw for the named datasets (the provenance record)."""
    out = {}
    for name in names:
        raw = dataset_dir(name) / "raw"
        files = sorted(p for p in raw.glob("*") if p.is_file() and p.name not in ("checksums.txt", "download_log.txt")) if raw.exists() else []
        out[name] = {p.name: dict(bytes=p.stat().st_size, sha256=sha256_of(p)) for p in files}
    return out


def _missing(name: str, what: str, how: str) -> FileNotFoundError:
    return FileNotFoundError(f"{what} not found under {dataset_dir(name)} (datasets root {datasets_root()}); {how}")


def _cache_dir(name: str) -> Path:
    d = dataset_dir(name) / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------------------------------------------------------
# UCI gas sensor array drift

GAS_ZIP = "uci224_gas_sensor_array_drift.zip"
GAS_URL = "https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip"
GAS_CLASSES = ["ethanol", "ethylene", "ammonia", "acetaldehyde", "acetone", "toluene"]
GAS_N_SENSORS = 16
GAS_BATCH_SIZES = [445, 1244, 1586, 161, 197, 2300, 3613, 294, 470, 3600]
GAS_BATCH_CLASS_COUNTS = {1: [90, 98, 83, 30, 70, 74], 2: [164, 334, 100, 109, 532, 5], 3: [365, 490, 216, 240, 275, 0], 4: [64, 43, 12, 30, 12, 0],
                          5: [28, 40, 20, 46, 63, 0], 6: [514, 574, 110, 29, 606, 467], 7: [649, 662, 360, 744, 630, 568],
                          8: [30, 30, 40, 33, 143, 18], 9: [61, 55, 100, 75, 78, 101], 10: [600, 600, 600, 600, 600, 600]}   # measured, tests check
GAS_SPLITS = ["batch1"] + [f"train12_test{k}" for k in range(3, 11)] + [f"train1to6_test{k}" for k in range(7, 11)] + [f"batch{k}_80" for k in range(1, 11)]
GAS_SCALES = ("global", "sensor")


def _parse_libsvm(text: str, n_feat: int = 128):
    X, y = [], []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        y.append(int(parts[0].split(";")[0]) - 1)
        row = np.zeros(n_feat)
        for tok in parts[1:]:
            i, v = tok.split(":")
            row[int(i) - 1] = float(v)
        X.append(row)
    return np.asarray(X), np.asarray(y, dtype=np.int64)


def gas_batches(rebuild: bool = False) -> Dict[int, tuple]:
    """{k: (X (n_k, 16) the steady-state DR per sensor, y (n_k,) gas 0 to 5)} for the 10 batches, parsed once from the zip into cache/gas.npz."""
    cache = _cache_dir("gas_drift") / "gas_batches.npz"
    if cache.exists() and not rebuild:
        z = np.load(cache)
        return {k: (z[f"X{k}"], z[f"y{k}"]) for k in range(1, 11)}
    zp = dataset_dir("gas_drift") / "raw" / GAS_ZIP
    if not zp.exists():
        raise _missing("gas_drift", GAS_ZIP, f"curl -L -o {zp} '{GAS_URL}'")
    out = {}
    with zipfile.ZipFile(zp) as zf:
        for k in range(1, 11):
            X, y = _parse_libsvm(zf.read(f"Dataset/batch{k}.dat").decode())
            out[k] = (X[:, 0::8].astype(np.float64), y)
    np.savez(cache, **{f"X{k}": v[0] for k, v in out.items()}, **{f"y{k}": v[1] for k, v in out.items()})
    return out


def gas_scale(Xtr: np.ndarray, Xte: np.ndarray, scale: str = "global"):
    """log10(|DR| + 1) scaled by the training rows' 1st and 99th percentiles (over every sensor for "global", per sensor for "sensor") to [0, 1]."""
    assert scale in GAS_SCALES, scale
    f = lambda X: np.log10(np.abs(X) + 1.0)
    ftr = f(Xtr)
    if scale == "global":
        lo, hi = np.percentile(ftr, [1, 99])
    else:
        lo, hi = np.percentile(ftr, [1, 99], axis=0)
    g = lambda X: np.clip((f(X) - lo) / np.maximum(hi - lo, 1e-9), 0.0, 1.0).astype(np.float32)
    return g(Xtr), g(Xte), dict(lo=np.asarray(lo).tolist(), hi=np.asarray(hi).tolist())


def load_gas_drift(split: str = "batch1", scale: str = "global", seed: int = 0) -> dict:
    """dict(xtr, ytr, xte, yte, classes, split, scale, gain, note, idx_tr, idx_te): the split's rows scaled by `gas_scale` on the training rows.
    seed: the rng of the within-batch draws ("batch1" and "batch<k>_80"; 0 is the declared split)."""
    assert split in GAS_SPLITS, f"{split} not in {GAS_SPLITS}"
    B = gas_batches()
    if split == "batch1" or split.endswith("_80"):
        k = 1 if split == "batch1" else int(split[5:-3])
        frac = 0.7 if split == "batch1" else 0.8
        X, y = B[k]
        perm = np.random.default_rng(seed).permutation(len(y))
        ntr = int(frac * len(y))
        itr, ite = perm[:ntr], perm[ntr:]
        Xtr, ytr, Xte, yte = X[itr], y[itr], X[ite], y[ite]
        idx_tr, idx_te = itr, ite
        note = f"batch {k}, random {int(100 * frac)} / {int(100 - 100 * frac)} split by numpy default_rng({seed})"
    else:
        head, tail = split.split("_test")
        train_b = [1, 2] if head == "train12" else list(range(1, 7))
        kte = int(tail)
        Xtr = np.concatenate([B[b][0] for b in train_b]); ytr = np.concatenate([B[b][1] for b in train_b])
        Xte, yte = B[kte]
        idx_tr = np.arange(len(ytr)); idx_te = np.arange(len(yte))
        note = f"train on batches {train_b} in batch order, test on batch {kte} (the drift protocol)"
    xtr, xte, gain = gas_scale(Xtr, Xte, scale)
    return dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte, classes=list(GAS_CLASSES), split=split, scale=scale, gain=gain, note=note, idx_tr=idx_tr, idx_te=idx_te)


# ---------------------------------------------------------------------------------------------------------------
# MIT-BIH arrhythmia database

MITDB_URL = "https://physionet.org/files/mitdb/1.0.0"
MITDB_FS = 360
MITBIH_RECORDS = ["100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "111", "112", "113", "114", "115", "116", "117", "118", "119",
                  "121", "122", "123", "124", "200", "201", "202", "203", "205", "207", "208", "209", "210", "212", "213", "214", "215", "217", "219",
                  "220", "221", "222", "223", "228", "230", "231", "232", "233", "234"]
MITBIH_PACED = ["102", "104", "107", "217"]
MITBIH_DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119", "122", "124", "201", "203", "205", "207", "208", "209", "215", "220", "223", "230"]
MITBIH_DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202", "210", "212", "213", "214", "219", "221", "222", "228", "231", "232", "233", "234"]
MITBIH_AAMI = {"N": "N", "L": "N", "R": "N", "e": "N", "j": "N", "A": "S", "a": "S", "J": "S", "S": "S", "V": "V", "E": "V", "F": "F", "/": "Q", "f": "Q", "Q": "Q"}
MITBIH_CLASSES = ["N", "S", "V", "F"]
MITBIH_WINDOW = dict(pre_s=0.25, post_s=0.45, dec=4)          # 90 + 162 samples at 360 Hz, every 4th: 63 inputs at 90 Hz
MITBIH_GAINS = ("record", "beat")
MITBIH_SPLITS = ("inter", "intra")
MITBIH_INTRA_TEST_CAP = 800
# WFDB annotation codes (wfdb/io/annotation.py ann_label_table): code -> symbol
ATR_CODES = {1: "N", 2: "L", 3: "R", 4: "a", 5: "V", 6: "F", 7: "J", 8: "A", 9: "S", 10: "E", 11: "j", 12: "/", 13: "Q", 14: "~", 16: "|", 18: "s",
             19: "T", 20: "*", 21: "D", 22: '"', 23: "=", 24: "p", 25: "B", 26: "^", 27: "t", 28: "+", 29: "u", 30: "?", 31: "!", 32: "[", 33: "]",
             34: "e", 35: "n", 36: "@", 37: "x", 38: "f", 39: "(", 40: ")", 41: "r"}


def read_hea(path: Path) -> dict:
    """The WFDB header: fs, n_samples and per signal (file, format, gain, baseline, adc_zero, init_value, checksum, name)."""
    lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    rec = lines[0].split()
    n_sig, fs, n_samp = int(rec[1]), float(rec[2]) if len(rec) > 2 else 250.0, int(rec[3]) if len(rec) > 3 else 0
    sigs = []
    for ln in lines[1:1 + n_sig]:
        f = ln.split()
        fmt = f[1].split("x")[0].split(":")[0].split("+")[0]
        gstr = f[2]
        units = None
        if "/" in gstr:
            gstr, units = gstr.split("/", 1)
        baseline = None
        if "(" in gstr:
            gstr, b = gstr[:-1].split("(")
            baseline = int(b)
        gain = float(gstr) if float(gstr) != 0 else 200.0
        adc_res = int(f[3]) if len(f) > 3 else 12
        adc_zero = int(f[4]) if len(f) > 4 else 0
        init_value = int(f[5]) if len(f) > 5 else adc_zero
        checksum = int(f[6]) if len(f) > 6 else None
        block = int(f[7]) if len(f) > 7 else 0
        name = " ".join(f[8:]) if len(f) > 8 else f"sig{len(sigs)}"
        sigs.append(dict(file=f[0], fmt=fmt, gain=gain, baseline=adc_zero if baseline is None else baseline, adc_res=adc_res, adc_zero=adc_zero,
                         init_value=init_value, checksum=checksum, block=block, name=name, units=units))
    return dict(record=rec[0], n_sig=n_sig, fs=fs, n_samples=n_samp, signals=sigs)


def read_dat212(path: Path, n_sig: int, n_samples: Optional[int] = None) -> np.ndarray:
    """(n_samples, n_sig) raw ADC integers of a format-212 file: each 3 bytes hold two 12-bit two's-complement samples, byte 1's low nibble the
    high bits of the first sample and its high nibble those of the second; channels interleave sample by sample."""
    b = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    n = (b.size // 3) * 3
    b0, b1, b2 = b[0:n:3].astype(np.int32), b[1:n:3].astype(np.int32), b[2:n:3].astype(np.int32)
    s0 = b0 | ((b1 & 0x0F) << 8); s1 = b2 | ((b1 >> 4) << 8)
    s = np.empty(2 * b0.size, dtype=np.int32); s[0::2] = s0; s[1::2] = s1
    s[s > 2047] -= 4096
    frames = s.size // n_sig
    s = s[:frames * n_sig].reshape(frames, n_sig)
    return s if n_samples is None else s[:n_samples]


def read_atr(path: Path):
    """(sample (n,), symbol (n,) of str) of a MIT-format annotation file; modifiers (NUM, SUB, CHN) and AUX strings are skipped."""
    b = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    w = (b[0:(b.size // 2) * 2:2].astype(np.int64) | (b[1:(b.size // 2) * 2:2].astype(np.int64) << 8))
    samples, symbols = [], []
    t, i = 0, 0
    while i < w.size:
        code, inc = int(w[i] >> 10), int(w[i] & 0x3FF)
        i += 1
        if code == 0 and inc == 0:
            break
        if code == 59:                                   # SKIP: a 32-bit increment (high word first) applies to the next annotation
            t += int(w[i] << 16) + int(w[i + 1]); i += 2
            continue
        if code == 63:                                   # AUX: inc bytes of text, padded to a whole word
            i += (inc + 1) // 2
            continue
        if code in (60, 61, 62):                         # NUM, SUB, CHN modifiers
            continue
        t += inc
        samples.append(t); symbols.append(ATR_CODES.get(code, "?"))
    return np.asarray(samples, dtype=np.int64), np.asarray(symbols)


def mitbih_record(rec: str):
    """(signal (n,) in physical units of lead MLII, annotation samples, symbols, lead name)."""
    raw = dataset_dir("mitdb") / "raw"
    hea = raw / f"{rec}.hea"
    if not hea.exists():
        raise _missing("mitdb", f"{rec}.hea", f"for r in $(curl -s {MITDB_URL}/RECORDS); do for e in atr dat hea; do curl -s -o {raw}/$r.$e {MITDB_URL}/$r.$e; done; done")
    H = read_hea(hea)
    names = [s["name"] for s in H["signals"]]
    ch = names.index("MLII") if "MLII" in names else 0
    adc = read_dat212(raw / H["signals"][ch]["file"], H["n_sig"], H["n_samples"] or None)
    sg = H["signals"][ch]
    x = (adc[:, ch].astype(np.float64) - sg["baseline"]) / sg["gain"]
    samp, sym = read_atr(raw / f"{rec}.atr")
    return x, samp, sym, names[ch]


def mitbih_beats(rec: str, pre_s: float = 0.25, post_s: float = 0.45, dec: int = 4, gain: str = "record"):
    """(X (n, W) float32 in [0, 1], y (n,) AAMI class index, lead) of one record's beats (Q and non-beat annotations dropped)."""
    assert gain in MITBIH_GAINS, gain
    x, samp, sym, lead = mitbih_record(rec)
    lo, hi = np.percentile(x, [5, 95]); med = np.median(x)
    xs = (x - med) / max(hi - lo, 1e-6)
    npre, npost = int(round(pre_s * MITDB_FS)), int(round(post_s * MITDB_FS))
    X, y = [], []
    for s, c in zip(samp, sym):
        k = MITBIH_AAMI.get(str(c))
        if k is None or k == "Q" or s - npre < 0 or s + npost > len(xs):
            continue
        w = xs[s - npre:s + npost:dec]
        w = (w - w.min()) / max(w.max() - w.min(), 1e-6) if gain == "beat" else np.clip(0.5 + 0.5 * w, 0.0, 1.0)
        X.append(w); y.append(MITBIH_CLASSES.index(k))
    return np.asarray(X, dtype=np.float32).reshape(len(y), -1), np.asarray(y, dtype=np.int64), lead


def mitbih_all_beats(gain: str = "record", rebuild: bool = False) -> dict:
    """{rec: (X, y, lead)} for the 44 non-paced records at the declared window, cached in mitdb/cache/beats_<gain>.npz."""
    cache = _cache_dir("mitdb") / f"beats_{gain}.npz"
    recs = [r for r in MITBIH_RECORDS if r not in MITBIH_PACED]
    if cache.exists() and not rebuild:
        z = np.load(cache)
        return {r: (z[f"X{r}"], z[f"y{r}"], str(z[f"lead{r}"])) for r in recs}
    out = {r: mitbih_beats(r, gain=gain, **{k: v for k, v in MITBIH_WINDOW.items()}) for r in recs}
    np.savez(cache, **{f"X{r}": v[0] for r, v in out.items()}, **{f"y{r}": v[1] for r, v in out.items()}, **{f"lead{r}": v[2] for r, v in out.items()})
    return out


def load_mitbih(split: str = "intra", gain: str = "record", seed: int = 0) -> dict:
    """dict(xtr, ytr, xte, yte, classes, split, gain, note, counts): the declared beat windows (63 inputs) under the inter-patient DS1 / DS2 split
    or the intra-patient balanced test split (seed 0 is the declared draw; the pooled order is DS1 then DS2)."""
    assert split in MITBIH_SPLITS and gain in MITBIH_GAINS
    beats = mitbih_all_beats(gain)
    cat = lambda recs, j: np.concatenate([beats[r][j] for r in recs])
    X1, y1, X2, y2 = cat(MITBIH_DS1, 0), cat(MITBIH_DS1, 1), cat(MITBIH_DS2, 0), cat(MITBIH_DS2, 1)
    if split == "inter":
        xtr, ytr, xte, yte = X1, y1, X2, y2
        note = "inter-patient: DS1 (22 records) train, DS2 (22 records) test (de Chazal 2004)"
    else:
        Xa = np.concatenate([X1, X2]); ya = np.concatenate([y1, y2])
        rng = np.random.default_rng(seed)
        te = []
        for c in range(len(MITBIH_CLASSES)):
            idx = np.flatnonzero(ya == c); rng.shuffle(idx)
            te.append(idx[:min(MITBIH_INTRA_TEST_CAP, len(idx) // 5)])
        mask = np.zeros(len(ya), dtype=bool); mask[np.concatenate(te)] = True
        xtr, ytr, xte, yte = Xa[~mask], ya[~mask], Xa[mask], ya[mask]
        note = f"intra-patient: per class min({MITBIH_INTRA_TEST_CAP}, n_c // 5) beats of all 44 records held out by numpy default_rng({seed}), the rest train"
    K = len(MITBIH_CLASSES)
    return dict(xtr=xtr, ytr=ytr, xte=xte, yte=yte, classes=list(MITBIH_CLASSES), split=split, gain=gain, note=note,
                counts=dict(train=np.bincount(ytr, minlength=K).tolist(), test=np.bincount(yte, minlength=K).tolist()),
                records=dict(DS1=MITBIH_DS1, DS2=MITBIH_DS2, paced_excluded=MITBIH_PACED), window=dict(MITBIH_WINDOW, fs=MITDB_FS))


# ---------------------------------------------------------------------------------------------------------------
# Wave_clus simulated spikes

WAVECLUS_ZIP = "Simulator.zip"
WAVECLUS_URL = "https://ndownloader.figshare.com/files/21819066"
WAVECLUS_FS = 24000
WAVECLUS_BENCH = [f"C_{fam}_noise{nz}" for fam in ("Easy1", "Easy2", "Difficult1", "Difficult2") for nz in ("005", "01", "02")]
WAVECLUS_DRIFT = "C_Drift_Easy2_noise015"
WAVECLUS_FILES = WAVECLUS_BENCH + [WAVECLUS_DRIFT]
WAVECLUS_WINDOW = dict(pre_ms=0.6, post_ms=1.4, dec=2)        # 14 and 33 samples at 24 kHz, every 2nd: 24 inputs
WAVECLUS_TRAIN_FRAC = 0.7
WAVECLUS_CLASSES = ["unit1", "unit2", "unit3"]


def waveclus_windows(name: str, pre_ms: float = 0.6, post_ms: float = 1.4, dec: int = 2):
    """(X (n, W) float32 in [0, 1], y (n,) unit 0 to 2, overlap (n,) 0 or 1) of one file, in time order, scaled once per file."""
    import scipy.io as sio
    zp = dataset_dir("waveclus") / "raw" / WAVECLUS_ZIP
    if not zp.exists():
        raise _missing("waveclus", WAVECLUS_ZIP, f"curl -L -o {zp} {WAVECLUS_URL}")
    with zipfile.ZipFile(zp) as zf:
        d = sio.loadmat(io.BytesIO(zf.read(f"Simulator/{name}.mat")))
    x = d["data"][0].astype(np.float64)
    st = d["spike_times"][0][0][0].astype(np.int64)
    cls = d["spike_class"][0][0][0].astype(np.int64) - 1
    ovl = d["spike_class"][0][1][0].astype(np.int64)
    npre, npost = int(pre_ms * WAVECLUS_FS / 1000), int(post_ms * WAVECLUS_FS / 1000)
    X, y, o = [], [], []
    for s, c, v in zip(st, cls, ovl):
        if s + 64 > len(x):
            continue
        pk = s + int(np.argmax(np.abs(x[s + 10:s + 40]))) + 10
        if pk - npre < 0 or pk + npost > len(x):
            continue
        X.append(x[pk - npre:pk + npost:dec]); y.append(c); o.append(v)
    X = np.asarray(X, dtype=np.float32)
    lo, hi = np.percentile(X, [1, 99])
    X = np.clip((X - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
    return X, np.asarray(y, dtype=np.int64), np.asarray(o, dtype=np.int64)


def waveclus_all(rebuild: bool = False) -> dict:
    """{name: (X, y, overlap)} for `WAVECLUS_FILES` at the declared window, cached in waveclus/cache/windows.npz."""
    cache = _cache_dir("waveclus") / "windows.npz"
    if cache.exists() and not rebuild:
        z = np.load(cache)
        return {n: (z[f"X_{n}"], z[f"y_{n}"], z[f"o_{n}"]) for n in WAVECLUS_FILES}
    out = {n: waveclus_windows(n, **WAVECLUS_WINDOW) for n in WAVECLUS_FILES}
    np.savez(cache, **{f"X_{n}": v[0] for n, v in out.items()}, **{f"y_{n}": v[1] for n, v in out.items()}, **{f"o_{n}": v[2] for n, v in out.items()})
    return out


def load_waveclus(name: str = "C_Easy1_noise005") -> dict:
    """dict(xtr, ytr, xte, yte, otr, ote, classes, file, note): the file's spikes in time order, the first 70 percent train, the rest test."""
    assert name in WAVECLUS_FILES, f"{name} not in {WAVECLUS_FILES}"
    X, y, o = waveclus_all()[name]
    ntr = int(WAVECLUS_TRAIN_FRAC * len(y))
    return dict(xtr=X[:ntr], ytr=y[:ntr], xte=X[ntr:], yte=y[ntr:], otr=o[:ntr], ote=o[ntr:], classes=list(WAVECLUS_CLASSES), file=name,
                note=f"time-ordered {int(100 * WAVECLUS_TRAIN_FRAC)} / {int(100 - 100 * WAVECLUS_TRAIN_FRAC)} split, {len(y)} spikes, {int(o.sum())} overlapping",
                window=dict(WAVECLUS_WINDOW, fs=WAVECLUS_FS))
