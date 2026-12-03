"""Load-once ngspice runner (torch-free). Load a circuit once, `alter` sources per solve,
`.op`, read the saved node voltages, `destroy all` between solves (keeps latency flat
and avoids the reload leak noted in docs/PRIOR_FINDINGS.md).
`_exec_chunked` is copied from paper_release/validation_tasks/xor/xor_circuit.py (read-only
reference): commands are joined with '; ' in chunks under ~900 characters.

Library selection (docs/NGSPICE_COST.md, tools/ngspice/README.md). The project reference is the
patched ngspice 42 with KLU at DEFAULT_LIBRARY (author decision 2026-09-21: "if patched 42 is
faster, use that"); it is loaded whenever it exists. CLLN_NGSPICE_LIBRARY overrides it with any
libngspice.so, in particular the stock conda ngspice 41 (STOCK_LIBRARY, or the word "stock") for
cross-checks. The path is handed to PySpice as NGSPICE_LIBRARY_PATH before the one NgSpiceShared
of this process is created, and one startup line on stderr states which library is loaded.
`library_info()` reports path, version, KLU and how it was selected.
"""
from __future__ import annotations

import os
import re
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

LIBRARY_ENV = "CLLN_NGSPICE_LIBRARY"
STOCK_LIBRARY = "libngspice.so"   # ngspice 41, no KLU (cross-check only)
DEFAULT_PREFIX = os.environ.get("CLLN_NGSPICE_PREFIX", "/usr/local")
DEFAULT_LIBRARY = DEFAULT_PREFIX + "/lib/libngspice.so"                     # patched ngspice 42 with KLU, the reference

_VLINE = re.compile(r"^\s*(\S+)\s*=\s*([-+0-9.eEinfa]+)\s*$")
_DISPLAY_LINE = re.compile(r"^\s*(\S+)\s*:\s*(voltage|current)\b")     # `display` lists "a : voltage, real, 1 long"


def _norm_key(k: str) -> str:
    """ngspice prints saved node vectors as `v(1)` or bare `a`, and branch currents as `va#branch`.
    Normalize to plain node names and `i(<source>)`."""
    k = k.strip().lower()
    if k.startswith("v(") and k.endswith(")"):
        return k[2:-1]
    if k.endswith("#branch"):
        return f"i({k[:-7]})"
    return k


def exec_chunked(ng, cmds: Iterable[str], max_len: int = 900, sep: str = "; ") -> None:
    buf: List[str] = []
    length = 0
    for c in cmds:
        c = str(c)
        cl = len(c)
        if buf and (length + len(sep) + cl) > max_len:
            ng.exec_command(sep.join(buf))
            buf = [c]
            length = cl
        else:
            length = (length + len(sep) + cl) if buf else cl
            buf.append(c)
    if buf:
        ng.exec_command(sep.join(buf))


_SHARED = None
_INFO: Optional[Dict] = None


def selected_library():
    """(path, source): the library this process loads and why.
    source: "env" (CLLN_NGSPICE_LIBRARY, the word "stock" meaning STOCK_LIBRARY), "default" (the
    patched ngspice 42 at DEFAULT_LIBRARY) or "stock-fallback" (no patched build installed)."""
    p = os.environ.get(LIBRARY_ENV, "").strip()
    if p:
        return (STOCK_LIBRARY if p.lower() == "stock" else p), "env"
    if os.path.exists(DEFAULT_LIBRARY):
        return DEFAULT_LIBRARY, "default"
    return STOCK_LIBRARY, "stock-fallback"


def shared_ngspice():
    """PySpice's NgSpiceShared can be constructed once per process; reuse it and reload circuits.
    A reload leaks memory in ngspice (docs/PRIOR_FINDINGS.md), so long runs load once and alter."""
    global _SHARED
    if _SHARED is None:
        lib, source = selected_library()
        if not os.path.exists(lib):
            raise FileNotFoundError(f"ngspice library {lib} (selected by {source}) does not exist")
        os.environ["NGSPICE_LIBRARY_PATH"] = lib          # read by PySpice at import time
        from PySpice.Spice.NgSpice.Shared import NgSpiceShared
        NgSpiceShared.LIBRARY_PATH = lib                 # in case PySpice was imported earlier
        _SHARED = NgSpiceShared(send_data=False)
        info = library_info(_SHARED)
        print(f"[clln_edges.spice] ngspice library: {lib} (ngspice {info['version']}, "
              f"{'KLU' if info['klu'] else 'no KLU'}), selected by {source}"
              + (" (WARNING: the patched reference build is not installed, see tools/ngspice/README.md)"
                 if source == "stock-fallback" else ""), file=sys.stderr, flush=True)
    return _SHARED


def library_info(ng=None) -> Dict:
    """Which ngspice is loaded: path, version, KLU/XSPICE/CIDER availability, selection source.
    KLU is detected from `version -f` ("Compiled with KLU Direct Linear Solver", ngspice 42 built
    with --enable-klu); ngspice 41 prints "Sparse" and ignores `.options klu` silently."""
    global _INFO
    if _INFO is not None and ng is None:
        return dict(_INFO)
    ng = ng or shared_ngspice()
    out = ng.exec_command("version -f")
    m = re.search(r"ngspice-(\d+)", out)
    path, source = selected_library()
    info = dict(path=path, source=source, reference=(path == DEFAULT_LIBRARY),
                version=int(m.group(1)) if m else ng.ngspice_version,
                klu="Compiled with KLU" in out,
                xspice=bool(ng.has_xspice), cider=bool(ng.has_cider),
                version_text=[ln for ln in out.splitlines() if "Compiled with" in ln or "ngspice-" in ln])
    _INFO = dict(info)
    return info


def klu_available() -> bool:
    return bool(library_info()["klu"])


class NgspiceRunner:
    def __init__(self, netlist: str, verbose: bool = False, want_currents: bool = False):
        self.want_currents = want_currents
        self.ng = shared_ngspice()
        self.netlist = netlist
        for cmd in ("destroy all", "remcirc"):
            try:
                self.ng.exec_command(cmd)
            except Exception:
                pass
        t0 = time.perf_counter()
        self.ng.load_circuit(netlist)
        self.load_seconds = time.perf_counter() - t0
        self.ng.exec_command("set numdgt=15")
        self.n_ops = 0
        self.op_seconds = 0.0
        self.verbose = verbose

    def alter(self, cmds: Iterable[str]) -> None:
        exec_chunked(self.ng, cmds)

    def set_sources(self, values: Dict[str, float], fmt: str = "{:.16g}") -> None:
        self.alter([f"alter {k} dc = {fmt.format(v)}" for k, v in values.items()])

    def set_resistors(self, values: Dict[str, float]) -> None:
        self.alter([f"alter {k} = {v:.12g}" for k, v in values.items()])

    def op(self) -> Dict[str, float]:
        """Run the operating point and return every saved vector as {name: value}.

        When the netlist saves a single voltage vector (or a single current vector) ngspice prints it under the plot's
        name, `allv = ...` (`alli = ...`), not under the vector's; `_resolve_lone_vectors` maps such a key back to the
        saved name through `display` (effort 3's one-node gate probes hit this; tests/test_ngspice_runner_lone_vector.py)."""
        t0 = time.perf_counter()
        self.ng.run()
        out = self.ng.exec_command("print allv")
        vals: Dict[str, float] = {}
        for line in out.splitlines():
            m = _VLINE.match(line)
            if m:
                vals[_norm_key(m.group(1))] = float(m.group(2))
        if self.want_currents:
            outi = self.ng.exec_command("print alli")
            for line in outi.splitlines():
                m = _VLINE.match(line)
                if m:
                    vals[_norm_key(m.group(1))] = float(m.group(2))
        if "allv" in vals or "alli" in vals:
            self._resolve_lone_vectors(vals)
        try:
            self.ng.exec_command("destroy all")
        except Exception:
            pass
        self.n_ops += 1
        self.op_seconds += time.perf_counter() - t0
        return vals

    def _resolve_lone_vectors(self, vals: Dict[str, float]) -> None:
        """Rename a lone `allv` / `alli` entry to the single voltage / current vector `display` lists (in place)."""
        names: Dict[str, List[str]] = {"voltage": [], "current": []}
        for line in self.ng.exec_command("display").splitlines():
            m = _DISPLAY_LINE.match(line)
            if m:
                names[m.group(2)].append(m.group(1))
        if "allv" in vals and len(names["voltage"]) == 1:
            vals[_norm_key(names["voltage"][0])] = vals.pop("allv")
        if "alli" in vals and len(names["current"]) == 1:
            vals[_norm_key(names["current"][0])] = vals.pop("alli")

    def op_nodes(self, netlist_nodes: Sequence[str]) -> np.ndarray:
        vals = self.op()
        return np.array([vals.get(str(n).lower(), np.nan) for n in netlist_nodes], dtype=np.float64)

    def sweep(self, netlist_nodes: Sequence[str], n_points: int) -> np.ndarray:
        """Run the resident `.dc` sweep (emit_dc_netlist) and return (n_points, len(nodes)) node
        voltages read from the sweep plot through the shared-library vector API. Counts as
        n_points solves in the latency accounting."""
        t0 = time.perf_counter()
        self.ng.run()
        plot = self.ng.plot(None, self.ng.last_plot)
        norm = {_norm_key(k): k for k in plot.keys()}
        V = np.full((n_points, len(netlist_nodes)), np.nan)
        for c, name in enumerate(netlist_nodes):
            key = norm.get(str(name).lower())
            if key is not None:
                data = np.asarray(getattr(plot[key], "_data"), dtype=np.float64)   # PySpice 1.5 Vector keeps the array in _data
                if data.size != n_points:
                    raise RuntimeError(f"sweep vector {key} has {data.size} points, expected {n_points}")
                V[:, c] = data
        try:
            self.ng.exec_command("destroy all")
        except Exception:
            pass
        self.n_ops += n_points
        self.op_seconds += time.perf_counter() - t0
        return V

    def rss_mb(self) -> float:
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS"):
                        return float(line.split()[1]) / 1024.0
        except Exception:
            pass
        return float("nan")
