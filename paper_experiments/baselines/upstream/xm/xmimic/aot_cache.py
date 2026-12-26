"""Two-tier serialized AOT executable cache for XMimic v4 (ported from XOmnia).

Tier 1 skips JAX tracing, lowering, and XLA compilation when AST-only runtime Python
source hash, native FFI library hashes (libxmk.so, libxmdev.so), physics identity,
structural config, input ABI, compiler options, and target device kind match.

Tier 2 falls back after lowering to reuse compiled binaries keyed by alpha-invariant
Merkle DAG StableHLO digest (including in-batch dedup for unified pair_grads).

Disabled by default (XMIMIC_AOT_CACHE=0). Set XMIMIC_AOT_CACHE=1 (or readwrite,
readonly, refresh) and optionally XMIMIC_AOT_CACHE_DIR to enable.
"""

from __future__ import annotations

import ast
import concurrent.futures
from dataclasses import dataclass, fields, is_dataclass
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import pickle
import re
import threading
import time
from typing import Any
import uuid

import jax
import jaxlib
import numpy as np
from jax._src.lib import xla_client
from jax.experimental import serialize_executable

from .runtime import _TRANSIENT_COMPILE_RE

SCHEMA_VERSION = 1
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VALID_MODES = ("off", "readwrite", "readonly", "refresh")
_TRANSIENT_NON_STRUCTURAL_CFG = frozenset({
    "seed",
    "log_dir",
    "iterations",
    "max_minutes",
    "ckpt_every",
    "clock_prime",
    "motion_dir",
})
_IGNORED_XMIMIC_ENV = frozenset({
    "XMIMIC_AOT_CACHE",
    "XMIMIC_AOT_CACHE_DIR",
    "XMIMIC_AOT_PROGRAM_REUSE",
    "XMIMIC_AOT_VERIFY_SAVE",
    "XMIMIC_COMPILE_WORKERS",
    "XMIMIC_COMPILE_LPT",
    "XMIMIC_COMPILE_LOG",
    "XMIMIC_CROSS_NODE_CACHE",
    "XMIMIC_PERSIST_AUTOTUNE",
    "XMIMIC_LOG_BG",
    "XMIMIC_WALK_PROBE",
    "XMIMIC_ARENA_MB",
    "XMIMIC_TOUCH",
    "XMIMIC_TOUCH_WM",
    "XMIMIC_ROWS_BG",
    "XMIMIC_ROLE_PROF",
    "XMIMIC_PAIR_PROF",
})
_EXCLUDED_AST_FILES = frozenset({"xmimic/evaluate.py", "xmimic/evaluate_clips.py"})
_LOC_RE = re.compile(r"\s+loc\((?:#loc\d*|\"[^\"]*\"|unknown)\)")
_LOC_DEF_RE = re.compile(r"^#loc.*$", re.MULTILINE)
_INFO_RE = re.compile(r'jax\.(?:arg|result)_info = "[^"]*"')
_MOD_RE = re.compile(r"module @\S+")
_VOLATILE_XLA_FLAG_PREFIXES = (
    "--xla_gpu_per_fusion_autotune_cache_dir",
    "--xla_gpu_dump_autotune_results_to",
    "--xla_gpu_load_autotune_results_from",
    "--xla_dump_to",
)
_AST_HASH_CACHE: dict[Path, str] = {}


@dataclass
class AOTSpec:
    name: str
    fn: Any
    args: tuple[Any, ...]
    static_argnums: tuple[int, ...] = ()
    compile_kwargs: dict[str, Any] | None = None
    target_devices: list[Any] | None = None
    cache_name: str | None = None


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def _canonicalize_tree_aux(obj: Any) -> Any:
    if type(obj).__name__ == "_NumPyArrayHashWrapper" and hasattr(obj, "array"):
        arr = np.ascontiguousarray(obj.array)
        return ("__np_hash_wrapper__", str(arr.dtype), list(arr.shape), hashlib.sha256(arr.tobytes()).hexdigest())
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        return ("__ndarray__", str(arr.dtype), list(arr.shape), hashlib.sha256(arr.tobytes()).hexdigest())
    if isinstance(obj, tuple):
        return ("__tuple__", [_canonicalize_tree_aux(x) for x in obj])
    if isinstance(obj, list):
        return ("__list__", [_canonicalize_tree_aux(x) for x in obj])
    if isinstance(obj, dict):
        return ("__dict__", [(repr(k), _canonicalize_tree_aux(v)) for k, v in obj.items()])
    if isinstance(obj, type):
        return ("__type__", f"{obj.__module__}.{obj.__qualname__}")
    if isinstance(obj, (bool, int, float, str, bytes, type(None))):
        return obj
    return repr(obj)


def _canonical_tree_node(tree: Any) -> Any:
    return {"nd": _canonicalize_tree_aux(tree.node_data()), "ch": [_canonical_tree_node(c) for c in tree.children()]}


def _tree_id_sha256(tree: Any) -> str:
    raw = repr(tree)
    if "_NumPyArrayHashWrapper" in raw:
        return hashlib.sha256(_canonical_json(_canonical_tree_node(tree))).hexdigest()
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _normalize_mode(raw: str | None) -> str:
    val = (raw or "0").strip().lower()
    if val in ("", "0", "off", "false", "no"):
        return "off"
    if val in ("1", "on", "true", "yes", "rw", "readwrite"):
        return "readwrite"
    if val in ("readonly", "ro"):
        return "readonly"
    if val == "refresh":
        return "refresh"
    raise ValueError(f"XMIMIC_AOT_CACHE must be one of {_VALID_MODES} (or 0/1), got {raw!r}")


def runtime_source_files(repo_root: Path = _REPO_ROOT) -> tuple[str, ...]:
    paths: set[Path] = set()
    train_py = repo_root / "train.py"
    if train_py.is_file():
        paths.add(train_py)
    pkg_dir = repo_root / "xmimic"
    if pkg_dir.is_dir():
        for p in pkg_dir.rglob("*.py"):
            if "__pycache__" not in p.parts and p.is_file():
                rel = p.relative_to(repo_root).as_posix()
                if rel not in _EXCLUDED_AST_FILES:
                    paths.add(p)
    return tuple(sorted(p.relative_to(repo_root).as_posix() for p in paths))


def python_ast_sha256(repo_root: Path = _REPO_ROOT, source_files: tuple[str, ...] | None = None) -> str:
    files = runtime_source_files(repo_root) if source_files is None else tuple(sorted(source_files))
    digest = hashlib.sha256()
    for rel in files:
        tree = ast.parse((repo_root / rel).read_bytes(), filename=rel)
        digest.update(len(rel).to_bytes(8, "big"))
        digest.update(rel.encode("utf-8"))
        digest.update(ast.dump(tree).encode("utf-8"))
    return digest.hexdigest()


def _cached_ast_sha256(repo_root: Path) -> str:
    resolved = repo_root.resolve()
    if resolved not in _AST_HASH_CACHE:
        _AST_HASH_CACHE[resolved] = python_ast_sha256(resolved)
    return _AST_HASH_CACHE[resolved]


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    st = path.stat()
    h.update(f"{st.st_size}:{st.st_mtime_ns}:".encode("utf-8"))
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ffi_lib_sha256(repo_root: Path) -> str:
    """Hash native FFI libraries (size + mtime_ns + sha256) so rebuilding libxmk.so never serves stale executables."""
    env_lib = os.environ.get("XMIMIC_FFI_LIB", "")
    libs = [Path(env_lib)] if env_lib else [repo_root / "native" / "bin" / "libxmk.so", repo_root / "native" / "bin" / "libxmdev.so"]
    parts = [f"{p.name}:{_file_sha256(p)}" for p in libs if p.is_file()]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest() if parts else ""


def _sim_identity(xm: Any) -> dict[str, Any]:
    sim = getattr(xm, "sim", None)
    if sim is None:
        return {}
    out: dict[str, Any] = {"cls": type(sim).__name__}
    for attr in ("xml_sha256", "xml_path", "lib_path", "so_path"):
        val = getattr(sim, attr, None)
        if val:
            out[attr] = str(val)
    return out


def _structural_cfg(cfg: Any) -> dict[str, Any]:
    if not is_dataclass(cfg):
        return {}
    return {f.name: getattr(cfg, f.name) for f in fields(cfg) if f.name not in _TRANSIENT_NON_STRUCTURAL_CFG}


def _normalize_xla_flags(raw: str) -> str:
    tokens, kept, skip_next = raw.split(), [], False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if any(tok.startswith(p + "=") for p in _VOLATILE_XLA_FLAG_PREFIXES):
            continue
        if tok in _VOLATILE_XLA_FLAG_PREFIXES:
            skip_next = True
            continue
        kept.append(tok)
    return " ".join(kept)


def _env_signature() -> dict[str, str]:
    sig: dict[str, str] = {}
    for k, v in sorted(os.environ.items()):
        if k in _IGNORED_XMIMIC_ENV:
            continue
        if k.startswith(("XM_", "XMIMIC_", "XMK_")):
            sig[k] = v
    xla_flags = _normalize_xla_flags(os.environ.get("XLA_FLAGS", ""))
    if xla_flags:
        sig["XLA_FLAGS"] = xla_flags
    for k in ("JAX_ENABLE_X64", "JAX_DEFAULT_MATMUL_PRECISION", "XM_CUATTR_ON"):
        if k in os.environ:
            sig[k] = os.environ[k]
    return sig


def _normalize_stablehlo(hlo_text: str) -> str:
    txt = _LOC_DEF_RE.sub("", hlo_text)
    txt = _LOC_RE.sub("", txt)
    txt = _INFO_RE.sub("", txt)
    txt = _MOD_RE.sub("module @fn", txt, count=1)
    return "\n".join(line.rstrip() for line in txt.splitlines() if line.strip())


def _stablehlo_merkle_digest(norm_text: str) -> str | None:
    reference = re.compile(r'@("[^"]*"|[\w.$-]+)')
    header, *chunks = re.split(r"(?m)^(?=  func\.func )", norm_text.rstrip().removesuffix("}"))
    if not chunks:
        return None
    names = [re.match(r'  func\.func (?:\w+ )?@("[^"]*"|[\w.$-]+)', chunk) for chunk in chunks]
    if not all(names) or "main" not in {name.group(1) for name in names}:
        return None
    functions = {name.group(1): chunk for name, chunk in zip(names, chunks)}
    callees = {name: (set(reference.findall(chunk)) & functions.keys()) - {name} for name, chunk in functions.items()}
    digests: dict[str, str] = {}
    while len(digests) < len(functions):
        ready = [name for name in functions if name not in digests and callees[name] <= digests.keys()]
        if not ready:
            return None
        for name in ready:
            body = reference.sub(
                lambda m: "@" + ("self" if m.group(1) == name else digests.get(m.group(1), m.group(1))),
                functions[name],
            )
            digests[name] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return hashlib.sha256((header + digests["main"]).encode("utf-8")).hexdigest()


def stablehlo_digest(hlo_text: str) -> str:
    norm = _normalize_stablehlo(hlo_text)
    merkle = _stablehlo_merkle_digest(norm)
    return merkle if merkle is not None else hashlib.sha256(norm.encode("utf-8")).hexdigest()


def _argument_abi(args: tuple[Any, ...], static_argnums: tuple[int, ...] = ()) -> dict[str, Any]:
    static_set = set(static_argnums)
    dynamic_args = tuple(a for i, a in enumerate(args) if i not in static_set)
    static_vals = [(i, repr(args[i])) for i in sorted(static_set) if i < len(args)]
    leaves, tree = jax.tree.flatten((dynamic_args, {}))
    avals = []
    for v in leaves:
        av = jax.core.get_aval(v)
        avals.append({"shape": list(av.shape), "dtype": str(av.dtype), "weak_type": bool(getattr(av, "weak_type", False))})
    return {"input_tree_sha256": _tree_id_sha256(tree), "input_avals": avals, "static": static_vals}


def _executable_abi(stage: Any) -> dict[str, Any]:
    return {
        "input_tree_sha256": _tree_id_sha256(stage.in_tree),
        "output_tree_sha256": _tree_id_sha256(stage.out_tree),
        "input_avals": [
            {"shape": list(v.shape), "dtype": str(v.dtype), "weak_type": bool(getattr(v, "weak_type", False))}
            for v in jax.tree.leaves(stage.in_avals)
        ],
        "output_avals": [{"shape": list(v.shape), "dtype": str(v.dtype)} for v in jax.tree.leaves(stage.out_info)],
        "donate_argnums": list(stage.donate_argnums),
    }


def _prepare_runtime_targets() -> None:
    if jax.default_backend() == "gpu":
        from . import ffi_kernels

        ffi_kernels.available()


_BASE_UNPICKLER = getattr(serialize_executable, "_JaxPjrtUnpickler", None)
if _BASE_UNPICKLER is not None:

    class _DeviceRemapUnpickler(_BASE_UNPICKLER):
        """Remap single- or multi-GPU device assignment IDs on executable reload."""

        def __init__(self, file_obj: io.BytesIO, saved_device_ids: tuple[int, ...], target_devices: list[Any]):
            super().__init__(file_obj, target_devices[0].client, target_devices)
            self.devices_by_id = dict(zip(saved_device_ids, target_devices, strict=True))

        def persistent_load(self, pid):
            if pid[0] != "exec":
                return super().persistent_load(pid)
            serialized, pos, fields_map = pid[1], 0, {}
            while pos < len(serialized):
                vals = []
                for _ in range(2):
                    val = shift = 0
                    while True:
                        byte = serialized[pos]
                        pos += 1
                        val |= (byte & 0x7F) << shift
                        shift += 7
                        if byte < 0x80:
                            break
                    vals.append(val)
                if vals[0] & 7 != 2:
                    raise ValueError("serialized executable fields must be length-delimited")
                fields_map[vals[0] >> 3] = serialized[pos : pos + vals[1]]
                pos += vals[1]
            options = xla_client.CompileOptions.ParseFromString(fields_map[2])
            assignment = options.device_assignment
            shape = (assignment.replica_count(), assignment.computation_count())
            expected = xla_client.DeviceAssignment.create(np.array(list(self.devices_by_id)).reshape(shape)).serialize()
            if assignment.serialize() != expected:
                raise ValueError("serialized executable device assignment differs from recorded devices")
            options.device_assignment = xla_client.DeviceAssignment.create(
                np.array([d.id for d in self.devices_by_id.values()]).reshape(shape)
            )
            return self.backend.deserialize_executable(serialized, executable_devices=self.execution_devices, compile_options=options)
else:
    _DeviceRemapUnpickler = None


def _deserialize_record(record: dict[str, Any], target_devices: list[Any]):
    serialized = record["serialized_executable"]
    saved_ids = tuple(record.get("execution_device_ids", ()))
    target_ids = tuple(d.id for d in target_devices)
    _prepare_runtime_targets()
    if saved_ids and saved_ids != target_ids:
        if _DeviceRemapUnpickler is None:
            raise RuntimeError("JAX version lacks _JaxPjrtUnpickler for device-ID remapping")
        unloaded, args_info, no_kwargs = _DeviceRemapUnpickler(io.BytesIO(serialized), saved_ids, target_devices).load()
        return jax.stages.Compiled(
            unloaded.load(), [], record["input_tree"].unflatten(args_info), record["output_tree"], no_kwargs=no_kwargs
        )
    return serialize_executable.deserialize_and_load(
        serialized, record["input_tree"], record["output_tree"], execution_devices=target_devices
    )


def _atomic_write_pickle(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("xb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_hardlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.lnk"
    try:
        os.link(src, tmp)
        os.replace(tmp, dst)
    except OSError:
        tmp.unlink(missing_ok=True)


def _record_binding_sha256(record: dict[str, Any]) -> str:
    keys = ("metadata", "serialized_sha256", "executable_abi", "execution_device_ids")
    return hashlib.sha256(_canonical_json({k: record[k] for k in keys})).hexdigest()


class AOTCache:
    """Two-tier serialized executable cache keyed on AST source hash + FFI .so hash (Tier 1) and StableHLO (Tier 2)."""

    def __init__(
        self,
        cache_dir: str | Path,
        mode: str = "readwrite",
        xm: Any = None,
        cfg: Any = None,
        repo_root: Path = _REPO_ROOT,
        source_sha256: str | None = None,
    ):
        self.mode = _normalize_mode(mode)
        self.directory = Path(cache_dir).expanduser()
        self.repo_root = Path(repo_root).resolve()
        self.trace_lock = threading.Lock()
        self.source_sha256 = source_sha256 if source_sha256 is not None else _cached_ast_sha256(self.repo_root)
        self.ffi_sha256 = _ffi_lib_sha256(self.repo_root)
        self.sim_id = _sim_identity(xm)
        self.struct_cfg = _structural_cfg(cfg)
        self.env_sig = _env_signature()
        self.pkg_vers = {"jax": jax.__version__, "jaxlib": jaxlib.__version__}
        for pkg in ("numpy", "mujoco"):
            try:
                self.pkg_vers[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                pass
        self.program_reuse = os.environ.get("XMIMIC_AOT_PROGRAM_REUSE", "1") != "0"
        if self.mode != "off":
            self.directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, xm: Any = None, cfg: Any = None) -> AOTCache | None:
        mode = _normalize_mode(os.environ.get("XMIMIC_AOT_CACHE", "0"))
        if mode == "off":
            return None
        cache_dir = os.environ.get("XMIMIC_AOT_CACHE_DIR", "")
        if not cache_dir:
            xdg = os.environ.get("XDG_CACHE_HOME", "")
            base = Path(xdg) / "xmimic" if xdg else Path.home() / ".cache" / "xmimic"
            cache_dir = str(base / "aot_v1")
        return cls(cache_dir=cache_dir, mode=mode, xm=xm, cfg=cfg)

    def _target_devices(self, spec: AOTSpec) -> list[Any]:
        return list(spec.target_devices) if spec.target_devices else [jax.local_devices()[0]]

    def _metadata(self, spec: AOTSpec, target_devices: list[Any]) -> dict[str, Any]:
        dev = target_devices[0]
        platform_vers = [str(getattr(getattr(d, "client", None), "platform_version", "")) for d in target_devices]
        return {
            "schema_v": SCHEMA_VERSION,
            "name": spec.cache_name or spec.name,
            "ast_sha256": self.source_sha256,
            "ffi_sha256": self.ffi_sha256,
            "sim_id": self.sim_id,
            "structural_cfg": self.struct_cfg,
            "arg_abi": _argument_abi(spec.args, spec.static_argnums),
            "compile_kwargs": spec.compile_kwargs or {},
            "device_kind": getattr(dev, "device_kind", str(dev)),
            "device_count": len(target_devices),
            "local_platform_versions": platform_vers,
            "env_flags": self.env_sig,
            "pkg_vers": self.pkg_vers,
        }

    def _tier1_path(self, metadata: dict[str, Any]) -> tuple[Path, str]:
        key = hashlib.sha256(_canonical_json(metadata)).hexdigest()
        return self.directory / "exec" / f"{metadata['name']}_{key[:24]}.aot", key

    def _program_key_and_path(self, metadata: dict[str, Any], lowered: Any, hlo_text: str) -> tuple[str | None, Path | None]:
        compile_args = getattr(getattr(lowered, "_lowering", None), "compile_args", {})
        if compile_args.get("host_callbacks"):
            return None, None
        payload = {
            "schema_v": SCHEMA_VERSION,
            "stablehlo_sha256": stablehlo_digest(hlo_text),
            "executable_abi": _executable_abi(lowered),
            "compile_kwargs": metadata["compile_kwargs"],
            "device_kind": metadata["device_kind"],
            "device_count": metadata["device_count"],
            "local_platform_versions": metadata["local_platform_versions"],
            "xla_flags": metadata["env_flags"].get("XLA_FLAGS", ""),
            "pkg_vers": metadata["pkg_vers"],
            "ffi_sha256": metadata["ffi_sha256"],
        }
        pkey = hashlib.sha256(_canonical_json(payload)).hexdigest()
        return pkey, self.directory / "programs" / f"{pkey}.aot"

    def _load_file(
        self,
        path: Path,
        target_devices: list[Any],
        arg_abi: dict[str, Any],
        expected_key: str | None = None,
        expected_program_key: str | None = None,
        lowered: Any = None,
    ) -> tuple[Any | None, dict[str, Any] | None]:
        if not path.is_file():
            return None, None
        try:
            with path.open("rb") as f:
                record = pickle.load(f)
            if record.get("schema_v") != SCHEMA_VERSION:
                raise ValueError("schema mismatch")
            if expected_key is not None and record.get("cache_key") != expected_key:
                raise ValueError("tier1 key mismatch")
            if expected_program_key is not None and record.get("program_key") != expected_program_key:
                raise ValueError("tier2 program key mismatch")
            serialized = record["serialized_executable"]
            if record.get("serialized_sha256") != hashlib.sha256(serialized).hexdigest():
                raise ValueError("serialized checksum mismatch")
            if record.get("binding_sha256") != _record_binding_sha256(record):
                raise ValueError("record binding checksum mismatch")
            abi = record["executable_abi"]
            if expected_program_key is None and record.get("arg_abi") != arg_abi:
                raise ValueError("ordered argument ABI mismatch")
            if lowered is not None and _executable_abi(lowered) != abi:
                raise ValueError("lowered executable ABI mismatch")
            compiled = _deserialize_record(record, target_devices)
            if _executable_abi(compiled) != abi:
                raise ValueError("restored executable ABI mismatch")
            return compiled, record
        except Exception as err:
            if self.mode == "readonly":
                raise RuntimeError(f"Failed to load required AOT artifact {path}: {err}") from err
            print(f"[aot_cache] rejected {path.name}: {err!r}", flush=True)
            return None, None

    def _save_record(
        self,
        spec: AOTSpec,
        metadata: dict[str, Any],
        t1_path: Path,
        t1_key: str,
        target_devices: list[Any],
        compiled: Any,
        program_key: str | None = None,
        program_path: Path | None = None,
        source_record: dict[str, Any] | None = None,
    ) -> Any:
        if self.mode not in ("readwrite", "refresh"):
            return compiled
        arg_abi = metadata["arg_abi"]
        if source_record is None:
            try:
                serialized, in_tree, out_tree = serialize_executable.serialize(compiled)
            except Exception as err:
                print(f"[aot_cache] serialize skipped for {spec.name}: {err!r}", flush=True)
                return compiled
            exec_ids = tuple(d.id for d in compiled.runtime_executable().local_devices())
            record = {
                "schema_v": SCHEMA_VERSION,
                "cache_key": t1_key,
                "metadata": metadata,
                "arg_abi": arg_abi,
                "serialized_sha256": hashlib.sha256(serialized).hexdigest(),
                "serialized_executable": serialized,
                "execution_device_ids": exec_ids,
                "input_tree": in_tree,
                "output_tree": out_tree,
                "executable_abi": _executable_abi(compiled),
                "program_key": program_key,
            }
        else:
            record = {**source_record, "cache_key": t1_key, "metadata": metadata, "arg_abi": arg_abi}
        record["binding_sha256"] = _record_binding_sha256(record)
        try:
            _atomic_write_pickle(t1_path, record)
            if source_record is not None:
                return compiled
            if os.environ.get("XMIMIC_AOT_VERIFY_SAVE", "0") == "1":
                reloaded, _ = self._load_file(t1_path, target_devices, arg_abi, expected_key=t1_key)
                if reloaded is None:
                    t1_path.unlink(missing_ok=True)
                    return compiled
                if program_path is not None:
                    _atomic_hardlink(t1_path, program_path)
                return reloaded
            if program_path is not None:
                _atomic_hardlink(t1_path, program_path)
            return compiled
        except Exception as err:
            t1_path.unlink(missing_ok=True)
            print(f"[aot_cache] save skipped for {spec.name}: {err!r}", flush=True)
            return compiled

    def compile_specs(self, specs: list[AOTSpec | Any]) -> list[Any]:
        """Resolve AOTSpecs via Tier 1 -> Tier 2 (incl. in-batch dedup) -> LPT-first parallel compile."""
        t0 = time.perf_counter()
        results: list[Any] = [None] * len(specs)
        compile_jobs: list[Any] = []
        compile_names: list[str] = []
        compile_hlo_bytes: list[int] = []
        compile_meta: list[tuple[int, AOTSpec | None, dict[str, Any] | None, Path | None, str | None, list[Any] | None, str | None, Path | None]] = []
        pending_by_pkey: dict[str, int] = {}
        dup_by_job: dict[int, list[tuple[int, AOTSpec, dict[str, Any], Path, str, list[Any], str, Path, Any]]] = {}
        n_t1 = n_t2 = n_comp = 0

        for idx, item in enumerate(specs):
            if not isinstance(item, AOTSpec):
                compile_jobs.append(item)
                compile_names.append(f"raw_{idx}")
                compile_hlo_bytes.append(-1)
                compile_meta.append((idx, None, None, None, None, None, None, None))
                continue
            target_devices = self._target_devices(item)
            metadata = self._metadata(item, target_devices)
            t1_path, t1_key = self._tier1_path(metadata)
            if self.mode != "refresh":
                th0 = time.perf_counter()
                compiled, _ = self._load_file(t1_path, target_devices, metadata["arg_abi"], expected_key=t1_key)
                if compiled is not None:
                    print(f"[aot_cache] {item.name}: tier1_hit={time.perf_counter() - th0:.2f}s", flush=True)
                    results[idx] = compiled
                    n_t1 += 1
                    continue
                if self.mode == "readonly":
                    raise FileNotFoundError(f"Required AOT artifact missing for {item.name}: {t1_path}")

            tl0 = time.perf_counter()
            with self.trace_lock:
                lowered = item.fn.lower(*item.args)
            l_dt = time.perf_counter() - tl0
            hlo_text = lowered.as_text()
            hlo_sz = len(hlo_text)
            pkey = ppath = None
            if self.program_reuse and self.mode in ("readwrite", "refresh"):
                pkey, ppath = self._program_key_and_path(metadata, lowered, hlo_text)
            if self.mode == "readwrite" and pkey is not None and ppath is not None and ppath.is_file():
                t2_0 = time.perf_counter()
                compiled, prec = self._load_file(
                    ppath, target_devices, metadata["arg_abi"], expected_program_key=pkey, lowered=lowered
                )
                if compiled is not None and prec is not None:
                    self._save_record(item, metadata, t1_path, t1_key, target_devices, compiled, pkey, ppath, source_record=prec)
                    print(f"[aot_cache] {item.name}: tier2_hit={time.perf_counter() - t2_0:.2f}s (lower={l_dt:.2f}s, hlo={hlo_sz})", flush=True)
                    results[idx] = compiled
                    n_t2 += 1
                    continue
            print(f"[aot_cache] {item.name}: tier1_miss (lower={l_dt:.2f}s, hlo={hlo_sz})", flush=True)

            if pkey is not None and ppath is not None and pkey in pending_by_pkey:
                dup_by_job.setdefault(pending_by_pkey[pkey], []).append(
                    (idx, item, metadata, t1_path, t1_key, target_devices, pkey, ppath, lowered)
                )
                continue
            kwargs = item.compile_kwargs or {}
            job_i = len(compile_jobs)
            if pkey is not None and ppath is not None:
                pending_by_pkey[pkey] = job_i
            compile_jobs.append(lambda lw=lowered, kw=kwargs: lw.compile(**kw))
            compile_names.append(item.name)
            compile_hlo_bytes.append(hlo_sz)
            compile_meta.append((idx, item, metadata, t1_path, t1_key, target_devices, pkey, ppath))

        if compile_jobs:
            workers = max(1, min(int(os.environ.get("XMIMIC_COMPILE_WORKERS", "2")), len(compile_jobs)))

            def _compile_and_save(job_i: int):
                lbl = compile_names[job_i]
                job = compile_jobs[job_i]
                idx, spec, metadata, t1_path, t1_key, target_devices, pkey, ppath = compile_meta[job_i]
                tc0 = time.perf_counter()
                for attempt in range(3):
                    try:
                        comp = job()
                        break
                    except Exception as err:
                        if attempt == 2 or not _TRANSIENT_COMPILE_RE.search(str(err)):
                            raise
                        print(f"[compile] retry {attempt + 2}/3 for {lbl}: {err!r}", flush=True)
                        time.sleep(15 * (attempt + 1))
                c_dt = time.perf_counter() - tc0
                if spec is None:
                    if c_dt >= 10.0 or os.environ.get("XMIMIC_COMPILE_LOG", "0") == "1":
                        print(f"[compile] {lbl}: {c_dt:.1f} s", flush=True)
                    return job_i, idx, comp, False
                assert metadata is not None and t1_path is not None and t1_key is not None and target_devices is not None
                ts0 = time.perf_counter()
                saved = self._save_record(spec, metadata, t1_path, t1_key, target_devices, comp, pkey, ppath)
                s_dt = time.perf_counter() - ts0
                save_lbl = "save_reload" if os.environ.get("XMIMIC_AOT_VERIFY_SAVE", "0") == "1" else "save"
                print(f"[aot_cache] {spec.name}: compile={c_dt:.1f}s {save_lbl}={s_dt:.1f}s hlo={compile_hlo_bytes[job_i]}", flush=True)
                return job_i, idx, saved, True

            lpt = os.environ.get("XMIMIC_COMPILE_LPT", "1") != "0"
            submit_order = sorted(range(len(compile_jobs)), key=lambda j: (-compile_hlo_bytes[j], j)) if lpt else list(range(len(compile_jobs)))
            with concurrent.futures.ThreadPoolExecutor(workers) as pool:
                futs = [pool.submit(_compile_and_save, j) for j in submit_order]
                for fut in concurrent.futures.as_completed(futs):
                    job_i, idx, comp, is_spec = fut.result()
                    results[idx] = comp
                    if is_spec:
                        n_comp += 1
                    for d_idx, d_spec, d_meta, d_t1_path, d_t1_key, d_devs, d_pkey, d_ppath, d_lowered in dup_by_job.get(job_i, ()):
                        d_comp, d_rec = self._load_file(
                            d_ppath, d_devs, d_meta["arg_abi"], expected_program_key=d_pkey, lowered=d_lowered
                        )
                        if d_comp is not None and d_rec is not None:
                            self._save_record(d_spec, d_meta, d_t1_path, d_t1_key, d_devs, d_comp, d_pkey, d_ppath, source_record=d_rec)
                            results[d_idx] = d_comp
                            n_t2 += 1
                            print(f"[aot_cache] {d_spec.name}: in_batch_tier2_hit=ok", flush=True)
                        else:
                            d_kw = d_spec.compile_kwargs or {}
                            tc0 = time.perf_counter()
                            d_fb = d_lowered.compile(**d_kw)
                            d_saved = self._save_record(d_spec, d_meta, d_t1_path, d_t1_key, d_devs, d_fb, d_pkey, d_ppath)
                            results[d_idx] = d_saved
                            n_comp += 1
                            print(f"[aot_cache] {d_spec.name}: in_batch_fallback_compile={time.perf_counter() - tc0:.1f}s", flush=True)

        print(f"[aot_cache] tier1={n_t1} tier2={n_t2} compiled={n_comp} ({time.perf_counter() - t0:.1f}s)", flush=True)
        return results
