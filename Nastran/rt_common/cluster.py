"""Unified cluster node registry, budget checks, and lazy-paramiko SSH/SFTP client."""

from __future__ import annotations

import copy
import json
import os
import posixpath
import re
import shlex
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from Nastran.rt_common.baseline import REPO_ROOT

DEFAULT_CLUSTER_NODES_JSON = REPO_ROOT / "cluster_nodes.json"
DEFAULT_PASSWORD_ENVS = ("MA37B_SSH_PASSWORD", "CH4_SSH_PASSWORD")
AUTHORIZED_NODE_THREAD_CAPS: dict[str, int] = {
    "3389": 224,
    "6002": 68,
    "6001": 56,
}
DEFAULT_MAX_PARALLEL_TOKENS = 32


def effective_max_threads(spec: dict[str, Any]) -> int:
    """Return configured max_total_threads clamped to the node's authorized hard ceiling."""
    node = str(spec.get("node") or spec.get("port") or "unknown")
    configured = int(spec["max_total_threads"])
    _require(configured > 0, f"Invalid max_total_threads={configured} for node {node}.")
    hard_cap = AUTHORIZED_NODE_THREAD_CAPS.get(node)
    return min(configured, hard_cap) if hard_cap is not None else configured


def effective_max_parallel_tokens(spec: dict[str, Any], *, default: int | None = DEFAULT_MAX_PARALLEL_TOKENS) -> int | None:
    """Return configured max_parallel_tokens, falling back to default when omitted."""
    raw = spec.get("max_parallel_tokens")
    if raw is None:
        return default
    tokens = int(raw)
    _require(tokens >= 0, f"Invalid max_parallel_tokens={tokens!r}.")
    return tokens


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _registry_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    override = os.environ.get("MA37B_CLUSTER_NODES_JSON")
    return Path(override) if override else DEFAULT_CLUSTER_NODES_JSON


def load_node_registry(path: str | Path | None = None) -> dict[str, Any]:
    """Load cluster_nodes.json and apply MA37B_* environment overrides."""
    target = _registry_path(path)
    raw = json.loads(target.read_text(encoding="utf-8-sig"))
    nodes_raw = raw.get("nodes")
    _require(isinstance(raw, dict) and isinstance(nodes_raw, dict) and bool(nodes_raw),
             f"Invalid cluster node registry: {target}")
    defaults = copy.deepcopy(raw.get("defaults", {}))
    matlab_ws_override = os.environ.get("MA37B_REMOTE_MATLAB_WS")
    shared_user = os.environ.get("MA37B_SSH_USER")
    nodes: dict[str, dict[str, Any]] = {}
    for node_id, raw_spec in nodes_raw.items():
        node = str(node_id)
        _require(isinstance(raw_spec, dict), f"Invalid spec for node {node}")
        spec = copy.deepcopy(raw_spec)
        spec["node"] = node
        spec["host"] = os.environ.get(f"MA37B_HOST_{node}") or spec.get("host") or defaults.get("host")
        port_raw = os.environ.get(f"MA37B_PORT_{node}")
        port = int(port_raw) if port_raw is not None and port_raw != "" else int(spec.get("port", node))
        _require(1 <= port <= 65535, f"Invalid port {port} for node {node}")
        spec["port"] = port
        spec["username"] = (
            os.environ.get(f"MA37B_USER_{node}")
            or shared_user
            or spec.get("username")
            or defaults.get("username")
        )
        spec.setdefault("default_host_key_policy", defaults.get("default_host_key_policy", "reject"))
        spec.setdefault("local_paramiko_python", defaults.get("local_paramiko_python"))
        remote_roots = dict(spec.get("remote_roots") or {})
        scratch_roots = dict(spec.get("scratch_roots") or {})
        if matlab_ws_override and ("matlab_ws" in remote_roots or node == "6002"):
            remote_roots["matlab_ws"] = matlab_ws_override
        spec["remote_roots"] = remote_roots
        spec["scratch_roots"] = scratch_roots
        nodes[node] = spec
    return {
        "schema": raw.get("schema", "ma37b_cluster_nodes_v1"),
        "defaults": defaults,
        "nodes": nodes,
    }


def get_node_spec(
    node: str,
    *,
    path: str | Path | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    """Return a copy of the node specification, optionally projecting profile root keys."""
    key = str(node)
    nodes = load_node_registry(path)["nodes"]
    _require(key in nodes, f"Unknown compute node: {node}")
    spec = copy.deepcopy(nodes[key])
    if profile is not None:
        if profile in spec["remote_roots"]:
            spec["remote_root"] = spec["remote_roots"][profile]
        if profile in spec["scratch_roots"]:
            spec["remote_scratch_root"] = spec["scratch_roots"][profile]
    return spec


def get_ssh_password(
    env_names: tuple[str, ...] = DEFAULT_PASSWORD_ENVS,
    *,
    pop: bool = False,
) -> str:
    """Read the first non-empty SSH secret from env_names without persisting it."""
    if not env_names:
        raise ValueError("env_names must not be empty.")
    for name in env_names:
        value = os.environ.pop(name, None) if pop else os.environ.get(name)
        if value:
            return value
    if len(env_names) == 1:
        raise RuntimeError(f"Set {env_names[0]} in the process environment.")
    fallbacks = " / ".join(env_names[1:])
    raise RuntimeError(f"Set {env_names[0]} (or {fallbacks}) before remote execution.")


def validate_node_budget(
    node_spec_or_id: str | dict[str, Any],
    jobs: int,
    smp: int,
    *,
    max_workers: int | None = None,
    max_licenses: int | None = None,
    default_max_parallel_tokens: int | None = None,
    path: str | Path | None = None,
) -> dict[str, int]:
    """Validate and compute concurrent workers and total thread count within node caps."""
    spec = get_node_spec(node_spec_or_id, path=path) if isinstance(node_spec_or_id, str) else node_spec_or_id
    node = str(spec.get("node") or spec.get("port") or "unknown")
    for label, val in (("jobs", jobs), ("smp", smp)):
        _require(isinstance(val, int) and not isinstance(val, bool), f"Invalid {label}={val!r} for node {node}.")
    if max_workers is not None:
        _require(isinstance(max_workers, int) and not isinstance(max_workers, bool) and max_workers > 0,
                 f"Invalid max_workers={max_workers!r} for node {node}.")
    if max_licenses is not None:
        _require(isinstance(max_licenses, int) and not isinstance(max_licenses, bool) and max_licenses > 0,
                 f"Invalid max_licenses={max_licenses!r} for node {node}.")
    max_total_threads = effective_max_threads(spec)
    _require(1 <= smp <= max_total_threads, f"Invalid smp={smp} for node {node}.")
    _require(jobs >= 0, "jobs must be nonnegative.")
    cap_workers = int(spec["max_workers"]) if max_workers is None else min(max_workers, int(spec["max_workers"]))
    spec_licenses = spec.get("max_licenses")
    effective_licenses = max_licenses
    if spec_licenses is not None:
        _require(
            isinstance(spec_licenses, int) and not isinstance(spec_licenses, bool) and spec_licenses > 0,
            f"Invalid max_licenses={spec_licenses!r} for node {node}.",
        )
        effective_licenses = spec_licenses if effective_licenses is None else min(effective_licenses, spec_licenses)
    if effective_licenses is not None:
        cap_workers = min(cap_workers, effective_licenses)
    workers = min(jobs, cap_workers, max_total_threads // smp)
    max_tokens = effective_max_parallel_tokens(spec, default=default_max_parallel_tokens)
    if smp > 1 and max_tokens is not None:
        workers = min(workers, max_tokens // smp)
    hard_cap = AUTHORIZED_NODE_THREAD_CAPS.get(node)
    if hard_cap is not None:
        _require(workers * smp <= hard_cap,
                 f"Authorized thread cap ({hard_cap}) exceeded for node {node}: {workers} * {smp}")
    _require(workers * smp <= max_total_threads,
             f"Node {node} thread cap ({max_total_threads}) exceeded: {workers} * {smp}")
    _require(not jobs or workers > 0, f"smp={smp} exceeds budget on node {node}.")
    return {"workers": int(workers), "smp": int(smp), "total_threads": int(workers * smp)}


def open_ssh_client(
    node_spec_or_id: str | dict[str, Any],
    *,
    password: str,
    host_key_policy: str | None = None,
    timeout: int = 30,
    keepalive: int = 30,
    load_system_host_keys: bool = True,
    path: str | Path | None = None,
):
    """Open a Paramiko SSHClient using lazy import and configured or explicit host key policy."""
    import paramiko

    if not password:
        raise RuntimeError("SSH password must be non-empty.")
    spec = get_node_spec(node_spec_or_id, path=path) if isinstance(node_spec_or_id, str) else node_spec_or_id
    resolved_policy = (
        str(spec.get("default_host_key_policy") or "reject").strip().lower()
        if host_key_policy is None
        else str(host_key_policy).strip().lower()
    )
    _require(resolved_policy in ("reject", "auto"), f"Unsupported host_key_policy: {resolved_policy!r}")
    client = paramiko.SSHClient()
    if load_system_host_keys:
        client.load_system_host_keys()
    policy = paramiko.RejectPolicy() if resolved_policy == "reject" else paramiko.AutoAddPolicy()
    client.set_missing_host_key_policy(policy)
    try:
        client.connect(
            spec["host"],
            port=int(spec["port"]),
            username=spec["username"],
            password=password,
            timeout=timeout,
            allow_agent=False,
            look_for_keys=False,
        )
        if keepalive:
            transport = client.get_transport()
            if transport is not None:
                transport.set_keepalive(keepalive)
    except Exception:
        client.close()
        raise
    return client


def sftp_mkdirs(sftp, path: str) -> None:
    """Recursively create POSIX directories over SFTP, tolerating generic OSError for missing dirs."""
    parts = path.split("/")
    current = "/"
    for part in parts:
        if not part:
            continue
        current = posixpath.join(current, part)
        try:
            sftp.stat(current)
        except FileNotFoundError:
            sftp.mkdir(current)
        except OSError:
            # Paramiko on some servers raises generic OSError when a path does not exist.
            try:
                sftp.mkdir(current)
            except OSError:
                sftp.stat(current)


def upload_deck_closure(
    client,
    local_root: Path,
    relative_prefix: str,
    deck_path: Path,
    seen: set[Path] | None = None,
) -> set[Path]:
    """Recursively upload a BDF deck and its INCLUDE dependencies using any client with upload()."""
    root = Path(local_root).resolve()
    deck = Path(deck_path).resolve()
    _require(root == deck or root in deck.parents, f"INCLUDE escaped {root}: {deck}")
    visited = set() if seen is None else seen
    if deck in visited:
        return visited
    visited.add(deck)
    rel = posixpath.join(relative_prefix, deck.relative_to(root).as_posix())
    client.upload(deck, rel)
    if deck.suffix.lower() == ".bdf":
        text = deck.read_text(encoding="ascii", errors="ignore")
        for inc in re.findall(r"INCLUDE\s+'([^']+)'", text, re.I):
            upload_deck_closure(client, root, relative_prefix, deck.parent / inc, visited)
    return visited


class ClusterNodeClient:
    """Context-managed SSH/SFTP client confined to one configured remote root."""

    def __init__(
        self,
        node_spec_or_id: str | dict[str, Any],
        *,
        remote_root: str | None = None,
        password: str | None = None,
        password_env: tuple[str, ...] | str = DEFAULT_PASSWORD_ENVS,
        host_key_policy: str | None = None,
        timeout: int = 30,
        keepalive: int = 30,
        load_system_host_keys: bool = True,
        local_output_guard: Callable[[Path], Path] | None = None,
        path: str | Path | None = None,
    ) -> None:
        spec = get_node_spec(node_spec_or_id, path=path) if isinstance(node_spec_or_id, str) else dict(node_spec_or_id)
        root = remote_root if remote_root is not None else spec.get("remote_root")
        _require(isinstance(root, str) and root.startswith("/"), f"Invalid remote_root: {root!r}")
        normalized_root = posixpath.normpath(root)
        envs = (password_env,) if isinstance(password_env, str) else tuple(password_env)
        secret = password if password is not None else get_ssh_password(envs)
        self.spec = spec
        self.node = str(spec["node"]) if spec.get("node") is not None else None
        self.remote_root = normalized_root
        self.local_output_guard = local_output_guard
        self.client = open_ssh_client(
            spec,
            password=secret,
            host_key_policy=host_key_policy,
            timeout=timeout,
            keepalive=keepalive,
            load_system_host_keys=load_system_host_keys,
        )
        try:
            self.sftp = self.client.open_sftp()
        except Exception:
            self.client.close()
            raise

    def __enter__(self) -> "ClusterNodeClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def remote_path(self, relative: str) -> str:
        """Resolve a relative POSIX path and enforce strict containment under remote_root."""
        _require(isinstance(relative, str) and bool(relative) and "\\" not in relative,
                 f"Invalid relative path: {relative!r}")
        path = PurePosixPath(relative)
        _require(not path.is_absolute() and ".." not in path.parts and str(path) != ".",
                 f"Invalid relative path: {relative}")
        joined = posixpath.normpath(posixpath.join(self.remote_root, str(path)))
        prefix = "/" if self.remote_root == "/" else self.remote_root + "/"
        _require(joined.startswith(prefix), f"Remote path escaped root {self.remote_root}: {relative}")
        return joined

    def command(self, cmd: str, *, timeout: int = 120) -> str:
        """Run a remote command and raise ValueError on nonzero exit status."""
        _, stdout, stderr = self.client.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        label = f"[{self.node}] command failed" if self.node else "Remote command failed"
        detail = f"{err[-1000:]} {out[-500:]}" if self.node else err[-1000:]
        _require(code == 0, f"{label} ({code}): {detail}")
        return out

    def mkdir(self, relative: str) -> None:
        self.command("mkdir -p " + shlex.quote(self.remote_path(relative)))

    def upload(self, local: str | Path, relative: str) -> None:
        src = Path(local).resolve()
        _require(src.is_file(), f"Missing local file: {src}")
        target = self.remote_path(relative)
        self.command("mkdir -p " + shlex.quote(posixpath.dirname(target)))
        tmp = target + ".upload"
        self.sftp.put(str(src), tmp)
        self.sftp.posix_rename(tmp, target)

    def upload_text(self, text: str, relative: str, *, encoding: str = "utf-8") -> None:
        target = self.remote_path(relative)
        self.command("mkdir -p " + shlex.quote(posixpath.dirname(target)))
        tmp = target + ".upload"
        with self.sftp.open(tmp, "wb") as stream:
            stream.write(text.encode(encoding))
        self.sftp.posix_rename(tmp, target)

    def download(self, relative: str, local: str | Path) -> Path:
        dst = Path(local)
        dst = self.local_output_guard(dst) if self.local_output_guard is not None else dst.resolve()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".download")
        self.sftp.get(self.remote_path(relative), str(tmp))
        tmp.replace(dst)
        return dst

    def read_json(self, relative: str) -> Any:
        with self.sftp.open(self.remote_path(relative), "r") as stream:
            return json.loads(stream.read().decode("utf-8"))

    def stat_size(self, relative: str) -> int | None:
        try:
            return int(self.sftp.stat(self.remote_path(relative)).st_size)
        except FileNotFoundError:
            return None

    def upload_deck_closure(
        self,
        local_root: Path,
        relative_prefix: str,
        deck_path: Path,
        seen: set[Path] | None = None,
    ) -> set[Path]:
        """Recursively upload a BDF deck and its INCLUDE dependencies within local_root."""
        return upload_deck_closure(self, local_root, relative_prefix, deck_path, seen)

    def close(self) -> None:
        try:
            self.sftp.close()
        finally:
            self.client.close()
