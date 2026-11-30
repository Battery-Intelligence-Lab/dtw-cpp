"""
@file _hpc.py
@brief Run a clustering on a SLURM cluster (e.g. Oxford ARC) and bring the labels back.
@details
    A run crosses as one file, job.toml: one ``key = value`` line per key, in the
    grammar ``dtwc_cl --config`` reads, and C++ checks the keys on the cluster as
    it checks any config file. The transport (ssh / rsync / sbatch) is the shell
    wrapper _slurm/slurm_remote.sh, package data found with importlib.resources,
    so an installed wheel needs no source checkout. This module
      1. writes the run directory: job.toml and, for series in memory, input.tsv,
      2. drives the wrapper: submit-job, then status until the job has left the
         queue, then download-cluster,
      3. parses the downloaded NAME_labels.csv into labels in input order.
    The cluster is out of a laptop's reach: tests/python/test_hpc.py runs the
    wrapper against local stand-ins for ssh, rsync and sbatch, and job.toml
    through a local dtwc_cl.
@author Volkan Kumtepeli
@date 30 Jun 2026
"""

import csv
import importlib.resources
import os
import re
import shutil
import subprocess
import tempfile
import time

import numpy as np

# A string as dtwc_cl's config writer quotes it (dtwc/cli/config.cpp
# config_value): these escapes, any other control byte as \u00XX, UTF-8 kept.
_ESCAPES = {"\b": "\\b", "\t": "\\t", "\n": "\\n", "\f": "\\f", "\r": "\\r",
            '"': '\\"', "\\": "\\\\"}


def _toml_value(value):
    """A Config value as a job.toml token: a bool, an integer or a float bare
    (``repr``, the shortest text that reads back to the same double), a string
    quoted."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return '"' + "".join(
        _ESCAPES.get(c) or (f"\\u{ord(c):04x}" if c < " " or c == "\x7f" else c)
        for c in value) + '"'


def _normalize_wait_controls(poll_seconds, timeout_seconds):
    """Validate polling controls before a remote job can be submitted."""
    normalized = []
    for name, value in (("poll_seconds", poll_seconds), ("timeout_seconds", timeout_seconds)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} must be a finite number")
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        if value <= 0.0:
            raise ValueError(f"{name} must be greater than zero")
        normalized.append(value)
    return tuple(normalized)


def write_series_tsv(series, path):
    """Write a list of 1-D series to a tab-delimited file, one series per row.

    Pure data — no header, no id column — matching ``dtwc_cl --skip-cols 0``.
    Ragged series are allowed (rows may differ in length). Values are written
    with ``repr``, the shortest text that reads back to the same double, so an
    HPC run clusters the same numbers as a local one.
    """
    path = str(path)
    with open(path, "w", encoding="utf-8", newline="") as f:
        for s in series:
            f.write("\t".join(repr(float(v)) for v in s))
            f.write("\n")
    return path


def parse_labels_csv(path, n=None):
    """Parse dtwc_cl's ``NAME_labels.csv`` into labels in INPUT order.

    The file has header ``name,cluster`` and a row per series, in dtwc_cl's
    series order. With ``n``, the series are input.tsv's ``n`` rows, which
    dtwc_cl names ``1..n``: the mapping is by name, ``labels[i] =
    cluster_of[str(i + 1)]``, whatever the row order, and a series absent from
    the file raises KeyError. Without ``n`` (a file read on the cluster, whose
    series a folder or Parquet file names its own way), the labels keep the
    rows' order.
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if n is None:
        return np.array([int(row["cluster"]) for row in rows], dtype=np.int64)
    mapping = {str(row["name"]).strip(): int(row["cluster"]) for row in rows}
    labels = np.empty(n, dtype=np.int64)
    for i in range(n):
        labels[i] = mapping[str(i + 1)]          # KeyError if a series is missing
    return labels


def parse_medoids_csv(path):
    """Parse dtwc_cl's ``NAME_medoids.csv`` (``cluster,medoid_index,medoid_name``)
    into 0-based medoid indices ordered by cluster id."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["cluster"]))
    return np.array([int(r["medoid_index"]) for r in rows], dtype=np.int64)


def _job_id(job_id):
    """``job_id`` as the decimal text of a Slurm job ID, else ValueError."""
    job_id = str(job_id)
    if re.fullmatch(r"[1-9][0-9]*", job_id) is None:
        raise ValueError("job_id must be a positive decimal Slurm job ID")
    return job_id


def _output_of(completed):
    """What a wrapper run printed: stdout, then stderr."""
    return (completed.stdout or "") + (completed.stderr or "")


def slurm_wrapper_path():
    """The SLURM wrapper shipped in this package; ``cluster_generic.slurm`` is beside it."""
    return str(importlib.resources.files("dtwcpp") / "_slurm" / "slurm_remote.sh")


def gpu_request(gpu_device=None):
    """The sbatch arguments that ask SLURM for a GPU of type ``gpu_device``
    (``None``: any GPU of compute capability 8.0 or newer), from
    _slurm/gpu_devices.txt, the table slurm_remote.sh reads too. A type below
    the CUDA floor, or one the table does not name, is a DeviceError."""
    from dtwcpp import DeviceError
    text = (importlib.resources.files("dtwcpp") / "_slurm" / "gpu_devices.txt").read_text(
        encoding="utf-8")
    rows = {fields[0]: fields[1:] for fields in map(str.split, text.splitlines())
            if len(fields) >= 3 and not fields[0].startswith("#")}
    types = ", ".join(t for t, (_, *request) in rows.items() if t != "*" and request != ["-"])
    name = "*" if gpu_device is None else str(gpu_device).lower()
    if name not in rows or (name == "*") != (gpu_device is None):
        raise DeviceError(f"gpu_device={gpu_device!r} is not a GPU type SLURM can be "
                          f"asked for: {types}.")
    capability, *request = rows[name]
    if request == ["-"]:
        raise DeviceError(f"gpu_device={gpu_device!r} has CUDA compute capability "
                          f"{capability}, below the 8.0 DTWC++ needs: ask for {types}.")
    return request


def _find_bash():
    """Return a working bash executable path (preferring Git Bash over WSL stubs on Windows)."""
    if os.name != "nt":
        return shutil.which("bash")

    candidates = []
    seen = set()

    def add(path):
        if path:
            norm = os.path.normcase(os.path.abspath(path))
            if norm not in seen and os.path.isfile(path):
                seen.add(norm)
                candidates.append(path)

    git = shutil.which("git")
    if git:
        git_root = os.path.dirname(os.path.dirname(os.path.abspath(git)))
        add(os.path.join(git_root, "bin", "bash.exe"))
        add(os.path.join(git_root, "usr", "bin", "bash.exe"))

    for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")):
        if base:
            add(os.path.join(base, "Git", "bin", "bash.exe"))
            add(os.path.join(base, "Git", "usr", "bin", "bash.exe"))
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        add(os.path.join(local_app_data, "Programs", "Git", "bin", "bash.exe"))
        add(os.path.join(local_app_data, "Programs", "Git", "usr", "bin", "bash.exe"))

    sys_root = os.path.normcase(os.path.abspath(os.environ.get("SystemRoot", r"C:\Windows")))
    wsl_stub = os.path.join(sys_root, "system32", "bash.exe")
    deferred = []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        cand = os.path.join(entry, "bash.exe")
        if os.path.normcase(os.path.abspath(cand)) == wsl_stub:
            deferred.append(cand)
        else:
            add(cand)
    add(shutil.which("bash"))
    for cand in deferred:
        add(cand)

    for cand in candidates:
        try:
            probe = subprocess.run(
                [cand, "-c", "uname -s"], check=False, capture_output=True, text=True, timeout=10,
            )
        except OSError:
            continue
        if probe.returncode == 0 and probe.stdout.strip():
            return cand
    return None


class SlurmRemoteRunner:
    """Thin wrapper around the packaged slurm_remote.sh (ssh + rsync + sbatch).

    ``repo_root`` is the project directory: it holds ``.env`` and receives
    ``results/``. It need not be a source checkout.
    """

    def __init__(self, repo_root):
        self.repo_root = os.path.abspath(str(repo_root))
        self.wrapper = slurm_wrapper_path()

    def preflight(self):
        """Refuse, before anything is written or sent, a device='hpc' this
        machine cannot drive: no bash, no wrapper, or no .env."""
        from dtwcpp import DeviceError
        if _find_bash() is None:
            raise DeviceError(
                "device='hpc' needs bash: on Windows install Git Bash (ships ssh + rsync)."
            )
        if not os.path.isfile(self.wrapper):
            raise DeviceError(
                f"SLURM wrapper not found: {self.wrapper}. The dtwcpp install is "
                "incomplete; reinstall the package."
            )
        if not os.path.isfile(os.path.join(self.repo_root, ".env")):
            raise DeviceError(
                f"Missing .env in {self.repo_root} (the working directory, or "
                "DTWC_REPO_ROOT). Create it with SLURM_USER, SLURM_HOST and "
                "SLURM_REMOTE_BASE; scripts/slurm/env.example in a source "
                "checkout is a template."
            )

    def _run(self, *args, timeout=None):
        # The wrapper resolves its project directory from DTWC_REPO_ROOT; pass
        # ours so an ambient value cannot point it at another .env.
        bash = _find_bash() or "bash"
        return subprocess.run([bash, self.wrapper, *args],
                              cwd=self.repo_root, capture_output=True, text=True,
                              env={**os.environ, "DTWC_REPO_ROOT": self.repo_root},
                              timeout=timeout)

    def submit_job(self, rundir, *, device="cpu", gpu_device=None):
        """Submit the run directory ``rundir`` (relative to the project
        directory) and return its SLURM job ID. ``device="gpu"`` asks for a GPU:
        one of type ``gpu_device``, else any the CUDA floor allows."""
        request = [] if device != "gpu" else (
            ["--gpu-device", gpu_device] if gpu_device else ["--gpu"])
        res = self._run("submit-job", rundir, *request)
        out = _output_of(res)
        if res.returncode != 0:
            raise RuntimeError(
                f"submit-job failed (exit {res.returncode}).\n"
                f"Wrapper output:\n{out or '<empty>'}"
            )
        m = re.search(r"Job ID:\s*(\d+)", out)
        if not m:
            raise RuntimeError(
                f"submit-job returned no Job ID (exit {res.returncode}). Check that "
                f".env has the right SLURM_USER/SLURM_HOST, that ssh to the cluster works, "
                f"and that a build exists there ('slurm_remote.sh build').\n"
                f"Wrapper output:\n{out or '<empty>'}"
            )
        return m.group(1)

    def wait(self, job_id, *, poll_seconds=20, timeout_seconds=86400):
        poll_seconds, timeout_seconds = _normalize_wait_controls(
            poll_seconds, timeout_seconds,
        )
        job_id = _job_id(job_id)
        expired = f"job {job_id} exceeded the {timeout_seconds:g}s timeout"
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(expired)
            try:
                status = self._run("status", timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(
                    f"status check for job {job_id} exceeded the "
                    f"{timeout_seconds:g}s timeout"
                ) from exc
            if status.returncode != 0:
                out = _output_of(status)
                raise RuntimeError(
                    f"status failed (exit {status.returncode}) while waiting for "
                    f"job {job_id}.\nWrapper output:\n{out or '<empty>'}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(expired)
            active = re.search(
                rf"(?m)^\s*{re.escape(job_id)}(?:\s|$)", status.stdout or "",
            )
            if active is None:
                return
            sleep_seconds = min(poll_seconds, deadline - time.monotonic())
            if sleep_seconds <= 0:
                raise TimeoutError(expired)
            time.sleep(sleep_seconds)

    def download_labels(self, name, job_id):
        """Download job ``job_id``'s labels; return the local ``<name>_labels.csv``."""
        job_id = _job_id(job_id)
        result = self._run("download-cluster", job_id)
        if result.returncode != 0:
            out = _output_of(result)
            raise RuntimeError(
                f"download-cluster failed (exit {result.returncode}) for job "
                f"{job_id}.\nWrapper output:\n{out or '<empty>'}"
            )
        labels = os.path.join(self.repo_root, "results", "slurm",
                              f"cluster_{job_id}", f"{name}_labels.csv")
        if not os.path.isfile(labels):
            raise FileNotFoundError(
                f"job {job_id} wrote no labels ({labels} is missing after the "
                f"download): dtwc_cl's messages are in logs/cluster_{job_id}.err "
                "under SLURM_REMOTE_BASE/src on the cluster, which "
                "'slurm_remote.sh download' fetches."
            )
        return labels


def cluster_on_hpc(data, config, keys, *, device="hpc", gpu_device=None,
                   poll_seconds=20, timeout_seconds=86400, repo_root=None,
                   runner=None, upload_input=False, return_details=False):
    """Cluster ``data`` by ``config`` on a SLURM cluster; return the labels in input order
    (or a details dict including medoids, report, and result_dir when ``return_details=True``).

    ``data`` is a :class:`dtwcpp.Dataset`. A path names a file on the cluster,
    read there and never here, so it is absolute unless ``upload_input=True``
    stages a local file/folder into the job directory; series in memory travel as
    input.tsv. job.toml holds the input, ``n-clusters``, ``name``, ``device``
    (``gpu`` for ``"hpc:gpu"``), a path's ``skip-rows``, ``skip-cols`` and
    ``delimiter`` when set, and the Config keys named in ``keys``, the ones the
    caller gave: a key not given is not written, so the cluster's dtwc_cl
    applies its own default. An ``"hpc:gpu"`` run asks SLURM for a GPU of type
    ``gpu_device`` (:func:`gpu_request`) and runs the build made for it.

    The project directory (``repo_root``, else ``$DTWC_REPO_ROOT``, else the
    working directory) holds ``.env`` and receives ``results/``. The cluster
    needs a build, made once from a source checkout with
    ``bash scripts/slurm/slurm_remote.sh upload`` and then ``build``.
    """
    from dtwcpp import InvalidInput
    gpu = device.strip().lower() == "hpc:gpu"
    if gpu_device is not None:
        gpu_device = str(gpu_device).lower()
    if gpu:
        gpu_request(gpu_device)  # an unknown or too old type: refused here
    poll_seconds, timeout_seconds = _normalize_wait_controls(
        poll_seconds, timeout_seconds,
    )
    name = config.name or data.name
    # The run's files on the cluster are <name>_labels.csv, ... in its results
    # directory, downloaded by that file name: a name must stay a file name.
    if name in ("", ".", "..") or "/" in name or "\\" in name:
        raise InvalidInput(
            f"cluster: device='hpc' names the run's files <name>_labels.csv, ..., so "
            f"name must be a file name, without '/' or '\\'; got {name!r}.")
    if data._ndim > 1:  # dtwc_cl takes ndim from an Arrow IPC file's metadata only
        raise InvalidInput(
            f"cluster: device='hpc' cannot send ndim={data._ndim}: job.toml has no ndim, so the "
            "cluster's dtwc_cl would read each series as one univariate series of its channels "
            "interleaved. Cluster multivariate series locally (an Arrow IPC file that records its "
            "ndim needs none here).")
    series = None
    staged_local_path = None
    staged_rel_name = None
    if data.is_path:
        raw_path = os.fspath(data.source)
        if upload_input and not os.path.exists(raw_path):  # staged from this machine
            raise FileNotFoundError(f"cluster: upload_input=True sends {raw_path!r} from this machine, "
                                    "and it does not exist here.")
        if upload_input:
            staged_local_path = raw_path
            if os.path.isdir(raw_path):
                staged_rel_name = "input_data"
            else:
                ext = os.path.splitext(raw_path)[1]
                staged_rel_name = "input" + ext
            items = [("input", staged_rel_name)]
        else:
            source = raw_path.replace("\\", "/")
            if not source.startswith("/"):
                raise InvalidInput(
                    f"cluster: device='hpc' reads '{source}' on the cluster; give its "
                    "absolute path there.")
            items = [("input", source)]
    else:
        series = data.as_series()  # load() has dropped skip_rows and skip_cols
        # Problem::cluster()'s guards, which the cluster would meet only after the queue.
        if not series:
            raise InvalidInput("cluster: dataset is empty.")
        if config.n_clusters > len(series):
            raise InvalidInput("cluster: k must not exceed the number of series.")
        items = [("input", "input.tsv")]
    items += [("n-clusters", config.n_clusters), ("name", name),
              ("device", "gpu" if gpu else "cpu")]
    if data.is_path:
        items += [(key, value) for key, value in (
            ("skip-rows", data.skip_rows), ("skip-cols", data.skip_cols),
            ("delimiter", data.delimiter)) if value]
    if data.dtype != "float64":  # a path or input.tsv is read in it on the cluster
        items.append(("dtype", data.dtype))
    items += [(key.replace("_", "-"), getattr(config, key))
              for key in keys if key != "name"]

    repo_root = repo_root or os.environ.get("DTWC_REPO_ROOT", os.getcwd())
    runner = runner or SlurmRemoteRunner(repo_root)
    runner.preflight()
    runs = os.path.join(repo_root, "results", "hpc")
    os.makedirs(runs, exist_ok=True)
    rundir = tempfile.mkdtemp(prefix="job.", dir=runs)  # one per run: no shared path
    try:
        if series is not None:
            write_series_tsv(series, os.path.join(rundir, "input.tsv"))
        elif staged_local_path is not None:
            dst = os.path.join(rundir, staged_rel_name)
            if os.path.isdir(staged_local_path):
                shutil.copytree(staged_local_path, dst)
            else:
                shutil.copy2(staged_local_path, dst)
        with open(os.path.join(rundir, "job.toml"), "w", encoding="utf-8",
                  newline="\n") as f:
            f.writelines(f"{key} = {_toml_value(value)}\n" for key, value in items)
    except Exception:
        shutil.rmtree(rundir, ignore_errors=True)
        raise

    # Relative to the project directory, so Git Bash's rsync cannot read
    # 'C:/...' as host:path.
    job_id = runner.submit_job(
        os.path.relpath(rundir, repo_root).replace(os.sep, "/"),
        device="gpu" if gpu else "cpu", gpu_device=gpu_device)
    runner.wait(job_id, poll_seconds=poll_seconds, timeout_seconds=timeout_seconds)
    labels_path = os.fspath(runner.download_labels(name, job_id))
    # The cluster ran its own copy and the labels are back; a file the copy kept
    # read-only (copy2) may stay behind rather than fail a finished run.
    shutil.rmtree(rundir, ignore_errors=True)
    parsed_labels = parse_labels_csv(labels_path, None if series is None else len(series))
    if not return_details:
        return parsed_labels
    result_dir = os.path.dirname(labels_path)
    medoids_path = os.path.join(result_dir, f"{name}_medoids.csv")
    report_path = os.path.join(result_dir, f"{name}_report.txt")
    medoids = parse_medoids_csv(medoids_path) if os.path.isfile(medoids_path) else None
    report = None
    if os.path.isfile(report_path):
        with open(report_path, encoding="utf-8") as rf:
            report = rf.read()
    return {
        "labels": parsed_labels,
        "medoids": medoids,
        "report": report,
        "result_dir": result_dir,
    }
