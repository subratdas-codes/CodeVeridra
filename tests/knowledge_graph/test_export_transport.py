"""Test-only process transport of existing canonical evidence; no source execution."""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from src.knowledge_graph.consumer_contract import decode_graph_evidence_v1
from src.schemas.repository import CommitRef
from tests.knowledge_graph.test_export import git, repository

WORKER = Path(__file__).resolve().parents[1] / "fixtures/export_transport_worker.py"
MAX_ARTIFACT = 512 * 1024
MAX_REPORT = 256 * 1024
MAX_LOG = 64 * 1024
PROCESS_TIMEOUT = 120
DOMAIN = b"codeveridra.graph-evidence.sha256/1\0"
APP = (
    "from lib import send\r\nif (\r\n    cafe\u0301\r\n):\r\n"
    "    \u00e9 = 0; send(); send()\r\nelif other:\r\n"
    "    send()\r\nelse:\r\n    send()\r\n"
)
LIB = "def send(): pass\r\ndef other(): pass\r\n"
BILLING = (
    "def charge(ready, approved):\n    if ready:\n        if approved:\n"
    "            send()\n\ndef send():\n    pass\n"
)


def read_bounded(path, limit):
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Test output size limit exceeded")
    return data


def save_evidence(folder, metadata, artifact, report, stdout, stderr):
    """Optional external pytest-run evidence, never a repository output."""
    destination = os.environ.get("S73_EVIDENCE_DIR")
    if destination is None:
        return
    dest = Path(destination) / (folder.name + "-" + uuid.uuid4().hex)
    dest.mkdir(parents=True)
    for name, path, limit in (
        ("artifact.graph", artifact, MAX_ARTIFACT),
        ("report.json", report, MAX_REPORT),
        ("stdout.log", stdout, MAX_LOG),
        ("stderr.log", stderr, MAX_LOG),
    ):
        if path.exists() and path.stat().st_size <= limit:
            shutil.copyfile(path, dest / name)
    (dest / "execution.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def kill_owned_worker(process):
    """Terminate only the test-owned launcher tree/group, then reap its root."""
    try:
        if os.name == "nt":
            command = [
                str(Path(os.environ["SystemRoot"]) / "System32/taskkill.exe"),
                "/PID",
                str(process.pid),
                "/T",
                "/F",
            ]
            stopped = subprocess.run(
                command, capture_output=True, timeout=10, check=True
            )
            method = {
                "command": command,
                "native_exit": stopped.returncode,
                "stdout": stopped.stdout.decode(errors="replace"),
            }
        else:
            os.killpg(process.pid, signal.SIGKILL)
            method = {"method": "test_owned_process_group", "signal": "SIGKILL"}
    finally:
        # Never let Popen.__exit__ wait without a bound if tree cleanup fails.
        # Such a failure is still raised; descendant cleanup is not guaranteed.
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
    return method


def worker(
    action,
    root,
    revision,
    folder,
    *,
    profile="default",
    expected=0,
    fault="none",
    seed_symbol="",
    limit=MAX_ARTIFACT,
    artifact=None,
    allowed_root=None,
    timeout=PROCESS_TIMEOUT,
    sleep_ready=False,
    observed=None,
):
    """Bound/reap one trusted worker; no credential object crosses its argv."""
    artifact = artifact or folder / "evidence.graph"
    key = action + "-" + uuid.uuid4().hex
    report = folder / (key + ".json")
    stdout, stderr = folder / (key + ".out"), folder / (key + ".err")
    args = [sys.executable, "-I", "-B"]
    coverage_dir = os.environ.get("S73_COVERAGE_DIR")
    if coverage_dir:
        data = Path(coverage_dir) / (".coverage.worker-" + uuid.uuid4().hex)
        data.parent.mkdir(parents=True, exist_ok=True)
        args += [
            "-m",
            "coverage",
            "run",
            "--branch",
            "--data-file=" + str(data),
            "--include=*export_transport_worker.py,*knowledge_graph/export.py",
        ]
    args += [
        str(WORKER),
        action,
        "--root",
        str(root),
        "--allowed-root",
        str(allowed_root or root),
        "--repo-id",
        revision.repo_id,
        "--commit",
        revision.commit,
        "--profile",
        profile,
        "--artifact",
        str(artifact),
        "--report",
        str(report),
        "--limit",
        str(limit),
        "--seed-symbol",
        seed_symbol,
        "--fault",
        fault,
    ]
    env = {
        k: os.environ[k]
        for k in ("PATH", "SystemRoot", "SystemDrive", "ProgramData", "TEMP", "TMP")
        if k in os.environ
    }
    env.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHON_DOTENV_DISABLED="1")
    start = time.monotonic()
    with (
        stdout.open("wb") as out,
        stderr.open("wb") as err,
        subprocess.Popen(
            args,
            cwd=folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=os.name != "nt",
        ) as process,
    ):
        if observed is not None:
            observed.append(process)
        try:
            if sleep_ready:
                deadline = start + 30
                while not report.exists():
                    if process.poll() is not None:
                        raise RuntimeError("Timeout probe exited before readiness")
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(args, 30)
                    time.sleep(0.01)
                assert json.loads(read_bounded(report, MAX_REPORT))["phase"] == "sleep"
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            termination = kill_owned_worker(process)
            out.flush()
            err.flush()
            save_evidence(
                folder,
                {
                    "command": args,
                    "native_exit": process.returncode,
                    "timeout": True,
                    "pid": process.pid,
                    "reaped": process.poll() is not None,
                    "termination": termination,
                },
                artifact,
                report,
                stdout,
                stderr,
            )
            raise
    output = read_bounded(stdout, MAX_LOG)
    errors = read_bounded(stderr, MAX_LOG)
    metadata = {
        "command": args,
        "native_exit": process.returncode,
        "pid": process.pid,
        "timeout": False,
        "elapsed_seconds": time.monotonic() - start,
    }
    save_evidence(folder, metadata, artifact, report, stdout, stderr)
    if process.returncode != expected:
        raise subprocess.CalledProcessError(process.returncode, args, output, errors)
    data = json.loads(read_bounded(report, MAX_REPORT))
    # Windows venv redirectors can launch a distinct interpreter process. The
    # report PID is diagnostic data, not a portable process/admission credential.
    assert data["pid"] != os.getpid()
    assert process.pid != os.getpid()
    return data


@pytest.fixture(scope="module")
def historical(tmp_path_factory):
    parent = tmp_path_factory.mktemp("s73-history")
    with tempfile.TemporaryDirectory(prefix="owned-", dir=parent) as name:
        folder = Path(name)
        root = folder / "repo"
        marker = folder / "analyzed-code-must-not-run"
        danger = f"__import__('pathlib').Path({str(marker)!r}).write_text('executed')\nraise RuntimeError('source executed')\n"
        pin = repository(root, {"app.py": APP, "lib.py": LIB, "danger.py": danger})
        pin = CommitRef(repo_id="s73/historical", commit=pin.commit)
        (root / "app.py").write_bytes(b"newer_only()\n")
        git(root, "add", "app.py")
        git(root, "commit", "-m", "newer source")
        later = CommitRef(repo_id=pin.repo_id, commit=git(root, "rev-parse", "HEAD"))
        (root / "app.py").write_bytes(b"dirty_only()\n")
        (root / "lib.py").write_bytes(b"def staged_only(): pass\n")
        git(root, "add", "lib.py")
        (root / "untracked.py").write_bytes(b"untracked_only()\n")
        status = git(root, "status", "--porcelain")
        produced = worker("produce", root, pin, folder)
        raw = read_bounded(folder / "evidence.graph", MAX_ARTIFACT)
        yield root, pin, later, produced, raw, marker
        assert git(root, "status", "--porcelain") == status
        assert not marker.exists()
    assert not folder.exists()


@pytest.fixture(scope="module")
def received(historical, tmp_path_factory):
    root, pin, _, produced, raw, _ = historical
    with tempfile.TemporaryDirectory(
        dir=tmp_path_factory.mktemp("s73-receive")
    ) as name:
        folder = Path(name)
        (folder / "evidence.graph").write_bytes(raw)
        report = worker("receive", root, pin, folder)
        assert produced["pid"] != report["pid"]
        return report


def test_distinct_processes_exact_canonical_bytes_fingerprint_and_fresh_admission(
    historical, received
):
    _, pin, _, produced, raw, _ = historical
    wire = json.loads(raw)
    content = json.dumps(
        wire["content"],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    assert (
        hashlib.sha256(DOMAIN + content).hexdigest()
        == produced["fingerprint"]
        == received["fingerprint"]
    )
    assert (
        produced["canonical_sha256"]
        == received["canonical_sha256"]
        == hashlib.sha256(raw).hexdigest()
    )
    assert produced["artifact_bytes"] == received["artifact_bytes"] == len(raw)
    assert produced["producer_invocations"] == received["producer_invocations"] == 1
    assert produced["revision"] == received["revision"] == pin.model_dump(mode="json")
    assert (
        received["canonical_equal"]
        and received["admission_basis"] == "independent_replay"
    )
    assert received["cleaned_up"] and received["closed_admission_rejected"]
    assert received["credential_values_rejected"] == [
        "bytes",
        "decoded",
        "fingerprint",
        "graph",
        "metadata",
    ]


def test_historical_source_and_cross_file_definitions(historical, received):
    root, pin, later, _, _, marker = historical
    assert later.commit != pin.commit
    assert received["sources"][pin.file_id_for("app.py")] == APP
    assert received["sources"][pin.file_id_for("lib.py")] == LIB
    assert {f["path"] for f in received["files"]} == {"app.py", "lib.py", "danger.py"}
    send = next(s for s in received["symbols"] if s["qualified_name"] == "send")
    assert send["location"]["file_id"] == pin.file_id_for("lib.py")
    assert any(
        r["definition_symbol"] == send["symbol_id"] for r in received["occurrences"]
    )
    assert (root / "app.py").read_bytes() == b"dirty_only()\n"
    assert not marker.exists()


def test_same_line_native_identity_unicode_crlf_ordered_guards_and_exact_event_join(
    historical, received
):
    _, pin, _, _, _, _ = historical
    fid = pin.file_id_for("app.py")
    calls = [r for r in received["occurrences"] if r["identity"][:2] == ["calls", fid]]
    assert [r["identity"][2] for r in calls] == [0, 1, 2, 3]
    assert [r["call"]["span"] for r in calls[:2]] == [[5, 12, 5, 18], [5, 20, 5, 26]]
    assert calls[0]["target"] == calls[1]["target"]
    assert calls[0]["guards"][0]["header"] == "if (\r\n    cafe\u0301\r\n):"
    outer, inner = calls[-1]["guards"]
    assert [outer["branch"], inner["branch"]] == ["if_false", "if_false"]
    assert [outer["transition"]["text"], inner["transition"]["text"]] == [
        "elif other:",
        "else:",
    ]
    assert outer["transition"]["next_condition"] == inner["condition"]
    events = [e for e in received["events"] if e["identity"][:2] == ["calls", fid]]
    assert [e["call_anchor"] for e in events] == [r["call"]["span"] for r in calls]
    assert [e["site"] for e in events] == [r["site"] for r in calls]
    assert received["control_flow_complete"] is False


@pytest.mark.parametrize("case", ["billing", "alternatives"])
def test_real_process_billing_and_original_candidate_ordinals(tmp_path, case):
    with tempfile.TemporaryDirectory(dir=tmp_path) as name:
        folder = Path(name)
        root = folder / "repo"
        files = (
            {"billing.py": BILLING}
            if case == "billing"
            else {
                "app.py": "import pkg\nimport missing\n",
                "one/pkg.py": "",
                "two/pkg/leaf.py": "",
            }
        )
        pin = repository(root, files)
        pin = CommitRef(repo_id="s73/" + case, commit=pin.commit)
        options = (
            {"seed_symbol": "charge"}
            if case == "billing"
            else {"profile": "alternatives"}
        )
        produced = worker("produce", root, pin, folder, **options)
        report = worker("receive", root, pin, folder, **options)
        assert (
            produced["pid"] != report["pid"]
            and report["admission_basis"] == "independent_replay"
        )
        assert produced["fingerprint"] == report["fingerprint"]
        if case == "billing":
            assert report["sources"][pin.file_id_for("billing.py")] == BILLING
            (call,) = [r for r in report["occurrences"] if r["identity"][0] == "calls"]
            assert call["site"]["start_line"] == 4
            assert [g["header"] for g in call["guards"]] == [
                "if ready:",
                "if approved:",
            ]
            target = next(
                s for s in report["symbols"] if s["symbol_id"] == call["target"]
            )
            assert (
                target["location"]["start_line"] == 6
                and target["location"]["end_line"] == 7
            )
        else:
            events = report["events"]
            assert [e["candidate_ordinal"] for e in events] == [None, 0, 1, None]
            assert [e["outcome"] for e in events] == [
                "candidates_opened",
                "discovered",
                "unavailable_endpoint",
                "unresolved",
            ]
            assert (
                events[0]["identity"]
                == events[1]["identity"]
                == events[2]["identity"]
                != events[3]["identity"]
            )
            assert events[2]["native_target"] is None
    assert not folder.exists()


@pytest.mark.parametrize("fault", ["revision", "configuration", "root"])
def test_received_bytes_cannot_choose_the_authorized_plan(historical, tmp_path, fault):
    root, pin, later, _, raw, _ = historical
    with tempfile.TemporaryDirectory(dir=tmp_path) as name:
        folder = Path(name)
        (folder / "evidence.graph").write_bytes(raw)
        options = {}
        revision = pin
        if fault == "revision":
            revision = later
        elif fault == "configuration":
            options["profile"] = "strict"
        else:
            other = folder / "other-root"
            other.mkdir()
            options["allowed_root"] = other
        report = worker("receive", root, revision, folder, expected=20, **options)
        assert report["status"] == "rejected" and report["producer_invocations"] == 1
        assert report["trusted_revision"] == revision.model_dump(mode="json")
        assert report["decoded"] and report["cleaned_up"]
        assert "admission_basis" not in report


def seal(wire):
    content = json.dumps(
        wire["content"],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    wire["fingerprint"] = hashlib.sha256(DOMAIN + content).hexdigest()
    return json.dumps(
        wire, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


@pytest.mark.parametrize(
    "fault",
    [
        "malformed",
        "truncated",
        "noncanonical",
        "duplicate_key",
        "invalid_utf8",
        "missing_node",
        "missing_source",
        "inconsistent_header",
    ],
)
def test_structural_corruption_rejects_before_reconstruction(
    historical, tmp_path, fault
):
    root, pin, _, _, raw, _ = historical
    if fault == "malformed":
        raw = b"not JSON"
    elif fault == "truncated":
        raw = raw[:-7]
    elif fault == "noncanonical":
        raw = json.dumps(json.loads(raw), indent=2).encode()
    elif fault == "duplicate_key":
        raw = b'{"fingerprint":"' + b"0" * 64 + b'",' + raw[1:]
    elif fault == "invalid_utf8":
        raw = b"\xff"
    else:
        wire = json.loads(raw)
        content = wire["content"]
        if fault == "missing_node":
            content["nodes"].pop()
        elif fault == "missing_source":
            content["source_texts"].pop(pin.file_id_for("app.py"))
        else:
            content["conditions"][0]["header"]["text"] = "if wrong:"
        raw = seal(wire)
    with tempfile.TemporaryDirectory(dir=tmp_path) as name:
        folder = Path(name)
        (folder / "evidence.graph").write_bytes(raw)
        report = worker("receive", root, pin, folder, expected=20)
        assert report["phase"] == "decode" and not report.get("decoded", False)
        assert report["producer_invocations"] == 0 and report["cleaned_up"]


def test_valid_rehashed_wrong_target_requires_independent_semantic_replay(
    historical, tmp_path
):
    root, pin, _, _, raw, _ = historical
    wire = json.loads(raw)
    other = next(
        s["symbol_id"]
        for s in wire["content"]["symbols"]
        if s["qualified_name"] == "other"
    )
    call = next(
        r
        for r in wire["content"]["records"]
        if r["call"] and r["identity"][:2] == ["calls", pin.file_id_for("app.py")]
    )
    call["native_resolution"]["target_id"] = other
    call["consolidated_resolution"]["selected"]["symbol_id"] = other
    call["shared_value"]["target_id"] = other
    call["representable_target_id"] = other
    altered = seal(wire)
    decode_graph_evidence_v1(altered)  # Explicit structural success, not admission.
    with tempfile.TemporaryDirectory(dir=tmp_path) as name:
        folder = Path(name)
        (folder / "evidence.graph").write_bytes(altered)
        report = worker("receive", root, pin, folder, expected=20)
        assert report["decoded"] and report["phase"] == "full_replay"
        assert report["producer_invocations"] == 1 and report["cleaned_up"]
        assert (
            "canonical content" in report["error"] and "admission_basis" not in report
        )


@pytest.mark.parametrize("action", ["produce", "receive"])
def test_artifact_byte_limit_is_enforced(historical, tmp_path, action):
    root, pin, _, _, raw, _ = historical
    with tempfile.TemporaryDirectory(dir=tmp_path) as name:
        folder = Path(name)
        if action == "receive":
            (folder / "evidence.graph").write_bytes(raw)
        report = worker(action, root, pin, folder, limit=16, expected=20)
        assert "size limit" in report["error"]
        assert report["producer_invocations"] == (1 if action == "produce" else 0)
        if action == "produce":
            assert not (folder / "evidence.graph").exists()
    assert not folder.exists()


def test_receiver_failure_releases_owned_resources(historical, tmp_path):
    root, pin, _, _, raw, _ = historical
    with tempfile.TemporaryDirectory(dir=tmp_path) as name:
        folder = Path(name)
        (folder / "evidence.graph").write_bytes(raw)
        report = worker(
            "receive", root, pin, folder, fault="after-admission", expected=20
        )
        assert report["admission_basis"] == "independent_replay"
        assert report["cleaned_up"] and report["closed_admission_rejected"]
        assert report["error_type"] == "RuntimeError"
    assert not folder.exists()


def test_failed_process_and_artifact_are_cleaned_up(historical, tmp_path):
    root, pin, _, _, _, _ = historical
    with (
        pytest.raises(subprocess.CalledProcessError) as caught,
        tempfile.TemporaryDirectory(dir=tmp_path) as name,
    ):
        folder = Path(name)
        worker("produce", root, pin, folder, fault="after-write")
    assert caught.value.returncode == 20 and not folder.exists()


def test_timeout_kills_reaps_worker_and_removes_temporary_files(historical, tmp_path):
    root, pin, _, _, _, _ = historical
    observed = []
    with (
        pytest.raises(subprocess.TimeoutExpired),
        tempfile.TemporaryDirectory(dir=tmp_path) as name,
    ):
        folder = Path(name)
        worker(
            "produce",
            root,
            pin,
            folder,
            fault="sleep",
            timeout=0.2,
            sleep_ready=True,
            observed=observed,
        )
    assert len(observed) == 1 and observed[0].poll() is not None
    assert not folder.exists()


def test_tree_cleanup_error_still_reaps_root_and_is_not_suppressed(monkeypatch):
    # A direct base-interpreter probe has no venv redirector or descendants.
    # It executes fixed trusted harness code, never analyzed repository source.
    failure = subprocess.TimeoutExpired(["controlled cleanup probe"], 10)

    def fail(*args, **kwargs):
        raise failure

    with subprocess.Popen(
        [sys._base_executable, "-I", "-S", "-c", "import time; time.sleep(60)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=os.name != "nt",
    ) as process:
        if os.name == "nt":
            monkeypatch.setattr(subprocess, "run", fail)
        else:
            monkeypatch.setattr(os, "killpg", fail)
        with pytest.raises(subprocess.TimeoutExpired) as caught:
            kill_owned_worker(process)
        assert caught.value is failure and process.poll() is not None
