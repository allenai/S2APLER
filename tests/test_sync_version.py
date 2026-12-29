"""Check version updates and the complete pre-commit hook's failure boundaries."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import sync_version
from tests.shell_helpers import run_bash


@pytest.mark.parametrize(
    (
        "staged",
        "staged_check_status",
        "version_diff_status",
        "worktree_check_status",
        "sync_status",
        "expected_status",
        "updates",
    ),
    [
        ("README.md", "1", "0", "1", "0", 0, False),
        ("VERSION", "0", "0", "1", "0", 0, False),
        ("VERSION", "1", "1", "1", "0", 1, False),
        ("VERSION", "1", "0", "0", "0", 1, False),
        ("VERSION", "1", "0", "1", "0", 0, True),
        ("VERSION", "1", "0", "1", "9", 9, False),
    ],
    ids=[
        "unrelated-change",
        "already-synchronized-staged",
        "unstaged-version-edits",
        "unstaged-manifest-updates",
        "update-and-stage",
        "sync-failure",
    ],
)
def test_pre_commit_hook_only_stages_successfully_synchronized_targets(
    tmp_path: Path,
    staged: str,
    staged_check_status: str,
    version_diff_status: str,
    worktree_check_status: str,
    sync_status: str,
    expected_status: int,
    updates: bool,
) -> None:
    """Run the whole hook with command boundaries stubbed, never touching real Git."""
    hook = (sync_version.ROOT / ".githooks" / "pre-commit").read_text(encoding="utf-8")
    commands = r"""
git() {
    case "$1" in
        rev-parse) pwd ;;
        diff)
            if [[ "$2" == "--cached" ]]; then
                printf '%s\n' "$STAGED_FILES"
            elif [[ "$2" == "--quiet" ]]; then
                return "$VERSION_DIFF_STATUS"
            else
                return 96
            fi
            ;;
        add) printf '<%s>\n' "${@:2}" > staged-files ;;
        *) return 97 ;;
    esac
}
uv() {
    printf '%s\n' "$*" >> commands
    case "$*" in
        'run --no-project python scripts/sync_version.py --print-targets')
            printf 'VERSION\r\nfolder with spaces/manifest.toml\r\nuv.lock\r\n' ;;
        'run --no-project python scripts/sync_version.py --check --staged') return "$STAGED_CHECK_STATUS" ;;
        'run --no-project python scripts/sync_version.py --check') return "$WORKTREE_CHECK_STATUS" ;;
        'run --no-project python scripts/sync_version.py') return "$SYNC_STATUS" ;;
        'sync --extra dev') return 0 ;;
        'run --active --no-project ruff format scripts/sync_version.py') return 0 ;;
        *) return 98 ;;
    esac
}
"""
    completed = run_bash(
        commands + hook,
        cwd=tmp_path,
        env={
            "STAGED_FILES": staged,
            "STAGED_CHECK_STATUS": staged_check_status,
            "VERSION_DIFF_STATUS": version_diff_status,
            "WORKTREE_CHECK_STATUS": worktree_check_status,
            "SYNC_STATUS": sync_status,
        },
    )
    assert completed.returncode == expected_status, completed.stdout + completed.stderr
    staged_files = tmp_path / "staged-files"
    if updates:
        assert staged_files.read_text().splitlines() == ["<VERSION>", "<folder with spaces/manifest.toml>", "<uv.lock>"]
    else:
        assert not staged_files.exists()
    log = tmp_path / "commands"
    if staged != "VERSION":
        assert not log.exists(), "Unrelated commits must not run version tooling"
    elif staged_check_status == "0":
        assert log.read_text().splitlines() == ["run --no-project python scripts/sync_version.py --check --staged"]
    elif version_diff_status != "0":
        assert log.read_text().splitlines() == ["run --no-project python scripts/sync_version.py --check --staged"]
        assert "unstaged changes" in completed.stderr
    elif worktree_check_status == "0":
        assert log.read_text().splitlines() == [
            "run --no-project python scripts/sync_version.py --check --staged",
            "run --no-project python scripts/sync_version.py --check",
        ]
        assert "staged index is out of sync" in completed.stderr
    elif sync_status != "0":
        assert log.read_text().splitlines()[-1] == "run --no-project python scripts/sync_version.py"
    else:
        assert log.read_text().splitlines() == [
            "run --no-project python scripts/sync_version.py --check --staged",
            "run --no-project python scripts/sync_version.py --check",
            "run --no-project python scripts/sync_version.py --print-targets",
            "run --no-project python scripts/sync_version.py",
            "sync --extra dev",
            "run --active --no-project ruff format scripts/sync_version.py",
        ]


def _write_version_fixture(root: Path) -> None:
    (root / "s2apler_rust").mkdir()
    (root / "VERSION").write_text("0.50.0\n", encoding="utf-8")
    (root / "pyproject.toml").write_text('[project]\nname = "s2apler"\nversion = "0.49.0"\n', encoding="utf-8")
    (root / "s2apler_rust" / "Cargo.toml").write_text(
        "\n".join(
            [
                "[package]",
                'name = "s2apler_rust"',
                'version = "0.49.0"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    (root / "s2apler_rust" / "Cargo.lock").write_text(
        "\n".join(
            [
                "[[package]]",
                'name = "s2apler_rust"',
                'version = "0.49.0"',
                "",
            ]
        ),
        encoding="utf-8",
    )
    (root / "uv.lock").write_text(
        "\n".join(
            [
                "[[package]]",
                'name = "s2apler"',
                'version = "0.49.0"',
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_sync_version_updates_rust_manifests_and_lockfiles(tmp_path: Path) -> None:
    _write_version_fixture(tmp_path)

    with pytest.raises(SystemExit, match="Version mismatch"):
        sync_version.verify_version("0.50.0", root=tmp_path)

    sync_version.sync_version("0.50.0", root=tmp_path)
    sync_version.verify_version("0.50.0", root=tmp_path)

    assert 'version = "0.50.0"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.50.0"' in (tmp_path / "s2apler_rust" / "Cargo.toml").read_text(encoding="utf-8")
    assert 'version = "0.50.0"' in (tmp_path / "s2apler_rust" / "Cargo.lock").read_text(encoding="utf-8")
    assert 'version = "0.50.0"' in (tmp_path / "uv.lock").read_text(encoding="utf-8")


def test_sync_version_spells_prereleases_for_python_and_cargo(tmp_path: Path) -> None:
    _write_version_fixture(tmp_path)

    sync_version.sync_version("0.50.0b1", root=tmp_path)
    sync_version.verify_version("0.50.0b1", root=tmp_path)

    assert 'version = "0.50.0b1"' in (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "0.50.0-beta.1"' in (tmp_path / "s2apler_rust" / "Cargo.toml").read_text(encoding="utf-8")
    assert 'version = "0.50.0-beta.1"' in (tmp_path / "s2apler_rust" / "Cargo.lock").read_text(encoding="utf-8")
    assert 'version = "0.50.0b1"' in (tmp_path / "uv.lock").read_text(encoding="utf-8")

    # The final release replaces the pre-release spelling everywhere.
    sync_version.sync_version("0.50.0", root=tmp_path)
    sync_version.verify_version("0.50.0", root=tmp_path)
    assert 'version = "0.50.0"' in (tmp_path / "s2apler_rust" / "Cargo.toml").read_text(encoding="utf-8")


def test_sync_version_rejects_ambiguous_targets(tmp_path: Path) -> None:
    _write_version_fixture(tmp_path)
    (tmp_path / "s2apler_rust" / "Cargo.toml").write_text(
        '[package]\nname = "s2apler_rust"\nversion = "0.49.0"\nversion = "0.49.0"\n',
        encoding="utf-8",
    )

    with pytest.raises(SystemExit, match="Expected one version match"):
        sync_version.sync_version("0.50.0", root=tmp_path)


def _git(root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        capture_output=True,
        check=True,
    )
    return completed.stdout.strip()


def _init_version_repo(root: Path, version: str = "0.49.0") -> None:
    _write_version_fixture(root)
    (root / "VERSION").write_text(f"{version}\n", encoding="utf-8")
    sync_version.sync_version(version, root=root)
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(
        root,
        "-c",
        "user.name=Local Test",
        "-c",
        "user.email=local@example.invalid",
        "-c",
        "core.hooksPath=disabled",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "baseline",
    )


def test_verify_staged_version_checks_git_index_not_working_tree(tmp_path: Path) -> None:
    _init_version_repo(tmp_path, "0.49.0")

    (tmp_path / "VERSION").write_text("0.50.0b1\n", encoding="utf-8")
    _git(tmp_path, "add", "VERSION")
    sync_version.sync_version("0.50.0b1", root=tmp_path)

    # Working tree matches, but the staged index still holds 0.49.0 manifests.
    sync_version.verify_version("0.50.0b1", root=tmp_path)
    with pytest.raises(SystemExit, match=r"Version mismatch in staged pyproject\.toml"):
        sync_version.verify_staged_version(root=tmp_path)

    _git(tmp_path, "add", "pyproject.toml", "s2apler_rust/Cargo.toml", "s2apler_rust/Cargo.lock", "uv.lock")
    assert sync_version.verify_staged_version(root=tmp_path) == "0.50.0b1"

    # Unstaged working-tree edits must not invalidate an already-consistent index.
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "s2apler"\nversion = "0.99.0"\n', encoding="utf-8")
    assert sync_version.verify_staged_version(root=tmp_path) == "0.50.0b1"


def test_verify_staged_version_rejects_missing_index_target(tmp_path: Path) -> None:
    (tmp_path / "VERSION").write_text("0.50.0\n", encoding="utf-8")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "VERSION")

    with pytest.raises(SystemExit, match=r"Staged file not found in Git index: pyproject\.toml"):
        sync_version.verify_staged_version(root=tmp_path)


def test_sync_version_cli_rejects_staged_without_check() -> None:
    completed = subprocess.run(
        [sys.executable, str(sync_version.ROOT / "scripts" / "sync_version.py"), "--staged"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert completed.returncode != 0
    assert "--staged requires --check" in completed.stderr


def test_pre_commit_hook_end_to_end_checks_staged_index(tmp_path: Path) -> None:
    _init_version_repo(tmp_path, "0.49.0")
    (tmp_path / "scripts").mkdir()
    shutil.copy2(sync_version.ROOT / "scripts" / "sync_version.py", tmp_path / "scripts" / "sync_version.py")
    hook = (sync_version.ROOT / ".githooks" / "pre-commit").read_text(encoding="utf-8")

    uv_stub = f"""
uv() {{
    printf '%s\\n' "$*" >> uv-commands
    case "$*" in
        'run --no-project python '*)
            shift 3
            "{Path(sys.executable).as_posix()}" "$@"
            ;;
        'sync --extra dev') return 0 ;;
        'run --active --no-project ruff format scripts/sync_version.py') return 0 ;;
        *) return 98 ;;
    esac
}}
"""

    def run_hook() -> subprocess.CompletedProcess[str]:
        log = tmp_path / "uv-commands"
        if log.exists():
            log.unlink()
        return run_bash(uv_stub + hook, cwd=tmp_path)

    # 1) Staged VERSION bump with unstaged manifest updates on disk must fail without running uv sync.
    (tmp_path / "VERSION").write_text("0.50.0\n", encoding="utf-8")
    _git(tmp_path, "add", "VERSION")
    sync_version.sync_version("0.50.0", root=tmp_path)
    res = run_hook()
    assert res.returncode == 1, res.stdout + res.stderr
    assert "staged index is out of sync" in res.stderr
    assert "sync --extra dev" not in (tmp_path / "uv-commands").read_text(encoding="utf-8")
    assert _git(tmp_path, "diff", "--cached", "--name-only").splitlines() == ["VERSION"]

    # 2) Unstaged VERSION edit while staged index is out of sync must also fail.
    (tmp_path / "VERSION").write_text("0.51.0\n", encoding="utf-8")
    res = run_hook()
    assert res.returncode == 1, res.stdout + res.stderr
    assert "unstaged changes" in res.stderr
    assert "sync --extra dev" not in (tmp_path / "uv-commands").read_text(encoding="utf-8")

    # 3) Staging the updated manifests hits the fast path with no uv sync.
    (tmp_path / "VERSION").write_text("0.50.0\n", encoding="utf-8")
    _git(tmp_path, "add", "VERSION", "pyproject.toml", "s2apler_rust/Cargo.toml", "s2apler_rust/Cargo.lock", "uv.lock")
    res = run_hook()
    assert res.returncode == 0, res.stdout + res.stderr
    assert (tmp_path / "uv-commands").read_text(encoding="utf-8").splitlines() == [
        "run --no-project python scripts/sync_version.py --check --staged"
    ]

    # 4) Staged VERSION bump with out-of-date manifests on disk syncs and stages every target.
    (tmp_path / "VERSION").write_text("0.51.0\n", encoding="utf-8")
    _git(tmp_path, "add", "VERSION")
    res = run_hook()
    assert res.returncode == 0, res.stdout + res.stderr
    assert "sync --extra dev" in (tmp_path / "uv-commands").read_text(encoding="utf-8")
    assert sync_version.verify_staged_version(root=tmp_path) == "0.51.0"
