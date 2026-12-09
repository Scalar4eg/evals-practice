"""Emergency checkpoint sync tool for students (and workshop verification).

Copies reference solutions from solutions/ into the active workspace files
(saving a .bak backup of the current file), or restores starter templates.

Usage:
    python scripts/sync_checkpoint.py --block 2
    python scripts/sync_checkpoint.py --block all
    python scripts/sync_checkpoint.py --restore-starter
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOLUTIONS_DIR = PROJECT_ROOT / "solutions"

BLOCK_MAP: dict[str, list[tuple[str, str]]] = {
    "2": [
        ("block2_metrics.py", "evals/metrics.py"),
        ("block2_judge.py", "evals/judge.py"),
    ],
    "3": [
        ("block3_pareto.py", "evals/analyze_pareto.py"),
    ],
    "4": [
        ("block4_prompts.py", "src/prompts.py"),
        ("block4_metamorphic.py", "tests/test_metamorphic.py"),
    ],
    "5": [
        ("block5_conseca.py", "src/security_conseca.py"),
    ],
}


def apply_block(block_id: str) -> None:
    pairs = BLOCK_MAP[block_id]
    for src_name, rel_dst in pairs:
        src = SOLUTIONS_DIR / src_name
        dst = PROJECT_ROOT / rel_dst
        if not src.exists():
            raise FileNotFoundError(f"Missing reference solution: {src}")
        backup = dst.with_suffix(dst.suffix + ".bak")
        if dst.exists() and not backup.exists():
            shutil.copy2(dst, backup)
        shutil.copy2(src, dst)
        print(f"[Block {block_id}] Synced {rel_dst} <- solutions/{src_name}")


def _restore_from_git(rel_dst: str, dst: Path) -> bool:
    """Restore clean starter file from git HEAD if available."""
    try:
        proc = subprocess.run(
            ["git", "show", f"HEAD:{rel_dst}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=True,
        )
        dst.write_bytes(proc.stdout)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def restore_starter() -> None:
    restored = 0
    for pairs in BLOCK_MAP.values():
        for _, rel_dst in pairs:
            dst = PROJECT_ROOT / rel_dst
            backup = dst.with_suffix(dst.suffix + ".bak")
            if _restore_from_git(rel_dst, dst):
                if backup.exists():
                    backup.unlink()
                print(f"[Restore] Restored clean starter {rel_dst} from git HEAD")
                restored += 1
            elif backup.exists():
                shutil.move(str(backup), str(dst))
                print(f"[Restore] Restored {rel_dst} from {backup.name}")
                restored += 1
    if restored == 0:
        print("No git HEAD or .bak starter backups found.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync workshop checkpoint solutions.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--block", choices=["2", "3", "4", "5", "all"], help="Block solution to sync")
    group.add_argument("--restore-starter", action="store_true", help="Restore starter TODO files from .bak")
    args = parser.parse_args()

    if args.restore_starter:
        restore_starter()
        return 0

    blocks = ["2", "3", "4", "5"] if args.block == "all" else [args.block]
    for b in blocks:
        apply_block(b)
    return 0


if __name__ == "__main__":
    sys.exit(main())
