"""Outcome-blind task-grouped RH20T cfg1 role assignment."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ARCHIVE_SHA256 = "4a3c8e1c1b341563606305c524466c360ae94db434e30c5284a669be39803f99"
ROLE_SALT = "FARC-R5-RH20T-CFG1-ROLE-V2"
ROLE_COUNTS = (
    ("fit", 50),
    ("interval_calibration", 25),
    ("policy_calibration", 32),
    ("locked_evaluation", 15),
)
EXCLUDED_TASKS = {"task_0001", "task_0002"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_task_roles(episodes_path: Path) -> list[dict[str, object]]:
    with Path(episodes_path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    task_episodes = Counter()
    task_blocks: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row["numeric_valid"] != "True" or row["task_id"] in EXCLUDED_TASKS:
            continue
        task_episodes[row["task_id"]] += 1
        task_blocks[row["task_id"]].add(row["task_user_block_id"])
    expected = sum(count for _, count in ROLE_COUNTS)
    if len(task_episodes) != expected:
        raise ValueError(f"expected {expected} eligible tasks, found {len(task_episodes)}")
    ordered = sorted(
        task_episodes,
        key=lambda task: hashlib.sha256(f"{ROLE_SALT}|{task}".encode()).hexdigest(),
    )
    role_by_task = {}
    cursor = 0
    for role, count in ROLE_COUNTS:
        for task in ordered[cursor : cursor + count]:
            role_by_task[task] = role
        cursor += count
    return [
        {
            "task_id": task,
            "role": role_by_task[task],
            "registry_episode_count": task_episodes[task],
            "task_user_block_count": len(task_blocks[task]),
            "role_order_sha256": hashlib.sha256(
                f"{ROLE_SALT}|{task}".encode()
            ).hexdigest(),
        }
        for task in sorted(task_episodes)
    ]


def write_task_roles(
    episodes_path: Path, output_csv: Path, output_manifest: Path
) -> dict[str, object]:
    output_csv = Path(output_csv)
    output_manifest = Path(output_manifest)
    if output_csv.exists() or output_manifest.exists():
        raise FileExistsError("frozen RH20T role artifact already exists")
    report_path = Path(episodes_path).parent / "audit_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("status") != "complete"
        or report.get("archive_sha256") != ARCHIVE_SHA256
        or report.get("compressed_bytes_read") != report.get("archive_size_bytes")
    ):
        raise ValueError("RH20T cache did not pass the frozen source identity gate")
    rows = build_task_roles(episodes_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    observed = Counter(row["role"] for row in rows)
    manifest = {
        "protocol_id": "FARC-R5-RH20T-CFG1-ROLES-V2",
        "source_archive_sha256": ARCHIVE_SHA256,
        "source_episodes_csv_sha256": _sha256(Path(episodes_path)),
        "role_salt": ROLE_SALT,
        "excluded_tasks": sorted(EXCLUDED_TASKS),
        "eligible_task_count": len(rows),
        "role_counts": dict(observed),
        "roles_csv_sha256": _sha256(output_csv),
    }
    output_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest

