#!/usr/bin/env python3
"""Reproduce the ROP release offline from its frozen records.

Run ``python3 -I code/replay.py`` from the repository root.  The replay checks the
file inventory, replays every archived model call through the strict parsers,
rebuilds every evidence report from the frozen rankings and reader records,
rescores the trace-deletion calls, and runs the reference evaluator on the
synthetic fixtures.  It uses no credentials, network access, or model calls.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from collections import Counter
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile
from typing import Any, BinaryIO
import zipfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/ARTIFACT_MANIFEST.json"
AUTHORITY = ROOT / "data/generated/ccr_reviewer_authority.zip"
PRIMARY_HOSTED_CALL_ARCHIVE = (
    ROOT / "data/generated/ccr_primary_hosted_call_archive.zip"
)
RETRIEVER_CONFIG = (
    ROOT / "configs/hybridqa_retriever_sensitivity_v1.yaml"
)
PRIMARY_HOSTED_LEDGER_AUDIT = ROOT / "data/evidence/primary_hosted_call_ledger_audit.json"
PRIMARY_HOSTED_CALL_ARCHIVE_REPORT = (
    ROOT / "data/evidence/primary_hosted_call_archive.json"
)
PRIMARY_ANSWER_DETAILS = (
    ROOT
    / "data/results/released/hybridqa_natural_v3/answer_confirmatory/details.jsonl"
)
PRIMARY_BRIDGE_DETAILS = (
    ROOT
    / "data/results/released/hybridqa_natural_v2/bridge_confirmatory/details.jsonl"
)
PRIMARY_REWRITE_DETAILS = (
    ROOT
    / "data/results/released/hybridqa_natural_v3/query_rewrite_confirmatory/details.jsonl"
)
RETURNED_OBJECT_PRESERVATION_SCHEMA_MEMBER = (
    "code/contracts/returned_object_preservation.schema.json"
)
RETURNED_OBJECT_PRESERVATION_HARD_EXAMPLE_MEMBER = (
    "code/contracts/examples/returned_object_preservation.hard.json"
)
RETURNED_OBJECT_PRESERVATION_EVALUATOR_MEMBER = (
    "code/contracts/evaluate_returned_object_preservation.py"
)
RETURNED_OBJECT_PRESERVATION_KERNEL_MEMBER = (
    "code/contracts/returned_object_preservation_kernel.py"
)
RETURNED_OBJECT_PRESERVATION_FIXTURE_PREFIX = (
    "code/contracts/fixtures/prospective_v1"
)
RETURNED_OBJECT_PRESERVATION_CASES_MEMBER = (
    RETURNED_OBJECT_PRESERVATION_FIXTURE_PREFIX + "/cases.json"
)
RETURNED_OBJECT_PRESERVATION_EXPECTED_LEDGER_MEMBER = (
    RETURNED_OBJECT_PRESERVATION_FIXTURE_PREFIX + "/expected_ledger.json"
)
RETURNED_OBJECT_PRESERVATION_KERNEL_CASES_MEMBER = (
    RETURNED_OBJECT_PRESERVATION_FIXTURE_PREFIX + "/kernel_cases.json"
)
RETURNED_OBJECT_PRESERVATION_KERNEL_EXPECTED_LEDGER_MEMBER = (
    RETURNED_OBJECT_PRESERVATION_FIXTURE_PREFIX
    + "/kernel_expected_ledger.json"
)
RETURNED_OBJECT_PRESERVATION_FIXTURE_MEMBERS = (
    "all_manifest.json",
    "all_run_envelope.json",
    "cases.json",
    "config.json",
    "dotted_id_manifest.json",
    "dotted_id_run_envelope.json",
    "expected_ledger.json",
    "hard_manifest.json",
    "hard_run_envelope.json",
    "identity_witness.json",
    "invalid_manifest.json",
    "invalid_run_envelope.json",
    "kernel_cases.json",
    "kernel_expected_ledger.json",
    "policy_hard.json",
    "policy_soft.json",
    "population.json",
    "population_dotted.json",
    "population_invalid_manifest.json",
    "population_invalid_run_envelope.json",
    "prompt.txt",
    "resolver.json",
    "returned_component.py",
    "run_pass.json",
    "set_all_manifest.json",
    "set_all_run_envelope.json",
    "set_manifest.json",
    "set_run_envelope.json",
    "soft_manifest.json",
    "soft_run_envelope.json",
    "witness_manifest.json",
    "witness_run_envelope.json",
)
RETURNED_OBJECT_PRESERVATION_SCHEMA_SHA256 = (
    "1787f662673ef768265848e2e61b7b445387020a10c162e383c79218cf0b7d62"
)
RETURNED_OBJECT_PRESERVATION_HARD_EXAMPLE_SHA256 = (
    "74259add4804927f0f5b6f9f4fae82678b7638cd355b74fd71733fac2ff7bb78"
)
RETURNED_OBJECT_PRESERVATION_EVALUATOR_SHA256 = (
    "1b5fd5a9581a72677bff9f67af036cc81c63492ff716c880e2e80065a1ddf33f"
)
RETURNED_OBJECT_PRESERVATION_KERNEL_SHA256 = (
    "1fc5584f070735173d6954a534e2a784c5aad4d9cb0383e3b95198b6cd186c17"
)
RETURNED_OBJECT_PRESERVATION_CASES_SHA256 = (
    "4460b19eef288951d4f4ee1fceb5608b12a2ec619bb8bb508a6214d52ff586bc"
)
RETURNED_OBJECT_PRESERVATION_EXPECTED_LEDGER_SHA256 = (
    "5f1434663c986aea0494e595595c364537f38d5ed09b11552618cca061ac5bc1"
)
RETURNED_OBJECT_PRESERVATION_KERNEL_CASES_SHA256 = (
    "108c39e4e34341da91201ee533a74ca2dfcf029d84105d9bcc40a4a594527488"
)
RETURNED_OBJECT_PRESERVATION_KERNEL_EXPECTED_LEDGER_SHA256 = (
    "2d4769b53cb88d9c92f21c5f593745e7b03ad8d4a65afe43378fe4c5d3c846ed"
)
RETURNED_OBJECT_PRESERVATION_FIXTURE_TREE_SHA256 = (
    "ba878e8262599242dce160f9737440d3d4cc4a82be0251bf8c6a1834fb5e7be7"
)
EXCLUDED_DIRECTORIES = frozenset(
    {".git", ".github", ".pytest_cache", ".venv", "__pycache__"}
)
EXCLUDED_NAMES = frozenset({".DS_Store", "Thumbs.db", "desktop.ini"})
RECORDED_PATH_PREFIXES = (
    ("code/configs/experiments/", "configs/"),
    ("code/src/ccr/", "code/ccr/"),
    ("scripts/", "code/analysis/"),
)
RETRIEVER_CONFIG_SHA256 = (
    "54b0801f4b6244807599b8936117b2435c9b7f1eba15095cea1d804d63f9eadc"
)
FORBIDDEN_CONTENT = (
    ("work" + "ing/").encode(),
    ("rebut" + "tal/").encode(),
    ("iter" + "ations/").encode(),
)
UNIX_ABSOLUTE_PATH_PATTERN = re.compile(
    rb"(?ix)(?:^|[\s\"'=:(])"
    rb"/(?:users|home|root|content|private|tmp|var|etc|opt|srv|mnt|media|volumes)"
    rb"(?:/|\b)"
)
FILE_URI_PREFIX = ("file" + "://").encode()
HOME_PATH_PREFIX = ("~" + "/").encode()
WINDOWS_DRIVE_PATTERN = re.compile(rb"(?i)(?<![A-Za-z0-9_])[A-Za-z]:[/\\]")
WORKSPACE_METADATA_PATTERN = re.compile(
    rb"(?i)(?:^|[\s\"'=:(])\.[a-z0-9._-]{1,128}[/\\]"
    rb"(?:attachments|worktrees|projects|sessions)(?:[/\\]|\b)"
)
EMAIL_PATTERN = re.compile(
    rb"(?i)[a-z0-9._%+\-]{1,64}@[a-z0-9.\-]{1,255}\.[a-z]{2,24}"
)
PRIVATE_SCAN_CHUNK_BYTES = 1024 * 1024
PRIVATE_SCAN_OVERLAP_BYTES = max(
    max(len(token) for token in FORBIDDEN_CONTENT),
    256,
    64 + 1 + 255 + 1 + 24,
) - 1


class VerificationError(RuntimeError):
    """Raised when a reviewer-artifact invariant fails."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _returned_object_fixture_tree_sha256(root: Path) -> str:
    """Hash the exact path/size/digest inventory of every shipped fixture byte."""

    rows: list[dict[str, Any]] = []
    for name in RETURNED_OBJECT_PRESERVATION_FIXTURE_MEMBERS:
        path = root / name
        if not path.is_file():
            raise VerificationError(
                f"returned-object preservation fixture member missing: {name}"
            )
        rows.append(
            {
                "path": name,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = (
        json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def contains_private_material(payload: bytes) -> bool:
    lowered = payload.lower()
    return (
        any(token in lowered for token in FORBIDDEN_CONTENT)
        or UNIX_ABSOLUTE_PATH_PATTERN.search(payload) is not None
        or FILE_URI_PREFIX in lowered
        or HOME_PATH_PREFIX in payload
        or WINDOWS_DRIVE_PATTERN.search(payload) is not None
        or WORKSPACE_METADATA_PATTERN.search(payload) is not None
        or EMAIL_PATTERN.search(payload) is not None
    )


def stream_contains_private_material(
    handle: BinaryIO,
    *,
    chunk_bytes: int = PRIVATE_SCAN_CHUNK_BYTES,
) -> bool:
    if chunk_bytes < 1:
        raise ValueError("privacy-scan chunk size must be positive")
    overlap = b""
    while True:
        chunk = handle.read(chunk_bytes)
        if not chunk:
            break
        window = overlap + chunk
        lowered = window.lower()
        if (
            any(token in lowered for token in FORBIDDEN_CONTENT)
            or UNIX_ABSOLUTE_PATH_PATTERN.search(window) is not None
            or FILE_URI_PREFIX in lowered
            or HOME_PATH_PREFIX in window
            or WINDOWS_DRIVE_PATTERN.search(window) is not None
            or WORKSPACE_METADATA_PATTERN.search(window) is not None
            or EMAIL_PATTERN.search(window) is not None
        ):
            return True
        overlap = window[-PRIVATE_SCAN_OVERLAP_BYTES:]
    return False


def safe_relative(path: str) -> bool:
    value = PurePosixPath(path)
    return bool(path) and not value.is_absolute() and ".." not in value.parts


def load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"cannot read JSON {path.relative_to(ROOT)}") from exc


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON member names instead of silently taking the last."""

    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON member: {key}")
        result[key] = value
    return result


def _load_strict_json(path: Path) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        try:
            label = path.relative_to(ROOT)
        except ValueError:
            label = path
        raise VerificationError(f"cannot read strict JSON {label}") from exc


def _json_equal(left: Any, right: Any) -> bool:
    """JSON equality that does not conflate booleans and integers."""

    return type(left) is type(right) and left == right


def _json_schema_errors(
    instance: Any, schema: Any, *, path: str = "$"
) -> list[str]:
    """Validate the dependency-free JSON Schema subset used by the contract.

    The public artifact intentionally has no third-party runtime dependency.
    The tracked schema uses only the keywords implemented here; its exact hash
    is independently locked below.
    """

    if not isinstance(schema, dict):
        return [f"{path}: schema node is not an object"]
    errors: list[str] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        type_checks = {
            "object": lambda value: isinstance(value, dict),
            "string": lambda value: isinstance(value, str),
            "integer": lambda value: type(value) is int,
            "boolean": lambda value: type(value) is bool,
        }
        check = type_checks.get(expected_type)
        if check is None:
            errors.append(f"{path}: unsupported schema type {expected_type!r}")
        elif not check(instance):
            errors.append(f"{path}: expected {expected_type}")

    if "const" in schema and not _json_equal(instance, schema["const"]):
        errors.append(f"{path}: value differs from const")
    if "enum" in schema and not any(
        _json_equal(instance, candidate) for candidate in schema["enum"]
    ):
        errors.append(f"{path}: value is not in enum")

    if isinstance(instance, str):
        pattern = schema.get("pattern")
        if pattern is not None:
            try:
                matched = re.search(pattern, instance) is not None
            except (re.error, TypeError) as exc:
                return [f"{path}: invalid schema pattern: {exc}"]
            if not matched:
                errors.append(f"{path}: string does not match pattern")

    if type(instance) is int and "minimum" in schema:
        if instance < schema["minimum"]:
            errors.append(f"{path}: integer is below minimum")

    if isinstance(instance, dict):
        required = schema.get("required", [])
        if not isinstance(required, list) or any(
            not isinstance(key, str) for key in required
        ):
            errors.append(f"{path}: schema required list is invalid")
        else:
            for key in required:
                if key not in instance:
                    errors.append(f"{path}: missing required member {key!r}")

        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            errors.append(f"{path}: schema properties is invalid")
        else:
            for key, subschema in properties.items():
                if key in instance:
                    errors.extend(
                        _json_schema_errors(
                            instance[key], subschema, path=f"{path}.{key}"
                        )
                    )
            if schema.get("additionalProperties") is False:
                for key in sorted(set(instance) - set(properties)):
                    errors.append(f"{path}: unexpected member {key!r}")

    for index, subschema in enumerate(schema.get("allOf", [])):
        errors.extend(
            _json_schema_errors(instance, subschema, path=f"{path}.allOf[{index}]")
        )

    if "anyOf" in schema:
        matches = [
            not _json_schema_errors(instance, subschema, path=path)
            for subschema in schema["anyOf"]
        ]
        if not any(matches):
            errors.append(f"{path}: no anyOf branch matched")

    if "oneOf" in schema:
        matches = sum(
            not _json_schema_errors(instance, subschema, path=path)
            for subschema in schema["oneOf"]
        )
        if matches != 1:
            errors.append(f"{path}: expected one oneOf match, observed {matches}")

    if "not" in schema and not _json_schema_errors(instance, schema["not"], path=path):
        errors.append(f"{path}: forbidden schema matched")

    if "if" in schema:
        condition_matches = not _json_schema_errors(instance, schema["if"], path=path)
        branch = "then" if condition_matches else "else"
        if branch in schema:
            errors.extend(_json_schema_errors(instance, schema[branch], path=path))
    return errors


def validate_returned_object_preservation_manifest(
    document: Any, schema: Any | None = None
) -> None:
    """Apply the tracked contract schema without a package or network lookup."""

    if schema is None:
        schema = _load_strict_json(
            ROOT / RETURNED_OBJECT_PRESERVATION_SCHEMA_MEMBER
        )
    errors = _json_schema_errors(document, schema)
    if errors:
        raise VerificationError(
            "returned-object preservation manifest is invalid: " + errors[0]
        )


def _require_contract_rejection(
    document: Any, schema: Any, *, label: str
) -> None:
    try:
        validate_returned_object_preservation_manifest(document, schema)
    except VerificationError:
        return
    raise VerificationError(f"returned-object contract accepted {label}")


def verify_returned_object_preservation_contract() -> str:
    """Validate the versioned schema, hard example, and activation boundary."""

    schema_path = ROOT / RETURNED_OBJECT_PRESERVATION_SCHEMA_MEMBER
    example_path = ROOT / RETURNED_OBJECT_PRESERVATION_HARD_EXAMPLE_MEMBER
    if (
        not schema_path.is_file()
        or not example_path.is_file()
    ):
        raise VerificationError(
            "returned-object preservation schema or hard example is missing"
        )
    if (
        sha256_file(schema_path)
        != RETURNED_OBJECT_PRESERVATION_SCHEMA_SHA256
        or sha256_file(example_path)
        != RETURNED_OBJECT_PRESERVATION_HARD_EXAMPLE_SHA256
    ):
        raise VerificationError("returned-object preservation contract hash changed")

    schema = _load_strict_json(schema_path)
    example = _load_strict_json(example_path)
    if (
        not isinstance(schema, dict)
        or schema.get("$schema")
        != "https://json-schema.org/draft/2020-12/schema"
        or schema.get("$id")
        != "urn:ccr:returned-object-preservation-contract:v1"
        or "$ref" in json.dumps(schema, ensure_ascii=False)
    ):
        raise VerificationError("returned-object preservation schema identity changed")
    validate_returned_object_preservation_manifest(example, schema)

    for field in ("population", "resolver", "returned_set", "retention"):
        mutated = copy.deepcopy(example)
        del mutated[field]
        _require_contract_rejection(
            mutated, schema, label=f"hard declaration without {field}"
        )
    for field in ("source_field", "type", "namespace"):
        mutated = copy.deepcopy(example)
        del mutated["selection"][field]
        _require_contract_rejection(
            mutated, schema, label=f"hard declaration without selection.{field}"
        )

    for mode in ("soft", "open"):
        nonapplicable = copy.deepcopy(example)
        nonapplicable["selection"] = {"mode": mode}
        for field in ("population", "resolver", "returned_set", "retention"):
            del nonapplicable[field]
        validate_returned_object_preservation_manifest(nonapplicable, schema)
        conflicting = copy.deepcopy(nonapplicable)
        conflicting["resolver"] = copy.deepcopy(example["resolver"])
        _require_contract_rejection(
            conflicting, schema, label=f"{mode} declaration with hard resolver"
        )

    witness = copy.deepcopy(example)
    del witness["selection"]["source_field"]
    witness["selection"]["identity_witness"] = {
        "witness_version": "rop-identity-witness/v1",
        "source_field": "selector.identity_witness",
        "artifact_locator": "resolver/identity-witness.json",
        "artifact_sha256": "1" * 64,
        "decoding": "bound_exact_inverse_map",
        "record_binding": "sha256_canonical_json",
        "authentication_basis": "trusted_producer_record_binding",
    }
    validate_returned_object_preservation_manifest(witness, schema)
    conflicting_identity_source = copy.deepcopy(witness)
    conflicting_identity_source["selection"]["source_field"] = (
        "selector.selected_link"
    )
    _require_contract_rejection(
        conflicting_identity_source,
        schema,
        label="hard declaration with raw key and identity witness",
    )

    for field in ("can_activate", "can_override_manifest"):
        mutated = copy.deepcopy(example)
        mutated["authority"]["natural_language_prompt"][field] = True
        _require_contract_rejection(
            mutated, schema, label=f"natural-language prompt {field}"
        )

    for field, value in (
        ("chronology_basis", "self_asserted_untrusted"),
        ("log_provenance_basis", "untrusted_log"),
        ("hash_scope", "proves_chronology"),
        ("adversarial_producer_resistance", True),
    ):
        mutated = copy.deepcopy(example)
        mutated["authority"]["manifest_authority"][field] = value
        _require_contract_rejection(
            mutated, schema, label=f"overstated trust field {field}"
        )

    all_retention = copy.deepcopy(example)
    all_retention["retention"]["quantifier"] = "all"
    validate_returned_object_preservation_manifest(all_retention, schema)
    expected_verdicts = {
        "total_verdicts": True,
        "declaration_invalid": "DECLARATION_INVALID",
        "soft_or_open": "NOT_APPLICABLE",
        "selected_key_invalid": "SELECTOR_ERROR",
        "selected_key_unresolvable": "RESOLUTION_ERROR",
        "returned_id_log_missing_or_malformed": "UNVERIFIABLE",
        "retention_satisfied": "PASS",
        "retention_violated": "FAIL",
        "ledger_policy": "retain_every_record",
        "metric_denominator": "hard_resolvable_verifiable_only",
    }
    if example.get("verdict_policy") != expected_verdicts:
        raise VerificationError("returned-object total-verdict policy changed")
    expected_run_policy = {
        "profile_version": "rop-run-profile/v1",
        "invalid_declaration_or_population": "RUN_INVALID",
        "expected_hard_record_failed": "RUN_FAIL",
        "expected_hard_record_missing_or_unverifiable": "RUN_UNVERIFIABLE",
        "all_expected_hard_records_passed": "RUN_PASS",
        "soft_or_open": "NOT_APPLICABLE",
        "status_histogram": "always",
        "eligible_expected_coverage": "eligible_over_expected",
        "diagnostic_pass_fraction": "PASS/(PASS+FAIL)",
        "diagnostic_is_conformance_verdict": False,
    }
    if example.get("run_policy") != expected_run_policy:
        raise VerificationError("returned-object strict run policy changed")
    return "returned_object_preservation_contract_validation"


def verify_returned_object_preservation_evaluator() -> str:
    """Replay the prospective fixture through the public pure evaluator."""

    evaluator_path = ROOT / RETURNED_OBJECT_PRESERVATION_EVALUATOR_MEMBER
    kernel_path = ROOT / RETURNED_OBJECT_PRESERVATION_KERNEL_MEMBER
    cases_path = ROOT / RETURNED_OBJECT_PRESERVATION_CASES_MEMBER
    expected_path = ROOT / RETURNED_OBJECT_PRESERVATION_EXPECTED_LEDGER_MEMBER
    kernel_cases_path = ROOT / RETURNED_OBJECT_PRESERVATION_KERNEL_CASES_MEMBER
    kernel_expected_path = (
        ROOT / RETURNED_OBJECT_PRESERVATION_KERNEL_EXPECTED_LEDGER_MEMBER
    )
    exact_hashes = {
        evaluator_path: RETURNED_OBJECT_PRESERVATION_EVALUATOR_SHA256,
        kernel_path: RETURNED_OBJECT_PRESERVATION_KERNEL_SHA256,
        cases_path: RETURNED_OBJECT_PRESERVATION_CASES_SHA256,
        expected_path: RETURNED_OBJECT_PRESERVATION_EXPECTED_LEDGER_SHA256,
        kernel_cases_path: RETURNED_OBJECT_PRESERVATION_KERNEL_CASES_SHA256,
        kernel_expected_path: (
            RETURNED_OBJECT_PRESERVATION_KERNEL_EXPECTED_LEDGER_SHA256
        ),
    }
    for path, expected in exact_hashes.items():
        if not path.is_file() or sha256_file(path) != expected:
            raise VerificationError(
                "returned-object preservation executable fixture hash changed"
            )
    fixture_root = ROOT / RETURNED_OBJECT_PRESERVATION_FIXTURE_PREFIX
    if (
        _returned_object_fixture_tree_sha256(fixture_root)
        != RETURNED_OBJECT_PRESERVATION_FIXTURE_TREE_SHA256
    ):
        raise VerificationError(
            "returned-object preservation transitive fixture tree changed"
        )

    spec = importlib.util.spec_from_file_location(
        "_ccr_returned_object_preservation_evaluator", evaluator_path
    )
    if spec is None or spec.loader is None:
        raise VerificationError("cannot load returned-object preservation evaluator")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        report = module.evaluate_bundle(cases_path)
        replayed = module.canonical_json_bytes(report)
        kernel_report = module.evaluate_kernel_bundle(kernel_cases_path)
        kernel_replayed = module.canonical_json_bytes(kernel_report)
    except Exception as exc:
        raise VerificationError(
            f"returned-object preservation fixture replay failed: {exc}"
        ) from exc
    if replayed != expected_path.read_bytes():
        raise VerificationError("returned-object preservation ledger replay changed")
    if kernel_replayed != kernel_expected_path.read_bytes():
        raise VerificationError("returned-object preservation kernel replay changed")
    if (
        kernel_report.get("status") != "complete"
        or kernel_report.get("kernel_version")
        != "rop-preservation-kernel/v1"
        or kernel_report.get("kernel_sha256")
        != RETURNED_OBJECT_PRESERVATION_KERNEL_SHA256
        or kernel_report.get("is_conformance_verdict") is not False
        or kernel_report.get("case_count") != 6
        or kernel_report.get("verdict_counts")
        != {
            "SELECTOR_ERROR": 1,
            "RESOLUTION_ERROR": 1,
            "UNVERIFIABLE": 1,
            "PASS": 2,
            "FAIL": 1,
        }
        or any(
            row.get("is_conformance_verdict") is not False
            for row in kernel_report.get("cases", [])
        )
    ):
        raise VerificationError("returned-object preservation kernel boundary changed")
    if (
        report.get("status") != "complete"
        or report.get("record_count") != 15
        or report.get("run_count") != 12
        or report.get("verdict_counts")
        != {
            "DECLARATION_INVALID": 1,
            "NOT_APPLICABLE": 1,
            "SELECTOR_ERROR": 2,
            "RESOLUTION_ERROR": 2,
            "UNVERIFIABLE": 1,
            "PASS": 6,
            "FAIL": 2,
        }
    ):
        raise VerificationError("returned-object preservation verdict coverage changed")
    rows = report.get("records")
    if not isinstance(rows, list) or sum(
        row.get("eligible_for_metric") is True for row in rows
    ) != 8:
        raise VerificationError("returned-object preservation denominator changed")

    schema = _load_strict_json(
        ROOT / RETURNED_OBJECT_PRESERVATION_SCHEMA_MEMBER
    )
    for name in (
        "hard_manifest.json",
        "all_manifest.json",
        "set_manifest.json",
        "set_all_manifest.json",
        "dotted_id_manifest.json",
        "soft_manifest.json",
        "population_invalid_manifest.json",
        "witness_manifest.json",
    ):
        validate_returned_object_preservation_manifest(
            _load_strict_json(fixture_root / name), schema
        )
    _require_contract_rejection(
        _load_strict_json(fixture_root / "invalid_manifest.json"),
        schema,
        label="tracked invalid prospective fixture",
    )

    by_case = {row.get("case_id"): row for row in rows}
    if (
        by_case.get("hard_any_alias_pass", {}).get("verdict") != "PASS"
        or by_case.get("prompt_cannot_activate_soft", {}).get("verdict")
        != "NOT_APPLICABLE"
        or by_case.get("hard_all_members_pass", {}).get("verdict") != "PASS"
        or by_case.get("hard_all_members_fail", {}).get("verdict") != "FAIL"
        or by_case.get("hard_key_set_any_accepts_one_object", {}).get("verdict")
        != "PASS"
        or by_case.get(
            "hard_key_set_all_accepts_one_complete_object", {}
        ).get("verdict")
        != "PASS"
        or by_case.get(
            "hard_key_set_all_accepts_singleton_alternative", {}
        ).get("verdict")
        != "PASS"
        or by_case.get(
            "hard_lossless_witness_pass_without_raw_key", {}
        ).get("verdict")
        != "PASS"
        or by_case.get(
            "hard_lossless_witness_binding_mismatch", {}
        ).get("verdict")
        != "SELECTOR_ERROR"
        or by_case.get(
            "hard_lossless_witness_unknown_value", {}
        ).get("verdict")
        != "RESOLUTION_ERROR"
    ):
        raise VerificationError(
            "returned-object preservation authority or retention semantics changed"
        )
    if report.get("run_status_counts") != {
        "RUN_INVALID": 4,
        "RUN_FAIL": 1,
        "RUN_UNVERIFIABLE": 3,
        "RUN_PASS": 3,
        "NOT_APPLICABLE": 1,
    }:
        raise VerificationError("returned-object strict run aggregation changed")
    runs = report.get("runs")
    if not isinstance(runs, list) or any(
        not {
            "status_histogram",
            "eligible_expected_coverage",
            "diagnostic_pass_fraction",
        }
        <= set(row)
        or row.get("diagnostic_pass_fraction", {}).get(
            "is_conformance_verdict"
        )
        is not False
        for row in runs
    ):
        raise VerificationError("returned-object run diagnostics changed")
    by_run = {row.get("run_id"): row for row in runs}
    dotted_pass = by_run.get("dotted_record_id_run_pass", {})
    dotted_duplicate = by_run.get("dotted_record_id_run_duplicate", {})
    dotted_missing = by_run.get("dotted_record_id_run_missing", {})
    witness_pass = by_run.get("lossless_witness_run_pass", {})
    invalid_precedence = by_run.get(
        "strict_run_invalid_precedes_record_fail", {}
    )
    if (
        dotted_pass.get("run_status") != "RUN_PASS"
        or dotted_pass.get("population_binding", {}).get("record_id_field")
        != "identity.record_key"
        or [
            row.get("record_id") for row in dotted_pass.get("records", [])
        ]
        != ["run_alpha", "run_beta"]
        or dotted_duplicate.get("run_status") != "RUN_INVALID"
        or dotted_duplicate.get("duplicate_record_ids") != ["run_alpha"]
        or dotted_duplicate.get("missing_record_ids") != ["run_beta"]
        or dotted_missing.get("run_status") != "RUN_UNVERIFIABLE"
        or dotted_missing.get("missing_record_ids") != ["run_beta"]
        or witness_pass.get("run_status") != "RUN_PASS"
        or invalid_precedence.get("run_status") != "RUN_INVALID"
        or invalid_precedence.get("status_histogram", {}).get("FAIL") != 1
    ):
        raise VerificationError(
            "returned-object population record-ID field semantics changed"
        )
    return "returned_object_preservation_executable_fixture"


def verify_manifest() -> dict[str, Any]:
    document = load_json(MANIFEST)
    if not isinstance(document, dict) or document.get("status") != "complete":
        raise VerificationError("artifact manifest status is not complete")
    rows = document.get("members")
    if not isinstance(rows, list) or not rows:
        raise VerificationError("artifact manifest has no members")
    declared: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"bytes", "path", "sha256"}:
            raise VerificationError("artifact manifest row schema changed")
        path = row["path"]
        if not isinstance(path, str) or not safe_relative(path) or path in declared:
            raise VerificationError(f"invalid or duplicate manifest path: {path!r}")
        if type(row["bytes"]) is not int or row["bytes"] < 0:
            raise VerificationError(f"invalid byte count for {path}")
        digest = row["sha256"]
        if not isinstance(digest, str) or len(digest) != 64:
            raise VerificationError(f"invalid SHA-256 for {path}")
        declared[path] = row

    actual: set[str] = set()
    for path in ROOT.rglob("*"):
        relative_parts = path.relative_to(ROOT).parts
        if EXCLUDED_DIRECTORIES.intersection(relative_parts):
            continue
        if path.name in EXCLUDED_NAMES:
            continue
        relative = path.relative_to(ROOT).as_posix()
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise VerificationError(f"artifact contains symlink: {relative}")
        if path.is_file() and relative != "data/manifests/ARTIFACT_MANIFEST.json":
            actual.add(relative)
    if actual != set(declared):
        missing = sorted(set(declared) - actual)
        extra = sorted(actual - set(declared))
        raise VerificationError(
            f"artifact member set differs; missing={missing}, extra={extra}"
        )
    for name, row in declared.items():
        path = ROOT / name
        if path.stat().st_size != row["bytes"]:
            raise VerificationError(f"byte count changed: {name}")
        if sha256_file(path) != row["sha256"]:
            raise VerificationError(f"SHA-256 changed: {name}")
    return {"member_count": len(declared), "status": "verified"}


def verify_no_private_material() -> dict[str, int]:
    files_checked = 0
    nested_members_checked = 0
    for path in release_files(ROOT):
        relative = path.relative_to(ROOT).as_posix()
        if contains_private_material(relative.encode()):
            raise VerificationError(f"private token in artifact path: {relative}")
        if path in {
            AUTHORITY,
            PRIMARY_HOSTED_CALL_ARCHIVE,
        }:
            with zipfile.ZipFile(path) as nested_archive:
                for info in nested_archive.infolist():
                    if contains_private_material(info.filename.encode()):
                        raise VerificationError(
                            f"private token in authority path: {info.filename}"
                        )
                    with nested_archive.open(info) as member:
                        if stream_contains_private_material(member):
                            raise VerificationError(
                                f"private token in authority member: {info.filename}"
                            )
                    nested_members_checked += 1
        else:
            with path.open("rb") as handle:
                if stream_contains_private_material(handle):
                    raise VerificationError(
                        f"private token in artifact member: {relative}"
                    )
        files_checked += 1
    return {
        "files_checked": files_checked,
        "nested_archive_members_checked": nested_members_checked,
    }


def compare_bytes(observed: Path, expected: Path, label: str) -> None:
    if observed.read_bytes() != expected.read_bytes():
        raise VerificationError(f"{label} replay differs from frozen evidence")


def pretty_json_bytes(document: Any) -> bytes:
    return (json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _subprocess_environment(env: dict[str, str] | None = None) -> dict[str, str]:
    environment = os.environ.copy()
    if env is not None:
        environment.update(env)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=_subprocess_environment(env),
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        detail = (completed.stderr or completed.stdout)[-4000:]
        raise VerificationError(f"command failed: {' '.join(command)}\n{detail}")



def release_files(root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.name not in EXCLUDED_NAMES
            and not EXCLUDED_DIRECTORIES.intersection(path.relative_to(root).parts)
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    )

def _current_path_for(member: str) -> str:
    for recorded, current in RECORDED_PATH_PREFIXES:
        if member.startswith(recorded):
            return current + member[len(recorded):]
    return member


def _read_artifact_member(member: str) -> bytes:
    """Read one manifest-verified member without permitting path escape."""

    if not isinstance(member, str) or not safe_relative(member):
        raise VerificationError(f"unsafe artifact member path: {member!r}")
    root = ROOT.resolve()
    path = ROOT.joinpath(*PurePosixPath(_current_path_for(member)).parts)
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise VerificationError(f"cannot read artifact member: {member}") from exc
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise VerificationError(f"invalid artifact member: {member}")
    try:
        return resolved.read_bytes()
    except OSError as exc:
        raise VerificationError(f"cannot read artifact member: {member}") from exc


def verify_hybridqa_bm25_reconstruction_contract() -> str:
    """Bind the public-source reconstruction witness without rebuilding 418 MB."""

    script_path = ROOT / "code/analysis/reconstruct_hybridqa_bm25.py"
    evidence_path = ROOT / "data/evidence/hybridqa_bm25_reconstruction.json"
    if not script_path.is_file() or not evidence_path.is_file():
        raise VerificationError("BM25 reconstruction script or evidence is missing")
    spec = importlib.util.spec_from_file_location(
        "_ccr_hybridqa_bm25_reconstruction", script_path
    )
    if spec is None or spec.loader is None:
        raise VerificationError("cannot load BM25 reconstruction script")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
        report = load_json(evidence_path)
        if not isinstance(report, dict):
            raise VerificationError("BM25 reconstruction evidence schema changed")
        expected_report = module.reconstruction_report(
            report.get("reconstructed_output"), script_path
        )
        if report != expected_report:
            raise VerificationError("BM25 reconstruction evidence contract changed")
        if evidence_path.read_bytes() != module.pretty_bytes(expected_report):
            raise VerificationError("BM25 reconstruction evidence bytes changed")
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError(
            f"BM25 reconstruction contract binding failed: {exc}"
        ) from exc

    source = report.get("source_contract", {})
    frozen = report.get("frozen_output", {})
    reconstructed = report.get("reconstructed_output", {})
    known_good_runtime = report.get("known_good_rebuild_runtime")
    runtime_acceptance = report.get("rebuild_runtime_acceptance")
    if (
        report.get("status")
        != "verified_exact_public_source_reconstruction"
        or report.get("schema_version") != 2
        or report.get("path_free") is not True
        or report.get("model_calls") != 0
        or report.get("api_calls") != 0
        or report.get("byte_identical_to_frozen_database") is not True
        or report.get("byte_identical_to_frozen_manifest") is not True
        or reconstructed != frozen
        or source.get("repository") != "wenhuchen/WikiTables-WithLinks"
        or source.get("commit")
        != "dc066e1a6d5281511d8b73a6107d5ad2824cc2b2"
        or source.get("raw_json_files") != 15_316
        or source.get("curated_json_files") != 15_314
        or source.get("excluded_files")
        != [
            "2014_Malaysia_Premier_League_0.json",
            "2014_Malaysia_Premier_League_1.json",
        ]
        or source.get("case_variant_filenames_retained_distinctly") is not True
        or known_good_runtime
        != {
            "python": {"implementation": "CPython", "version": "3.14.5"},
            "sqlite": {
                "version": "3.53.1",
                "database_page_size_bytes": 4_096,
                "compile_options": {
                    "count": 53,
                    "canonicalization": (
                        "lexicographically sorted option strings encoded as "
                        "UTF-8 canonical JSON"
                    ),
                    "canonical_sha256": (
                        "99d80fee03818112b412ae76c1b334602ab6b6de6899610155a90a043ed5bbbc"
                    ),
                },
            },
            "platform": "macOS-26.5.2-arm64-arm-64bit-Mach-O",
        }
        or runtime_acceptance
        != {
            "frozen_output_exact_bytes_observed_in_known_good_runtime": True,
            "cross_environment_portability_claimed": False,
            "other_runtime_pass_condition": (
                "all frozen output byte counts and SHA-256 identities match "
                "exactly"
            ),
        }
    ):
        raise VerificationError("BM25 reconstruction witness declaration changed")

    identifier_report = load_json(
        ROOT / "data/evidence/identifier_aware_executor_audit.json"
    )
    if not isinstance(identifier_report, dict):
        raise VerificationError("identifier-aware evidence schema changed")
    source_database = identifier_report.get("inputs", {}).get(
        "source_bm25_database", {}
    )
    cross_binding = {
        "database_bytes": "bytes",
        "database_sha256": "sha256",
        "document_count": "document_count",
        "source_file_count": "source_file_count",
        "source_inventory_sha256": "source_inventory_sha256",
        "internal_manifest_bytes": "manifest_bytes",
        "internal_manifest_sha256": "manifest_sha256",
    }
    for reconstruction_key, identifier_key in cross_binding.items():
        if frozen.get(reconstruction_key) != source_database.get(identifier_key):
            raise VerificationError(
                "BM25 reconstruction and identifier-aware database bindings differ: "
                f"{reconstruction_key}"
            )

    manifest_member = (
        "data/results/released/hybridqa_natural_v1/"
        "bm25_v1/index_manifest.json"
    )
    manifest_payload = _read_artifact_member(manifest_member)
    if (
        len(manifest_payload) != frozen.get("manifest_bytes")
        or hashlib.sha256(manifest_payload).hexdigest()
        != frozen.get("manifest_sha256")
    ):
        raise VerificationError("released BM25 manifest identity changed")
    try:
        manifest = json.loads(manifest_payload)
    except json.JSONDecodeError as exc:
        raise VerificationError("released BM25 manifest is invalid JSON") from exc
    released_manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")
    if (
        manifest_payload != released_manifest_bytes
        or len(module.canonical_bytes(manifest))
        != frozen.get("internal_manifest_bytes")
        or hashlib.sha256(module.canonical_bytes(manifest)).hexdigest()
        != frozen.get("internal_manifest_sha256")
        or manifest.get("index_version") != "hybridqa-sqlite-fts5-v1"
        or manifest.get("status") != "complete"
        or manifest.get("source_file_count") != frozen.get("source_file_count")
        or manifest.get("document_count") != frozen.get("document_count")
        or manifest.get("duplicate_link_count")
        != frozen.get("duplicate_link_count")
        or manifest.get("source_inventory_sha256")
        != frozen.get("source_inventory_sha256")
    ):
        raise VerificationError("released BM25 manifest contract changed")
    return "hybridqa_bm25_reconstruction_contract_binding"


def replay_sensitivity() -> str:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "code")]
    )
    program = (
        "import json; from experiments.analyze_retriever_sensitivity import build; "
        "print(json.dumps(build(), ensure_ascii=False, sort_keys=True))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        env=_subprocess_environment(environment),
        capture_output=True,
        text=True,
    )
    if completed.returncode:
        raise VerificationError(
            "retriever-sensitivity replay failed\n" + completed.stderr[-4000:]
        )
    observed = json.loads(completed.stdout)
    expected = load_json(
        ROOT
        / "data/results/released/hybridqa_natural_v3_retriever_sensitivity_v1/analysis.json"
    )
    if observed != expected:
        raise VerificationError("retriever-sensitivity replay differs from release")
    return "retriever_sensitivity"


def replay_authority(directory: Path) -> list[str]:
    if not AUTHORITY.is_file():
        return []
    qwen = directory / "qwen_core_promotion"
    run(
        [
            sys.executable,
            "-I",
            "-B",
            "code/analysis/promote_qwen_core.py",
            "--archive",
            str(AUTHORITY),
            "--output-dir",
            str(qwen),
        ]
    )
    for name in ("items.jsonl", "manifest.json", "summary.json"):
        compare_bytes(
            qwen / name,
            ROOT / "data/evidence/qwen_core_promotion" / name,
            f"Qwen {name}",
        )
    broad = directory / "broad_dev_audit.json"
    run(
        [
            sys.executable,
            "-I",
            "-B",
            "code/analysis/recompute_broad_dev_audit.py",
            "--archive",
            str(AUTHORITY),
            "--output",
            str(broad),
        ]
    )
    compare_bytes(broad, ROOT / "data/evidence/broad_dev_audit.json", "broad audit")
    return ["qwen_core_promotion", "broad_dev_audit"]


# Evidence reports rebuilt from manifest-verified release members.  Each entry
# names the report, the script that rebuilds it, whether that script records its
# own path, and whether it serializes through its ``identity`` helper module.
MEMBER_REPORTS = (
    ("delivery_stack_audit", "recompute_delivery_stack_audit.py", False, False),
    ("bm25_omission_taxonomy", "recompute_bm25_omission_taxonomy.py", False, False),
    ("mismatch_overlap_analysis", "recompute_mismatch_overlap.py", False, True),
    ("mismatch_stack_cutoffs", "recompute_mismatch_stack_cutoffs.py", False, True),
    (
        "lossy_query_target_divergence",
        "recompute_lossy_query_target_divergence.py",
        True,
        False,
    ),
    (
        "full_cohort_stack_decisions",
        "recompute_full_cohort_stack_decisions.py",
        False,
        True,
    ),
    (
        "mismatch_ordering_robustness",
        "recompute_mismatch_ordering_robustness.py",
        False,
        True,
    ),
    (
        "mismatch_preservation_gap_uncertainty",
        "recompute_mismatch_preservation_gap_uncertainty.py",
        False,
        True,
    ),
    (
        "mismatch_metric_inversion_uncertainty",
        "recompute_mismatch_metric_inversion_uncertainty.py",
        False,
        True,
    ),
    ("answer_associations", "recompute_answer_associations.py", False, True),
    (
        "qwen_decoded_id_replication",
        "recompute_qwen_decoded_id_replication.py",
        True,
        False,
    ),
    ("transfer_scope_audit", "recompute_transfer_scope_audit.py", False, False),
)


def _load_module(relative: str, name: str) -> Any:
    path = ROOT / relative
    if not path.is_file():
        raise VerificationError(f"replay script is missing: {relative}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise VerificationError(f"cannot load replay script: {relative}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replay_member_report(
    name: str, script: str, records_script_path: bool, identity_serializer: bool
) -> str:
    """Rebuild one evidence report from release members and compare its bytes."""

    relative = f"code/analysis/{script}"
    try:
        module = _load_module(relative, f"_rop_{name}")
        if records_script_path:
            report = module.build_report_from_members(
                _read_artifact_member, script_path=ROOT / relative
            )
        else:
            report = module.build_report_from_members(_read_artifact_member)
        serializer = module.identity if identity_serializer else module
        observed = serializer.canonical_json_bytes(report)
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError(f"{name} replay failed: {exc}") from exc
    if observed != (ROOT / f"data/evidence/{name}.json").read_bytes():
        raise VerificationError(f"{name} rebuild differs from the released report")
    return name


def build_primary_hosted_ledger_audit(archive_report: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the hosted-call ledger summary from the answer ledger and archive replay."""

    status_counts: Counter[str] = Counter()
    valid_counts: Counter[str] = Counter()
    cells: Counter[str] = Counter()
    keys: set[tuple[str, str, str]] = set()
    upstream: list[dict[str, str]] = []
    rows = 0
    with PRIMARY_ANSWER_DETAILS.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                raise VerificationError("blank answer-ledger row")
            row = json.loads(line)
            rows += 1
            key = (row.get("model"), row.get("question_id"), row.get("condition"))
            if key in keys:
                raise VerificationError(f"duplicate answer-ledger cell: {key}")
            keys.add(key)
            status_counts[str(row.get("status"))] += 1
            valid_counts[str(row.get("valid_json")).lower()] += 1
            cells[f"{row.get('model')}/{row.get('condition')}"] += 1
            if row.get("status") == "upstream_invalid":
                upstream.append(
                    {
                        "condition": row.get("condition"),
                        "item_id": row.get("question_id"),
                        "model": row.get("model"),
                    }
                )
    upstream.sort(key=lambda item: (item["model"], item["item_id"], item["condition"]))
    coverage = archive_report["coverage"]
    issued_answers = coverage["issued_by_experiment"]["answer"]
    if status_counts.get("succeeded", 0) != issued_answers:
        raise VerificationError("answer ledger and call archive disagree on issued answers")
    if len(upstream) != coverage["unissued_answer_cells"]:
        raise VerificationError("answer ledger and call archive disagree on unissued cells")
    return {
        "answer_export": {
            "bytes": PRIMARY_ANSWER_DETAILS.stat().st_size,
            "row_count": rows,
            "sha256": sha256_file(PRIMARY_ANSWER_DETAILS),
        },
        "answer_export_status": dict(sorted(status_counts.items())),
        "answer_export_valid_json": dict(sorted(valid_counts.items())),
        "answer_rows_by_model_and_condition": dict(sorted(cells.items())),
        "every_planned_answer_cell_accounted_for": (
            rows == coverage["planned_answer_cells"]
            and issued_answers + len(upstream) == rows
        ),
        "hosted_archive": {
            "bytes": PRIMARY_HOSTED_CALL_ARCHIVE.stat().st_size,
            "sha256": sha256_file(PRIMARY_HOSTED_CALL_ARCHIVE),
        },
        "issued_answer_logical_tasks": issued_answers,
        "issued_by_experiment": coverage["issued_by_experiment"],
        "issued_logical_tasks": coverage["issued_calls"],
        "no_missing_terminal_records_for_issued_logical_tasks": (
            coverage["response_bearing_terminal_rows"] == coverage["issued_calls"]
        ),
        "planned_answer_cells": rows,
        "response_bearing_terminal_rows": coverage["response_bearing_terminal_rows"],
        "retried_logical_tasks": coverage["retried_logical_tasks"],
        "retryable_failed_attempts": coverage["retryable_failed_attempts"],
        "schema_version": 1,
        "scope": "primary_hosted_call_public_projection",
        "status": "verified",
        "terminal_attempt_distribution": coverage["terminal_attempt_distribution"],
        "transport_attempts_started": coverage["transport_attempts_started"],
        "upstream_invalid_cells": {
            "by_condition": dict(
                sorted(Counter(item["condition"] for item in upstream).items())
            ),
            "count": len(upstream),
            "keys": upstream,
        },
    }


def replay_primary_hosted_ledgers(directory: Path) -> dict[str, Any]:
    """Replay every archived call, then rebuild the ledger and export summaries."""

    export = load_json(PRIMARY_HOSTED_CALL_ARCHIVE_REPORT)
    expected_archive_sha256 = export.get("archive", {}).get("sha256")
    if not isinstance(expected_archive_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", expected_archive_sha256
    ):
        raise VerificationError("call-archive digest is missing or invalid")
    report_path = directory / "primary_hosted_call_archive_verification.json"
    run(
        [
            sys.executable,
            "-I",
            "-B",
            "code/analysis/verify_primary_hosted_call_archive.py",
            "--archive",
            str(PRIMARY_HOSTED_CALL_ARCHIVE),
            "--expected-archive-sha256",
            expected_archive_sha256,
            "--bridge-details",
            str(PRIMARY_BRIDGE_DETAILS),
            "--rewrite-details",
            str(PRIMARY_REWRITE_DETAILS),
            "--answer-details",
            str(PRIMARY_ANSWER_DETAILS),
            "--parser-root",
            str(ROOT),
            "--report",
            str(report_path),
        ]
    )
    compare_bytes(
        report_path,
        ROOT / "data/evidence/primary_hosted_call_archive_verification.json",
        "call-archive verification",
    )
    archive_report = load_json(report_path)
    with zipfile.ZipFile(PRIMARY_HOSTED_CALL_ARCHIVE) as archive:
        manifest_sha256 = hashlib.sha256(archive.read("MANIFEST.json")).hexdigest()
    coverage = {
        key: value
        for key, value in archive_report["coverage"].items()
        if key
        not in {"compact_rows_bound_one_to_one", "issued_model_counts", "unissued_by_condition"}
    }
    if (
        export.get("archive", {}).get("bytes") != PRIMARY_HOSTED_CALL_ARCHIVE.stat().st_size
        or export.get("archive", {}).get("filename") != PRIMARY_HOSTED_CALL_ARCHIVE.name
        or export.get("archive_manifest_sha256") != manifest_sha256
        or export.get("archive_manifest_sha256") != archive_report.get("archive_manifest_sha256")
        or export.get("coverage") != coverage
        or export.get("paper_scope") != archive_report.get("paper_scope")
        or export.get("privacy") != archive_report.get("privacy")
    ):
        raise VerificationError("call-archive export summary differs from the replay")
    ledger = build_primary_hosted_ledger_audit(archive_report)
    if (
        json.dumps(ledger, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8") != PRIMARY_HOSTED_LEDGER_AUDIT.read_bytes():
        raise VerificationError("hosted-call ledger summary differs from the rebuild")
    return {
        "archive_coverage": archive_report["coverage"],
        "ledger_summary": "primary_hosted_call_ledger_audit",
        "status": "reproduced",
    }


def replay_identifier_aware_executors(
    directory: Path, *, corpus_round_trip: bool
) -> dict[str, Any]:
    """Rebuild the identifier-aware results offline.

    The primary-cohort results are rebuilt from the released frozen rankings.
    The corpus title-only round trip needs only the identifier inventory and
    is rebuilt in a disposable SQLite FTS5 index.  The executed rankings came
    from the source passage database, which ``reconstruct_hybridqa_bm25.py``
    rebuilds from the public HybridQA source tables.
    """

    relative = "code/analysis/recompute_identifier_aware_executors.py"
    script_path = ROOT / relative
    report = load_json(ROOT / "data/evidence/identifier_aware_executor_audit.json")
    try:
        module = _load_module(relative, "_rop_identifier_aware_executors")
        payloads = {
            member: _read_artifact_member(member) for member in module.EXPECTED_MEMBERS
        }
        rankings_path = ROOT / module.FROZEN_RANKINGS_PATH
        rebuilt = module.replay_primary_from_frozen_rankings(
            payloads, rankings_path.read_bytes()
        )
        corpus = (
            module.replay_corpus_title_only(
                payloads, directory / "identifier_title_only.sqlite"
            )
            if corpus_round_trip
            else None
        )
    except VerificationError:
        raise
    except Exception as exc:
        raise VerificationError(f"identifier-aware replay failed: {exc}") from exc

    if report.get("inputs", {}).get("artifact_members") != rebuilt["artifact_members"]:
        raise VerificationError("identifier-aware input members differ")
    for field in ("inventory", "primary_cohort", "primary_selected_id_preservation"):
        if report.get(field) != rebuilt[field]:
            raise VerificationError(f"identifier-aware {field} differs from the rebuild")
    if report.get("frozen_primary_rankings") != rebuilt["frozen_rankings"]:
        raise VerificationError("identifier-aware frozen-ranking binding differs")
    if report.get("replay", {}).get("script_sha256") != sha256_file(script_path):
        raise VerificationError("identifier-aware report was not produced by this script")
    round_trip = report.get("corpus_wide_round_trip", {})
    links = rebuilt["inventory"]["identifier_count"]
    exact = round_trip.get("exact_decoded_equality", {})
    if exact.get("queries") != links or any(
        value.get("numerator") != links for value in exact.get("preservation", {}).values()
    ):
        raise VerificationError("identifier-aware exact round trip differs")
    result: dict[str, Any] = {
        "frozen_primary_rankings": rebuilt["frozen_rankings"]["records"],
        "primary_cohort_rebuilt": True,
        "corpus_title_only_rebuilt": False,
    }
    if corpus is not None:
        recorded = round_trip.get("title_only_bm25", {})
        counts = {key: value for key, value in corpus.items() if key != "ranking_identity_sha256"}
        if {key: recorded.get(key) for key in counts} != counts:
            raise VerificationError("identifier-aware title-only round trip differs")
        result["corpus_title_only_rebuilt"] = True
        result["corpus_title_only_ranking_sha256_matches"] = (
            recorded.get("ranking_identity_sha256") == corpus["ranking_identity_sha256"]
        )
    return result


def verify_hybridqa_result_bundles() -> dict[str, int]:
    """Recompute result-set hashes and retriever statistics for released bundles."""

    for path in (str(ROOT / "code"),):
        if path not in sys.path:
            sys.path.insert(0, path)
    importlib.invalidate_caches()
    module = importlib.import_module("experiments.verify_released_artifacts")
    try:
        report = module.verify(ROOT)
    except module.VerificationError as exc:
        raise VerificationError(f"released result bundles: {exc}") from exc
    return {
        "result_bundles": report["released_result_bundles"],
        "retriever_conditions": report["retriever_sensitivity_conditions"],
        "retriever_records": report["retriever_sensitivity_records"],
    }


def replay_gemini_passage_ablation() -> dict[str, Any]:
    """Rescore every trace-deletion call and rebuild the analysis summary."""

    module = _load_module(
        "code/analysis/recompute_gemini_passage_ablation.py", "_rop_gemini_passage_ablation"
    )
    try:
        return module.verify(ROOT / "data/evidence" / module.RELEASE_ID)
    except module.VerificationError as exc:
        raise VerificationError(f"trace-deletion replay failed: {exc}") from exc


def verify_freeze_provenance() -> dict[str, Any]:
    """Check that the retriever configuration matches its pinned identity."""

    if sha256_file(RETRIEVER_CONFIG) != RETRIEVER_CONFIG_SHA256:
        raise VerificationError("executed retriever configuration changed")
    return {"retriever_config_sha256": RETRIEVER_CONFIG_SHA256}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument(
        "--skip-corpus-round-trip",
        action="store_true",
        help="skip the corpus-wide title-only rebuild (the slowest step)",
    )
    result.add_argument(
        "--inventory-only",
        action="store_true",
        help="check the file inventory and privacy scan only",
    )
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        report: dict[str, Any] = {
            "schema_version": 1,
            "manifest": verify_manifest(),
            "privacy": verify_no_private_material(),
            "freeze": verify_freeze_provenance(),
        }
        if not args.inventory_only:
            with tempfile.TemporaryDirectory(prefix="rop-replay-") as name:
                directory = Path(name)
                report["primary_hosted_calls"] = replay_primary_hosted_ledgers(directory)
                report["rebuilt_reports"] = [
                    replay_member_report(*entry) for entry in MEMBER_REPORTS
                ]
                report["rebuilt_reports"].extend(replay_authority(directory))
                report["identifier_aware_executors"] = replay_identifier_aware_executors(
                    directory, corpus_round_trip=not args.skip_corpus_round_trip
                )
            report["bm25_reconstruction_contract"] = (
                verify_hybridqa_bm25_reconstruction_contract()
            )
            report["retriever_sensitivity"] = replay_sensitivity()
            report["hybridqa_result_bundles"] = verify_hybridqa_result_bundles()
            report["trace_deletion"] = replay_gemini_passage_ablation()
            report["rop_contract"] = [
                verify_returned_object_preservation_contract(),
                verify_returned_object_preservation_evaluator(),
            ]
        report.update(
            {
                "status": "inventory_checked" if args.inventory_only else "reproduced",
                "credentials_used": False,
                "model_or_api_calls": 0,
                "network_used": False,
            }
        )
    except (
        VerificationError,
        OSError,
        KeyError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        print(f"ROP replay failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
