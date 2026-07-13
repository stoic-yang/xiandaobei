#!/usr/bin/env python3
"""Statically verify the gfx936 M=4096 TunableOp preset in rocm.py."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path


EXPECTED_M4096_ROWS = {
    (
        "GemmTunableOp_BFloat16_TN",
        "tn_14336_4096_5120_ld_5120_5120_14336",
        "Gemm_Rocblas_20981",
    ): 1.728960,
    (
        "GemmTunableOp_BFloat16_TN",
        "tn_16480_4096_5120_ld_5120_5120_16480",
        "Gemm_Rocblas_20845",
    ): 2.058720,
    (
        "GemmTunableOp_BFloat16_TN",
        "tn_5120_4096_6144_ld_6144_6144_5120",
        "Gemm_Rocblas_20981",
    ): 0.700960,
    (
        "GemmTunableOp_BFloat16_TN",
        "tn_5120_4096_17408_ld_17408_17408_5120",
        "Gemm_Rocblas_20845",
    ): 2.332575,
    (
        "GemmTunableOp_BFloat16_TN",
        "tn_34816_4096_5120_ld_5120_5120_34816",
        "Gemm_Rocblas_20981",
    ): 4.089747,
}


def assigned_literals(module: ast.Module) -> dict[str, object]:
    values: dict[str, object] = {}
    for node in module.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if target.id not in {"_GFX936_TUNABLEOP_PRESET", "_GFX936_TUNABLEOP_ROWS"}:
            continue
        values[target.id] = ast.literal_eval(node.value)
    return values


def parse_csv_rows(preset: str) -> list[tuple[tuple[str, str, str], float]]:
    rows: list[tuple[tuple[str, str, str], float]] = []
    for line in preset.splitlines():
        if not line.startswith("GemmTunableOp_"):
            continue
        operator, shape, solution, timing = line.split(",")
        rows.append(((operator, shape, solution), float(timing)))
    return rows


def verify(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    module = ast.parse(source, filename=str(path))
    values = assigned_literals(module)

    preset = values.get("_GFX936_TUNABLEOP_PRESET")
    mapping = values.get("_GFX936_TUNABLEOP_ROWS")
    if not isinstance(preset, str) or not isinstance(mapping, dict):
        raise SystemExit("missing literal gfx936 preset or mapping")

    csv_rows = parse_csv_rows(preset)
    csv_mapping = dict(csv_rows)
    if len(csv_rows) != 11 or len(csv_mapping) != 11:
        raise SystemExit(
            f"expected 11 unique CSV rows, got rows={len(csv_rows)} unique={len(csv_mapping)}"
        )
    if len(mapping) != 11 or csv_mapping != mapping:
        raise SystemExit("CSV rows and _GFX936_TUNABLEOP_ROWS are not identical")
    if not EXPECTED_M4096_ROWS.items() <= mapping.items():
        raise SystemExit("one or more expected M=4096 rows are missing or changed")
    if "Gemm_Rocblas_20854" in source:
        raise SystemExit("rejected regression solution Gemm_Rocblas_20854 is present")

    required_fragments = (
        'if "gfx936" not in _GCN_ARCH:',
        "tunable.tuning_enable(False)",
        "tunable.record_untuned_enable(False)",
        "read_ok = bool(tunable.read_file(result_path))",
        "_configure_gfx936_tunableop_preset()",
    )
    missing = [fragment for fragment in required_fragments if fragment not in source]
    if missing:
        raise SystemExit(f"missing safety fragments: {missing}")

    print(
        "PASS: ast=1 csv_rows=11 mapping_rows=11 m4096_rows=5 "
        "online_tuning=0 recording=0 rejected_20854=absent"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("rocm_py", type=Path)
    args = parser.parse_args()
    verify(args.rocm_py)


if __name__ == "__main__":
    main()
