"""Two-layer schema, formula-invariant, and immutable baseline checker for LLFA V6 & V7 CSV artifacts.

IMPORTANT: Never uses Python `assert` statements so `python -O` preserves 100% of checks.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST_DIR = HERE / "manifests"


class VerificationFailure(RuntimeError):
    """Raised when one or more CSV integrity, formula, or baseline checks fail."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        msg = f"Verification FAILED with {len(errors)} error(s):\n" + "\n".join(f"  - {e}" for e in errors[:40])
        if len(errors) > 40:
            msg += f"\n  ... ({len(errors) - 40} additional errors truncated)"
        super().__init__(msg)


def _fmt_err(table: str, key: tuple[str, ...] | str, col: str, val: object, reason: str) -> str:
    return f"table={table} | key={key} | col={col} | val={val!r} | {reason}"


def _parse_float(raw: str) -> float:
    s = raw.strip()
    if s == "":
        return float("nan")
    return float(s)


def build_directory_manifest(
    csv_dir: Path,
    table_specs: dict[str, dict],
    pinned_label: str,
    aggregates: dict | None = None,
) -> dict:
    """Create a canonical manifest dictionary from a trusted reference CSV directory."""
    files_out: dict[str, dict] = {}
    for fname, spec in sorted(table_specs.items()):
        path = csv_dir / fname
        raw_lf = path.read_bytes().replace(b"\r\n", b"\n")
        lf_sha = hashlib.sha256(raw_lf).hexdigest()
        reader = csv.reader(io.StringIO(raw_lf.decode("utf-8-sig"), newline=""))
        header = next(reader)
        key_cols: list[str] = spec["key"]
        resource_cols = set(spec.get("resource_cols", []))
        rows_map: dict[str, dict[str, str]] = {}
        auto_str_cols: set[str] = set(spec.get("str_cols", []))
        nullable_set = set(spec.get("nullable_cols", []))
        for row in reader:
            d = dict(zip(header, row))
            pk = "|".join(d[c] for c in key_cols)
            if pk in rows_map:
                raise ValueError(f"Duplicate primary key {pk} while building manifest for {fname}")
            for c in header:
                if c in key_cols or c in resource_cols:
                    continue
                sval = d[c].strip()
                if sval == "" and c in nullable_set:
                    continue
                try:
                    float(sval)
                except ValueError:
                    auto_str_cols.add(c)
            rows_map[pk] = {c: d[c] for c in header if c not in resource_cols and c not in key_cols}
        files_out[fname] = {
            "header": header,
            "key": key_cols,
            "str_cols": sorted(auto_str_cols),
            "resource_cols": sorted(resource_cols),
            "nullable_cols": sorted(spec.get("nullable_cols", [])),
            "int_cols": sorted(spec.get("int_cols", [])),
            "ari_cols": sorted(spec.get("ari_cols", [])),
            "unit_cols": sorted(spec.get("unit_cols", [])),
            "nonneg_cols": sorted(spec.get("nonneg_cols", [])),
            "binary_cols": sorted(spec.get("binary_cols", [])),
            "verdict_cols": sorted(spec.get("verdict_cols", [])),
            "row_count": len(rows_map),
            "archive_lf_sha256": lf_sha,
            "rows": dict(sorted(rows_map.items())),
        }
    return {
        "pinned_label": pinned_label,
        "files": files_out,
        "aggregates": aggregates or {},
    }


def save_manifest_gz(manifest: dict, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with gzip.open(dest, "wb", compresslevel=9) as handle:
        handle.write(payload)


def load_manifest_gz(src: Path) -> dict:
    with gzip.open(src, "rb") as handle:
        return json.loads(handle.read().decode("utf-8"))


def _check_row_ranges(
    fname: str,
    pk: str,
    d: dict[str, str],
    fspec: dict,
    errors: list[str],
) -> dict[str, float]:
    header: list[str] = fspec["header"]
    key_set = set(fspec["key"])
    str_cols = set(fspec.get("str_cols", []))
    nullable = set(fspec.get("nullable_cols", []))
    resource = set(fspec.get("resource_cols", []))
    int_cols = set(fspec.get("int_cols", []))
    ari_cols = set(fspec.get("ari_cols", []))
    unit_cols = set(fspec.get("unit_cols", []))
    nonneg_cols = set(fspec.get("nonneg_cols", []))
    binary_cols = set(fspec.get("binary_cols", []))
    verdict_cols = set(fspec.get("verdict_cols", []))

    parsed: dict[str, float] = {}
    for col in header:
        raw = d[col]
        if col in key_set:
            if raw.strip() == "":
                errors.append(_fmt_err(fname, pk, col, raw, "empty primary-key component"))
            continue

        if col in str_cols:
            if raw.strip() == "":
                errors.append(_fmt_err(fname, pk, col, raw, "empty categorical/string value"))
            continue

        try:
            val = _parse_float(raw)
        except ValueError:
            errors.append(_fmt_err(fname, pk, col, raw, "non-numeric value in numeric column"))
            continue

        if math.isnan(val):
            if col not in nullable:
                errors.append(_fmt_err(fname, pk, col, raw, "unexpected NaN / empty value"))
            parsed[col] = val
            continue

        if not math.isfinite(val):
            errors.append(_fmt_err(fname, pk, col, raw, "non-finite Inf value"))
            continue

        parsed[col] = val

        if col in resource:
            if val < 0.0:
                errors.append(_fmt_err(fname, pk, col, raw, "negative resource measurement"))
            if (col == "ms" or col.endswith("_ms") or col.endswith("_s")) and val <= 0.0:
                errors.append(_fmt_err(fname, pk, col, raw, "non-positive elapsed runtime"))
            continue

        if col in int_cols:
            if abs(val - round(val)) > 1.0e-9:
                errors.append(_fmt_err(fname, pk, col, raw, "expected integer value"))
        if col in binary_cols:
            if val not in (0.0, 1.0):
                errors.append(_fmt_err(fname, pk, col, raw, "expected binary {0, 1} flag"))
        if col in verdict_cols:
            if val not in (-1.0, 0.0, 1.0):
                errors.append(_fmt_err(fname, pk, col, raw, "expected verdict in {-1, 0, 1}"))
        if col in ari_cols:
            if val < -1.0 - 1.0e-9 or val > 1.0 + 1.0e-9:
                errors.append(_fmt_err(fname, pk, col, raw, "ARI outside [-1, 1]"))
        if col in unit_cols:
            if val < -1.0e-9 or val > 1.0 + 1.0e-7:
                errors.append(_fmt_err(fname, pk, col, raw, "unit metric outside [0, 1]"))
        if col in nonneg_cols:
            if val < -1.0e-9:
                errors.append(_fmt_err(fname, pk, col, raw, "expected non-negative quantity"))

    return parsed


def _check_v6_formulas(tables: dict[str, dict[str, tuple[dict[str, str], dict[str, float]]]], errors: list[str]) -> None:
    """Verify algebraic, abstention, alarm, communication, and cross-table invariants on V6 tables."""
    ds_dims = {
        "Wine": (172, 13, 3, 5, 6),
        "WDBC": (565, 30, 2, 5, 4),
        "Digits": (1777, 64, 10, 5, 20),
        "Iris": (144, 4, 3, 5, 6),
    }

    for tname in ("certificates.csv", "validation.csv"):
        if tname not in tables:
            continue
        for pk, (raw, num) in tables[tname].items():
            gx = num.get("GX", 0.0)
            pen = num.get("penalty", 0.0)
            if gx <= 0.0:
                errors.append(_fmt_err(tname, pk, "GX", gx, "GX must be strictly positive"))
            for step in (1, 2):
                lo = num.get(f"lo{step}", float("nan"))
                hi = num.get(f"hi{step}", float("nan"))
                vd = int(round(num.get(f"verdict{step}", 99)))
                if not (lo <= pen + 1.0e-7 and pen <= hi + 1.0e-7):
                    errors.append(_fmt_err(tname, pk, f"lo{step}/hi{step}", (lo, pen, hi), "bracket fails to enclose penalty"))
                exp_vd = int(hi < gx - 1.0e-7) - int(lo > gx + 1.0e-7)
                if vd != exp_vd:
                    errors.append(_fmt_err(tname, pk, f"verdict{step}", vd, f"abstention/verdict formula mismatch (expected {exp_vd})"))
            if num.get("lo2", 0.0) < num.get("lo1", 0.0) - 1.0e-8 or num.get("hi2", 0.0) > num.get("hi1", 0.0) + 1.0e-8:
                errors.append(_fmt_err(tname, pk, "lo2/hi2", (num.get("lo1"), num.get("lo2"), num.get("hi2"), num.get("hi1")), "nested monotonicity violated"))

            if tname == "certificates.csv":
                res = num.get("residual", float("nan"))
                valid_deg = int(round(num.get("valid_degree", 0)))
                if valid_deg == 0 and not math.isnan(res):
                    errors.append(_fmt_err(tname, pk, "residual", res, "residual must be NaN when valid_degree == 0"))
                if not math.isnan(res) and num.get("angle", 0.0) > res + 1.0e-7:
                    errors.append(_fmt_err(tname, pk, "residual", res, "residual bound violated by observed angle"))

            if tname == "validation.csv":
                ds = raw["dataset"]
                N, p, k, m, a = ds_dims[ds]
                exp_cap = (N + m * a) * k + m * a * p
                b = int(round(num.get("b", 0)))
                c = int(round(num.get("c", 0)))
                exp_post_slots = N * k + m * (b * p + b * (b + 1) // 2 + b * k)
                exp_dml_slots = m * c * (p + 1)
                exp_fed_slots = 40 * m * a * p + N * a
                if int(round(num.get("cap", -1))) != exp_cap:
                    errors.append(_fmt_err(tname, pk, "cap", num.get("cap"), f"expected ceiling {exp_cap}"))
                if int(round(num.get("post_slots", -1))) != exp_post_slots or exp_post_slots > exp_cap:
                    errors.append(_fmt_err(tname, pk, "post_slots", num.get("post_slots"), f"invalid post_slots vs {exp_post_slots} / cap {exp_cap}"))
                if int(round(num.get("dml_slots", -1))) != exp_dml_slots or exp_dml_slots > exp_cap:
                    errors.append(_fmt_err(tname, pk, "dml_slots", num.get("dml_slots"), f"invalid dml_slots vs {exp_dml_slots} / cap {exp_cap}"))
                if int(round(num.get("fed_slots", -1))) != exp_fed_slots:
                    errors.append(_fmt_err(tname, pk, "fed_slots", num.get("fed_slots"), f"expected fed_slots {exp_fed_slots}"))
                exp_alarm = int(num.get("min_degree", 1.0) <= 0.0 or num.get("lmax", 0.0) > 1.01)
                if int(round(num.get("alarm", -1))) != exp_alarm:
                    errors.append(_fmt_err(tname, pk, "alarm", num.get("alarm"), f"alarm formula mismatch (expected {exp_alarm})"))
                exp_guarded = num.get("white", 0.0) if exp_alarm else num.get("base", 0.0)
                if abs(num.get("guarded", 0.0) - exp_guarded) > 1.0e-11:
                    errors.append(_fmt_err(tname, pk, "guarded", num.get("guarded"), "guarded != (white if alarm else base)"))

    if "guard.csv" in tables:
        for pk, (raw, num) in tables["guard.csv"].items():
            exp_alarm = int(num.get("min_degree", 1.0) <= 0.0 or num.get("lmax", 0.0) > 1.01)
            if int(round(num.get("alarm", -1))) != exp_alarm:
                errors.append(_fmt_err("guard.csv", pk, "alarm", num.get("alarm"), "alarm formula mismatch"))
            exp_guarded = num.get("white", 0.0) if exp_alarm else num.get("base", 0.0)
            exp_clip = num.get("clip", 0.0) if exp_alarm else num.get("base", 0.0)
            if abs(num.get("guarded", 0.0) - exp_guarded) > 1.0e-11:
                errors.append(_fmt_err("guard.csv", pk, "guarded", num.get("guarded"), "guarded mismatch"))
            if abs(num.get("auto_clip", 0.0) - exp_clip) > 1.0e-11:
                errors.append(_fmt_err("guard.csv", pk, "auto_clip", num.get("auto_clip"), "auto_clip mismatch"))

    if "scaling.csv" in tables:
        for pk, (raw, num) in tables["scaling.csv"].items():
            exp_slots = 4 * int(float(raw["N"])) + 93 * int(float(raw["m"]))
            if int(round(num.get("slots", -1))) != exp_slots:
                errors.append(_fmt_err("scaling.csv", pk, "slots", num.get("slots"), f"expected 4N+93m={exp_slots}"))

    # Cross-table consistency between validation.csv and clock.csv
    if "validation.csv" in tables and "clock.csv" in tables:
        val_tbl = tables["validation.csv"]
        for pk, (raw, num) in tables["clock.csv"].items():
            if int(round(num.get("calibrate", 1))) == 0 and raw["method"] in ("llfa", "post"):
                v_pk = f"{raw['dataset']}|random|{raw['seed']}"
                if v_pk not in val_tbl:
                    errors.append(_fmt_err("clock.csv", pk, "seed", raw["seed"], f"missing {v_pk} in validation.csv"))
                else:
                    target_col = "base" if raw["method"] == "llfa" else "capped_post"
                    v_ari = val_tbl[v_pk][1].get(target_col, float("nan"))
                    if abs(num.get("ARI", 0.0) - v_ari) > 1.0e-7:
                        errors.append(_fmt_err("clock.csv", pk, "ARI", num.get("ARI"), f"cross-table mismatch with validation.csv {target_col}={v_ari}"))


def _check_v7_formulas(tables: dict[str, dict[str, tuple[dict[str, str], dict[str, float]]]], errors: list[str]) -> None:
    """Verify algebraic, abstention, alarm, communication, and cross-table invariants on V7 tables."""
    ds_dims = {
        "Wine": (172, 13, 3, 5, 6),
        "WDBC": (565, 30, 2, 5, 4),
        "Digits": (1777, 64, 10, 5, 20),
        "Iris": (144, 4, 3, 5, 6),
    }

    for audit_tbl in ("dev_240_audit.csv", "confirmatory_480.csv", "alt_shift_randproj_120.csv"):
        if audit_tbl not in tables:
            continue
        tbl = tables[audit_tbl]
        for pk, (raw, num) in tbl.items():
            ds = raw["dataset"]
            N, p, k, m, a = ds_dims[ds]
            # Nuclear identities vs Pre and vs Post
            gx = num.get("GX", 0.0)
            gpost = num.get("Gpost", 0.0)
            pen = num.get("P", 0.0)
            nuc_base = num.get("nuc_llfa", 0.0)
            nuc_pre = num.get("nuc_pre", 0.0)
            nuc_post = num.get("nuc_post", 0.0)
            if nuc_post > nuc_pre + 1.0e-8:
                errors.append(_fmt_err(audit_tbl, pk, "nuc_post", nuc_post, f"exceeds nuc_pre={nuc_pre}"))
            if abs((nuc_base - nuc_pre) - (pen - gx)) > 1.0e-7:
                errors.append(_fmt_err(audit_tbl, pk, "nuc_llfa", nuc_base, "Proposition 2 identity violated"))
            if abs((nuc_base - nuc_post) - (pen - gpost)) > 1.0e-7:
                errors.append(_fmt_err(audit_tbl, pk, "nuc_llfa", nuc_base, "Post nuclear identity violated"))

            # Bracket & strict abstention vs Pre (GX) and vs Post (Gpost)
            lo1, hi1 = num.get("lo1", 0.0), num.get("hi1", 0.0)
            lo2, hi2 = num.get("lo2", 0.0), num.get("hi2", 0.0)
            if not (0.0 - 1.0e-9 <= lo1 <= lo2 + 1.0e-8 and lo2 <= pen + 1.0e-7 and pen <= hi2 + 1.0e-7 and hi2 <= hi1 + 1.0e-8):
                errors.append(_fmt_err(audit_tbl, pk, "lo2/hi2", (lo1, lo2, pen, hi2, hi1), "Theorem 3 nested bracket violated"))
            exp_v_pre = int(hi2 < gx - 1.0e-7) - int(lo2 > gx + 1.0e-7)
            exp_v_post = int(hi2 < gpost - 1.0e-7) - int(lo2 > gpost + 1.0e-7)
            if int(round(num.get("verdict_pre", 99))) != exp_v_pre:
                errors.append(_fmt_err(audit_tbl, pk, "verdict_pre", num.get("verdict_pre"), f"expected {exp_v_pre}"))
            if int(round(num.get("verdict_post", 99))) != exp_v_post:
                errors.append(_fmt_err(audit_tbl, pk, "verdict_post", num.get("verdict_post"), f"expected {exp_v_post}"))

            # Reject fake/placeholder Krylov or Lanczos matvec counts (must execute genuine W-products >= k)
            kry_mv = int(round(num.get("krylov_w_products", -1)))
            lan_mv = int(round(num.get("lanczos_w_products", -1)))
            if kry_mv < k:
                errors.append(_fmt_err(audit_tbl, pk, "krylov_w_products", kry_mv, f"expected >= k={k} genuine Krylov W-products"))
            if lan_mv < k:
                errors.append(_fmt_err(audit_tbl, pk, "lanczos_w_products", lan_mv, f"placeholder or invalid Lanczos W-products (expected >= k={k})"))
            lan_p = num.get("lanczos_P", float("nan"))
            lan_err = num.get("lanczos_abs_err", float("nan"))
            if abs(abs(lan_p - pen) - lan_err) > 1.0e-9:
                errors.append(_fmt_err(audit_tbl, pk, "lanczos_abs_err", lan_err, "lanczos_abs_err != |lanczos_P - P|"))

            # Alarm & triggered readouts
            exp_alarm = int(num.get("min_degree", 1.0) <= 0.0 or num.get("lmax", 0.0) > 1.01)
            if int(round(num.get("alarm_orig", -1))) != exp_alarm:
                errors.append(_fmt_err(audit_tbl, pk, "alarm_orig", num.get("alarm_orig"), "alarm formula mismatch"))
            exp_tw = num.get("llfa_whiten_ari", 0.0) if exp_alarm else num.get("llfa_ari", 0.0)
            if abs(num.get("llfa_trig_whiten_ari", 0.0) - exp_tw) > 1.0e-11:
                errors.append(_fmt_err(audit_tbl, pk, "llfa_trig_whiten_ari", num.get("llfa_trig_whiten_ari"), "triggered whiten mismatch"))

            # Communication ceiling
            exp_cap = (N + m * a) * k + m * a * p
            b = int(round(num.get("b_cap", 0)))
            c = int(round(num.get("c_dml", 0)))
            exp_post_slots = N * k + m * (b * p + b * (b + 1) // 2 + b * k)
            exp_dml_slots = m * c * (p + 1)
            if int(round(num.get("B0_slots", -1))) != exp_cap:
                errors.append(_fmt_err(audit_tbl, pk, "B0_slots", num.get("B0_slots"), f"expected {exp_cap}"))
            if int(round(num.get("capped_post_slots", -1))) != exp_post_slots or exp_post_slots > exp_cap:
                errors.append(_fmt_err(audit_tbl, pk, "capped_post_slots", num.get("capped_post_slots"), "invalid capped_post_slots"))
            if int(round(num.get("dml_slots", -1))) != exp_dml_slots or exp_dml_slots > exp_cap:
                errors.append(_fmt_err(audit_tbl, pk, "dml_slots", num.get("dml_slots"), "invalid dml_slots"))

            # Frozen bandwidth check across modes
            if raw["mode"] == "fixed":
                rnd_pk = f"{ds}|random|{raw['seed']}"
                if rnd_pk in tbl:
                    if abs(num.get("sigma", 0.0) - tbl[rnd_pk][1].get("sigma", -1.0)) > 1.0e-11:
                        errors.append(_fmt_err(audit_tbl, pk, "sigma", num.get("sigma"), "fixed bandwidth != matching random bandwidth"))


def verify_directory(
    csv_dir: Path,
    manifest: dict,
    suite: str = "v6",
    mode: str = "archive",
    float_rtol: float = 1.0e-8,
    float_atol: float = 1.0e-8,
    ari_atol: float = 1.0e-10,
    include_files: set[str] | None = None,
) -> dict:
    """Verify csv_dir against an immutable manifest (Layer 1 schema/formulas + Layer 2 keyed baseline)."""
    if mode not in ("archive", "rerun"):
        raise ValueError(f"Unsupported verification mode: {mode}")

    csv_dir = Path(csv_dir)
    if include_files is None:
        expected_files: dict[str, dict] = manifest["files"]
    else:
        expected_files = {k: v for k, v in manifest["files"].items() if k in include_files}
    errors: list[str] = []

    if not csv_dir.exists():
        raise VerificationFailure([f"Directory does not exist: {csv_dir}"])

    actual_csvs = {p.name for p in csv_dir.glob("*.csv")}
    missing_files = sorted(set(expected_files) - actual_csvs)
    extra_files = sorted(actual_csvs - set(expected_files))
    for mf in missing_files:
        errors.append(_fmt_err(mf, "<file>", "<all>", None, "missing expected CSV table"))
    for ef in extra_files:
        errors.append(_fmt_err(ef, "<file>", "<all>", None, "unexpected extra CSV table"))

    parsed_tables: dict[str, dict[str, tuple[dict[str, str], dict[str, float]]]] = {}

    for fname, fspec in sorted(expected_files.items()):
        fpath = csv_dir / fname
        if not fpath.exists():
            continue
        raw_lf = fpath.read_bytes().replace(b"\r\n", b"\n")
        if mode == "archive" and hashlib.sha256(raw_lf).hexdigest() != fspec["archive_lf_sha256"]:
            errors.append(_fmt_err(fname, "<file>", "<sha256>", hashlib.sha256(raw_lf).hexdigest()[:16], "archive LF SHA-256 differs from pinned snapshot"))

        try:
            text = raw_lf.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            errors.append(_fmt_err(fname, "<file>", "<encoding>", str(exc), "invalid UTF-8 encoding"))
            continue

        reader = csv.reader(io.StringIO(text, newline=""))
        try:
            header = next(reader)
        except StopIteration:
            errors.append(_fmt_err(fname, "<header>", "<all>", None, "empty CSV file"))
            continue

        exp_header: list[str] = fspec["header"]
        if len(header) != len(set(header)):
            errors.append(_fmt_err(fname, "<header>", "<duplicate>", header, "duplicate column names in header"))
            continue
        if header != exp_header:
            errors.append(_fmt_err(fname, "<header>", "<schema>", header, f"header differs from expected {exp_header}"))
            continue

        key_cols: list[str] = fspec["key"]
        exp_rows: dict[str, dict[str, str]] = fspec["rows"]
        ari_cols = set(fspec.get("ari_cols", []))
        int_cols = set(fspec.get("int_cols", []))
        binary_cols = set(fspec.get("binary_cols", []))
        verdict_cols = set(fspec.get("verdict_cols", []))

        seen_rows: dict[str, tuple[dict[str, str], dict[str, float]]] = {}
        for line_no, row in enumerate(reader, start=2):
            if len(row) != len(header):
                errors.append(_fmt_err(fname, f"line:{line_no}", "<row_width>", len(row), f"expected {len(header)} columns"))
                continue
            d = dict(zip(header, row))
            pk_tuple = tuple(d[c] for c in key_cols)
            if any(k.strip() == "" for k in pk_tuple):
                errors.append(_fmt_err(fname, pk_tuple, "<primary_key>", pk_tuple, f"empty primary key at line {line_no}"))
                continue
            pk = "|".join(pk_tuple)
            if pk in seen_rows:
                errors.append(_fmt_err(fname, pk, "<primary_key>", pk, f"duplicate primary key at line {line_no}"))
                continue

            num_map = _check_row_ranges(fname, pk, d, fspec, errors)
            seen_rows[pk] = (d, num_map)

            if pk not in exp_rows:
                errors.append(_fmt_err(fname, pk, "<primary_key>", pk, "unexpected primary key not in reference key universe"))
                continue

            # Layer 2: Keyed cell-by-cell comparison against immutable reference
            ref_row = exp_rows[pk]
            str_cols = set(fspec.get("str_cols", []))
            for col, ref_raw in ref_row.items():
                got_raw = d[col]
                if col in str_cols:
                    if got_raw != ref_raw:
                        errors.append(_fmt_err(fname, pk, col, got_raw, f"categorical/string mismatch (expected {ref_raw!r})"))
                    continue

                ref_val = _parse_float(ref_raw)
                if col not in num_map:
                    continue
                got_val = num_map[col]
                if math.isnan(ref_val) or math.isnan(got_val):
                    if math.isnan(ref_val) != math.isnan(got_val):
                        errors.append(_fmt_err(fname, pk, col, got_raw, f"NaN mismatch against reference {ref_raw!r}"))
                    continue

                if col in int_cols or col in binary_cols or col in verdict_cols:
                    if int(round(got_val)) != int(round(ref_val)):
                        errors.append(_fmt_err(fname, pk, col, got_raw, f"integer/flag mismatch (expected {ref_raw})"))
                elif col in ari_cols:
                    if abs(got_val - ref_val) > ari_atol:
                        errors.append(_fmt_err(fname, pk, col, got_raw, f"ARI differs from reference {ref_raw} (diff={got_val - ref_val:+.3e})"))
                else:
                    tol = float_atol + float_rtol * max(abs(ref_val), abs(got_val))
                    if abs(got_val - ref_val) > tol:
                        errors.append(_fmt_err(fname, pk, col, got_raw, f"numeric value differs from reference {ref_raw} (diff={got_val - ref_val:+.3e}, tol={tol:.2e})"))

        missing_keys = sorted(set(exp_rows) - set(seen_rows))
        for mk in missing_keys[:20]:
            errors.append(_fmt_err(fname, mk, "<primary_key>", None, "missing expected primary key row"))
        if len(seen_rows) != fspec["row_count"]:
            errors.append(_fmt_err(fname, "<row_count>", "<rows>", len(seen_rows), f"expected {fspec['row_count']} unique rows"))

        parsed_tables[fname] = seen_rows

    if suite == "v6":
        _check_v6_formulas(parsed_tables, errors)
    elif suite == "v7":
        _check_v7_formulas(parsed_tables, errors)

    # Check manuscript aggregate invariants if registered
    checked_aggs = 0
    for agg_id, agg in sorted(manifest.get("aggregates", {}).items()):
        tname = agg["table"]
        if tname not in expected_files or tname not in parsed_tables:
            continue
        checked_aggs += 1
        filt: dict[str, str] = agg.get("filter", {})
        col = agg["col"]
        op = agg["op"]
        expected_val = float(agg["value"])
        tol = float(agg.get("tol", 1.0e-4))
        vals = []
        for _, (raw, num) in parsed_tables[tname].items():
            if all(raw.get(fk) == fv for fk, fv in filt.items()):
                vals.append(num[col])
        if not vals:
            errors.append(_fmt_err(tname, agg_id, col, None, "no rows matched aggregate filter"))
            continue
        if op == "mean":
            actual_val = sum(vals) / len(vals)
        elif op == "sum":
            actual_val = sum(vals)
        else:
            raise ValueError(f"Unknown aggregate op: {op}")
        if abs(actual_val - expected_val) > tol:
            errors.append(_fmt_err(tname, agg_id, col, actual_val, f"manuscript aggregate {op} mismatch (expected {expected_val}, tol={tol})"))

    if errors:
        raise VerificationFailure(errors)

    return {
        "suite": suite,
        "mode": mode,
        "tables_checked": len(expected_files),
        "rows_checked": sum(len(v) for v in parsed_tables.values()),
        "aggregates_checked": checked_aggs,
        "pinned_label": manifest["pinned_label"],
    }
