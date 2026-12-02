"""
math_engine.py
=============================================================================
Aasaan Khata - Deterministic Math Validation Layer
=============================================================================
Post-processing engine to validate and audit VLM extraction results from
handwritten Urdu wholesale ledgers.

Handles:
1. Urdu / Arabic-Indic numerals conversion (۰۱۲۳۴۵۶۷۸۹ -> 0123456789).
2. Pakistani currency slashes and artifacts (e.g. '2500/-', '1000/=', 'Rs.').
3. Deterministic arithmetic checks:
   - Line-Item: Quantity * Unit Rate == Line Total
   - Wholesale unit conversions (e.g. Mann / 40kg, Bags).
   - Grand Total: Sum of line totals (+ expenses - discounts) == Grand Total.
4. Auto-correction suggestions (e.g. if 2 of 3 fields match).
5. HITL (Human-in-the-Loop) routing flags and audit logs.
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict

# Numeral translations
URDU_DIGITS = {
    '۰': '0', '۱': '1', '۲': '2', '۳': '3', '۴': '4',
    '۵': '5', '۶': '6', '۷': '7', '۸': '8', '۹': '9',
    '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
    '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9',
}

# Common wholesale unit conversion factors
UNIT_FACTORS = {
    'من': 40.0,      # 1 Mann = 40 kg
    'mann': 40.0,
    'mon': 40.0,
    'maund': 40.0,
}


def clean_numeric_string(raw: Any) -> Optional[float]:
    """
    Cleans raw OCR / VLM text string into a clean float.
    Removes currency symbols ('/-', '/=', 'Rs', 'PKR', 'روپے'), Urdu digits, commas.
    """
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    
    text = str(raw).strip()
    if not text:
        return None
    
    # Replace Urdu and Arabic digits with Western digits
    for u_digit, w_digit in URDU_DIGITS.items():
        text = text.replace(u_digit, w_digit)
    
    # Strip common Pakistani currency notation like '/-', '/=', 'Rs.', 'روپے'
    text = re.sub(r'[\/\\\-—=]+$', '', text)      # Trailing slashes or hyphens (e.g. 2500/-)
    text = re.sub(r'^(rs\.?|pkr|روپے)\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*(rs\.?|pkr|روپے)$', '', text, flags=re.IGNORECASE)
    
    # Remove commas used as thousands separators
    text = text.replace(',', '')
    
    # Extract the first valid floating number found
    match = re.search(r'[-+]?\d*\.?\d+', text)
    if match:
        try:
            return float(match.group(0))
        except ValueError:
            return None
    return None


@dataclass
class LineValidationResult:
    index: int
    item_name: str
    quantity: Optional[float]
    unit: str
    rate: Optional[float]
    extracted_total: Optional[float]
    calculated_total: Optional[float]
    is_valid: bool
    status: str  # 'VERIFIED', 'MISMATCH', 'MISSING_DATA', 'AUTO_CORRECTED'
    diff: float = 0.0
    suggested_correction: Optional[Dict[str, float]] = None
    warning_message: str = ""
    requires_hitl: bool = False


@dataclass
class DocumentValidationResult:
    is_valid: bool
    status: str  # 'ALL_VERIFIED', 'MATH_DISCREPANCY', 'PARTIAL_REVIEW_NEEDED'
    line_results: List[LineValidationResult] = field(default_factory=list)
    sum_of_lines: float = 0.0
    extracted_grand_total: Optional[float] = None
    grand_total_diff: float = 0.0
    grand_total_valid: bool = False
    requires_hitl: bool = False
    audit_summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "status": self.status,
            "sum_of_lines": self.sum_of_lines,
            "extracted_grand_total": self.extracted_grand_total,
            "grand_total_diff": self.grand_total_diff,
            "grand_total_valid": self.grand_total_valid,
            "requires_hitl": self.requires_hitl,
            "audit_summary": self.audit_summary,
            "line_results": [asdict(lr) for lr in self.line_results],
        }


class MathValidator:
    """
    Validates arithmetic in ledger data extracted by the VLM.
    """
    def __init__(self, tolerance: float = 1.0, relative_tolerance: float = 0.01):
        self.tolerance = tolerance
        self.relative_tolerance = relative_tolerance

    def validate_line(
        self,
        index: int,
        item_name: str,
        raw_quantity: Any,
        raw_rate: Any,
        raw_total: Any,
        unit: str = ""
    ) -> LineValidationResult:
        """
        Validates: Quantity * Rate == Line Total.
        Also checks wholesale unit factors (e.g. rate per 40kg).
        """
        qty = clean_numeric_string(raw_quantity)
        rate = clean_numeric_string(raw_rate)
        extracted_total = clean_numeric_string(raw_total)

        # Case 1: Any essential field missing
        if qty is None or rate is None or extracted_total is None:
            # Check if two fields exist and we can deduce the third
            suggested = None
            if qty is not None and rate is not None and extracted_total is None:
                suggested = {"line_total": round(qty * rate, 2)}
            elif extracted_total is not None and rate is not None and rate > 0 and qty is None:
                suggested = {"quantity": round(extracted_total / rate, 2)}
            elif extracted_total is not None and qty is not None and qty > 0 and rate is None:
                suggested = {"rate": round(extracted_total / qty, 2)}

            return LineValidationResult(
                index=index,
                item_name=item_name or "نامعلوم (Unknown)",
                quantity=qty,
                unit=unit,
                rate=rate,
                extracted_total=extracted_total,
                calculated_total=round(qty * rate, 2) if (qty is not None and rate is not None) else None,
                is_valid=False,
                status="MISSING_DATA",
                diff=0.0,
                suggested_correction=suggested,
                warning_message="Missing quantity, rate, or line total in entry.",
                requires_hitl=True
            )

        # Standard direct multiplication
        direct_calc = round(qty * rate, 2)
        diff = abs(direct_calc - extracted_total)

        # Check standard match within tolerance
        if diff <= self.tolerance or (extracted_total > 0 and (diff / extracted_total) <= self.relative_tolerance):
            return LineValidationResult(
                index=index,
                item_name=item_name,
                quantity=qty,
                unit=unit,
                rate=rate,
                extracted_total=extracted_total,
                calculated_total=direct_calc,
                is_valid=True,
                status="VERIFIED",
                diff=diff,
                requires_hitl=False
            )

        # Check if unit factor applies (e.g. Rate is per Mann / 40kg, but qty is in kg)
        unit_lower = unit.lower().strip()
        factor = UNIT_FACTORS.get(unit_lower, None)
        if factor:
            mann_calc = round((qty / factor) * rate, 2)
            mann_diff = abs(mann_calc - extracted_total)
            if mann_diff <= self.tolerance or (extracted_total > 0 and (mann_diff / extracted_total) <= self.relative_tolerance):
                return LineValidationResult(
                    index=index,
                    item_name=item_name,
                    quantity=qty,
                    unit=unit,
                    rate=rate,
                    extracted_total=extracted_total,
                    calculated_total=mann_calc,
                    is_valid=True,
                    status="VERIFIED",
                    diff=mann_diff,
                    warning_message=f"Verified using wholesale Mann (40kg) divisor.",
                    requires_hitl=False
                )

        # Arithmetic Mismatch detected
        # Formulate suggested corrections
        suggested = {}
        # Hypothesis 1: OCR misread total, Qty & Rate are correct
        suggested["suggested_total"] = direct_calc
        # Hypothesis 2: OCR misread Rate, Qty & Total are correct
        if qty > 0:
            suggested["suggested_rate"] = round(extracted_total / qty, 2)
        # Hypothesis 3: OCR misread Qty, Rate & Total are correct
        if rate > 0:
            suggested["suggested_qty"] = round(extracted_total / rate, 2)

        return LineValidationResult(
            index=index,
            item_name=item_name,
            quantity=qty,
            unit=unit,
            rate=rate,
            extracted_total=extracted_total,
            calculated_total=direct_calc,
            is_valid=False,
            status="MISMATCH",
            diff=round(diff, 2),
            suggested_correction=suggested,
            warning_message=f"Math error: {qty} × {rate} = {direct_calc}, but ledger reads {extracted_total} (Diff: {diff:.2f})",
            requires_hitl=True
        )

    def validate_document(
        self,
        extracted_data: Dict[str, Any]
    ) -> DocumentValidationResult:
        """
        Validates entire document dictionary containing items and grand total.
        Supports both schema formats:
        - {"items": [...], "grand_total": 1234}
        - {"ledger": {"transactions": [...], "total": 1234}}
        - {"entries": [...], "total": 1234}
        """
        # Normalize items list
        items = []
        if "items" in extracted_data and isinstance(extracted_data["items"], list):
            items = extracted_data["items"]
        elif "transactions" in extracted_data and isinstance(extracted_data["transactions"], list):
            items = extracted_data["transactions"]
        elif "entries" in extracted_data and isinstance(extracted_data["entries"], list):
            items = extracted_data["entries"]
        elif "ledger" in extracted_data and isinstance(extracted_data["ledger"], dict):
            sub = extracted_data["ledger"]
            items = sub.get("transactions", sub.get("items", sub.get("entries", [])))

        # Normalize grand total
        raw_grand_total = None
        for key in ["grand_total", "total", "net_amount", "balance", "total_amount"]:
            if key in extracted_data:
                raw_grand_total = extracted_data[key]
                break
        if raw_grand_total is None and "ledger" in extracted_data and isinstance(extracted_data["ledger"], dict):
            for key in ["grand_total", "total", "net_amount", "balance"]:
                if key in extracted_data["ledger"]:
                    raw_grand_total = extracted_data["ledger"][key]
                    break

        extracted_grand_total = clean_numeric_string(raw_grand_total)

        line_results: List[LineValidationResult] = []
        sum_of_lines = 0.0
        has_any_line_error = False

        for idx, entry in enumerate(items):
            if not isinstance(entry, dict):
                continue
            item_name = str(entry.get("item", entry.get("particulars", entry.get("description", entry.get("name", f"Item #{idx+1}")))))
            qty = entry.get("quantity", entry.get("qty", entry.get("count", None)))
            rate = entry.get("rate", entry.get("unit_rate", entry.get("price", None)))
            total = entry.get("line_total", entry.get("amount", entry.get("total", None)))
            unit = str(entry.get("unit", ""))

            res = self.validate_line(idx, item_name, qty, rate, total, unit)
            line_results.append(res)
            
            # Use calculated total if verified, else extracted
            if res.extracted_total is not None:
                sum_of_lines += res.extracted_total
            elif res.calculated_total is not None:
                sum_of_lines += res.calculated_total

            if not res.is_valid:
                has_any_line_error = True

        sum_of_lines = round(sum_of_lines, 2)

        # Grand total check
        grand_total_valid = False
        grand_total_diff = 0.0
        if extracted_grand_total is not None:
            grand_total_diff = abs(sum_of_lines - extracted_grand_total)
            if grand_total_diff <= self.tolerance or (extracted_grand_total > 0 and (grand_total_diff / extracted_grand_total) <= self.relative_tolerance):
                grand_total_valid = True
        else:
            grand_total_diff = 0.0

        # Overall status
        if len(line_results) == 0:
            status = "NO_DATA"
            is_valid = False
            requires_hitl = True
            audit = "No line items found to validate."
        elif not has_any_line_error and (grand_total_valid or extracted_grand_total is None):
            status = "ALL_VERIFIED"
            is_valid = True
            requires_hitl = False
            audit = f"All {len(line_results)} items passed math validation. Line sum: {sum_of_lines}"
        else:
            status = "MATH_DISCREPANCY"
            is_valid = False
            requires_hitl = True
            reasons = []
            if has_any_line_error:
                err_count = sum(1 for r in line_results if not r.is_valid)
                reasons.append(f"{err_count}/{len(line_results)} line items failed multiplication check")
            if extracted_grand_total is not None and not grand_total_valid:
                reasons.append(f"Sum of lines ({sum_of_lines}) != Grand Total ({extracted_grand_total}), diff: {grand_total_diff:.2f}")
            audit = " ; ".join(reasons)

        return DocumentValidationResult(
            is_valid=is_valid,
            status=status,
            line_results=line_results,
            sum_of_lines=sum_of_lines,
            extracted_grand_total=extracted_grand_total,
            grand_total_diff=round(grand_total_diff, 2),
            grand_total_valid=grand_total_valid,
            requires_hitl=requires_hitl,
            audit_summary=audit
        )


def _match_col_indices(columns: List[str]) -> Dict[str, Optional[int]]:
    """Identifies semantic column indices from bilingual/Urdu ledger headers."""
    idx_map: Dict[str, Optional[int]] = {
        "date": None, "desc": None, "folio": None,
        "qty": None, "rate": None, "amount": None,
        "debit": None, "credit": None, "balance": None,
    }
    for i, raw_col in enumerate(columns):
        c = str(raw_col or "").lower()
        if idx_map["date"] is None and ("تاریخ" in c or "date" in c):
            idx_map["date"] = i
        elif idx_map["qty"] is None and ("تعداد" in c or "qty" in c or "quantity" in c or "وزن" in c):
            idx_map["qty"] = i
        elif idx_map["rate"] is None and ("ریٹ" in c or "نرخ" in c or "rate" in c or "price" in c):
            idx_map["rate"] = i
        elif idx_map["debit"] is None and ("نام" in c or "بنام" in c or "debit" in c or "dr" == c.strip()):
            idx_map["debit"] = i
        elif idx_map["credit"] is None and ("جمع" in c or "credit" in c or "cr" == c.strip()):
            idx_map["credit"] = i
        elif idx_map["balance"] is None and ("بقایا" in c or "بیلنس" in c or "balance" in c):
            idx_map["balance"] = i
        elif idx_map["amount"] is None and ("رقم" in c or "روپیہ" in c or "amount" in c or "total" in c or "ٹوٹل" in c):
            idx_map["amount"] = i
        elif idx_map["folio"] is None and ("صفحہ" in c or "صفحه" in c or "folio" in c):
            idx_map["folio"] = i
        elif idx_map["desc"] is None and ("تفصیل" in c or "آمدن" in c or "description" in c or "particular" in c or "item" in c):
            idx_map["desc"] = i
    return idx_map


def _is_total_row(desc_text: str) -> bool:
    """Checks if a row description represents a page total / subtotal row."""
    t = str(desc_text or "").strip().lower()
    if not t:
        return False
    total_markers = ("میزان", "کل میزان", "کل رقم", "ٹوٹل", "total", "grand total", "sub total", "subtotal")
    return any(m in t for m in total_markers)


def validate_ledger_table(
    columns: List[str],
    rows: List[List[Any]],
    tolerance: float = 1.0,
    relative_tolerance: float = 0.01,
) -> Dict[str, Any]:
    """
    Validates tabular ledger extractions (Full Ledger Page or Stage F) across:
    1. Itemized bills (qty * rate == amount)
    2. Running-balance ledgers (prev_balance + credit - debit == balance)
    3. Roznamcha / single-amount tables (numeric parsing + sum vs total row)

    Returns a JSON-serializable audit report with per-row flags and suggestions.
    """
    col_map = _match_col_indices(columns)
    validator = MathValidator(tolerance=tolerance, relative_tolerance=relative_tolerance)

    if not rows:
        return {
            "mode": "empty",
            "is_valid": False,
            "status": "NO_DATA",
            "requires_hitl": True,
            "audit_summary": "No transaction rows found to validate.",
            "sum_of_amounts": 0.0,
            "extracted_total": None,
            "total_diff": 0.0,
            "flagged_rows": [],
            "row_results": [],
        }

    # Mode 1: Itemized qty * rate
    if col_map["qty"] is not None and col_map["rate"] is not None and col_map["amount"] is not None:
        items = []
        extracted_grand = None
        for r in rows:
            desc = str(r[col_map["desc"]] if col_map["desc"] is not None and col_map["desc"] < len(r) else "")
            amt_raw = r[col_map["amount"]] if col_map["amount"] < len(r) else ""
            if _is_total_row(desc):
                extracted_grand = amt_raw
                continue
            items.append({
                "item": desc or "Item",
                "quantity": r[col_map["qty"]] if col_map["qty"] < len(r) else None,
                "rate": r[col_map["rate"]] if col_map["rate"] < len(r) else None,
                "line_total": amt_raw,
            })
        doc_res = validator.validate_document({"items": items, "grand_total": extracted_grand}).to_dict()
        flagged = [lr["index"] for lr in doc_res["line_results"] if lr.get("requires_hitl")]
        return {
            "mode": "itemized_bill",
            "is_valid": doc_res["is_valid"],
            "status": doc_res["status"],
            "requires_hitl": doc_res["requires_hitl"],
            "audit_summary": doc_res["audit_summary"],
            "sum_of_amounts": doc_res["sum_of_lines"],
            "extracted_total": doc_res["extracted_grand_total"],
            "total_diff": doc_res["grand_total_diff"],
            "flagged_rows": flagged,
            "row_results": doc_res["line_results"],
        }

    # Mode 2: Running-balance (debit/naam, credit/jama, balance)
    if col_map["balance"] is not None and (col_map["debit"] is not None or col_map["credit"] is not None):
        row_results = []
        flagged = []
        prev_bal: Optional[float] = None
        total_dr = 0.0
        total_cr = 0.0

        for idx, r in enumerate(rows):
            desc = str(r[col_map["desc"]] if col_map["desc"] is not None and col_map["desc"] < len(r) else "")
            dr = clean_numeric_string(r[col_map["debit"]] if col_map["debit"] is not None and col_map["debit"] < len(r) else None) or 0.0
            cr = clean_numeric_string(r[col_map["credit"]] if col_map["credit"] is not None and col_map["credit"] < len(r) else None) or 0.0
            bal = clean_numeric_string(r[col_map["balance"]] if col_map["balance"] < len(r) else None)
            total_dr += dr
            total_cr += cr

            if bal is None:
                flagged.append(idx)
                row_results.append({
                    "index": idx, "status": "MISSING_BALANCE", "is_valid": False,
                    "requires_hitl": True, "warning_message": "Missing running balance value.",
                    "suggested_correction": {"balance": round(prev_bal + cr - dr, 2)} if prev_bal is not None else None
                })
                continue

            if prev_bal is None:
                prev_bal = bal
                row_results.append({"index": idx, "status": "OPENING_ROW", "is_valid": True, "requires_hitl": False, "warning_message": ""})
                continue

            expected_cr_plus = round(prev_bal + cr - dr, 2)
            diff = abs(expected_cr_plus - bal)
            if diff <= tolerance or (abs(bal) > 0 and diff / abs(bal) <= relative_tolerance):
                row_results.append({"index": idx, "status": "VERIFIED", "is_valid": True, "requires_hitl": False, "warning_message": ""})
            else:
                flagged.append(idx)
                row_results.append({
                    "index": idx,
                    "status": "BALANCE_MISMATCH",
                    "is_valid": False,
                    "requires_hitl": True,
                    "warning_message": f"Expected balance {expected_cr_plus:,.0f} (prev {prev_bal:,.0f} + {cr:,.0f} - {dr:,.0f}), found {bal:,.0f} (diff {diff:,.0f}).",
                    "suggested_correction": {"column_idx": col_map["balance"], "suggested_value": f"{expected_cr_plus:g}/-"}
                })
            prev_bal = bal

        is_valid = len(flagged) == 0
        return {
            "mode": "running_balance",
            "is_valid": is_valid,
            "status": "ALL_VERIFIED" if is_valid else "MATH_DISCREPANCY",
            "requires_hitl": not is_valid,
            "audit_summary": (
                f"All {len(rows)} running-balance rows verified (Total Cr: {total_cr:,.0f}, Dr: {total_dr:,.0f})."
                if is_valid else f"{len(flagged)}/{len(rows)} running-balance rows have balance discrepancies."
            ),
            "sum_of_amounts": round(total_cr - total_dr, 2),
            "extracted_total": prev_bal,
            "total_diff": 0.0,
            "flagged_rows": flagged,
            "row_results": row_results,
        }

    # Mode 3: Single-amount Roznamcha / Khata (Date, Description, Folio, Amount)
    amt_idx = col_map["amount"] if col_map["amount"] is not None else (len(columns) - 1 if columns else None)
    desc_idx = col_map["desc"]

    row_results = []
    flagged = []
    sum_amounts = 0.0
    extracted_total = None
    total_row_idx = None

    for idx, r in enumerate(rows):
        desc = str(r[desc_idx] if desc_idx is not None and desc_idx < len(r) else "").strip()
        raw_amt = r[amt_idx] if amt_idx is not None and amt_idx < len(r) else ""
        amt_str = str(raw_amt if raw_amt is not None else "").strip()
        parsed_amt = clean_numeric_string(raw_amt)

        if _is_total_row(desc):
            total_row_idx = idx
            extracted_total = parsed_amt
            row_results.append({
                "index": idx, "status": "TOTAL_ROW", "is_valid": parsed_amt is not None,
                "requires_hitl": parsed_amt is None,
                "warning_message": "" if parsed_amt is not None else "Total row amount could not be parsed."
            })
            if parsed_amt is None:
                flagged.append(idx)
            continue

        # Check empty or unparseable amount
        if not amt_str or amt_str in ("—", "-"):
            flagged.append(idx)
            row_results.append({
                "index": idx, "status": "MISSING_AMOUNT", "is_valid": False,
                "requires_hitl": True, "warning_message": "Missing amount in transaction row."
            })
        elif parsed_amt is None:
            flagged.append(idx)
            row_results.append({
                "index": idx, "status": "UNPARSEABLE_AMOUNT", "is_valid": False,
                "requires_hitl": True, "warning_message": f"Invalid numeric amount: '{amt_str}'."
            })
        else:
            sum_amounts += parsed_amt
            row_results.append({
                "index": idx, "status": "PARSED_OK", "is_valid": True,
                "requires_hitl": False, "parsed_amount": parsed_amt, "warning_message": ""
            })

    sum_amounts = round(sum_amounts, 2)
    total_diff = 0.0
    total_valid = True

    if extracted_total is not None:
        total_diff = round(abs(sum_amounts - extracted_total), 2)
        if total_diff > tolerance and (extracted_total <= 0 or (total_diff / extracted_total) > relative_tolerance):
            total_valid = False
            if total_row_idx is not None and total_row_idx not in flagged:
                flagged.append(total_row_idx)
                row_results[total_row_idx]["is_valid"] = False
                row_results[total_row_idx]["requires_hitl"] = True
                row_results[total_row_idx]["status"] = "TOTAL_MISMATCH"
                row_results[total_row_idx]["warning_message"] = (
                    f"Extracted total ({extracted_total:,.0f}) != sum of rows ({sum_amounts:,.0f}), diff: {total_diff:,.0f}."
                )
                row_results[total_row_idx]["suggested_correction"] = {
                    "row_idx": total_row_idx,
                    "column_idx": amt_idx,
                    "suggested_value": f"{sum_amounts:g}/-",
                }

    is_valid = (len(flagged) == 0) and total_valid
    if is_valid:
        status = "ALL_VERIFIED"
        summary = f"All {len(rows)} rows parsed cleanly. Computed sum: {sum_amounts:,.0f}/-"
        if extracted_total is not None:
            summary += f" (matches total row {extracted_total:,.0f}/-)."
    else:
        status = "NEEDS_REVIEW"
        parts = []
        if flagged:
            parts.append(f"{len(flagged)}/{len(rows)} rows flagged for review")
        if not total_valid:
            parts.append(f"Sum ({sum_amounts:,.0f}) != Total ({extracted_total:,.0f}), diff {total_diff:,.0f}")
        parts.append(f"Computed sum: {sum_amounts:,.0f}/-")
        summary = " | ".join(parts)

    return {
        "mode": "roznamcha_amount",
        "is_valid": is_valid,
        "status": status,
        "requires_hitl": not is_valid,
        "audit_summary": summary,
        "sum_of_amounts": sum_amounts,
        "extracted_total": extracted_total,
        "total_diff": total_diff,
        "amount_col_idx": amt_idx,
        "flagged_rows": sorted(flagged),
        "row_results": row_results,
    }
