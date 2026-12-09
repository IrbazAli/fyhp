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


def is_hallucinated_number_str(raw: Any) -> bool:
    """Detects known VLM sequential digit hallucinations (e.g. '1234567890') or implausible >=8-digit khata entries."""
    if raw is None:
        return False
    s = str(raw).strip()
    for u_d, w_d in URDU_DIGITS.items():
        s = s.replace(u_d, w_d)
    digits_only = re.sub(r'\D', '', s)
    if any(seq in digits_only for seq in ("123456", "012345", "234567", "345678", "987654")):
        return True
    # Only check raw single-token digit length if not an inline addition expression like '40 + 80 + 50 = 170'
    if '+' not in s and '=' not in s and len(digits_only) >= 8:
        return True
    return False


def clean_numeric_string(raw: Any) -> Optional[float]:
    """
    Cleans raw OCR / VLM text string into a clean float.
    Removes currency symbols ('/-', '/=', 'Rs', 'PKR', 'روپے'), Urdu digits, commas.
    Supports inline '+' sums (e.g. '50+50', '40 + 80 + 50 = 170', '120+').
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

    # Handle inline equations like '40 + 80 + 50 = 170' before stripping '='
    if '=' in text and re.search(r'\d', text):
        lhs, rhs = text.split('=', 1)
        lhs_clean = clean_numeric_string(lhs)
        rhs_clean = clean_numeric_string(rhs)
        if '+' in lhs and lhs_clean is not None:
            return lhs_clean
        if rhs_clean is not None:
            return rhs_clean

    # Strip common Pakistani currency notation like '/-', '/=', 'Rs.', 'روپے', trailing '+'
    text = re.sub(r'[\/\\\-—=+]+$', '', text)
    text = re.sub(r'^(rs\.?|pkr|روپے)\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*(rs\.?|pkr|روپے)$', '', text, flags=re.IGNORECASE)
    
    # Remove commas and outer parentheses (e.g. '(6195)' -> '6195')
    text = text.replace(',', '').strip()
    if text.startswith('(') and text.endswith(')'):
        text = text[1:-1].strip()

    # Evaluate simple inline addition expressions (e.g. '50+50', '40 + 80')
    if re.fullmatch(r'\d+(?:\.\d+)?(?:\s*\+\s*\d+(?:\.\d+)?)+', text):
        try:
            return float(sum(float(part.strip()) for part in text.split('+')))
        except ValueError:
            pass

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

    # Mode 3: Single-amount Roznamcha / Khata with 4-State Munshi Block FSM
    # States: COLLECTING -> AFTER_GROSS -> AFTER_PAID -> AFTER_BALANCE
    # Rules:
    # 1. Every regular entry MUST have a name/description + amount (CREDIT_ENTRY).
    # 2. First blank-desc row (no Folio) after entries = DAY_GROSS_CREDIT (sum of above entries).
    # 3. Consecutive next blank-desc row OR 'خرچ' row = DAY_PAID_DEDUCTION (paid/minus from credit).
    # 4. Consecutive next blank-desc row OR 'کیش' row = DAY_NET_BALANCE (gross - paid).
    amt_idx = col_map["amount"] if col_map["amount"] is not None else (len(columns) - 1 if columns else None)
    desc_idx = col_map["desc"]
    fol_idx = col_map["folio"]

    def _is_kharch(d: str) -> bool:
        dl = d.strip().lower()
        return dl == "خرچ" or dl.startswith("خرچ ") or "کل خرچ" in dl

    def _is_cash(d: str) -> bool:
        dl = d.strip().lower()
        return dl in ("کیش", "حاضر کیش", "نقد کیش") or dl.startswith("کیش ")

    def _is_izafi(d: str) -> bool:
        dl = d.strip().lower()
        return dl == "اضافی" or dl.startswith("اضافی ")

    row_results: List[Dict[str, Any]] = []
    flagged: List[int] = []

    state = "COLLECTING"
    block_rows: List[Tuple[int, float]] = []
    block_sum = 0.0
    gross_val: Optional[float] = None
    paid_val: Optional[float] = None
    net_val: Optional[float] = None
    last_net_idx: Optional[int] = None

    verified_blocks = 0
    block_errors: List[str] = []
    total_credit_sum = 0.0
    total_paid_sum = 0.0
    total_gross_fallback = 0.0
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
                "index": idx, "status": "TOTAL_ROW", "row_role": "PAGE_TOTAL",
                "is_valid": parsed_amt is not None, "requires_hitl": parsed_amt is None,
                "warning_message": "" if parsed_amt is not None else "Total row amount could not be parsed."
            })
            if parsed_amt is None:
                flagged.append(idx)
            state = "COLLECTING"
            gross_val = None
            paid_val = None
            continue

        if not amt_str or amt_str in ("—", "-"):
            flagged.append(idx)
            row_results.append({
                "index": idx, "status": "MISSING_AMOUNT", "row_role": "CREDIT_ENTRY",
                "is_valid": False, "requires_hitl": True,
                "warning_message": "Missing amount in transaction row."
            })
            if state in ("AFTER_GROSS", "AFTER_BALANCE"):
                state = "COLLECTING"
                block_rows = []
                block_sum = 0.0
                gross_val = None
                paid_val = None
            continue

        if is_hallucinated_number_str(amt_str):
            flagged.append(idx)
            row_results.append({
                "index": idx, "status": "HALLUCINATED_AMOUNT", "row_role": "CREDIT_ENTRY",
                "is_valid": False, "requires_hitl": True,
                "warning_message": f"Rejected VLM digit hallucination: '{amt_str}'."
            })
            continue

        if parsed_amt is None:
            flagged.append(idx)
            row_results.append({
                "index": idx, "status": "UNPARSEABLE_AMOUNT", "row_role": "CREDIT_ENTRY",
                "is_valid": False, "requires_hitl": True,
                "warning_message": f"Invalid numeric amount: '{amt_str}'."
            })
            continue

        fol_str = str(r[fol_idx] if fol_idx is not None and fol_idx < len(r) else "").strip()
        # Any non-empty Folio (including 'Nil') marks a real transaction row; summary rows have Folio blank
        has_folio = bool(fol_str and fol_str not in ("—", "-"))
        is_blank_desc = (desc == "" or desc == "—" or desc == "-") and not has_folio

        # State: AFTER_PAID -> Consecutive blank-desc row OR کیش = DAY_NET_BALANCE (gross - paid)
        if state == "AFTER_PAID" and (is_blank_desc or _is_cash(desc)) and gross_val is not None and paid_val is not None:
            expected_net = round(gross_val - paid_val, 2)
            diff = round(abs(expected_net - parsed_amt), 2)
            ok = diff <= tolerance
            if ok:
                verified_blocks += 1
                row_results.append({
                    "index": idx, "status": "VERIFIED_BALANCE", "row_role": "DAY_NET_BALANCE",
                    "is_valid": True, "requires_hitl": False, "parsed_amount": parsed_amt,
                    "warning_message": ""
                })
            else:
                flagged.append(idx)
                msg = f"Net day total mismatch: {gross_val:,.0f} - {paid_val:,.0f} = {expected_net:,.0f}, read {parsed_amt:,.0f} (diff {diff:,.0f})."
                block_errors.append(msg)
                row_results.append({
                    "index": idx, "status": "BLOCK_BALANCE_MISMATCH", "row_role": "DAY_NET_BALANCE",
                    "is_valid": False, "requires_hitl": True, "parsed_amount": parsed_amt,
                    "warning_message": msg,
                    "suggested_correction": {"row_idx": idx, "column_idx": amt_idx, "suggested_value": f"{expected_net:g}/-"}
                })
            net_val = parsed_amt
            last_net_idx = idx
            gross_val = parsed_amt
            paid_val = None
            block_rows = [(idx, parsed_amt)]
            block_sum = parsed_amt
            state = "AFTER_BALANCE"
            continue

        # State: AFTER_BALANCE -> Auto-detect blank additions (اضافی) when followed by larger net balance
        if state == "AFTER_BALANCE" and is_blank_desc and net_val is not None and last_net_idx is not None and idx + 1 < len(rows):
            next_row = rows[idx + 1]
            next_desc_val = str(next_row[desc_idx] if desc_idx is not None and desc_idx < len(next_row) else "").strip()
            next_fol_val = str(next_row[fol_idx] if fol_idx is not None and fol_idx < len(next_row) else "").strip()
            next_has_fol = bool(next_fol_val and next_fol_val not in ("—", "-"))
            next_is_summary = (next_desc_val in ("", "—", "-") and not next_has_fol) or _is_cash(next_desc_val)
            next_amt_val = clean_numeric_string(next_row[amt_idx] if amt_idx is not None and amt_idx < len(next_row) else "")
            if next_is_summary and next_amt_val is not None and next_amt_val > net_val:
                add_diff = abs((net_val + parsed_amt) - next_amt_val)
                sub_diff = abs((net_val - parsed_amt) - next_amt_val)
                if add_diff <= tolerance or add_diff < sub_diff * 0.25:
                    block_rows = [(last_net_idx, net_val), (idx, parsed_amt)]
                    block_sum = net_val + parsed_amt
                    total_credit_sum += parsed_amt
                    gross_val = None
                    paid_val = None
                    state = "COLLECTING"
                    row_results.append({
                        "index": idx, "status": "ADDITION_ROW", "row_role": "BALANCE_ADDITION",
                        "is_valid": True, "requires_hitl": False, "parsed_amount": parsed_amt,
                        "warning_message": ""
                    })
                    continue

        # State: AFTER_GROSS or AFTER_BALANCE -> Consecutive blank-desc OR خرچ = DAY_PAID_DEDUCTION
        if state in ("AFTER_GROSS", "AFTER_BALANCE") and (_is_kharch(desc) or is_blank_desc) and gross_val is not None:
            paid_val = parsed_amt
            total_paid_sum += parsed_amt
            row_results.append({
                "index": idx, "status": "EXPENSE_ROW", "row_role": "DAY_PAID_DEDUCTION",
                "is_valid": True, "requires_hitl": False, "parsed_amount": parsed_amt,
                "warning_message": ""
            })
            state = "AFTER_PAID"
            continue

        # State: COLLECTING -> Check blank-description row (Subtotal vs Phantom vs Missing Name)
        if state == "COLLECTING" and (desc == "" or desc == "—" or desc == "-"):
            # Look ahead to distinguish a mid-block missed description from a genuine day credit subtotal
            next_is_named_entry = False
            if idx + 1 < len(rows):
                next_desc = str(rows[idx + 1][desc_idx] if desc_idx is not None and desc_idx < len(rows[idx + 1]) else "").strip()
                if next_desc and next_desc not in ("—", "-") and not _is_kharch(next_desc) and not _is_cash(next_desc):
                    next_is_named_entry = True

            # Folio-concatenation phantom guard (e.g. previous Folio '278' merged into '278400' splitting the block)
            prev_fol_str = str(rows[idx - 1][fol_idx] if idx > 0 and fol_idx is not None and fol_idx < len(rows[idx - 1]) else "").strip()
            prev_fol_digits = re.sub(r'\D', '', prev_fol_str)
            amt_int_str = str(int(round(parsed_amt))) if parsed_amt >= 0 else ""
            breaks_block = abs(round(block_sum, 2) - parsed_amt) > tolerance
            is_folio_prefix_phantom = bool(
                not has_folio
                and prev_fol_digits
                and len(prev_fol_digits) >= 2
                and len(amt_int_str) > len(prev_fol_digits)
                and amt_int_str.startswith(prev_fol_digits)
                and breaks_block
                and (next_is_named_entry or (block_sum > 0 and parsed_amt > block_sum * 3.0))
            )
            if is_folio_prefix_phantom:
                flagged.append(idx)
                row_results.append({
                    "index": idx, "status": "PHANTOM_ROW_SUSPECT", "severity": "danger",
                    "row_role": "CREDIT_ENTRY", "is_valid": False, "requires_hitl": True,
                    "parsed_amount": parsed_amt,
                    "warning_message": (
                        f"Suspected phantom row (amount '{amt_int_str}' starts with previous Folio "
                        f"'{prev_fol_digits}' and breaks block) — Keep (✓) or Cancel (✕) this row."
                    ),
                })
                continue

            is_missing_name_guard = (
                has_folio
                or len(block_rows) == 0
                or (block_sum > 0 and parsed_amt < block_sum * 0.45 and next_is_named_entry)
            )
            if is_missing_name_guard:
                # Empty description with Folio data is a cropping/extraction artifact -> danger row (tick/cross UI)
                flagged.append(idx)
                block_rows.append((idx, parsed_amt))
                block_sum += parsed_amt
                total_gross_fallback += parsed_amt
                total_credit_sum += parsed_amt
                if has_folio:
                    row_results.append({
                        "index": idx, "status": "FOLIO_WITHOUT_DESC", "severity": "danger",
                        "row_role": "CREDIT_ENTRY", "is_valid": False, "requires_hitl": True,
                        "parsed_amount": parsed_amt,
                        "warning_message": "Empty description cannot have a Folio (cropping issue) — Keep (✓) or Cancel (✕) this row."
                    })
                else:
                    row_results.append({
                        "index": idx, "status": "MISSING_DESCRIPTION", "row_role": "CREDIT_ENTRY",
                        "is_valid": False, "requires_hitl": True, "parsed_amount": parsed_amt,
                        "warning_message": "Transaction row requires a name/description (only summary rows may leave it blank)."
                    })
                continue

            # Genuine 1st blank-description row after >=1 named entries -> DAY_GROSS_CREDIT
            expected_sub = round(block_sum, 2)
            diff = round(abs(expected_sub - parsed_amt), 2)
            ok = diff <= tolerance
            if ok:
                verified_blocks += 1
                row_results.append({
                    "index": idx, "status": "VERIFIED_SUBTOTAL", "row_role": "DAY_GROSS_CREDIT",
                    "is_valid": True, "requires_hitl": False, "parsed_amount": parsed_amt,
                    "warning_message": ""
                })
            else:
                flagged.append(idx)
                signed_diff = round(expected_sub - parsed_amt, 2)
                localized_hint = ""
                dup_found = False

                # First check if excess (+signed_diff) equals a FOLIO_WITHOUT_DESC or duplicated amount row
                if signed_diff > 0:
                    amt_counts: Dict[float, List[int]] = {}
                    for b_idx, b_val in block_rows:
                        key_v = round(b_val, 2)
                        amt_counts.setdefault(key_v, []).append(b_idx)

                    dup_target_idx: Optional[int] = None
                    for b_idx, b_val in block_rows:
                        if abs(b_val - signed_diff) <= tolerance and b_idx < len(row_results):
                            if row_results[b_idx].get("status") in ("FOLIO_WITHOUT_DESC", "MISSING_DESCRIPTION"):
                                dup_target_idx = b_idx
                                break
                    if dup_target_idx is None:
                        for key_v, idxs_list in amt_counts.items():
                            if len(idxs_list) >= 2 and abs(key_v - signed_diff) <= tolerance:
                                # Prefer flagging the copy with missing description or the second copy
                                dup_target_idx = idxs_list[-1]
                                for cand_i in idxs_list:
                                    if cand_i < len(row_results) and row_results[cand_i].get("status") in ("FOLIO_WITHOUT_DESC", "MISSING_DESCRIPTION"):
                                        dup_target_idx = cand_i
                                        break
                                break

                    if dup_target_idx is not None and dup_target_idx < len(row_results):
                        dup_found = True
                        localized_hint = f" Likely extra/duplicate row {dup_target_idx + 1} (+{signed_diff:,.0f}/-) — click ✕ to cancel it."
                        row_results[dup_target_idx]["requires_hitl"] = True
                        row_results[dup_target_idx]["is_valid"] = False
                        row_results[dup_target_idx]["severity"] = "danger"
                        if row_results[dup_target_idx].get("status") != "FOLIO_WITHOUT_DESC":
                            row_results[dup_target_idx]["status"] = "DUPLICATE_ROW_SUSPECT"
                        row_results[dup_target_idx]["warning_message"] = (
                            f"Extra/duplicate row (+{signed_diff:,.0f}/-) causes block mismatch — Keep (✓) or Cancel (✕) this row."
                        )
                        if dup_target_idx not in flagged:
                            flagged.append(dup_target_idx)

                if not dup_found:
                    for b_idx, b_val in block_rows:
                        candidate = round(b_val - signed_diff, 2)
                        if candidate > 0 and b_idx < len(row_results):
                            s_orig = str(int(round(b_val)))
                            s_cand = str(int(round(candidate)))
                            if s_orig[0] == s_cand[0] or abs(len(s_orig) - len(s_cand)) <= 1:
                                localized_hint = f" Possible misread on row {b_idx + 1}: {b_val:,.0f} -> {candidate:,.0f}."
                                row_results[b_idx]["requires_hitl"] = True
                                row_results[b_idx]["is_valid"] = False
                                row_results[b_idx]["status"] = "SUSPECT_ROW"
                                row_results[b_idx]["warning_message"] = (
                                    f"Block sum differs by {signed_diff:+,.0f}; if this row is {candidate:,.0f}/-, block balances to {parsed_amt:,.0f}/-."
                                )
                                row_results[b_idx]["suggested_correction"] = {
                                    "row_idx": b_idx, "column_idx": amt_idx, "suggested_value": f"{candidate:g}/-"
                                }
                                if b_idx not in flagged:
                                    flagged.append(b_idx)
                                break

                msg = f"Day credit subtotal mismatch: sum of {len(block_rows)} rows ({expected_sub:,.0f}) != total ({parsed_amt:,.0f}), diff {diff:,.0f}.{localized_hint}"
                block_errors.append(msg)
                row_results.append({
                    "index": idx, "status": "BLOCK_MATH_MISMATCH", "row_role": "DAY_GROSS_CREDIT",
                    "is_valid": False, "requires_hitl": True, "parsed_amount": parsed_amt,
                    "warning_message": msg,
                    "suggested_correction": {"row_idx": idx, "column_idx": amt_idx, "suggested_value": f"{expected_sub:g}/-"}
                })

            gross_val = parsed_amt
            paid_val = None
            block_rows = []
            block_sum = 0.0
            state = "AFTER_GROSS"
            continue

        # Named خرچ outside AFTER_GROSS/AFTER_BALANCE
        if _is_kharch(desc):
            paid_val = parsed_amt
            total_paid_sum += parsed_amt
            if gross_val is None and block_sum > 0:
                gross_val = block_sum
            row_results.append({
                "index": idx, "status": "EXPENSE_ROW", "row_role": "DAY_PAID_DEDUCTION",
                "is_valid": True, "requires_hitl": False, "parsed_amount": parsed_amt,
                "warning_message": ""
            })
            state = "AFTER_PAID"
            continue

        # Transition from AFTER_GROSS / AFTER_BALANCE / AFTER_PAID into a new named entry
        if state in ("AFTER_GROSS", "AFTER_BALANCE", "AFTER_PAID"):
            if state == "AFTER_BALANCE" and _is_izafi(desc) and net_val is not None and last_net_idx is not None:
                # Addition on top of verified net balance (e.g. اضافی 200)
                block_rows = [(last_net_idx, net_val), (idx, parsed_amt)]
                block_sum = net_val + parsed_amt
            elif state == "AFTER_BALANCE" and _is_cash(desc) and net_val is not None:
                # Cross-day carry-forward check: previous net balance should match next opening کیش
                cf_diff = round(abs(net_val - parsed_amt), 2)
                if cf_diff <= tolerance:
                    verified_blocks += 1
                block_rows = [(idx, parsed_amt)]
                block_sum = parsed_amt
            else:
                block_rows = [(idx, parsed_amt)]
                block_sum = parsed_amt
            gross_val = None
            paid_val = None
            net_val = None
            state = "COLLECTING"
            total_credit_sum += parsed_amt
            total_gross_fallback += parsed_amt
            row_results.append({
                "index": idx, "status": "PARSED_OK", "row_role": "CREDIT_ENTRY",
                "is_valid": True, "requires_hitl": False, "parsed_amount": parsed_amt,
                "warning_message": ""
            })
            continue

        # Regular named entry inside COLLECTING
        block_rows.append((idx, parsed_amt))
        block_sum += parsed_amt
        total_credit_sum += parsed_amt
        total_gross_fallback += parsed_amt
        row_results.append({
            "index": idx, "status": "PARSED_OK", "row_role": "CREDIT_ENTRY",
            "is_valid": True, "requires_hitl": False, "parsed_amount": parsed_amt,
            "warning_message": ""
        })

    sum_amounts = round(total_credit_sum if total_credit_sum > 0 else total_gross_fallback, 2)
    computed_net = round(sum_amounts - total_paid_sum, 2) if total_paid_sum > 0 else sum_amounts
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
        summary = f"All {len(rows)} rows passed Roznamcha validation"
        if verified_blocks:
            summary += f" ({verified_blocks} block checks verified)."
        else:
            summary += f". Sum: {sum_amounts:,.0f}/-"
    else:
        status = "NEEDS_REVIEW"
        parts = []
        if flagged:
            parts.append(f"{len(flagged)}/{len(rows)} rows flagged")
        if block_errors:
            parts.append(block_errors[0])
        elif not total_valid:
            parts.append(f"Sum ({sum_amounts:,.0f}) != Total ({extracted_total:,.0f}), diff {total_diff:,.0f}")
        summary = " | ".join(parts)

    return {
        "mode": "roznamcha_amount",
        "is_valid": is_valid,
        "status": status,
        "requires_hitl": not is_valid,
        "audit_summary": summary,
        "sum_of_amounts": sum_amounts,
        "total_credit": round(total_credit_sum, 2),
        "total_paid": round(total_paid_sum, 2),
        "net_balance": computed_net,
        "extracted_total": extracted_total,
        "total_diff": total_diff,
        "verified_blocks": verified_blocks,
        "amount_col_idx": amt_idx,
        "flagged_rows": sorted(set(flagged)),
        "row_results": row_results,
    }


def solve_block_with_beams(
    columns: List[str],
    rows: List[List[Any]],
    beam_candidates_by_row: Dict[int, List[str]],
    tolerance: float = 1.0,
    relative_tolerance: float = 0.01,
) -> Dict[int, Tuple[str, int]]:
    """
    Tests top-K VLM beam candidates on rows within mismatched Roznamcha blocks.
    Returns {row_idx: (winning_amount_str, beam_rank_1based)} for single-row or
    pairwise substitutions that strictly reduce flagged rows (preferring 0 flags).
    """
    base_res = validate_ledger_table(columns, rows, tolerance=tolerance, relative_tolerance=relative_tolerance)
    amt_idx = base_res.get("amount_col_idx")
    if amt_idx is None or base_res.get("is_valid"):
        return {}

    base_flags = len(base_res.get("flagged_rows", []))
    base_verified = base_res.get("verified_blocks", 0)
    best_score = (base_flags, -base_verified)
    best_patch: Dict[int, Tuple[str, int]] = {}

    def _is_meaningful_improvement(score: Tuple[int, int]) -> bool:
        # Must strictly reduce flagged rows OR strictly increase verified_blocks without adding flags
        return score[0] < base_flags or (score[0] == base_flags and score[1] < -base_verified)

    base_row_res = base_res.get("row_results", [])
    verified_amts_by_row: Dict[int, float] = {}
    for i, rr in enumerate(base_row_res):
        if i < len(rows) and amt_idx < len(rows[i]) and rr.get("is_valid"):
            nv = clean_numeric_string(rows[i][amt_idx])
            if nv is not None:
                verified_amts_by_row[i] = nv

    def _is_neighbor_leak(target_idx: int, cand_val: float) -> bool:
        orig_val = clean_numeric_string(rows[target_idx][amt_idx]) if target_idx < len(rows) and amt_idx < len(rows[target_idx]) else None
        if orig_val is not None and abs(cand_val - orig_val) <= 1e-6:
            return False
        for nb in (target_idx - 1, target_idx + 1):
            nb_val = verified_amts_by_row.get(nb)
            if nb_val is not None and abs(cand_val - nb_val) <= 1e-6:
                return True
        return False

    # 1. Try single-row beam substitutions
    for r_idx, cands in beam_candidates_by_row.items():
        if r_idx >= len(rows):
            continue
        for rank, cand_str in enumerate(cands, start=1):
            cand_val = clean_numeric_string(cand_str)
            if cand_val is None or _is_neighbor_leak(r_idx, cand_val):
                continue
            trial = [list(r) for r in rows]
            trial[r_idx][amt_idx] = cand_str
            res = validate_ledger_table(columns, trial, tolerance=tolerance, relative_tolerance=relative_tolerance)
            score = (len(res.get("flagged_rows", [])), -res.get("verified_blocks", 0))
            if _is_meaningful_improvement(score) and score < best_score:
                best_score = score
                best_patch = {r_idx: (cand_str, rank)}
                if score[0] == 0:
                    return best_patch

    # 2. Try pairwise beam substitutions among top-3 beams if single-row didn't reach 0
    row_keys = [k for k in beam_candidates_by_row.keys() if k < len(rows)]
    if len(row_keys) >= 2 and best_score[0] > 0:
        for i in range(len(row_keys)):
            for j in range(i + 1, len(row_keys)):
                r1, r2 = row_keys[i], row_keys[j]
                for rank1, c1 in enumerate(beam_candidates_by_row[r1][:3], start=1):
                    v1 = clean_numeric_string(c1)
                    if v1 is None or _is_neighbor_leak(r1, v1):
                        continue
                    for rank2, c2 in enumerate(beam_candidates_by_row[r2][:3], start=1):
                        v2 = clean_numeric_string(c2)
                        if v2 is None or _is_neighbor_leak(r2, v2):
                            continue
                        trial = [list(r) for r in rows]
                        trial[r1][amt_idx] = c1
                        trial[r2][amt_idx] = c2
                        res = validate_ledger_table(columns, trial, tolerance=tolerance, relative_tolerance=relative_tolerance)
                        score = (len(res.get("flagged_rows", [])), -res.get("verified_blocks", 0))
                        if _is_meaningful_improvement(score) and score < best_score:
                            best_score = score
                            best_patch = {r1: (c1, rank1), r2: (c2, rank2)}
                            if score[0] == 0:
                                return best_patch

    return best_patch
