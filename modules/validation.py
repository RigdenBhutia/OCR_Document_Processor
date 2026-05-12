import re
from datetime import datetime


# ── Date Standardization ───────────────────────────────────────

def standardize_date(date_str: str) -> str:
    """
    Converts any date format to YYYY-MM-DD.
    Handles: DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY, YYYY-MM-DD
    """
    if not date_str:
        return None

    # already in YYYY-MM-DD format
    if re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        return date_str

    # try common formats
    formats = [
        "%d/%m/%Y",   # 12/05/2024
        "%d-%m-%Y",   # 12-05-2024
        "%d.%m.%Y",   # 12.05.2024
        "%Y/%m/%d",   # 2024/05/12
        "%Y.%m.%d",   # 2024.05.12
        "%d-%m-%y",   # 12-05-24
    ]

    for fmt in formats:
        try:
            parsed = datetime.strptime(date_str.strip(), fmt)
            return parsed.strftime("%Y-%m-%d")
        except ValueError:
            continue

    # couldn't parse — return as is
    return date_str


# ── Amount Standardization ─────────────────────────────────────

def standardize_amount(amount_str: str) -> float:
    """
    Converts amount string to float.
    Handles: "5,000.00", "5000", "₹5000", "$5000"
    """
    if not amount_str:
        return None

    try:
        # remove currency symbols and commas
        cleaned = re.sub(r'[₹$,\s]', '', str(amount_str))
        return float(cleaned)
    except ValueError:
        return None


# ── Required Fields Per Doc Type ──────────────────────────────

REQUIRED_FIELDS = {
    "invoice":   ["invoice_no", "amount"],
    "id":        ["name", "reg_no"],
    "pharmacy":  ["date", "total"],
    "pathology": ["patient", "date"],
    "unknown":   []
}


# ── Main Validation Function ───────────────────────────────────

def validate_fields(fields: dict, doc_type: str) -> dict:
    """
    Cleans, standardizes and validates extracted fields.
    Returns validated fields with a status and any issues found.
    """

    print(f"\n[Validation] Validating fields for doc_type: {doc_type}")

    validated = {}
    issues    = []

    # ── Step 1: Standardize each field ────────────────────────
    for key, value in fields.items():

        if value is None:
            validated[key] = None
            continue

        # standardize date fields
        if "date" in key or key in ["dob", "valid_upto"]:
            standardized = standardize_date(str(value))
            validated[key] = standardized

        # standardize amount fields
        elif key in ["amount", "total", "bus_fare"]:
            standardized = standardize_amount(str(value))
            validated[key] = standardized

        # everything else — just strip whitespace
        else:
            validated[key] = str(value).strip()

    # ── Step 2: Check for missing required fields ──────────────
    required = REQUIRED_FIELDS.get(doc_type, [])

    for field in required:
        if validated.get(field) is None:
            issues.append(f"missing required field: '{field}'")

    # ── Step 3: Determine status ───────────────────────────────
    if issues:
        status = "invalid"
    else:
        status = "valid"

    # ── Step 4: Print summary ──────────────────────────────────
    print(f"[Validation] Status: {status}")
    if issues:
        for issue in issues:
            print(f"  ⚠ {issue}")
    else:
        print(f"  ✓ All required fields present")

    return {
        "fields": validated,
        "status": status,
        "issues": issues
    }