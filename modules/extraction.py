import re

from matplotlib import lines, text
from modules.validation import standardize_date


# ── Utility Functions ──────────────────────────────────────────

def find_value_after_label(lines: list, labels: list) -> str:
    """
    Searches through layout lines for a label keyword,
    then returns the value that appears after it on the same line.

    Example:
      line = ["DOB", ":", "18-12-2004"]
      label = "DOB"
      returns "18-12-2004"
    """
    for line in lines:
        line_lower = [w.lower() for w in line]
        for label in labels:
            label_lower = label.lower()
            # check if any word in the line matches the label
            for i, word in enumerate(line_lower):
                if label_lower in word:
                    # grab everything after this word
                    # skip ":" if it appears right after
                    rest = line[i+1:]
                    rest = [w for w in rest if w.strip() not in [":", "-", ""]]
                    if rest:
                        return " ".join(rest)
    return None


def find_regex_in_text(pattern: str, text: str) -> str:
    """
    Searches for a regex pattern in the full OCR text.
    Returns first match or None.
    """
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group().strip()
    return None


# filler words that appear at the start of extracted values
LEADING_FILLERS = ["no.", "no", "gr.", "gr", "upto", "till", ":", "-", "number", "num"]

def clean_value(value: str) -> str:
    if not value:
        return None

    # remove markdown links [B.Tech](http://B.Tech) → B.Tech
    value = re.sub(r'\[(.+?)\]\(.+?\)', r'\1', value)

    value = value.strip()
    value = re.sub(r'\s+', ' ', value)

    # strip leading filler words one by one
    # e.g. "No. 22U10842"   → "22U10842"
    # e.g. "Gr. B+"         → "B+"
    # e.g. "upto 30.06.2026"→ "30.06.2026"
    words = value.split()
    while words and words[0].lower().rstrip('.') in LEADING_FILLERS:
        words.pop(0)

    return " ".join(words) if words else None

# ── Doc Type Specific Extractors ──────────────────────────────

def extract_id(text: str, lines: list) -> dict:
    """
    Generic ID extractor — works for any ID card type.
    College ID, Voter ID, Aadhaar, PAN, Driving License etc.
    Extracts all key:value pairs found on the document.
    """

    extracted = {}

    # ── Step 1: Extract all label:value pairs generically ──────
    # ── Step 1: Extract all label:value pairs generically ──────
    for line in lines:
        line_text = " ".join(line)

        if ":" in line_text:
            parts = line_text.split(":", 1)
            label = parts[0].strip().lower().replace(" ", "_")
            value = parts[1].strip()

            # only keep if:
            # - label is short enough
            # - label contains no digits (filters "validupto_30.06")
            # - label is not empty
            # - value is not empty
            if (label and value
                    and len(label) < 20
                    and not re.search(r'\d', label)):   # ← key fix
                extracted[label] = clean_value(value)

    # ── Step 2: Known field fallbacks ──────────────────────────
    # these run if Step 1 didn't find them

    # name
    if not any("name" in k for k in extracted.keys()):
        name = find_value_after_label(lines, ["name", "full name"])
        if not name:
            # look for Mr/Mrs/Ms prefix
            for line in lines:
                for i, word in enumerate(line):
                    if word.lower() in ["mr.", "mrs.", "ms.", "mr", "mrs", "ms"]:
                        rest = line[i+1:]
                        if rest:
                            name = " ".join(rest)
                            break
                if name:
                    break
        if name:
            name = name.replace('-', ' ')              # ← add this
            name = re.sub(r'\s+', ' ', name).strip()  
            extracted["name"] = clean_value(name)

    # dob
    if not any(k in extracted for k in ["dob", "date_of_birth", "birth_date"]):
        dob = find_value_after_label(lines, ["dob", "date of birth", "d.o.b", "birth date"])
        if not dob:
            dob = find_regex_in_text(r'\d{2}[-/]\d{2}[-/]\d{4}', text)
        if dob:
            extracted["dob"] = clean_value(dob)

    # reg_no / id_no / voter_id / aadhaar_no / pan_no
    if not any(k in extracted for k in ["reg_no", "id_no", "voter_id",
                                         "aadhaar_no", "pan_no", "regn_no"]):
        reg_no = find_value_after_label(lines, [
            "regn no", "regn", "reg no", "registration",
            "voter id", "aadhaar", "pan", "id no", "roll no"
        ])
        if reg_no:
            reg_no = re.sub(r'^no\.?\s*', '', reg_no, flags=re.IGNORECASE).strip()
            reg_no = reg_no.replace(' ', '')                        
            reg_no = re.sub(r'^(\d{2})0(\d{5,})$', r'\1U\2', reg_no)
            extracted["reg_no"] = clean_value(reg_no)

    # address — voter ID and Aadhaar have this
    if not any("address" in k for k in extracted.keys()):
        address = find_value_after_label(lines, ["address", "addr"])
        if address:
            extracted["address"] = clean_value(address)

    # father / husband name — voter ID specific
    if not any(k in extracted for k in ["father", "father_name", "husband_name"]):
        father = find_value_after_label(lines, [
            "father", "father name", "s/o", "d/o", "husband", "w/o"
        ])
        if father:
            extracted["father_name"] = clean_value(father)

    # gender
    if "gender" not in extracted:
        gender = find_value_after_label(lines, ["gender", "sex"])
        if not gender:
            # detect from text directly
            if re.search(r'\bmale\b', text, re.IGNORECASE):
                gender = "Male"
            elif re.search(r'\bfemale\b', text, re.IGNORECASE):
                gender = "Female"
        if gender:
            extracted["gender"] = clean_value(gender)

    # valid upto
    if not any(k in extracted for k in ["valid_upto", "validity", "expiry"]):
        valid_upto = find_value_after_label(lines, [
            "valid upto", "valid till", "validity", "validupto", "expiry"
        ])
        if valid_upto:
            valid_upto = valid_upto.replace(":", ".")
            match = re.search(r'\d{2}[./]\d{2}[./]\d{4}', valid_upto)
            if match:
                valid_upto = match.group(0)
            extracted["valid_upto"] = clean_value(valid_upto)
        else:
            # take last date found — usually valid upto
            dates = re.findall(r'\d{2}[./-]\d{2}[./-]\d{4}', text)
            if len(dates) > 1:
                extracted["valid_upto"] = dates[-1]

    # blood group
    blood_key = next((k for k in extracted if "blood" in k), None)
    if blood_key:
        value = extracted[blood_key]
        match = re.search(r'\b(A|B|AB|O)[+\-]?\b', str(value), re.IGNORECASE)
        if match:
            raw = match.group(0).upper()
            if not raw.endswith(('+', '-')):
                raw = raw + '+'
            extracted[blood_key] = raw
    else:
        blood = find_value_after_label(lines, ["blood gr", "blood group", "blood"])
        if blood:
            match = re.search(r'\b(A|B|AB|O)[+\-]?\b', blood, re.IGNORECASE)
            if match:
                raw = match.group(0).upper()
                if not raw.endswith(('+', '-')):
                    raw = raw + '+'
                extracted["blood_group"] = raw

    # department / programme — college ID specific
    if "department" not in extracted:
        dept = find_value_after_label(lines, ["department", "dept"])
        if dept:
            extracted["department"] = clean_value(dept)

    if "programme" not in extracted:
        prog = find_value_after_label(lines, ["programme", "program", "course"])
        if prog:
            extracted["programme"] = clean_value(prog)

        

    # ── Step 3: Standardize date fields ────────────────────────
    date_keys = ["dob", "date_of_birth", "birth_date", "valid_upto",
                 "validity", "expiry", "issue_date"]
    for key in list(extracted.keys()):
        if key in date_keys or "date" in key:
            if extracted[key]:
                # fix colon used instead of dot
                val = str(extracted[key]).replace(":", ".")
                # try to parse and standardize
                for fmt in ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
                            "%Y-%m-%d", "%Y/%m/%d"]:
                    try:
                        from datetime import datetime
                        parsed = datetime.strptime(val.strip(), fmt)
                        extracted[key] = parsed.strftime("%Y-%m-%d")
                        break
                    except ValueError:
                        continue

    # ── Step 4: Remove empty values ────────────────────────────
    extracted = {k: v for k, v in extracted.items() if v}

    print(f"[Extraction] Found {len(extracted)} fields")

    return extracted


def extract_invoice(text: str, lines: list) -> dict:
    """Extracts fields from invoices."""

    # ── Invoice No ─────────────────────────────────────────────
    invoice_no = find_value_after_label(lines, ["invoice no", "invoice number", "bill no"])
    if not invoice_no:
    # handles spaces inserted by OCR — "RW 825-A 000415779"
      match = re.search(r'([A-Z]{1,3}\s*\d{2,3}\s*-\s*[A-Z]\s*\d{6,})', text, re.IGNORECASE)
      if match:
        # remove spaces OCR inserted inside the invoice number
        invoice_no = match.group(1).replace(" ", "")
    if not invoice_no:
      match = re.search(r'invoice\s*no[\.:]?\s*:?\s*([A-Za-z0-9\-/]+)', text, re.IGNORECASE)
      if match:
        invoice_no = match.group(1)

    # ── Date ───────────────────────────────────────────────────
    date = find_value_after_label(lines, ["date", "invoice date", "bill date"])
    if not date:
        match = re.search(r'date[:\s]*(\d{4}[-/]\d{2}[-/]\d{2}|\d{2}[-/]\d{2}[-/]\d{4})', text, re.IGNORECASE)
        if match:
            date = match.group(1)
    if not date:
        date = find_regex_in_text(r'\d{4}[-/]\d{2}[-/]\d{2}', text)
    if not date:
        date = find_regex_in_text(r'\d{2}[-/]\d{2}[-/]\d{4}', text)

    # ── Amount ─────────────────────────────────────────────────
    amount = None
    for line in lines:
        line_lower = [w.lower() for w in line]
        if any("total" in w for w in line_lower):
            numbers = [w for w in line if re.match(r'^\d+\.?\d*$', w)]
            if numbers:
                amount = numbers[-1]
                break
    if not amount:
        match = re.search(r'(total|amount)[:\s]*[₹$]?\s*(\d+\.?\d*)', text, re.IGNORECASE)
        if match:
            amount = match.group(2)
    if not amount:
        match = re.search(r'(\d+\.?\d*)\s*INR', text, re.IGNORECASE)
        if match:
            amount = match.group(1)

    # ── GSTIN ──────────────────────────────────────────────────
    match = re.search(r'\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9][Z][A-Z0-9])\b', text, re.IGNORECASE)
    gstin = match.group(1).upper() if match else None

    if not gstin:
        for i, line in enumerate(lines):
            line_text = " ".join(line).lower()
            if "gst" in line_text and "number" in line_text:
                if i + 1 < len(lines):
                    next_line_tokens = lines[i+1]
                    for token in next_line_tokens:
                        if re.match(r'^\d{2}[A-Z]', token, re.IGNORECASE) and len(token) >= 10:
                            gstin = token.upper()
                            break
                break

    if not gstin:
        matches = re.findall(r'\b(\d{2}[A-Z0-9]{10,13})\b', text, re.IGNORECASE)
        if matches:
            gstin = max(matches, key=len).upper()

    # ── Vendor ─────────────────────────────────────────────────
    vendor = find_value_after_label(lines, ["vendor", "seller", "from", "sold by", "shipped by"])
    if not vendor:
        known_vendors = {
            "makemytrip": "MakeMyTrip",
            "redbus":     "RedBus",
            "amazon":     "Amazon",
            "flipkart":   "Flipkart",
            "shiprocket": "Shiprocket",
            "irctc":      "IRCTC"
        }
        text_lower = text.lower()
        for key, name in known_vendors.items():
            if key in text_lower:
                vendor = name
                break

    return {
        "invoice_no": clean_value(invoice_no),
        "date":       clean_value(date),
        "amount":     clean_value(amount),
        "gstin":      clean_value(gstin),
        "vendor":     clean_value(vendor)
    }

def extract_pathology(text: str, lines: list) -> dict:
    """Extracts fields from pathology reports."""

    # ── Patient ────────────────────────────────────────────────
    patient = find_value_after_label(lines, ["patient", "patient name", "name"])
    if not patient:
        for line in lines:
            for i, word in enumerate(line):
                word_lower = word.lower()
                # handle "Mr." separate AND "Mr.Rohan" fused
                if (word_lower.startswith("mr.") or 
                    word_lower.startswith("mrs.") or 
                    word_lower.startswith("ms.")):
                    
                    # extract name — remove the prefix first
                    after_prefix = word.split(".", 1)[-1]  # "Rohan" from "Mr.Rohan"
                    rest = []
                    if after_prefix:
                        rest.append(after_prefix)
                    rest.extend(line[i+1:])   # add remaining words on same line
                    rest = [w for w in rest if w.strip()]
                    if rest:
                        patient = " ".join(rest)
                        break
            if patient:
                break
    if patient:
        patient = patient.replace('-', ' ')
        patient = re.sub(r'\s+', ' ', patient).strip()

    # ── Age ────────────────────────────────────────────────────
    age = None
    for line in lines:
        for i, word in enumerate(line):
            if word.lower().startswith("age"):
                if ":" in word and len(word) > 4:
                    # fused "Age:28,Male" — extract just after colon
                    age = word.split(":", 1)[-1].strip()
                else:
                    # separate "Age :" — grab next word only
                    rest = [w for w in line[i+1:] 
                            if w.strip() not in [":", ""]]
                    if rest:
                        age = rest[0]  # just first token e.g. "23,"
                # clean trailing comma
                if age:
                    age = age.rstrip(",").strip()
                break
        if age:
            break

    # ── Report No ──────────────────────────────────────────────
    report_no = find_value_after_label(lines, ["report no", "lab no", "sample no", "uhid"])
    if not report_no:
        # handle fused "UHIO:3030" — extract value after colon
        for line in lines:
            for word in line:
                if word.lower().startswith("uhid") or word.lower().startswith("uhio"):
                    if ":" in word:
                        report_no = word.split(":", 1)[-1].strip()
                        break
            if report_no:
                break
    if not report_no:
        match = re.search(r'([A-Z]\d{5,})', text)
        if match:
            report_no = match.group(1)

    # ── Date ───────────────────────────────────────────────────
    date = find_value_after_label(lines, ["date", "report date", "collection date"])
    if not date:
        date = find_regex_in_text(r'\d{2}[-/]\d{2}[-/]\d{4}', text)
    if not date:
        date = find_regex_in_text(r'\d{4}[-/]\d{2}[-/]\d{2}', text)
    if not date:
        # extract year from footer timestamp e.g. "202355.50" → "2023"
        match = re.search(r'\b(202[0-9])\d{2}', text)
        if match:
            date = match.group(1)
    if not date:
        match = re.search(r'\b(20\d{2})\b', text)
        if match:
            date = match.group(1)

            
    # ── Doctor ─────────────────────────────────────────────────
    doctor = find_value_after_label(lines, ["doctor", "referred by", "physician"])
    if not doctor:
        for line in lines:
            line_text = " ".join(line)
            if "Dr." in line_text:
                matches = re.findall(
                    r'Dr\.\s+([A-Za-z][a-z\']+(?:\s+[A-Za-z][A-Za-z\']+){0,2})',
                    line_text
                )
                clean = [m for m in matches if not re.search(r'[$@#0-9]', m)]
                if clean:
                    name = clean[0]
                    # strip trailing "Dr" or "Dr." if regex grabbed it
                    name = re.sub(r'\s+Dr\.?$', '', name, flags=re.IGNORECASE).strip()
                    doctor = "Dr. " + name
                    break

    return {
        "patient":   clean_value(patient),
        "age":       clean_value(age),
        "doctor":    clean_value(doctor),
        "date":      clean_value(date),
        "report_no": clean_value(report_no)
    }

def extract_pharmacy(text: str, lines: list) -> dict:
    """Extracts fields from pharmacy bills."""

    # ── Patient ────────────────────────────────────────────────
    patient = find_value_after_label(lines, ["patient name", "patient"])
    if not patient:
        for line in lines:
            for i, word in enumerate(line):
                word_lower = word.lower()
                if (word_lower.startswith("mr.") or
                    word_lower.startswith("mrs.") or
                    word_lower.startswith("ms.")):
                    after_prefix = word.split(".", 1)[-1]
                    rest = []
                    if after_prefix:
                        rest.append(after_prefix)
                    rest.extend(line[i+1:])
                    rest = [w for w in rest if w.strip()]
                    if rest:
                        patient = " ".join(rest)
                        break
                elif word.lower() in ["mr.", "mrs.", "ms.", "mr", "mrs", "ms"]:
                    rest = line[i+1:]
                    name_parts = []
                    for w in rest:
                        if w.lower() in ["payer", "cash", "age", "address",
                                         "phone", "mob", "to", "bill", "name"]:
                            break
                        name_parts.append(w)
                    if name_parts:
                        patient = " ".join(name_parts)
                        break
            if patient:
                break
    if patient:
        patient = re.sub(r'^name\s+', '', patient, flags=re.IGNORECASE).strip()
        patient = re.sub(r'^(mr\.|mrs\.|ms\.)\s*', '', patient, flags=re.IGNORECASE).strip()
        patient = re.split(r'\s+(payer|cash|age|phone|to)\b', patient, flags=re.IGNORECASE)[0].strip()

    # ── Doctor ─────────────────────────────────────────────────
    doctor = find_value_after_label(lines, ["doctor", "physician", "prescribed by", "consulting"])
    if not doctor:
        for line in lines:
            line_text = " ".join(line)
            if "Dr." in line_text or "DR." in line_text:
                matches = re.findall(r'Dr\.?\s*([A-Za-z][A-Za-z\']+(?:\s+[A-Za-z][A-Za-z\']+){0,2})', line_text)
                clean   = [m for m in matches if not re.search(r'[$@#0-9]', m)]
                if clean:
                    name = clean[-1]
                    name = re.sub(r'\s+Dr\.?$', '', name, flags=re.IGNORECASE).strip()
                    doctor = "Dr. " + name
                    break

    # ── Date ───────────────────────────────────────────────────
    date = find_value_after_label(lines, ["date", "bill date", "invoice date"])
    if date:
        match = re.search(r'(\d{2}[/-]\d{2}[/-]\d{4})', date)
        date  = match.group(1) if match else None
    if not date:
        match = re.search(r'(\d{2}[/-]\d{2}[/-]\d{4})', text)
        date  = match.group(1) if match else None
    if not date:
        match = re.search(r'(\d{4}[/-]\d{2}[/-]\d{2})', text)
        date  = match.group(1) if match else None

    # ── Bill No ────────────────────────────────────────────────
    bill_no = find_value_after_label(lines, ["bill no", "bill number", "receipt no", "invoice no"])
    if not bill_no:
        match = re.search(r'bill\s*no\s*([A-Za-z]+)\s*(\d{2}/\d{4,})', text, re.IGNORECASE)
        if match:
            bill_no = match.group(1) + "/" + match.group(2)
    if not bill_no:
        match = re.search(r'bill\s*no[\.:]?\s*([A-Za-z0-9\-/\s]{3,20})', text, re.IGNORECASE)
        if match:
            bill_no = match.group(1).strip().replace(" ", "/")

    # ── Total ──────────────────────────────────────────────────
    total = None
    for line in lines:
        line_lower = [w.lower() for w in line]
        if any("total" in w for w in line_lower):
            numbers = [w for w in line if re.match(r'^\d+\.?\d*$', w)]
            if numbers:
                total = numbers[-1]
                break
    if not total:
        match = re.search(r'(total|amount)[:\s]*[₹$]?\s*(\d+\.?\d*)', text, re.IGNORECASE)
        if match:
            total = match.group(2)

    return {
        "patient": clean_value(patient),
        "doctor":  clean_value(doctor),
        "date":    clean_value(date),
        "bill_no": clean_value(bill_no),
        "total":   clean_value(total)
    }


# ── Main Extraction Function ───────────────────────────────────

def extract_information(text: str, lines: list, doc_type: str) -> dict:
    """
    Main extraction function.
    Routes to the correct extractor based on doc_type.
    """

    print(f"[Extraction] Extracting fields for doc_type: {doc_type}")

    if doc_type == "id":
        fields = extract_id(text, lines)

    elif doc_type == "invoice":
        fields = extract_invoice(text, lines)

    elif doc_type == "pharmacy":
        fields = extract_pharmacy(text, lines)

    elif doc_type == "pathology":
        fields = extract_pathology(text, lines)

    else:
        # unknown doc type — try generic date and amount extraction
        print(f"[Extraction] Unknown doc type '{doc_type}' — running generic extraction")
        fields = {
            "date":   find_regex_in_text(r'\d{2}[-/]\d{2}[-/]\d{4}', text),
            "amount": find_regex_in_text(r'[\u20b9$]?\s*\d+[,.]?\d*', text)
        }

    # print what was extracted
    print(f"[Extraction] Extracted fields:")
    for key, value in fields.items():
        print(f"  {key:15s} → {value}")

    return fields