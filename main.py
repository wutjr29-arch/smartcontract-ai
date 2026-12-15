import io
import json
import os
import re
import smtplib
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent

VALID_CATEGORIES = [
    "บริการ IT",
    "จัดซื้อจัดจ้าง",
    "เช่าพื้นที่",
    "NDA / ความลับ",
    "พันธมิตรธุรกิจ",
]

CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

THAI_MONTHS = {
    "มกราคม": 1, "ม.ค.": 1, "มค": 1,
    "กุมภาพันธ์": 2, "ก.พ.": 2, "กพ": 2,
    "มีนาคม": 3, "มี.ค.": 3, "มีค": 3,
    "เมษายน": 4, "เม.ย.": 4, "เมย": 4,
    "พฤษภาคม": 5, "พ.ค.": 5, "พค": 5,
    "มิถุนายน": 6, "มิ.ย.": 6, "มิย": 6,
    "กรกฎาคม": 7, "ก.ค.": 7, "กค": 7,
    "สิงหาคม": 8, "ส.ค.": 8, "สค": 8,
    "กันยายน": 9, "ก.ย.": 9, "กย": 9,
    "ตุลาคม": 10, "ต.ค.": 10, "ตค": 10,
    "พฤศจิกายน": 11, "พ.ย.": 11, "พย": 11,
    "ธันวาคม": 12, "ธ.ค.": 12, "ธค": 12,
}

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")

app = FastAPI(
    title="SmartContract AI Backend",
    description="FastAPI backend for contract text extraction and AI risk analysis",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_gemini_config() -> tuple[str, str]:
    load_dotenv(BASE_DIR / ".env", override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    return api_key, model


def has_gemini_key() -> bool:
    api_key, _ = get_gemini_config()
    return bool(api_key and api_key != "your_gemini_api_key_here")


def sanitize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).replace("\x00", "")
    text = CONTROL_CHARS_RE.sub("", text)
    return text.encode("utf-8", errors="ignore").decode("utf-8")


def normalize_thai_digits(text: str) -> str:
    return text.translate(THAI_DIGITS)


def extract_text_from_file(filename: str, content: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages_text = []
        for page in reader.pages:
            text = sanitize_text(page.extract_text() or "")
            if text.strip():
                pages_text.append(text.strip())
        return "\n\n".join(pages_text).strip()

    if ext == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paragraphs = []
            for p in root.findall(".//w:p", ns):
                runs = [t.text for t in p.findall(".//w:t", ns) if t.text]
                line = "".join(runs).strip()
                if line:
                    paragraphs.append(line)
            return sanitize_text("\n".join(paragraphs)).strip()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"ไม่สามารถอ่านไฟล์ .docx ได้: {exc}")

    if ext == ".txt":
        for encoding in ("utf-8-sig", "utf-8", "cp874", "latin-1"):
            try:
                return sanitize_text(content.decode(encoding)).strip()
            except UnicodeDecodeError:
                continue
        return sanitize_text(content.decode("utf-8", errors="ignore")).strip()

    raise HTTPException(
        status_code=400,
        detail="รองรับไฟล์ .pdf, .docx และ .txt สำหรับการวิเคราะห์ด้วย Backend API",
    )


def _to_ce_year(year: int) -> int:
    if year > 2400:
        return year - 543
    if year < 100:
        return 2000 + year if year < 50 else 1900 + year
    return year


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        y = _to_ce_year(year)
        if 1990 <= y <= 2100:
            return date(y, month, day)
    except ValueError:
        return None
    return None


def _add_months(d: date, months: int) -> date:
    total = (d.year * 12 + (d.month - 1)) + months
    y, m = divmod(total, 12)
    m += 1
    for day in (d.day, 28):
        try:
            return date(y, m, day) - timedelta(days=1)
        except ValueError:
            continue
    return d + timedelta(days=30 * months)


ENG_MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}


def extract_dates_from_text(text: str) -> tuple[str, str, int | None]:
    """Extract (start_date_iso, end_date_iso, duration_months) from Thai/English contract text."""
    norm = normalize_thai_digits(text)
    month_pattern = "|".join(re.escape(m) for m in sorted(THAI_MONTHS.keys(), key=len, reverse=True))
    eng_month_pattern = "|".join(sorted(ENG_MONTHS.keys(), key=len, reverse=True))

    # Match Thai dates including "วันที่ 1 เดือน มกราคม พ.ศ. 2570", "15 ธ.ค. 2569", "1 มกราคม ปี 2570"
    thai_date_re = re.compile(
        rf"(\d{{1,2}})\s*(?:เดือน\s*)?({month_pattern})\s*(?:(?:ปี\s*)?(?:พ\.?\s*ศ\.?|ค\.?\s*ศ\.?)\s*)?(\d{{4}})"
    )
    eng_date_re = re.compile(rf"\b(\d{{1,2}})\s+({eng_month_pattern})\.?,?\s+(\d{{4}})\b", re.IGNORECASE)
    iso_date_re = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
    dmy_date_re = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})\b")

    # Store (start_pos, end_pos, date_obj)
    found_dates: list[tuple[int, int, date]] = []
    seen_spans: list[tuple[int, int]] = []

    def _add_match(s: int, e: int, d: date | None):
        if not d:
            return
        for ps, pe in seen_spans:
            if not (e <= ps or s >= pe):
                return
        seen_spans.append((s, e))
        found_dates.append((s, e, d))

    for m in thai_date_re.finditer(norm):
        _add_match(m.start(), m.end(), _safe_date(int(m.group(3)), THAI_MONTHS[m.group(2)], int(m.group(1))))
    for m in eng_date_re.finditer(norm):
        _add_match(m.start(), m.end(), _safe_date(int(m.group(3)), ENG_MONTHS[m.group(2).lower()], int(m.group(1))))
    for m in iso_date_re.finditer(norm):
        _add_match(m.start(), m.end(), _safe_date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in dmy_date_re.finditer(norm):
        _add_match(m.start(), m.end(), _safe_date(int(m.group(3)), int(m.group(2)), int(m.group(1))))

    found_dates.sort(key=lambda x: x[0])

    # Detect explicit duration (e.g. "ระยะเวลาการเช่า 1 (หนึ่ง) ปี", "มีกำหนด 2 ปี 6 เดือน", "เป็นเวลา 6 เดือน")
    duration_months: int | None = None
    dur_prefix = r"(?:ระยะเวลา(?:การเช่า|สัญญา|จ้าง|บริการ)?|มีกำหนด(?:เวลา)?|กำหนดเวลา|อายุสัญญา|เป็นเวลา|เช่า(?:เป็นเวลา|มีกำหนด)?)"
    dur_ym = re.search(rf"{dur_prefix}[^\d\n]{{0,25}}(\d+)\s*(?:\([^)]{{1,30}}\)\s*)?ปี\s*(\d+)\s*(?:\([^)]{{1,30}}\)\s*)?เดือน", norm)
    dur_year = re.search(rf"{dur_prefix}[^\d\n]{{0,25}}(\d+)\s*(?:\([^)]{{1,30}}\)\s*)?ปี", norm)
    dur_month = re.search(rf"{dur_prefix}[^\d\n]{{0,25}}(\d+)\s*(?:\([^)]{{1,30}}\)\s*)?เดือน", norm)
    if dur_ym:
        duration_months = int(dur_ym.group(1)) * 12 + int(dur_ym.group(2))
    elif dur_year:
        duration_months = int(dur_year.group(1)) * 12
    elif dur_month:
        duration_months = int(dur_month.group(1))

    start_dt: date | None = None
    end_dt: date | None = None

    # 1. Highest priority: explicit date range pair "<date1> ... (ถึง|จนถึง|สิ้นสุด|-|–|to) ... <date2>"
    range_connectors = ("ถึง", "จนถึง", "สิ้นสุด", "หมดอายุ", "ครบกำหนด", "-", "–", "—", " to ")
    for i in range(len(found_dates) - 1):
        s1, e1, d1 = found_dates[i]
        s2, e2, d2 = found_dates[i + 1]
        between = norm[e1:s2]
        if len(between) <= 50 and d2 > d1 and any(conn in between.lower() for conn in range_connectors):
            start_dt = d1
            end_dt = d2
            break

    # 2. Explicit start / end keywords before individual dates
    start_keywords = (
        "ตั้งแต่วันที่", "มีผลตั้งแต่", "มีผลบังคับใช้", "เริ่มตั้งแต่",
        "เริ่มวันที่", "เริ่มเช่า", "นับแต่วันที่", "นับตั้งแต่", "วันเริ่มต้น", "เริ่มต้นวันที่",
    )
    end_keywords = (
        "ถึงวันที่", "จนถึงวันที่", "สิ้นสุดวันที่", "สิ้นสุดในวันที่",
        "หมดอายุวันที่", "หมดสัญญาวันที่", "ครบกำหนดวันที่", "ครบกำหนดในวันที่",
        "วันสิ้นสุด", "วันหมดอายุ", "สิ้นสุดลงในวันที่",
    )

    if start_dt is None or end_dt is None:
        for s_pos, _e_pos, d in found_dates:
            ctx_before = norm[max(0, s_pos - 40):s_pos]
            if start_dt is None and any(k in ctx_before for k in start_keywords):
                start_dt = d
            elif end_dt is None and any(k in ctx_before for k in end_keywords):
                if start_dt is None or d > start_dt:
                    end_dt = d

    # 3. Fallback if still missing
    if start_dt is None and found_dates:
        # If there are >= 3 dates and first looks like header signing date, still check if 2nd & 3rd form a pair
        start_dt = found_dates[0][2]
    if end_dt is None and len(found_dates) >= 2:
        for _, _, d in found_dates:
            if start_dt and d > start_dt:
                end_dt = d
                break

    today = date.today()
    if start_dt is None:
        start_dt = today
    if end_dt is None:
        if duration_months:
            end_dt = _add_months(start_dt, duration_months)
        else:
            end_dt = _add_months(start_dt, 12)
    elif duration_months is None and end_dt > start_dt:
        days_diff = (end_dt - start_dt).days
        if days_diff >= 28:
            duration_months = max(1, round(days_diff / 30.44))

    return start_dt.isoformat(), end_dt.isoformat(), duration_months


def extract_parties_from_text(text: str) -> str:
    """Extract counterparty name(s) — companies or Thai individuals."""
    cleaned = re.sub(r"[ \t]+", " ", text)

    # 1. Explicit "คู่สัญญา:" label
    label_match = re.search(r"คู่สัญญา\s*[:：]\s*([^\n]+)", cleaned)
    if label_match:
        val = label_match.group(1).strip(" .;,")
        if len(val) >= 3:
            return val[:120]

    # 2. Thai companies ("บริษัท ... จำกัด" / "ห้างหุ้นส่วนจำกัด ...")
    companies = re.findall(
        r"((?:บริษัท|ห้างหุ้นส่วนจำกัด|ธนาคาร|มูลนิธิ|สมาคม)\s+[^\n,()]{2,80}?(?:จำกัด(?:\s*\(มหาชน\))?|มหาชน))",
        cleaned,
    )
    unique_companies = []
    for c in companies:
        c_clean = re.sub(r"\s+", " ", c).strip()
        if c_clean not in unique_companies:
            unique_companies.append(c_clean)
    if unique_companies:
        return " / ".join(unique_companies[:2])[:140]

    # 3. Thai individuals ("นาย/นาง/นางสาว ชื่อ นามสกุล")
    people = re.findall(
        r"((?:นาย|นางสาว|นาง|ดร\.|ผศ\.|รศ\.|ศ\.)\s*[ก-๙a-zA-Z]{2,30}(?:\s+[ก-๙a-zA-Z]{2,35})?)",
        cleaned,
    )
    unique_people = []
    for p in people:
        p_clean = re.sub(r"\s+", " ", p).strip()
        # Filter out noise words accidentally attached as surname
        p_clean = re.sub(r"\s+(?:ซึ่งต่อไป|อยู่บ้านเลขที่|ถือบัตร|อายุ|ฝ่ายหนึ่ง|อีกฝ่าย|เรียกว่า).*$", "", p_clean).strip()
        if len(p_clean) >= 5 and p_clean not in unique_people:
            unique_people.append(p_clean)
    if unique_people:
        if len(unique_people) >= 2:
            return f"{unique_people[0]} และ {unique_people[1]}"[:140]
        return unique_people[0][:140]

    return "ไม่ระบุชื่อคู่สัญญา (ตรวจสอบจากเอกสาร)"


EXCLUDED_AMOUNT_CTX = (
    "เงินประกัน", "เงินมัดจำ", "มัดจำ", "ค่าปรับ", "เบี้ยปรับ",
    "ค่าเสียหาย", "ค่าส่วนกลาง", "ค่าน้ำ", "ค่าไฟ", "ดอกเบี้ย",
    "ค่าธรรมเนียม", "ค่าล่าช้า", "ปรับวันละ", "ล่วงหน้า",
)


def _parse_thb(raw_num: str) -> int:
    cleaned = raw_num.replace(",", "").strip()
    try:
        return int(round(float(cleaned)))
    except ValueError:
        return 0


def extract_value_from_text(text: str, category: str, duration_months: int | None) -> tuple[int, str]:
    """Extract (total_value_thb, value_note) while handling decimals, Thai parentheticals, monthly/yearly rates, and excluding deposits/penalties/postal codes."""
    if category == "NDA / ความลับ":
        return 0, ""

    norm = normalize_thai_digits(text)
    # Clean pypdf spacing artifacts inside numbers (e.g. "15 , 000 . 00" or "15,000.-")
    norm = re.sub(r"(\d)\s*,\s*(\d{3})", r"\1,\2", norm)
    norm = re.sub(r"(\d)\s*\.\s*(\d{2})\b", r"\1.\2", norm)
    norm = re.sub(r"(\d)\s*\.-", r"\1", norm)

    num_pat = r"(\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d{3,10}(?:\.\d{1,2})?)"

    # 1. Explicit total contract value
    explicit_total = re.search(
        rf"(?:มูลค่าสัญญา|ราคารวม|รวมเป็นเงิน|ค่าจ้างทั้งสิ้น|ยอดรวมทั้งสิ้น|ค่าตอบแทนรวม|วงเงินสัญญา|ราคาซื้อขาย(?:รวม)?|ค่าบริการรวม|เป็นเงินทั้งสิ้น)[^\d\n]{{0,35}}{num_pat}\s*(?:บาท|THB)?",
        norm,
        re.IGNORECASE,
    )
    if explicit_total:
        val = _parse_thb(explicit_total.group(1))
        if val > 0:
            return val, f"มูลค่ารวมตามสัญญา {val:,} บาท"

    # 2. Monthly rate (supports "เดือนละ 15,000.00 บาท", "15,000 บาท (หนึ่งหมื่นห้าพันบาทถ้วน) ต่อเดือน", "15,000 บาท/เดือน")
    monthly_patterns = [
        rf"(?:เดือนละ|รายเดือน)[^\d\n]{{0,20}}{num_pat}\s*(?:บาท|THB)?",
        rf"{num_pat}\s*(?:บาท|THB)\s*(?:\([^)]{{1,80}}\)\s*)?(?:/|ต่อ|ละ)\s*เดือน",
        rf"(?:ค่าเช่า|ค่าบริการ|ค่าจ้าง)(?:รายเดือน|ประจำเดือน)?[^\d\n]{{0,25}}{num_pat}\s*(?:บาท|THB)\s*(?:\([^)]{{1,80}}\)\s*)?(?:ต่อเดือน|/เดือน|ทุกเดือน|ของทุกเดือน)",
    ]
    for pat in monthly_patterns:
        for m in re.finditer(pat, norm, re.IGNORECASE):
            ctx_window = norm[max(0, m.start() - 25):m.start()] + " " + m.group(0)[:m.start(1) - m.start()]
            # Only inspect text after the last "บาท" in ctx_window so earlier clauses don't pollute this match
            if "บาท" in ctx_window:
                ctx_window = ctx_window.rsplit("บาท", 1)[-1]
            if any(ex in ctx_window for ex in EXCLUDED_AMOUNT_CTX):
                continue
            monthly = _parse_thb(m.group(1))
            if monthly >= 500:
                months = duration_months if (duration_months and 1 <= duration_months <= 120) else 12
                total = monthly * months
                return total, f"{monthly:,} บาท/เดือน × {months} เดือน = {total:,} บาท"

    # 3. Annual rate (e.g. "ปีละ 240,000 บาท", "240,000 บาท/ปี")
    yearly_patterns = [
        rf"(?:ปีละ|รายปี)[^\d\n]{{0,20}}{num_pat}\s*(?:บาท|THB)?",
        rf"{num_pat}\s*(?:บาท|THB)\s*(?:\([^)]{{1,80}}\)\s*)?(?:/|ต่อ|ละ)\s*ปี",
    ]
    for pat in yearly_patterns:
        for m in re.finditer(pat, norm, re.IGNORECASE):
            ctx_window = norm[max(0, m.start() - 25):m.start()] + " " + m.group(0)[:m.start(1) - m.start()]
            if "บาท" in ctx_window:
                ctx_window = ctx_window.rsplit("บาท", 1)[-1]
            if any(ex in ctx_window for ex in EXCLUDED_AMOUNT_CTX):
                continue
            yearly = _parse_thb(m.group(1))
            if yearly >= 1000:
                years = max(1, round((duration_months or 12) / 12))
                total = yearly * years
                return total, f"{yearly:,} บาท/ปี × {years} ปี = {total:,} บาท"

    # 4. General amounts explicitly followed by บาท / THB (excluding deposits, penalties, utilities)
    preferred_amounts: list[int] = []
    fallback_amounts: list[int] = []
    for m in re.finditer(rf"{num_pat}\s*(?:บาท|THB)", norm, re.IGNORECASE):
        ctx_before = norm[max(0, m.start() - 35):m.start()]
        if "บาท" in ctx_before:
            ctx_before = ctx_before.rsplit("บาท", 1)[-1]
        val = _parse_thb(m.group(1))
        if val <= 0:
            continue
        if any(ex in ctx_before for ex in EXCLUDED_AMOUNT_CTX):
            continue
        if any(k in ctx_before for k in ("ค่าเช่า", "ค่าจ้าง", "ค่าบริการ", "ราคา", "ค่าตอบแทน", "มูลค่า", "จำนวนเงิน")):
            preferred_amounts.append(val)
        else:
            fallback_amounts.append(val)

    if preferred_amounts:
        best = max(preferred_amounts)
        return best, f"{best:,} บาท"
    if fallback_amounts:
        best = max(fallback_amounts)
        return best, f"{best:,} บาท"

    return 0, ""


def split_contract_segments(text: str) -> list[str]:
    """Split contract into clauses/paragraphs for precise excerpt quoting."""
    # Split on "ข้อ 1", "ข้อ 2.", newlines, or numbered headings
    raw_parts = re.split(r"(?=\n?\s*(?:ข้อ\s*\d+|หมวด\s*\d+|\d+\.\s+))|\n{2,}", text)
    segments = []
    for part in raw_parts:
        clean = re.sub(r"\s+", " ", part).strip()
        if len(clean) >= 15:
            segments.append(clean)
    if not segments and text.strip():
        segments = [re.sub(r"\s+", " ", text).strip()]
    return segments


def find_excerpt(segments: list[str], keywords: tuple[str, ...]) -> str | None:
    for seg in segments:
        low = seg.lower()
        if any(k in low for k in keywords):
            return seg[:260] + ("..." if len(seg) > 260 else "")
    return None


def normalize_analysis(raw: dict[str, Any], filename: str) -> dict[str, Any]:
    today = date.today()
    default_start = today.isoformat()
    default_end = (today + timedelta(days=365)).isoformat()
    base_name = Path(filename).stem

    category = sanitize_text(raw.get("category") or "จัดซื้อจัดจ้าง").strip()
    if category not in VALID_CATEGORIES:
        category = "จัดซื้อจัดจ้าง"

    try:
        value = float(raw.get("value") or 0)
        if value < 0:
            value = 0
    except (TypeError, ValueError):
        value = 0

    try:
        risk_score = int(round(float(raw.get("risk_score", 45))))
    except (TypeError, ValueError):
        risk_score = 45
    risk_score = max(0, min(100, risk_score))

    risk_level = sanitize_text(raw.get("risk_level") or "").strip().lower()
    if risk_level not in ("low", "medium", "high"):
        risk_level = "high" if risk_score >= 70 else "medium" if risk_score >= 40 else "low"

    iso_date_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    start_date = sanitize_text(raw.get("start_date") or default_start).strip()
    end_date = sanitize_text(raw.get("end_date") or default_end).strip()
    if not iso_date_re.match(start_date):
        start_date = default_start
    if not iso_date_re.match(end_date):
        end_date = default_end

    raw_clauses = raw.get("clauses")
    clauses = []
    if isinstance(raw_clauses, list):
        for idx, cl in enumerate(raw_clauses, start=1):
            if not isinstance(cl, dict):
                continue
            sev = sanitize_text(cl.get("severity") or "medium").strip().lower()
            if sev not in ("low", "medium", "high"):
                sev = "medium"
            clauses.append(
                {
                    "id": sanitize_text(cl.get("id") or f"cl-ai-{idx}"),
                    "title": sanitize_text(cl.get("title") or f"ข้อกำหนดที่ควรตรวจสอบ #{idx}"),
                    "severity": sev,
                    "excerpt": sanitize_text(cl.get("excerpt") or ""),
                    "suggestion": sanitize_text(
                        cl.get("suggestion") or "ควรตรวจสอบรายละเอียดร่วมกับฝ่ายกฎหมายก่อนลงนาม"
                    ),
                    "resolved": bool(cl.get("resolved", False)),
                }
            )

    if not clauses:
        clauses = [
            {
                "id": "cl-ai-1",
                "title": "ข้อกำหนดทั่วไปและเงื่อนไขการชำระเงิน",
                "severity": "low",
                "excerpt": "ไม่พบข้อกำหนดที่เสียเปรียบอย่างรุนแรงจากข้อความที่สกัดได้",
                "suggestion": "ตรวจสอบความถูกต้องของชื่อคู่สัญญา มูลค่า และวันครบกำหนดก่อนลงนาม",
                "resolved": False,
            }
        ]

    default_title = base_name if "สัญญา" in base_name else f"สัญญา{base_name}"
    return {
        "title": sanitize_text(raw.get("title") or default_title).strip(),
        "code": sanitize_text(raw.get("code") or f"CNT-{today.year}-{abs(hash(filename)) % 900 + 100}").strip(),
        "category": category,
        "party": sanitize_text(raw.get("party") or "ไม่ระบุชื่อคู่สัญญา").strip(),
        "value": int(value) if value.is_integer() else value,
        "start_date": start_date,
        "end_date": end_date,
        "summary": sanitize_text(raw.get("summary") or f"สรุปสาระสำคัญจากเอกสาร {filename}").strip(),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "clauses": clauses,
    }


def analyze_with_gemini(text: str, filename: str, raw_bytes: bytes | None = None) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    api_key, model_name = get_gemini_config()
    if api_key.startswith("AQ."):
        client = genai.Client(vertexai=True, api_key=api_key)
    else:
        client = genai.Client(api_key=api_key)

    truncated_text = text[:35000]
    prompt = f"""คุณเป็นผู้เชี่ยวชาญด้านกฎหมายสัญญาไทยและการบริหารความเสี่ยง (SmartContract AI)
วิเคราะห์เอกสารสัญญาจากไฟล์ "{filename}" อย่างละเอียด แม่นยำ และอ้างอิงเฉพาะข้อมูลที่ปรากฏจริงในเอกสารเท่านั้น ห้ามแต่งข้อมูลเอง

ส่งกลับผลลัพธ์เป็น JSON ตามโครงสร้างนี้เท่านั้น:
{{
  "title": "ชื่อสัญญาภาษาไทยที่ชัดเจนตรงตามหัวเอกสาร",
  "code": "เลขที่อ้างอิงสัญญาจากเอกสาร (ถ้าไม่มีให้สร้างเช่น CNT-2026-XXX)",
  "category": "เลือก 1 ค่าจาก: บริการ IT | จัดซื้อจัดจ้าง | เช่าพื้นที่ | NDA / ความลับ | พันธมิตรธุรกิจ",
  "party": "ชื่อคู่สัญญาที่ระบุในเอกสาร (ทั้งนิติบุคคลหรือบุคคลธรรมดา เช่น นาย/นาง/บริษัท...)",
  "value": 0,
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "summary": "สรุปสาระสำคัญของสัญญาเป็นภาษาไทยที่กระชับ ชัดเจน 2-4 ประโยค ระบุคู่สัญญา มูลค่า ระยะเวลา และเงื่อนไขหลัก",
  "risk_score": 0,
  "risk_level": "low หรือ medium หรือ high",
  "clauses": [
    {{
      "id": "cl-1",
      "title": "ชื่อข้อกำหนดที่ตรวจพบความเสี่ยง (อ้างอิงเลขข้อถ้ามี)",
      "severity": "low หรือ medium หรือ high",
      "excerpt": "คัดลอกข้อความจริงจากสัญญาส่วนที่ก่อให้เกิดความเสี่ยง",
      "suggestion": "คำแนะนำการแก้ไขข้อสัญญาเป็นภาษาไทยเชิงปฏิบัติ",
      "resolved": false
    }}
  ]
}}

กฎความแม่นยำที่ต้องปฏิบัติตามอย่างเคร่งครัด:
1. วันที่ภาษาไทย (พ.ศ.) ต้องแปลงเป็น ค.ศ. เสมอโดยลบ 543 (เช่น 15 ธันวาคม 2569 -> 2026-12-15)
2. มูลค่าสัญญา (value) ต้องเป็นตัวเลขบาทสุทธิตลอดอายุสัญญา (ห้ามนำรหัสไปรษณีย์หรือเลขบัตรมาใส่! หากเป็นค่าเช่ารายเดือน เช่น 10,000 บาท/เดือน ระยะเวลา 1 ปี ให้คำนวณเป็น 120000)
3. ใน clauses ให้ยกข้อความจริง (excerpt) จากสัญญา 2-5 ข้อที่สำคัญที่สุด พร้อมประเมินความรุนแรงตามความเสี่ยงทางกฎหมายจริง (เช่น การริบเงินประกัน, สิทธิ์บอกเลิกสัญญาฝ่ายเดียว, ค่าปรับสูงเกินควร, การต่ออายุอัตโนมัติ, ข้อจำกัดความรับผิด/PDPA, ภาระซ่อมแซม, การขึ้นค่าเช่า)
4. risk_score เป็นจำนวนเต็ม 0-100 (70+ = high, 40-69 = medium, 0-39 = low)
"""

    contents: Any
    ext = Path(filename).suffix.lower()
    # If PDF and pypdf extracted very little text (e.g. scanned/image PDF), send PDF bytes directly to Gemini multimodal
    if ext == ".pdf" and raw_bytes and len(truncated_text) < 200:
        contents = [
            types.Part.from_bytes(data=raw_bytes, mime_type="application/pdf"),
            prompt,
        ]
    else:
        contents = f"{prompt}\n\nเนื้อหาเอกสารสัญญา:\n{truncated_text}"

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    raw_text = (response.text or "").strip()
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)

    parsed = json.loads(raw_text)
    return normalize_analysis(parsed, filename)


RISK_RULES = [
    {
        "id": "cl-rule-renew",
        "title": "เงื่อนไขการต่ออายุสัญญาอัตโนมัติ (Auto-Renewal)",
        "severity": "high",
        "score": 26,
        "keywords": ("ต่ออายุอัตโนมัติ", "ต่อสัญญาอัตโนมัติ", "auto-renew", "auto renew", "ต่ออายุโดยอัตโนมัติ"),
        "suggestion": "แก้ไขให้ต้องได้รับการยืนยันเป็นลายลักษณ์อักษรจากทั้งสองฝ่ายก่อนต่ออายุ และตั้งแจ้งเตือนล่วงหน้าอย่างน้อย 60 วัน",
    },
    {
        "id": "cl-rule-unilateral",
        "title": "สิทธิ์บอกเลิกสัญญาฝ่ายเดียว / เลิกสัญญาทันที",
        "severity": "high",
        "score": 26,
        "keywords": ("บอกเลิกสัญญาได้ทันที", "บอกเลิกสัญญาฝ่ายเดียว", "เลิกสัญญาได้ทันที", "ไม่ต้องแจ้งล่วงหน้า", "terminate at will", "ขับไล่ได้ทันที", "ยึดทรัพย์สิน"),
        "suggestion": "กำหนดให้ต้องมีหนังสือแจ้งเตือนให้แก้ไขเหตุผิดสัญญาภายใน 15-30 วันก่อนใช้สิทธิ์บอกเลิกสัญญา",
    },
    {
        "id": "cl-rule-liability",
        "title": "ข้อจำกัดความรับผิดและความคุ้มครองข้อมูลส่วนบุคคล (PDPA)",
        "severity": "high",
        "score": 24,
        "keywords": ("จำกัดความรับผิด", "ไม่รับผิดชอบต่อความเสียหาย", "limitation of liability", "pdpa", "ข้อมูลรั่วไหล", "ไม่รับผิดทุกกรณี"),
        "suggestion": "เพิ่มข้อยกเว้นไม่จำกัดความรับผิดกรณีละเมิด พ.ร.บ. PDPA หรือความประมาทเลินเล่ออย่างร้ายแรง",
    },
    {
        "id": "cl-rule-deposit",
        "title": "เงื่อนไขเงินประกัน / เงินมัดจำ และการริบเงินประกัน",
        "severity": "medium",
        "score": 18,
        "keywords": ("ริบเงินประกัน", "ริบเงินมัดจำ", "เงินประกัน", "เงินมัดจำ", "คืนเงินประกัน", "ค่าประกัน"),
        "suggestion": "ระบุเงื่อนไขการหักและกำหนดระยะเวลาคืนเงินประกันให้ชัดเจน (เช่น ภายใน 30 วันหลังส่งมอบคืน) พร้อมหลักฐานค่าเสียหายจริง",
    },
    {
        "id": "cl-rule-penalty",
        "title": "เงื่อนไขค่าปรับและการคิดดอกเบี้ยผิดนัด",
        "severity": "medium",
        "score": 18,
        "keywords": ("ค่าปรับ", "เบี้ยปรับ", "ดอกเบี้ยผิดนัด", "ชำระล่าช้า", "ปรับวันละ", "penalty", "ปรับร้อยละ"),
        "suggestion": "ตรวจสอบอัตราค่าปรับและดอกเบี้ยผิดนัดไม่ให้สูงเกินสมควร (ดอกเบี้ยผิดนัดตามกฎหมายแพ่ง 5% ต่อปี หรือกำหนดเพดานค่าปรับไม่เกิน 10%)",
    },
    {
        "id": "cl-rule-repair",
        "title": "ภาระค่าซ่อมแซมและบำรุงรักษาทรัพย์สิน",
        "severity": "medium",
        "score": 14,
        "keywords": ("ซ่อมแซม", "บำรุงรักษา", "ดัดแปลง", "ต่อเติม", "ชำรุดทรุดโทรม", "ค่าใช้จ่ายในการซ่อม"),
        "suggestion": "แยกความรับผิดชอบให้ชัดเจนระหว่างการซ่อมแซมเล็กน้อย (ผู้เช่า) กับโครงสร้างหลัก/ระบบสาธารณูปโภค (ผู้ให้เช่า)",
    },
    {
        "id": "cl-rule-sublease",
        "title": "ข้อจำกัดการให้เช่าช่วงหรือโอนสิทธิ์ตามสัญญา",
        "severity": "low",
        "score": 8,
        "keywords": ("เช่าช่วง", "โอนสิทธิ", "โอนสิทธิ์", "sublease", "assign"),
        "suggestion": "หากจำเป็นต้องโอนสิทธิ์ให้บริษัทในเครือ ควรระบุข้อยกเว้นให้ขอความยินยอมเป็นลายลักษณ์อักษรโดยไม่ปฏิเสธอย่างไม่มีเหตุผล",
    },
    {
        "id": "cl-rule-jurisdiction",
        "title": "กฎหมายที่ใช้บังคับและเขตอำนาจศาล / อนุญาโตตุลาการ",
        "severity": "high",
        "score": 22,
        "keywords": ("อนุญาโตตุลาการ", "สิงคโปร์", "ศาลต่างประเทศ", "governing law", "arbitration"),
        "suggestion": "เจรจาให้อยู่ภายใต้กฎหมายไทยและเขตอำนาจศาลไทยเพื่อลดต้นทุนหากเกิดข้อพิพาท",
    },
    {
        "id": "cl-rule-price",
        "title": "เงื่อนไขการปรับขึ้นราคา / ค่าเช่า",
        "severity": "medium",
        "score": 15,
        "keywords": ("ปรับค่าเช่า", "ปรับราคา", "ขึ้นค่าเช่า", "ปรับอัตราค่าบริการ", "price increase"),
        "suggestion": "กำหนดเพดานการปรับขึ้นราคาให้ชัดเจน (เช่น ไม่เกิน 3-5% ต่อรอบสัญญา) และต้องแจ้งล่วงหน้าอย่างน้อย 60 วัน",
    },
]


def analyze_with_mock(text: str, filename: str) -> dict[str, Any]:
    combined = f"{filename}\n{text}".lower()
    today = date.today()
    base_name = Path(filename).stem

    # 1. Accurate category detection (specific terms first)
    if any(k in combined for k in ("เช่าบ้าน", "เช่าพื้นที่", "สัญญาเช่า", "เช่าอาคาร", "เช่าสำนักงาน", "ผู้ให้เช่า", "ผู้เช่า", "lease")):
        category = "เช่าพื้นที่"
    elif any(k in combined for k in ("nda", "รักษาความลับ", "ข้อมูลความลับ", "confidential", "non-disclosure")):
        category = "NDA / ความลับ"
    elif any(k in combined for k in ("cloud", "sla", "software", "saas", "server", "ซอฟต์แวร์", "คลาวด์", "พัฒนาระบบ", "ไอที")):
        category = "บริการ IT"
    elif any(k in combined for k in ("พันธมิตร", "ตัวแทนจำหน่าย", "ร่วมทุน", "partner", "distributor", "การตลาด")):
        category = "พันธมิตรธุรกิจ"
    else:
        category = "จัดซื้อจัดจ้าง"

    # 2. Extract structured fields from actual document content
    start_date, end_date, duration_months = extract_dates_from_text(text)
    party = extract_parties_from_text(text)
    value, value_note = extract_value_from_text(text, category, duration_months)

    # Extract contract code if present in text
    code_match = re.search(r"(?:เลขที่(?:สัญญา)?|Contract\s*No\.?)\s*[:：]?\s*([A-Za-z0-9ก-๙\-/]{4,25})", text, re.IGNORECASE)
    code = code_match.group(1).strip() if code_match else f"CNT-{today.year}-{abs(hash(filename)) % 900 + 100}"

    # Extract title from first meaningful heading line if it contains "สัญญา"
    title = base_name if "สัญญา" in base_name else f"สัญญา{base_name}"
    first_lines = [line.strip() for line in text.splitlines() if line.strip()][:3]
    for line in first_lines:
        if "สัญญา" in line and 6 <= len(line) <= 90:
            title = line
            break

    # 3. Scan actual clauses/paragraphs for risk rules with real excerpts
    segments = split_contract_segments(text)
    clauses = []
    risk_score = 15

    for rule in RISK_RULES:
        excerpt = find_excerpt(segments, rule["keywords"])
        if excerpt:
            risk_score += rule["score"]
            clauses.append(
                {
                    "id": rule["id"],
                    "title": rule["title"],
                    "severity": rule["severity"],
                    "excerpt": excerpt,
                    "suggestion": rule["suggestion"],
                    "resolved": False,
                }
            )

    if not clauses:
        risk_score = 32
        first_seg = segments[0][:240] if segments else f"สกัดข้อความจาก {filename} ({len(text)} ตัวอักษร)"
        clauses.append(
            {
                "id": "cl-rule-general",
                "title": "ตรวจสอบเงื่อนไขหลัก การชำระเงิน และการเลิกสัญญา",
                "severity": "low",
                "excerpt": first_seg,
                "suggestion": "ไม่พบคำสำคัญความเสี่ยงสูงในเบื้องต้น แนะนำตรวจสอบวันครบกำหนด เงื่อนไขการชำระเงิน และลายมือชื่อคู่สัญญาให้ครบถ้วน (ใส่ GEMINI_API_KEY เพื่อวิเคราะห์เชิงลึกด้วย AI)",
                "resolved": False,
            }
        )

    risk_score = min(95, risk_score)
    risk_level = "high" if risk_score >= 70 else "medium" if risk_score >= 40 else "low"

    # 4. Build clean structured summary (not raw cut-off address header)
    dur_text = f" ระยะเวลาประมาณ {duration_months} เดือน" if duration_months else ""
    val_text = f" มูลค่าสัญญา: {value_note}" if value_note else (f" มูลค่ารวมประมาณ {value:,} บาท" if value > 0 else "")
    risk_topics = ", ".join(c["title"] for c in clauses[:3])
    summary = (
        f"{title} (หมวด{category}) คู่สัญญา: {party}{val_text}{dur_text} "
        f"(มีผล {start_date} ถึง {end_date}) — ประเด็นสำคัญที่ตรวจพบ: {risk_topics}"
    )

    return normalize_analysis(
        {
            "title": title,
            "code": code,
            "category": category,
            "party": party,
            "value": value,
            "start_date": start_date,
            "end_date": end_date,
            "summary": summary,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "clauses": clauses,
        },
        filename,
    )


@app.get("/")
def serve_frontend():
    index_path = BASE_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check():
    api_key, model_name = get_gemini_config()
    active = bool(api_key and api_key != "your_gemini_api_key_here")
    smtp_ready = bool(os.getenv("SMTP_USER", "").strip() and os.getenv("SMTP_PASS", "").strip())
    resend_ready = bool(os.getenv("RESEND_API_KEY", "").strip())
    return {
        "status": "ok",
        "ai_mode": "gemini" if active else "rule_based_nlp",
        "model": model_name if active else None,
        "email_mode": "smtp" if smtp_ready else ("resend" if resend_ready else "mock"),
    }


class AlertContractItem(BaseModel):
    code: str = ""
    title: str = ""
    party: str = ""
    endDate: str = ""
    days: int = 0
    riskLevel: str = "low"


class SendAlertEmailRequest(BaseModel):
    to_email: str
    user_name: str = "ผู้ใช้งาน"
    rules: list[int] = Field(default_factory=lambda: [90, 60, 30])
    contracts: list[AlertContractItem] = Field(default_factory=list)


def build_alert_email_html(req: SendAlertEmailRequest) -> tuple[str, str]:
    count = len(req.contracts)
    subject = (
        f"[SmartContract AI] แจ้งเตือนสัญญาใกล้ครบกำหนด {count} รายการ"
        if count > 0
        else "[SmartContract AI] ทดสอบระบบแจ้งเตือนอีเมลอัตโนมัติสำเร็จ"
    )

    if count > 0:
        rows_html = ""
        for c in req.contracts:
            color = "#be123c" if c.days <= 30 else "#b45309"
            rows_html += (
                f"<tr>"
                f"<td style='padding:10px;border-bottom:1px solid #e2e8f0;font-family:monospace;font-size:12px;'>{sanitize_text(c.code)}</td>"
                f"<td style='padding:10px;border-bottom:1px solid #e2e8f0;font-size:13px;'><strong>{sanitize_text(c.title)}</strong><br/><span style='color:#64748b;font-size:12px;'>{sanitize_text(c.party)}</span></td>"
                f"<td style='padding:10px;border-bottom:1px solid #e2e8f0;font-size:12px;color:{color};font-weight:bold;white-space:nowrap;'>อีก {c.days} วัน ({sanitize_text(c.endDate)})</td>"
                f"</tr>"
            )
        body_block = f"""
        <p style="font-size:14px;color:#334155;">พบสัญญาที่ใกล้ครบกำหนดตามเงื่อนไขการแจ้งเตือนล่วงหน้า ({', '.join(str(r) for r in req.rules)} วัน) จำนวน <strong>{count} รายการ</strong>:</p>
        <table style="width:100%;border-collapse:collapse;margin:16px 0;border:1px solid #e2e8f0;border-radius:8px;overflow:hidden;">
          <thead>
            <tr style="background:#f8fafc;text-align:left;font-size:12px;color:#475569;">
              <th style="padding:10px;border-bottom:2px solid #cbd5e1;">รหัสสัญญา</th>
              <th style="padding:10px;border-bottom:2px solid #cbd5e1;">ชื่อสัญญา / คู่สัญญา</th>
              <th style="padding:10px;border-bottom:2px solid #cbd5e1;">กำหนดครบอายุ</th>
            </tr>
          </thead>
          <tbody>{rows_html}</tbody>
        </table>
        """
    else:
        body_block = f"""
        <p style="font-size:14px;color:#334155;">ระบบแจ้งเตือนอีเมลอัตโนมัติของ <strong>SmartContract AI</strong> เชื่อมต่อกับอีเมล <strong>{sanitize_text(req.to_email)}</strong> เรียบร้อยแล้ว ขณะนี้ยังไม่มีสัญญาที่ใกล้ครบกำหนดภายใน {', '.join(str(r) for r in req.rules) or '90'} วัน</p>
        """

    html = f"""<!DOCTYPE html>
<html lang="th"><body style="margin:0;padding:24px;background:#f4f6f9;font-family:'Sarabun',Arial,sans-serif;">
  <div style="max-width:600px;margin:0 auto;background:#ffffff;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0;">
    <div style="background:#0c2340;color:#ffffff;padding:20px 24px;border-bottom:4px solid #f59e0b;">
      <div style="font-size:18px;font-weight:800;">SmartContract AI</div>
      <div style="font-size:12px;color:#fcd34d;margin-top:2px;">ระบบแจ้งเตือนวันสำคัญและกำหนดต่ออายุสัญญาอัตโนมัติ</div>
    </div>
    <div style="padding:24px;">
      <p style="font-size:14px;color:#0c2340;margin-top:0;">เรียนคุณ <strong>{sanitize_text(req.user_name)}</strong>,</p>
      {body_block}
      <div style="margin-top:20px;">
        <a href="https://smartcontract-ai-54jz.onrender.com" style="display:inline-block;background:#0c2340;color:#ffffff;text-decoration:none;padding:10px 20px;border-radius:8px;font-size:13px;font-weight:bold;">เปิดดูใน SmartContract AI &rarr;</a>
      </div>
    </div>
    <div style="background:#f8fafc;padding:14px 24px;font-size:11px;color:#64748b;border-top:1px solid #e2e8f0;">
      อีเมลนี้ส่งโดยอัตโนมัติจากระบบ SmartContract AI ไปยังอีเมลผู้ใช้งาน ({sanitize_text(req.to_email)})
    </div>
  </div>
</body></html>"""
    return subject, html


@app.post("/api/send-alert-email")
def send_alert_email(req: SendAlertEmailRequest):
    load_dotenv(BASE_DIR / ".env", override=True)
    to_email = req.to_email.strip()
    if not to_email or "@" not in to_email:
        raise HTTPException(status_code=400, detail="ไม่พบอีเมลผู้ใช้งานที่ถูกต้อง กรุณาเข้าสู่ระบบก่อน")

    subject, html_body = build_alert_email_html(req)

    smtp_user = os.getenv("SMTP_USER", "").strip()
    smtp_pass = os.getenv("SMTP_PASS", "").strip()
    smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com"
    smtp_port = int(os.getenv("SMTP_PORT", "587").strip() or "587")
    resend_key = os.getenv("RESEND_API_KEY", "").strip()
    mail_from = os.getenv("MAIL_FROM", smtp_user or "SmartContract AI <onboarding@resend.dev>").strip()

    # 1. Send via SMTP (e.g. Gmail App Password)
    if smtp_user and smtp_pass:
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = f"SmartContract AI <{smtp_user}>"
            msg["To"] = to_email
            msg.attach(MIMEText(html_body, "html", "utf-8"))

            with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(smtp_user, smtp_pass)
                server.sendmail(smtp_user, [to_email], msg.as_string())

            return {
                "status": "sent",
                "mode": "smtp",
                "to_email": to_email,
                "subject": subject,
                "contracts_count": len(req.contracts),
            }
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ส่งอีเมลผ่าน SMTP ไม่สำเร็จ: {type(exc).__name__}: {exc}")

    # 2. Send via Resend HTTP API
    if resend_key:
        try:
            payload = json.dumps({
                "from": mail_from,
                "to": [to_email],
                "subject": subject,
                "html": html_body,
            }).encode("utf-8")
            http_req = urllib.request.Request(
                "https://api.resend.com/emails",
                data=payload,
                headers={
                    "Authorization": f"Bearer {resend_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "SmartContractAI/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(http_req, timeout=15) as resp:
                resp.read()
            return {
                "status": "sent",
                "mode": "resend",
                "to_email": to_email,
                "subject": subject,
                "contracts_count": len(req.contracts),
            }
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise HTTPException(status_code=500, detail=f"ส่งอีเมลผ่าน Resend ไม่สำเร็จ ({exc.code}): {err_body}")
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"ส่งอีเมลผ่าน Resend ไม่สำเร็จ: {type(exc).__name__}: {exc}")

    # 3. Mock fallback if SMTP/Resend env vars are not configured yet
    return {
        "status": "simulated",
        "mode": "mock",
        "to_email": to_email,
        "subject": subject,
        "contracts_count": len(req.contracts),
        "message": "จำลองการส่งอีเมลสำเร็จ (หากต้องการส่งเข้ากล่องจดหมายจริง ให้ตั้งค่า SMTP_USER และ SMTP_PASS ใน Render Environment)",
    }


@app.post("/api/analyze-contract")
async def analyze_contract(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="กรุณาเลือกไฟล์สัญญาที่ต้องการวิเคราะห์")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="ไฟล์ที่อัปโหลดไม่มีข้อมูล")
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="ขนาดไฟล์เกินขีดจำกัด 25 MB")

    extracted_text = extract_text_from_file(file.filename, content)

    warning = None
    if has_gemini_key():
        try:
            result = analyze_with_gemini(extracted_text, file.filename, raw_bytes=content)
            mode = "gemini"
        except Exception as exc:
            result = analyze_with_mock(extracted_text, file.filename)
            mode = "mock_fallback"
            warning = f"ไม่สามารถเรียก Gemini API ได้ จึงใช้ระบบวิเคราะห์ภาษาไทยอัตโนมัติแทน ({type(exc).__name__})"
    else:
        result = analyze_with_mock(extracted_text, file.filename)
        mode = "mock"

    return {
        **result,
        "mode": mode,
        "source_name": file.filename,
        "extracted_chars": len(extracted_text),
        "warning": warning,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
