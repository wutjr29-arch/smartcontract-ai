import io
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pypdf import PdfReader

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def get_gemini_config() -> tuple[str, str]:
    load_dotenv(BASE_DIR / ".env", override=True)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    return api_key, model

VALID_CATEGORIES = [
    "บริการ IT",
    "จัดซื้อจัดจ้าง",
    "เช่าพื้นที่",
    "NDA / ความลับ",
    "พันธมิตรธุรกิจ",
]

app = FastAPI(
    title="SmartContract AI Backend",
    description="FastAPI backend for contract text extraction and AI risk analysis",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def has_gemini_key() -> bool:
    api_key, _ = get_gemini_config()
    return bool(api_key and api_key != "your_gemini_api_key_here")


CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value)
    text = text.replace("\x00", "")
    text = CONTROL_CHARS_RE.sub("", text)
    # Remove lone UTF-16 surrogates if any
    return text.encode("utf-8", errors="ignore").decode("utf-8")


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

    if ext == ".txt":
        for encoding in ("utf-8-sig", "utf-8", "cp874", "latin-1"):
            try:
                return sanitize_text(content.decode(encoding)).strip()
            except UnicodeDecodeError:
                continue
        return sanitize_text(content.decode("utf-8", errors="ignore")).strip()

    raise HTTPException(
        status_code=400,
        detail="รองรับเฉพาะไฟล์ .pdf และ .txt สำหรับการวิเคราะห์ด้วย Backend API",
    )


def normalize_analysis(raw: dict[str, Any], filename: str) -> dict[str, Any]:
    today = date.today()
    default_start = today.isoformat()
    default_end = (today + timedelta(days=365)).isoformat()
    base_name = Path(filename).stem

    category = str(raw.get("category") or "จัดซื้อจัดจ้าง").strip()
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

    risk_level = str(raw.get("risk_level") or "").strip().lower()
    if risk_level not in ("low", "medium", "high"):
        risk_level = "high" if risk_score >= 70 else "medium" if risk_score >= 40 else "low"

    iso_date_re = re.compile(r"^\d{4}-\d{2}-\d{2}$")
    start_date = str(raw.get("start_date") or default_start).strip()
    end_date = str(raw.get("end_date") or default_end).strip()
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
            sev = str(cl.get("severity") or "medium").strip().lower()
            if sev not in ("low", "medium", "high"):
                sev = "medium"
            clauses.append(
                {
                    "id": sanitize_text(cl.get("id") or f"cl-ai-{idx}"),
                    "title": sanitize_text(cl.get("title") or f"ข้อกำหนดที่ควรตรวจสอบ #{idx}"),
                    "severity": sev,
                    "excerpt": sanitize_text(cl.get("excerpt") or ""),
                    "suggestion": sanitize_text(cl.get("suggestion") or "ควรตรวจสอบรายละเอียดร่วมกับฝ่ายกฎหมายก่อนลงนาม"),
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

    return {
        "title": sanitize_text(raw.get("title") or f"สัญญา{base_name}").strip(),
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


def analyze_with_gemini(text: str, filename: str) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    api_key, model_name = get_gemini_config()
    if api_key.startswith("AQ."):
        client = genai.Client(vertexai=True, api_key=api_key)
    else:
        client = genai.Client(api_key=api_key)
    truncated_text = text[:30000]

    prompt = f"""คุณเป็นผู้เชี่ยวชาญด้านกฎหมายสัญญาและการบริหารความเสี่ยง (SmartContract AI)
วิเคราะห์ข้อความสัญญาจากไฟล์ "{filename}" ด้านล่าง และส่งกลับผลลัพธ์เป็น JSON เท่านั้นตามโครงสร้างนี้:
{{
  "title": "ชื่อสัญญาภาษาไทยที่ชัดเจน",
  "code": "เลขที่สัญญา (ถ้าไม่มีให้สร้างเช่น CNT-2026-XXX)",
  "category": "เลือก 1 ค่าจาก: บริการ IT | จัดซื้อจัดจ้าง | เช่าพื้นที่ | NDA / ความลับ | พันธมิตรธุรกิจ",
  "party": "ชื่อบริษัทหรือคู่สัญญาอีกฝ่าย",
  "value": 0,
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "summary": "สรุปสาระสำคัญของสัญญาภาษาไทย 2-3 ประโยค",
  "risk_score": 0,
  "risk_level": "low หรือ medium หรือ high",
  "clauses": [
    {{
      "id": "cl-1",
      "title": "ชื่อข้อกำหนดที่ตรวจพบความเสี่ยง",
      "severity": "low หรือ medium หรือ high",
      "excerpt": "ข้อความสำคัญจากสัญญาที่ก่อให้เกิดความเสี่ยง",
      "suggestion": "คำแนะนำการแก้ไขข้อสัญญาเป็นภาษาไทย",
      "resolved": false
    }}
  ]
}}

ข้อกำหนดเพิ่มเติม:
- value ต้องเป็นตัวเลข (บาท) ไม่มีเครื่องหมายจุลภาค ถ้าเป็น NDA หรือไม่มีมูลค่าให้ใส่ 0
- risk_score เป็นตัวเลขจำนวนเต็ม 0 ถึง 100 (70+ = high, 40-69 = medium, 0-39 = low)
- ระบุ clauses อย่างน้อย 1-4 ข้อที่สำคัญที่สุด

เนื้อหาเอกสารสัญญา:
{truncated_text}
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    raw_text = (response.text or "").strip()
    if raw_text.startswith("```"):
        raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
        raw_text = re.sub(r"\s*```$", "", raw_text)

    parsed = json.loads(raw_text)
    return normalize_analysis(parsed, filename)


def analyze_with_mock(text: str, filename: str) -> dict[str, Any]:
    combined = f"{filename}\n{text}".lower()
    today = date.today()
    base_name = Path(filename).stem

    # Detect category from keywords (check specific contract types first)
    if any(k in combined for k in ("เช่าบ้าน", "เช่าพื้นที่", "สัญญาเช่า", "เช่าอาคาร", "เช่าสำนักงาน", "lease")):
        category = "เช่าพื้นที่"
    elif any(k in combined for k in ("nda", "ความลับ", "confidential", "non-disclosure")):
        category = "NDA / ความลับ"
    elif any(k in combined for k in ("cloud", "sla", "software", "saas", "server", "ซอฟต์แวร์", "คลาวด์")):
        category = "บริการ IT"
    elif any(k in combined for k in ("พันธมิตร", "ตัวแทน", "partner", "การตลาด", "distributor")):
        category = "พันธมิตรธุรกิจ"
    else:
        category = "จัดซื้อจัดจ้าง"

    # Try extracting party name from Thai/English patterns
    party_match = re.search(r"(บริษัท\s+[^\n,()]+?จำกัด(?:\s*\(มหาชน\))?)", text)
    party = party_match.group(1).strip() if party_match else "บริษัท คู่สัญญาตัวอย่าง (ประเทศไทย) จำกัด"

    # Try extracting monetary value (e.g., 1,500,000 บาท)
    value = 0 if category == "NDA / ความลับ" else 1500000
    money_match = re.search(r"(\d{1,3}(?:,\d{3})+|\d{5,})\s*(?:บาท|thb)", text, re.IGNORECASE)
    if money_match:
        try:
            value = int(money_match.group(1).replace(",", ""))
        except ValueError:
            pass

    # Detect risk clauses based on keywords in text
    clauses = []
    risk_score = 28

    if any(k in combined for k in ("auto-renew", "ต่ออายุอัตโนมัติ", "ต่อสัญญาอัตโนมัติ")):
        risk_score += 28
        clauses.append(
            {
                "id": "cl-mock-renew",
                "title": "เงื่อนไขการต่ออายุสัญญาอัตโนมัติ (Auto-Renewal)",
                "severity": "high",
                "excerpt": "ตรวจพบเงื่อนไขการต่ออายุสัญญาอัตโนมัติหากไม่แจ้งยกเลิกล่วงหน้าตามกำหนด",
                "suggestion": "แก้ไขให้ต้องได้รับความยินยอมเป็นลายลักษณ์อักษรจากทั้งสองฝ่ายก่อนต่ออายุ และตั้งแจ้งเตือนล่วงหน้าอย่างน้อย 60 วัน",
                "resolved": False,
            }
        )

    if any(k in combined for k in ("จำกัดความรับผิด", "limitation of liability", "pdpa", "ข้อมูลรั่วไหล")):
        risk_score += 24
        clauses.append(
            {
                "id": "cl-mock-liability",
                "title": "ข้อจำกัดความรับผิดและความปลอดภัยข้อมูล (Liability & PDPA)",
                "severity": "high",
                "excerpt": "พบข้อกำหนดเกี่ยวกับการจำกัดความรับผิดหรือการคุ้มครองข้อมูลส่วนบุคคลที่อาจไม่ครอบคลุมความเสียหายจริง",
                "suggestion": "เพิ่มข้อยกเว้นไม่จำกัดความรับผิดกรณีละเมิด PDPA หรือความประมาทเลินเล่ออย่างร้ายแรง",
                "resolved": False,
            }
        )

    if any(k in combined for k in ("บอกเลิกสัญญาฝ่ายเดียว", "terminate at will", "ไม่ต้องแจ้งล่วงหน้า")):
        risk_score += 25
        clauses.append(
            {
                "id": "cl-mock-term",
                "title": "สิทธิ์บอกเลิกสัญญาฝ่ายเดียวโดยไม่แจ้งล่วงหน้า",
                "severity": "high",
                "excerpt": "พบถ้อยคำที่ให้คู่สัญญาสามารถบอกเลิกสัญญาฝ่ายเดียวได้ทันที",
                "suggestion": "กำหนดระยะเวลาแจ้งล่วงหน้าเป็นลายลักษณ์อักษรอย่างน้อย 30-60 วัน และระบุเงื่อนไขชดเชยต้นทุนที่เกิดขึ้นแล้ว",
                "resolved": False,
            }
        )

    if any(k in combined for k in ("ค่าปรับ", "ดอกเบี้ย", "penalty", "ล่าช้า", "มัดจำ")):
        risk_score += 18
        clauses.append(
            {
                "id": "cl-mock-penalty",
                "title": "เงื่อนไขค่าปรับและดอกเบี้ยผิดนัด",
                "severity": "medium",
                "excerpt": "ตรวจพบข้อกำหนดเกี่ยวกับค่าปรับ การคืนเงินมัดจำ หรือดอกเบี้ยกรณีชำระล่าช้า",
                "suggestion": "ตรวจสอบเพดานค่าปรับไม่ให้เกิน 10% ของมูลค่าสัญญา และอัตราดอกเบี้ยผิดนัดให้สอดคล้องกับกฎหมายแพ่ง",
                "resolved": False,
            }
        )

    if not clauses:
        risk_score = 46
        clauses.append(
            {
                "id": "cl-mock-default",
                "title": "ข้อกำหนดการส่งมอบงานและเงื่อนไขการชำระเงิน",
                "severity": "medium",
                "excerpt": f"สกัดข้อมูลจากเอกสาร \"{filename}\" ({len(text)} ตัวอักษร) พบเงื่อนไขการส่งมอบและการชำระเงินมาตรฐาน",
                "suggestion": "ควรระบุเกณฑ์การตรวจรับงาน (Acceptance Criteria) และกำหนดกรอบเวลาการชำระเงินให้ชัดเจน",
                "resolved": False,
            }
        )

    risk_score = min(95, risk_score)
    risk_level = "high" if risk_score >= 70 else "medium" if risk_score >= 40 else "low"

    snippet = re.sub(r"\s+", " ", text).strip()[:180]
    summary = (
        f"วิเคราะห์ไฟล์ \"{filename}\" (โหมดจำลองอัตโนมัติ) หมวด{category} กับ {party}"
        + (f" — สาระสำคัญบางส่วน: {snippet}..." if snippet else "")
    )

    return normalize_analysis(
        {
            "title": base_name if "สัญญา" in base_name else f"สัญญา{base_name}",
            "code": f"CNT-{today.year}-{abs(hash(filename)) % 900 + 100}",
            "category": category,
            "party": party,
            "value": value,
            "start_date": today.isoformat(),
            "end_date": (today + timedelta(days=365)).isoformat(),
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
    return {
        "status": "ok",
        "ai_mode": "gemini" if active else "mock",
        "model": model_name if active else None,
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
            result = analyze_with_gemini(extracted_text, file.filename)
            mode = "gemini"
        except Exception as exc:
            result = analyze_with_mock(extracted_text, file.filename)
            mode = "mock_fallback"
            warning = f"ไม่สามารถเรียก Gemini API ได้ จึงใช้โหมดจำลองแทน ({type(exc).__name__})"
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
