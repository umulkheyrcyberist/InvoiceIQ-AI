
import os
import json
import base64
import re
import io

from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from groq import Groq
import fitz
from PIL import Image


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

# Load .env from the same folder as app.py
load_dotenv(ROOT / ".env", override=True)

API_KEY = os.getenv("GROQ_API_KEY", "").strip()
MODEL = os.getenv("GROQ_MODEL", "").strip()


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(title="InvoiceIQ AI")

app.mount(
    "/static",
    StaticFiles(directory=ROOT / "static"),
    name="static"
)


# --------------------------------------------------
# IMAGE AND PDF PROCESSING
# --------------------------------------------------

def image_data_from_upload(filename: str, raw: bytes):
    ext = Path(filename).suffix.lower()

    pages = []
    extracted_text = ""

    if ext == ".pdf":
        try:
            doc = fitz.open(stream=raw, filetype="pdf")

            for page in doc:
                extracted_text += page.get_text("text") + "\n"

                pix = page.get_pixmap(
                    matrix=fitz.Matrix(1.7, 1.7),
                    alpha=False
                )

                img = Image.open(
                    io.BytesIO(pix.tobytes("png"))
                ).convert("RGB")

                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=88)

                pages.append(
                    base64.b64encode(buf.getvalue()).decode()
                )

                if len(pages) >= 4:
                    break

            doc.close()

        except Exception as e:
            raise HTTPException(
                400,
                f"PDF could not be read: {e}"
            )

    elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
        try:
            img = Image.open(
                io.BytesIO(raw)
            ).convert("RGB")

            img.thumbnail((2200, 2200))

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=90)

            pages.append(
                base64.b64encode(buf.getvalue()).decode()
            )

        except Exception as e:
            raise HTTPException(
                400,
                f"Image could not be read: {e}"
            )

    else:
        raise HTTPException(
            400,
            "Please upload a PDF, PNG, JPG, or WEBP invoice."
        )

    return pages, extracted_text.strip()


# --------------------------------------------------
# ACCOUNTING NUMBER VALIDATION
# --------------------------------------------------

def as_decimal(value):
    if value is None or value == "":
        return None

    try:
        cleaned = re.sub(
            r"[^0-9,.\-]",
            "",
            str(value)
        ).replace(",", "")

        return Decimal(cleaned)

    except (InvalidOperation, ValueError):
        return None


def validate_invoice(data: dict[str, Any]):

    subtotal = as_decimal(data.get("subtotal"))
    tax = as_decimal(data.get("tax_amount"))
    total = as_decimal(data.get("total"))

    issues = []

    if subtotal is not None and tax is not None and total is not None:

        calculated = subtotal + tax
        difference = abs(calculated - total)

        if difference <= Decimal("0.02"):
            status = "Verified"

        else:
            status = "Mismatch"

            issues.append(
                f"Subtotal + tax is {calculated:.2f}, "
                f"but invoice total is {total:.2f}."
            )

    else:
        status = "Needs review"

        issues.append(
            "Some amount fields are missing or could not be read; "
            "verify the original invoice."
        )

    if (
        (subtotal is not None and subtotal < 0)
        or (tax is not None and tax < 0)
        or (total is not None and total < 0)
    ):
        status = "Needs review"

        issues.append(
            "One or more amounts are negative; "
            "confirm whether this is a credit note."
        )

    return {
        "status": status,

        "calculated_total": (
            str((subtotal + tax).quantize(Decimal("0.01")))
            if subtotal is not None and tax is not None
            else None
        ),

        "difference": (
            str(abs(subtotal + tax - total).quantize(Decimal("0.01")))
            if subtotal is not None
            and tax is not None
            and total is not None
            else None
        ),

        "issues": issues
    }


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home():

    return (
        ROOT / "static" / "index.html"
    ).read_text(encoding="utf-8")


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/api/health")
def health():

    return {
        "ok": True,
        "groq_configured": bool(API_KEY),
        "model_configured": bool(MODEL)
    }


# --------------------------------------------------
# AI INVOICE ANALYSIS
# --------------------------------------------------

@app.post("/api/analyze")
async def analyze_invoice(file: UploadFile = File(...)):

    raw = await file.read()

    if len(raw) > 12 * 1024 * 1024:
        raise HTTPException(
            413,
            "File is too large. Maximum size is 12 MB."
        )

    if not API_KEY:
        raise HTTPException(
            503,
            "GROQ_API_KEY is missing. "
            "Check your .env file and restart the app."
        )

    if not MODEL:
        raise HTTPException(
            503,
            "GROQ_MODEL is missing. "
            "Add a vision-capable model ID to .env."
        )

    pages, pdf_text = image_data_from_upload(
        file.filename or "invoice",
        raw
    )

    client = Groq(api_key=API_KEY)

    prompt = """
You are an invoice document extraction assistant.

Read the invoice image(s) and return ONLY valid JSON.

Use this exact schema:

{
 "supplier_name": string|null,
 "invoice_number": string|null,
 "invoice_date": string|null,
 "due_date": string|null,
 "currency": string|null,
 "subtotal": number|null,
 "tax_rate_percent": number|null,
 "tax_amount": number|null,
 "total": number|null,
 "line_items": [
   {
     "description": string,
     "quantity": number|null,
     "unit_price": number|null,
     "amount": number|null
   }
 ],
 "payment_terms": string|null,
 "notes": string|null
}

Do not invent values.
Use null when unreadable or absent.
Preserve the printed currency.
Amounts must be numeric without currency symbols.
Do not decide whether arithmetic is correct.
"""

    content = [
        {
            "type": "text",
            "text": prompt
        }
    ]

    if pdf_text:
        content.append({
            "type": "text",
            "text": (
                "PDF text layer (may be incomplete):\n"
                + pdf_text[:12000]
            )
        })

    for encoded in pages:

        content.append({
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64," + encoded
            }
        })

    try:

        response = client.chat.completions.create(

            model=MODEL,

            messages=[
                {
                    "role": "user",
                    "content": content
                }
            ],

            temperature=0.1,

            response_format={
                "type": "json_object"
            },

            max_tokens=2200
        )

        extracted = json.loads(
            response.choices[0].message.content
        )

    except Exception as e:

        raise HTTPException(
            502,
            f"AI analysis failed: {str(e)}"
        )

    validation = validate_invoice(extracted)

    return {
        "invoice": extracted,
        "validation": validation,
        "model": MODEL,
        "ocr_note": (
            "Text layer and vision-based document reading were used. "
            "Always compare extracted values with the original."
        )
    }
