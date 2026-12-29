import io
import streamlit as st
from PIL import Image

_GEMINI_VISION_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

_PRODUCT_PROMPT = (
    "Identify the exact product in this image for an e-commerce price search. "
    "Include brand, product name, model number/edition, and key variant (color/capacity/size) if visible. "
    "Return ONLY a concise search query (max 10 words), with no punctuation or extra explanation."
)


def _get_gemini_api_key(api_key: str | None = None) -> str | None:
    if api_key and api_key.strip():
        return api_key.strip()
    try:
        val = st.secrets.get("gemini_api_key")
        return val.strip() if isinstance(val, str) and val.strip() else None
    except Exception:
        return None


def extract_item_name_gemini(image: Image.Image, api_key: str | None = None):
    """Identify the product in an image using Google Gemini Vision models."""
    resolved_key = _get_gemini_api_key(api_key)
    if not resolved_key:
        return None, "gemini_missing_key"

    try:
        from google import genai
        from google.genai import types
    except ImportError:
        return None, "gemini_not_installed"

    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    image_bytes = buf.getvalue()

    client = genai.Client(api_key=resolved_key)

    for model in _GEMINI_VISION_MODELS:
        try:
            response = client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
                    _PRODUCT_PROMPT,
                ],
                config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=60),
            )
            caption = (response.text or "").strip().strip('"').strip("'")
            if caption:
                return caption, f"Gemini ({model})"
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "quota" in err_msg or "rate" in err_msg:
                return None, "gemini_rate_limit"
            if "api key" in err_msg or "401" in err_msg or "403" in err_msg:
                return None, "gemini_invalid_key"
            print(f"⚠️ Gemini error with {model}: {e}")
            continue

    return None, "gemini_unavailable"
