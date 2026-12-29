import streamlit as st
from groq import Groq
from PIL import Image
import io, base64

# Vision-capable models to try in order
_GROQ_VISION_MODELS = [
    "qwen/qwen3.8-27b",
]

_PRODUCT_PROMPT = (
    "Identify the exact product in this image for an e-commerce price search. "
    "Include brand, product name, model number, and key variant (color/size/capacity) if visible. "
    "Return ONLY a concise search query (max 10 words), with no extra text or punctuation."
)

@st.cache_resource
def load_groq_client(api_key: str):
    return Groq(api_key=api_key)

def _get_groq_api_key(api_key: str | None = None) -> str | None:
    if api_key and api_key.strip():
        return api_key.strip()
    try:
        val = st.secrets.get("groq_api_key")
        return val.strip() if isinstance(val, str) and val.strip() else None
    except Exception:
        return None

def _image_to_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def extract_item_name_groq(image: Image.Image, api_key: str | None = None):
    """Try to get product search query from Groq API using available vision models."""
    resolved_key = _get_groq_api_key(api_key)
    if not resolved_key:
        return None, "groq_missing_key"

    client = load_groq_client(resolved_key)
    img_b64 = _image_to_b64(image)

    for model in _GROQ_VISION_MODELS:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": _PRODUCT_PROMPT,
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_b64}"
                                }
                            }
                        ],
                    }
                ],
                max_tokens=80,
                temperature=0.1,
            )
            caption = response.choices[0].message.content.strip().strip('"').strip("'")
            if caption:
                print(f"✅ Groq succeeded with model: {model}")
                return caption, f"Groq ({model.split('/')[-1]})"

        except Exception as e:
            err_msg = str(e).lower()
            if "model_not_found" in err_msg or "not found" in err_msg or "404" in err_msg:
                print(f"⚠️ Groq model not available: {model}, trying next...")
                continue
            elif "rate limit" in err_msg or "quota" in err_msg or "429" in err_msg:
                print(f"⚠️ Groq rate limit/quota exceeded for {model}.")
                return None, "groq_rate_limit"
            else:
                print(f"❌ Groq error with {model}:", e)
                continue

    print("⚠️ No Groq vision model available, falling back to BLIP.")
    return None, "groq_unavailable"


