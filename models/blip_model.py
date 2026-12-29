import streamlit as st
from PIL import Image


@st.cache_resource
def load_blip_model():
    from transformers.models.blip import BlipProcessor, BlipForConditionalGeneration
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base", use_fast=False)
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model


def extract_caption_with_blip(image: Image.Image):
    try:
        processor, model = load_blip_model()
        inputs = processor(image, return_tensors="pt")
        out = model.generate(**inputs, max_new_tokens=50)
        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption, "blip"
    except ImportError:
        return "", "blip_not_installed"
    except Exception as e:
        print(f"⚠️ BLIP error: {e}")
        return "", "blip_unavailable"
