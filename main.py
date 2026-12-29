import os

os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

import streamlit as st
from PIL import Image

from models.blip_model import extract_caption_with_blip
from models.gemini_client import extract_item_name_gemini
from models.groq_client import extract_item_name_groq
from services.product_service import (
    fetch_centralized_google_reviews,
    fetch_prices_from_amazon_google,
)
from services.youtube_service import fetch_google_review_videos, fetch_youtube_videos
from utils.ui_helpers import apply_global_styles, render_video_grid

REGION_CONFIG = {
    "India (INR)": {"gl": "in", "hl": "en", "currency": "INR", "symbol": "₹"},
    "United States (USD)": {"gl": "us", "hl": "en", "currency": "USD", "symbol": "$"},
    "United Kingdom (GBP)": {"gl": "uk", "hl": "en", "currency": "GBP", "symbol": "£"},
    "Canada (CAD)": {"gl": "ca", "hl": "en", "currency": "CAD", "symbol": "CA$"},
    "Australia (AUD)": {"gl": "au", "hl": "en", "currency": "AUD", "symbol": "A$"},
    "Germany (EUR)": {"gl": "de", "hl": "en", "currency": "EUR", "symbol": "€"},
    "Japan (JPY)": {"gl": "jp", "hl": "en", "currency": "JPY", "symbol": "¥"},
}


def _get_secret(key: str) -> str:
    try:
        val = st.secrets.get(key, "")
        return val.strip() if isinstance(val, str) else ""
    except Exception:
        return ""


def detect_product_name(
    image: Image.Image,
    method: str,
    gemini_key: str,
    groq_key: str,
):
    """Detect product name using the chosen vision pipeline with graceful fallback."""
    warnings = []

    if method in ("auto", "gemini"):
        caption, source = extract_item_name_gemini(image, api_key=gemini_key)
        if caption:
            return caption, source, warnings
        warnings.append(f"Gemini skipped ({source})")
        if method == "gemini":
            caption, source = extract_item_name_groq(image, api_key=groq_key)
            if caption:
                return caption, source, warnings
            warnings.append(f"Groq skipped ({source})")

    if method in ("auto", "groq"):
        caption, source = extract_item_name_groq(image, api_key=groq_key)
        if caption:
            return caption, source, warnings
        warnings.append(f"Groq skipped ({source})")

    caption, source = extract_caption_with_blip(image)
    return caption, source, warnings


# ---------------- Page Setup ----------------
st.set_page_config(
    page_title="Smart Price Finder",
    page_icon="🛒",
    layout="wide",
)
apply_global_styles()

st.title("🛒 Smart Price Finder from an Image")
st.write(
    """
    Upload a **product image**, and I’ll:
    - 🔍 Identify the exact product using Vision AI (Gemini / Groq / BLIP)
    - 💲 Compare live prices across multiple e-commerce platforms in your chosen region
    - 📝 Fetch Google product reviews and review videos
    """
)

# ---------------- Sidebar: Region & API Keys ----------------
with st.sidebar:
    st.header("🌍 Region & Currency")
    selected_region_label = st.selectbox(
        "Country / Region",
        list(REGION_CONFIG.keys()),
        index=0,
    )
    region = REGION_CONFIG[selected_region_label]

    st.divider()
    st.header("🔑 API Keys")
    st.caption("Loaded from `.streamlit/secrets.toml` when present; override here if needed.")

    serp_api_key = st.text_input(
        "SerpApi Key",
        value=_get_secret("serp_api_key"),
        type="password",
    )
    gemini_api_key = st.text_input(
        "Gemini API Key (Free tier)",
        value=_get_secret("gemini_api_key"),
        type="password",
    )
    groq_api_key = st.text_input(
        "Groq API Key",
        value=_get_secret("groq_api_key"),
        type="password",
    )

# ---------------- Session State ----------------
for key, default in (
    ("products", []),
    ("user_query", ""),
    ("last_uploaded", None),
    ("centralized_reviews", None),
    ("reviews_source", None),
    ("review_videos", None),
):
    if key not in st.session_state:
        st.session_state[key] = default

uploaded_file = st.file_uploader(
    "Upload a product image",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
)

if uploaded_file != st.session_state.last_uploaded:
    st.session_state.last_uploaded = uploaded_file
    st.session_state.products = []
    st.session_state.user_query = ""
    st.session_state.centralized_reviews = None
    st.session_state.reviews_source = None
    st.session_state.review_videos = None

# ---------------- Image Detection ----------------
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    col_img, col_opts = st.columns([1, 2])

    with col_img:
        st.image(image, caption="Uploaded Image", width=280)

    with col_opts:
        method_labels = {
            "Auto (Gemini → Groq → BLIP)": "auto",
            "Gemini Vision (Free Tier)": "gemini",
            "Groq Vision (Llama 4)": "groq",
            "BLIP (Local Offline)": "blip",
        }
        chosen_label = st.radio(
            "Select product recognition model:",
            list(method_labels.keys()),
            index=0,
            horizontal=True,
        )
        selected_method = method_labels[chosen_label]

        if (
            not st.session_state.user_query
            or st.session_state.get("caption_source_method") != selected_method
        ):
            with st.spinner("🔍 Identifying product..."):
                detected_item, detected_source, warnings = detect_product_name(
                    image,
                    selected_method,
                    gemini_api_key,
                    groq_api_key,
                )
                st.session_state.user_query = detected_item or ""
                st.session_state.caption_source = detected_source
                st.session_state.caption_source_method = selected_method
                st.session_state.detection_warnings = warnings

        for w in st.session_state.get("detection_warnings", []):
            st.warning(f"⚠️ {w}")

        if st.session_state.get("caption_source"):
            st.caption(f"✅ Detected using **{st.session_state.caption_source}**")

        user_query = st.text_area("✍️ Refine product search query", key="user_query")

        if st.button("🔎 Search Prices", type="primary"):
            if not serp_api_key:
                st.error("Please provide a `serp_api_key` in `.streamlit/secrets.toml` or the sidebar.")
            elif not user_query.strip():
                st.warning("Please enter a product name or query first.")
            else:
                with st.spinner(f"💰 Fetching prices in {selected_region_label}..."):
                    st.session_state.products = fetch_prices_from_amazon_google(
                        user_query.strip(),
                        serp_api_key,
                        hl=region["hl"],
                        gl=region["gl"],
                        currency=region["currency"],
                    )
                    st.session_state.centralized_reviews = None
                    st.session_state.reviews_source = None
                    st.session_state.review_videos = None

# ---------------- Render Results ----------------
products = st.session_state.products
if products:
    st.divider()
    st.subheader(f"Results for: {st.session_state.user_query} ({selected_region_label})")

    priced_products = [p for p in products if p.get("price") is not None]
    if priced_products:
        best_deal = min(priced_products, key=lambda x: x["price"])
        best_price_text = best_deal.get("price_str") or f"{region['symbol']}{best_deal['price']}"
        st.success(
            f"🏆 **Lowest Price Found:** {best_price_text} at **{best_deal['source']}** — "
            f"[View Deal]({best_deal['link']})"
        )

    all_stores = sorted({p["source"] for p in products if p.get("source")})
    col_sort, col_store = st.columns([1, 2])
    with col_sort:
        sort_order = st.radio(
            "Sort by price:",
            ["Low → High", "High → Low"],
            index=0,
            horizontal=True,
        )
    with col_store:
        selected_stores = st.multiselect(
            "Filter by e-commerce platform:",
            all_stores,
            default=all_stores,
        )

    filtered_products = [
        p for p in priced_products if p.get("source") in selected_stores
    ]
    filtered_products = sorted(
        filtered_products,
        key=lambda x: x["price"],
        reverse=(sort_order == "High → Low"),
    )

    # ---------------- Centralized Google Reviews (Product-level) ----------------
    rated = [p for p in products if p.get("rating")]
    with st.expander("📝 Centralized Google Reviews for this Product"):
        if rated:
            avg_rating = sum(float(p["rating"]) for p in rated) / len(rated)
            total_reviews = sum(int(p["reviews_count"]) for p in rated if p.get("reviews_count"))
            reviews_txt = f" across {total_reviews:,} reviews" if total_reviews else ""
            st.caption(f"⭐ Average rating from listed stores: **{avg_rating:.1f} / 5**{reviews_txt}")

        if st.button("Load Google Reviews", key="load_centralized_reviews_btn"):
            ranked_tokens = tuple(
                p["pageToken"]
                for p in sorted(
                    products,
                    key=lambda x: (x.get("reviews_count") or 0, x.get("rating") or 0),
                    reverse=True,
                )
                if p.get("pageToken")
            )
            with st.spinner("Fetching centralized Google reviews..."):
                reviews, rev_source = fetch_centralized_google_reviews(
                    st.session_state.user_query,
                    ranked_tokens,
                    serp_api_key,
                    hl=region["hl"],
                    gl=region["gl"],
                )
                st.session_state.centralized_reviews = reviews
                st.session_state.reviews_source = rev_source

        centralized = st.session_state.centralized_reviews
        if isinstance(centralized, list):
            if centralized:
                if st.session_state.reviews_source:
                    st.caption(f"Source: **{st.session_state.reviews_source}**")
                for r in centralized:
                    title_txt = f"**{r['title']}** — " if r.get("title") else ""
                    rating_txt = f"⭐ {r['rating']} | " if r.get("rating") else ""
                    date_txt = f"{r['date']} | " if r.get("date") else ""
                    user_txt = f"by {r['user']} " if r.get("user") else ""
                    src_txt = f"({r['source']})" if r.get("source") else ""
                    link_txt = f" [Read more]({r['link']})" if r.get("link") else ""
                    st.markdown(
                        f"- {title_txt}{rating_txt}{date_txt}{user_txt}{src_txt}\n"
                        f"  - {r.get('snippet') or ''}{link_txt}"
                    )
            else:
                st.info("No Google reviews found for this product.")

    # ---------------- Review Videos (Product-level, on-demand) ----------------
    with st.expander("🎥 Google & YouTube Review Videos for this Product"):
        if st.button("Load Review Videos", key="load_review_videos_btn"):
            with st.spinner("Fetching review videos..."):
                g_videos = fetch_google_review_videos(
                    st.session_state.user_query,
                    serp_api_key,
                    hl=region["hl"],
                    gl=region["gl"],
                )
                yt_videos = fetch_youtube_videos(
                    st.session_state.user_query,
                    serp_api_key,
                    hl=region["hl"],
                    gl=region["gl"],
                )
                st.session_state.review_videos = {
                    "google": g_videos,
                    "youtube": yt_videos,
                }

        rv = st.session_state.review_videos
        if rv:
            if rv["google"]:
                st.markdown("**Google Review Videos**")
                render_video_grid(rv["google"], group="google-reviews")
            if rv["youtube"]:
                st.markdown("**YouTube Review Videos**")
                render_video_grid(rv["youtube"], group="youtube-reviews")
            if not rv["google"] and not rv["youtube"]:
                st.info("No review videos found.")

    # ---------------- Product Cards ----------------
    for p_idx, p in enumerate(filtered_products):
        price_display = p.get("price_str") or (
            f"{region['symbol']}{p['price']}" if p.get("price") is not None else "N/A"
        )
        col_thumb, col_info = st.columns([1, 5])
        with col_thumb:
            if p.get("thumbnail"):
                st.image(p["thumbnail"], width=95)
        with col_info:
            rating_line = ""
            if p.get("rating"):
                count_txt = f" ({p['reviews_count']} reviews)" if p.get("reviews_count") else ""
                rating_line = f" | ⭐ {p['rating']}{count_txt}"
            delivery_line = f" — {p['delivery']}" if p.get("delivery") else ""

            st.markdown(
                f"**{p['title']}**\n\n"
                f"- **Price:** {price_display}{delivery_line}\n"
                f"- **Platform:** {p['source']}{rating_line}\n"
                f"- [Buy Here]({p['link']})"
            )
