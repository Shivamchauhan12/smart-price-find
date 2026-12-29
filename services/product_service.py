import requests
import streamlit as st
from urllib.parse import quote_plus


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_product_reviews(
    page_token: str,
    serp_api_key: str,
    hl: str = "en",
    gl: str = "in",
    max_reviews: int = 5,
):
    if not page_token or not serp_api_key:
        return []

    params = {
        "engine": "google_immersive_product",
        "page_token": page_token,
        "api_key": serp_api_key,
        "reviews": "true",
        "hl": hl,
        "gl": gl,
    }
    try:
        resp = requests.get("https://serpapi.com/search.json", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("❌ Error fetching reviews:", e)
        return []

    product_results = data.get("product_results") or data.get("product_result") or {}
    review_candidates = []
    if isinstance(product_results, dict):
        review_candidates = (
            product_results.get("user_reviews") or product_results.get("reviews") or []
        )

    if not review_candidates:
        review_candidates = (
            data.get("user_reviews")
            or data.get("reviews_results")
            or data.get("reviews")
            or []
        )

    if isinstance(review_candidates, dict):
        review_candidates = (
            review_candidates.get("reviews")
            or review_candidates.get("user_reviews")
            or []
        )

    if not isinstance(review_candidates, list):
        review_candidates = []

    reviews = []
    for r in review_candidates[:max_reviews]:
        reviews.append(
            {
                "title": r.get("title") or None,
                "rating": r.get("rating") or r.get("stars") or None,
                "snippet": r.get("text") or r.get("snippet") or r.get("review_text") or None,
                "date": r.get("date") or None,
                "user": r.get("user_name") or r.get("user") or None,
                "source": r.get("source") or None,
                "icon": r.get("icon") or r.get("profile_photo") or None,
            }
        )
    return reviews


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices_from_amazon_google(
    query: str,
    serp_api_key: str,
    hl: str = "en",
    gl: str = "in",
    currency: str = "INR",
    max_results: int = 15,
):
    if not query or not serp_api_key:
        return []

    results = []
    g_params = {
        "engine": "google_shopping",
        "q": query,
        "hl": hl,
        "gl": gl,
        "currency": currency,
        "api_key": serp_api_key,
    }

    try:
        resp = requests.get("https://serpapi.com/search.json", params=g_params, timeout=15)
        resp.raise_for_status()
        g_resp = resp.json()
    except Exception as e:
        print("❌ Error fetching shopping data:", e)
        return []

    for item in g_resp.get("shopping_results", [])[:max_results]:
        product_id = item.get("product_id")
        link = item.get("product_link") or item.get("link")

        if not link and product_id:
            link = f"https://www.google.com/shopping/product/{product_id}?hl={hl}&gl={gl}"
        elif not link:
            link = f"https://www.google.com/search?tbm=shop&q={quote_plus(query)}&hl={hl}&gl={gl}"

        safe_link = requests.utils.requote_uri(link) if link else None

        results.append(
            {
                "title": item.get("title"),
                "price": item.get("extracted_price"),
                "price_str": item.get("price"),
                "source": item.get("source") or "Unknown Store",
                "rating": item.get("rating"),
                "reviews_count": item.get("reviews"),
                "delivery": item.get("delivery"),
                "thumbnail": item.get("thumbnail"),
                "pageToken": item.get("immersive_product_page_token"),
                "link": safe_link,
                "product_id": product_id,
            }
        )
    return results


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_centralized_google_reviews(
    query: str,
    page_tokens: tuple[str, ...],
    serp_api_key: str,
    hl: str = "en",
    gl: str = "in",
    max_reviews: int = 8,
):
    """Fetch centralized Google reviews: try immersive product tokens first, then Google web search fallback."""
    if not serp_api_key:
        return [], None

    for token in page_tokens[:3]:
        reviews = fetch_product_reviews(
            token, serp_api_key, hl=hl, gl=gl, max_reviews=max_reviews
        )
        if reviews:
            return reviews, "Google Shopping Product Reviews"

    if not query:
        return [], None

    params = {
        "engine": "google",
        "q": f"{query} reviews",
        "hl": hl,
        "gl": gl,
        "api_key": serp_api_key,
    }
    try:
        resp = requests.get("https://serpapi.com/search.json", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("❌ Error fetching fallback Google reviews:", e)
        return [], None

    reviews = []
    for item in data.get("organic_results", [])[:max_reviews]:
        rich = item.get("rich_snippet", {}).get("top", {}).get("detected_extensions", {})
        rating = rich.get("rating") or rich.get("score")
        snippet = item.get("snippet")
        if not snippet:
            continue
        reviews.append(
            {
                "title": item.get("title"),
                "rating": rating,
                "snippet": snippet,
                "date": item.get("date"),
                "user": None,
                "source": item.get("displayed_link") or item.get("source") or "Google Search",
                "link": item.get("link"),
            }
        )

    return reviews, ("Google Search Reviews" if reviews else None)
