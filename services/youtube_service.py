import requests
import streamlit as st


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_youtube_videos(
    query: str,
    serp_api_key: str,
    hl: str = "en",
    gl: str = "in",
    max_results: int = 3,
):
    if not query or not serp_api_key:
        return []

    search_query = query if "review" in query.lower() else f"{query} review"
    params = {
        "engine": "youtube",
        "search_query": search_query,
        "api_key": serp_api_key,
        "hl": hl,
        "gl": gl,
    }
    try:
        resp = requests.get("https://serpapi.com/search.json", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("❌ Error fetching YouTube videos:", e)
        return []

    videos = []
    for v in data.get("video_results", [])[:max_results]:
        thumb = v.get("thumbnail")
        if isinstance(thumb, list) and len(thumb) > 0:
            thumb_url = thumb[0].get("url")
        elif isinstance(thumb, dict):
            thumb_url = thumb.get("url")
        elif isinstance(thumb, str):
            thumb_url = thumb
        else:
            thumb_url = None

        videos.append(
            {
                "title": v.get("title"),
                "link": v.get("link"),
                "thumbnail": thumb_url,
                "source": "YouTube",
            }
        )
    return videos


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_google_review_videos(
    query: str,
    serp_api_key: str,
    hl: str = "en",
    gl: str = "in",
    max_results: int = 3,
):
    if not query or not serp_api_key:
        return []

    search_query = query if "review" in query.lower() else f"{query} review"
    params = {
        "engine": "google_videos",
        "q": search_query,
        "api_key": serp_api_key,
        "hl": hl,
        "gl": gl,
    }
    try:
        resp = requests.get("https://serpapi.com/search.json", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print("❌ Error fetching Google review videos:", e)
        return []

    videos = []
    for v in data.get("video_results", [])[:max_results]:
        videos.append(
            {
                "title": v.get("title"),
                "link": v.get("link"),
                "thumbnail": v.get("thumbnail"),
                "source": v.get("displayed_link") or "Google Videos",
            }
        )
    return videos
