# youtube_service.py

import os
import re
import requests
from datetime import datetime
from dotenv import load_dotenv


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

YOUTUBE_API_KEY = os.getenv(
    "YOUTUBE_API_KEY",
    ""
).strip()

BASE_URL = "https://www.googleapis.com/youtube/v3"


# ============================================================
# SETTINGS
# ============================================================

DEFAULT_LIMIT = 20

CHANNEL_FETCH_LIMIT = 30


# ============================================================
# CHANNELS — DMH သာ
# ============================================================

CHANNELS = [
    {
        "name": "မိုးလေဝသနှင့်ဇလဗေဒညွှန်ကြားမှုဦးစီးဌာန (DMH)",
        "type": "handle",
        "identifier": "@studiodmh9534",
        "priority": 1,
        "max_results": CHANNEL_FETCH_LIMIT
    }
]


# ============================================================
# ALLOWED CATEGORIES
# ============================================================
#
# DMH Channel အတွက် မိုးလေဝသ၊ ဇလဗေဒ၊ ရေအခြေအနေ
# နှင့် စိုက်ပျိုးရေးဆိုင်ရာ အကြောင်းအရာများ
# ============================================================

ALLOWED_CATEGORIES = {

    # --------------------------------------------------------
    # Weather / မိုးလေဝသ
    # --------------------------------------------------------
    "weather": [
        "မိုးလေဝသ",
        "မိုးလေဝသခန့်မှန်းချက်",
        "မိုးလေဝသခန့်မှန်း",
        "မိုးလေဝသသတင်း",
        "ရာသီဥတု",
        "ရာသီဥတုခန့်မှန်းချက်",
        "မိုးရွာ",
        "မိုးရွာသွန်း",
        "မိုးသည်း",
        "မိုးကြီး",
        "မိုးခေါင်",
        "မုန်တိုင်း",
        "လေပြင်း",
        "လေတိုက်",
        "မိုးတိမ်",
        "မိုးတိမ်တိုက်",
        "အပူချိန်",
        "မိုးရေချိန်",
        "နှင်း",
        "နှင်းကျ",
        "အအေး",
        "အပူ",
        "weather",
        "forecast",
        "weather forecast",
        "climate",
        "rainfall",
        "storm",
        "temperature",
        "rain",
        "cyclone"
    ],

    # --------------------------------------------------------
    # River / Water Level — ဇလဗေဒ
    # --------------------------------------------------------
    "river_water": [
        "မြစ်ရေ",
        "မြစ်ရေတက်",
        "မြစ်ရေကျ",
        "မြစ်ရေအခြေအနေ",
        "မြစ်ရေမှတ်",
        "ရေအခြေအနေ",
        "ရေကြီး",
        "ရေလျှံ",
        "ရေကြီးရေလျှံ",
        "ရေလွှမ်း",
        "ရေလွှမ်းမိုး",
        "ရေမှတ်",
        "စိုးရိမ်ရေမှတ်",
        "မြစ်",
        "ချောင်းရေ",
        "ဆည်ရေ",
        "ရေဝင်",
        "ရေထွက်",
        "ဇလဗေဒ",
        "water level",
        "river level",
        "river",
        "flood",
        "flooding",
        "hydrology"
    ],

    # --------------------------------------------------------
    # Agriculture — စိုက်ပျိုးရေးဆိုင်ရာ
    # --------------------------------------------------------
    "agriculture": [
        "စိုက်ပျိုးရေး",
        "လယ်ယာ",
        "တောင်သူ",
        "လယ်သမား",
        "စိုက်ပျိုး",
        "စိုက်ပျိုးနည်း",
        "သီးနှံ",
        "စပါးစိုက်",
        "မြေဩဇာ",
        "မြေသြဇာ",
        "ဓာတ်မြေဩဇာ",
        "ပိုးမွှား",
        "အပင်ရောဂါ",
        "agriculture",
        "farmer",
        "farm",
        "crop",
        "paddy",
        "rice"
    ]
}


# ============================================================
# MYANMAR KEYWORDS
# ============================================================

MYANMAR_KEYWORDS = [
    "မြန်မာ",
    "မြန်မာနိုင်ငံ",
    "Myanmar",
    "ရန်ကုန်",
    "မန္တလေး",
    "ပဲခူး",
    "ဧရာဝတီ",
    "မကွေး",
    "စစ်ကိုင်း",
    "တနင်္သာရီ",
    "မွန်",
    "ကရင်",
    "ကချင်",
    "ရှမ်း",
    "ချင်း",
    "ရခိုင်",
    "ကယား",
    "နေပြည်တော်",
    "ပုသိမ်",
    "ဟင်္သာတ",
    "မြောင်းမြ",
    "မအူပင်",
    "လပွတ္တာ",
    "မုံရွာ",
    "ပခုက္ကူ",
    "မိတ္ထီလာ",
    "မြစ်ကြီးနား",
    "တောင်ကြီး",
    "မော်လမြိုင်",
    "Yangon",
    "Mandalay",
    "Bago",
    "Ayeyarwady",
    "Magway",
    "Sagaing"
]


# ============================================================
# POLITICAL EXCLUSION KEYWORDS
# ============================================================

POLITICAL_KEYWORDS = [
    "နိုင်ငံရေး",
    "နိုင်ငံရေးသတင်း",
    "ရွေးကောက်ပွဲ",
    "မဲပေး",
    "မဲဆန္ဒ",
    "ပါတီ",
    "နိုင်ငံရေးပါတီ",
    "လွှတ်တော်",
    "အစိုးရ",
    "သမ္မတ",
    "ဝန်ကြီးချုပ်",
    "ဝန်ကြီး",
    "နိုင်ငံရေးအခြေအနေ",
    "စစ်ရေး",
    "စစ်ပွဲ",
    "တိုက်ပွဲ",
    "လက်နက်ကိုင်",
    "တော်လှန်ရေး",
    "အာဏာသိမ်း",
    "အတိုက်အခံ",
    "နိုင်ငံရေးအကျဉ်းသား",
    "politics",
    "political",
    "election",
    "parliament",
    "president",
    "government",
    "minister",
    "military",
    "war",
    "conflict",
    "coup",
    "opposition"
]


# ============================================================
# OTHER UNWANTED CONTENT
# ============================================================

OTHER_EXCLUDED_KEYWORDS = [
    "အားကစား",
    "ဘောလုံး",
    "ဘတ်စကက်ဘော",
    "football",
    "sports",
    "ဖျော်ဖြေရေး",
    "အနုပညာ",
    "ရုပ်ရှင်",
    "သီချင်း",
    "အဆိုတော်",
    "entertainment",
    "celebrity",
    "မှုခင်း",
    "ရာဇဝတ်",
    "crime",
    "criminal"
]


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text):

    if not text:
        return ""

    text = str(text)
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def contains_keyword(text, keywords):

    normalized = normalize_text(text)

    for keyword in keywords:

        keyword = normalize_text(keyword)

        if keyword and keyword in normalized:
            return True

    return False


# ============================================================
# CATEGORY MATCHING
# ============================================================

def get_matched_categories(title, description=""):

    text = f"{title} {description}"
    matched = []

    for category, keywords in ALLOWED_CATEGORIES.items():

        if contains_keyword(text, keywords):
            matched.append(category)

    return matched


def is_political_content(title, description=""):

    text = f"{title} {description}"
    return contains_keyword(text, POLITICAL_KEYWORDS)


def is_other_unwanted_content(title, description=""):

    text = f"{title} {description}"
    return contains_keyword(text, OTHER_EXCLUDED_KEYWORDS)


def is_myanmar_relevant(title, description=""):

    text = f"{title} {description}"

    if contains_keyword(text, MYANMAR_KEYWORDS):
        return True

    if re.search(r"[\u1000-\u109F]", text):
        return True

    return False


# ============================================================
# VIDEO FILTER
# ============================================================

def filter_video(title, description=""):

    # 1. Political
    if is_political_content(title, description):
        return {
            "allowed": False,
            "categories": [],
            "reason": "political_content"
        }

    # 2. Other unwanted
    if is_other_unwanted_content(title, description):
        return {
            "allowed": False,
            "categories": [],
            "reason": "unwanted_content"
        }

    # 3. Allowed categories
    categories = get_matched_categories(title, description)

    if not categories:
        return {
            "allowed": False,
            "categories": [],
            "reason": "not_allowed_category"
        }

    # 4. Myanmar relevance
    if not is_myanmar_relevant(title, description):
        return {
            "allowed": False,
            "categories": categories,
            "reason": "not_myanmar_relevant"
        }

    return {
        "allowed": True,
        "categories": categories,
        "reason": "approved"
    }


# ============================================================
# API KEY CHECK
# ============================================================

def is_api_key_available():

    if not YOUTUBE_API_KEY:
        print("❌ YOUTUBE_API_KEY မတွေ့ပါ")
        return False

    return True


# ============================================================
# YOUTUBE API REQUEST
# ============================================================

def youtube_request(endpoint, params):

    if not is_api_key_available():
        return None

    url = f"{BASE_URL}/{endpoint}"
    request_params = dict(params)
    request_params["key"] = YOUTUBE_API_KEY

    try:

        response = requests.get(url, params=request_params, timeout=15)
        response.raise_for_status()
        data = response.json()

        if "error" in data:
            print("❌ YouTube API Error:", data["error"].get("message", "Unknown error"))
            return None

        return data

    except requests.exceptions.Timeout:
        print("❌ YouTube API timeout")

    except requests.exceptions.ConnectionError:
        print("❌ YouTube API connection error")

    except requests.exceptions.HTTPError as e:
        print(f"❌ YouTube HTTP Error: {e}")

    except requests.exceptions.RequestException as e:
        print(f"❌ YouTube Request Error: {e}")

    except ValueError:
        print("❌ Invalid JSON response")

    return None


# ============================================================
# GET CHANNEL ID FROM HANDLE
# ============================================================

def get_channel_id_from_handle(handle):

    if not handle:
        return None

    handle = handle.strip()

    if not handle.startswith("@"):
        handle = "@" + handle

    data = youtube_request(
        "channels",
        {
            "part": "id,snippet",
            "forHandle": handle
        }
    )

    if not data:
        return None

    items = data.get("items", [])

    if not items:
        print(f"⚠️ Channel မတွေ့ပါ: {handle}")
        return None

    channel_id = items[0].get("id")

    if channel_id:
        print(f"✅ {handle} → {channel_id}")

    return channel_id


# ============================================================
# GET UPLOADS PLAYLIST
# ============================================================

def get_uploads_playlist(channel_id):

    if not channel_id:
        return None

    data = youtube_request(
        "channels",
        {
            "part": "contentDetails",
            "id": channel_id
        }
    )

    if not data:
        return None

    items = data.get("items", [])

    if not items:
        return None

    try:
        return items[0]["contentDetails"]["relatedPlaylists"]["uploads"]

    except (KeyError, TypeError, IndexError):
        return None


# ============================================================
# GET VIDEOS FROM PLAYLIST
# ============================================================

def get_videos_from_playlist(playlist_id, max_results=30, channel_name=""):

    if not playlist_id:
        return []

    max_results = max(1, min(int(max_results), 50))

    data = youtube_request(
        "playlistItems",
        {
            "part": "snippet,contentDetails",
            "playlistId": playlist_id,
            "maxResults": max_results
        }
    )

    if not data:
        return []

    videos = []

    for item in data.get("items", []):

        snippet = item.get("snippet", {})
        resource = snippet.get("resourceId", {})
        video_id = resource.get("videoId")

        if not video_id:
            continue

        title = snippet.get("title", "")
        description = snippet.get("description", "")

        result = filter_video(title, description)

        if not result["allowed"]:
            print(f"🚫 Filtered: {title}")
            print(f"   Reason: {result['reason']}")
            continue

        thumbnails = snippet.get("thumbnails", {})
        thumbnail = ""

        for quality in ["high", "medium", "default"]:
            if quality in thumbnails:
                thumbnail = thumbnails[quality].get("url", "")
                if thumbnail:
                    break

        published_at = snippet.get("publishedAt", "")

        videos.append({
            "title": title,
            "description": description,
            "video_id": video_id,
            "thumbnail": thumbnail,
            "published_at": published_at,
            "channel_name": snippet.get("channelTitle", channel_name),
            "channel_id": snippet.get("channelId", ""),
            "video_url": "https://www.youtube.com/watch?v=" + video_id,
            "embed_url": "https://www.youtube.com/embed/" + video_id,
            "categories": result["categories"],
            "filter_status": "approved"
        })

    return videos


# ============================================================
# GET ONE CHANNEL VIDEOS
# ============================================================

def get_channel_videos(channel):

    name = channel.get("name", "Unknown")
    channel_type = channel.get("type", "handle")
    identifier = channel.get("identifier", "")
    max_results = channel.get("max_results", CHANNEL_FETCH_LIMIT)
    priority = channel.get("priority", 99)

    if channel_type == "handle":
        channel_id = get_channel_id_from_handle(identifier)
    else:
        channel_id = identifier

    if not channel_id:
        print(f"⚠️ {name}: Channel ID မရပါ")
        return []

    playlist_id = get_uploads_playlist(channel_id)

    if not playlist_id:
        print(f"⚠️ {name}: Uploads playlist မရပါ")
        return []

    videos = get_videos_from_playlist(playlist_id, max_results, name)

    for video in videos:
        video["source_name"] = name
        video["source_priority"] = priority
        video["source_channel_id"] = channel_id

    print(f"✅ {name}: {len(videos)} approved videos")

    return videos


# ============================================================
# REMOVE DUPLICATES
# ============================================================

def remove_duplicate_videos(videos):

    unique = []
    seen = set()

    for video in videos:

        video_id = video.get("video_id")

        if not video_id:
            continue

        if video_id in seen:
            continue

        seen.add(video_id)
        unique.append(video)

    return unique


# ============================================================
# SORT BY PUBLISHED TIME
# ============================================================

def sort_videos_by_date(videos):

    return sorted(
        videos,
        key=lambda video: (video.get("published_at", "") or ""),
        reverse=True
    )


# ============================================================
# FORMAT DATE
# ============================================================

def format_published_date(date_string):

    if not date_string:
        return ""

    try:
        dt = datetime.fromisoformat(date_string.replace("Z", "+00:00"))
        return dt.strftime("%d-%m-%Y %H:%M")

    except (ValueError, TypeError):
        return date_string


# ============================================================
# MAIN FUNCTION
# ============================================================

def fetch_agriculture_weather_videos(limit=DEFAULT_LIMIT):
    """
    DMH Channel မှ ဗီဒီယိုများကို ရယူပြီး -
    1. Political content ဖယ်
    2. Other unwanted content ဖယ်
    3. Weather / River-Water / Agriculture ပဲထား
    4. Myanmar-related ဖြစ်ရမည်
    5. Duplicate ဖယ်
    6. Published time အလိုက် အသစ် → အဟောင်း စီ
    7. Top N ပြန်ပေး
    """

    if not is_api_key_available():
        return []

    all_videos = []

    for channel in CHANNELS:

        try:
            videos = get_channel_videos(channel)
            all_videos.extend(videos)

        except Exception as e:
            print(f"❌ {channel.get('name')}: {e}")

    all_videos = remove_duplicate_videos(all_videos)
    all_videos = sort_videos_by_date(all_videos)

    for video in all_videos:
        video["published_date"] = format_published_date(
            video.get("published_at", "")
        )

    return all_videos[:limit]


# ============================================================
# DEFAULT VIDEOS
# ============================================================

def get_latest_videos():

    return fetch_agriculture_weather_videos(limit=20)


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("🌦️ DMH Weather & Hydrology YouTube Service")
    print("=" * 70)

    if not is_api_key_available():

        print("\n❌ YOUTUBE_API_KEY မရှိပါ")
        print("👉 .env ဖိုင်ကို စစ်ပါ")

    else:

        print("\n🔑 YouTube API Key: OK")
        print("\n📺 Fetching videos from DMH channel...")

        videos = get_latest_videos()

        print("\n" + "=" * 70)
        print(f"📊 Total approved videos: {len(videos)}")
        print("=" * 70)

        for index, video in enumerate(videos, start=1):

            print(f"\n{index}. {video.get('title', '')}")
            print(f"   Channel: {video.get('channel_name', '')}")
            print(f"   Category: {', '.join(video.get('categories', []))}")
            print(f"   Date: {video.get('published_date', '')}")
            print(f"   Video ID: {video.get('video_id', '')}")
            print(f"   URL: {video.get('video_url', '')}")