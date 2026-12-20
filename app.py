# -*- coding: utf-8 -*-
"""
=========================================================
Myanmar Rice Pest & Disease Prediction System
=========================================================
Flask + ML + CSV Dataset + AI Chatbot + SQLite Auth
=========================================================
"""
import os
import re
import json
import uuid
import time
import logging
from datetime import datetime

import pandas as pd
import numpy as np
import joblib
import pytz
import requests
from youtube_service import fetch_agriculture_weather_videos
from flask import (
    Flask, render_template, request, session, redirect,
    jsonify, make_response, url_for, flash
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

try:
    from fuzzywuzzy import fuzz
except ImportError:
    fuzz = None

# ==================== News Feature Import ===================  # (တစ်ကြိမ်သာ import)

# ==================== Database Models Import ====================
from models import (
    init_database, User, get_user, verify_user,
    create_user, get_user_by_id,
    get_user_by_email,           # ← ✅ ထည့်သွင်းထားသည်
    get_all_farming_events, create_farming_event,
    update_farming_event, delete_farming_event,
    get_farming_events_by_timeline,
    get_forum_posts, create_forum_post, get_forum_post,
    delete_forum_post, get_forum_comments, create_forum_comment,
    delete_forum_comment, toggle_reaction, get_reactions,
    ForumPost,
    save_disease_history,
    save_chat_message,
    get_saved_articles,
    get_disease_history,
    change_user_password,
    # ===== PRIVATE CHAT IMPORTS =====
    get_private_rooms,
    get_room_participants,
    get_room_messages,
    send_private_message,
    get_or_create_private_room,
    get_private_unread_count,
    delete_private_message,
    mark_room_messages_as_read,
    get_room_unread_count,
    save_farm_measurement,
    get_farm_measurements,
    get_farm_measurement_total,
    delete_farm_measurement,
    delete_all_farm_measurements
)

load_dotenv()

# ==================== Myanmar Timezone ====================
MYANMAR_TZ = pytz.timezone('Asia/Yangon')

def get_current_time():
    return datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')

# ==================== Logging ====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== Flask App ====================
app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "rice-project-secret-key")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

# Initialize Database
init_database()

# ==================== Dataset Candidates ====================
DATASET_CANDIDATES = [
    os.path.join(BASE_DIR, "dataset", "myanmar_rice_pest_disease_dataset.csv"),
    os.path.join(BASE_DIR, "rice_disease_clean_data.csv"),
    os.path.join(BASE_DIR, "dataset", "rice_disease_clean_data.csv"),
    os.path.join(MODEL_DIR, "rice_disease_clean_data.csv"),
]

FEATURE_COLUMNS = [
    "leaf_color", "spot_shape", "spot_color", "leaf_drying",
    "stem_condition", "panicle_condition", "growth_stage",
    "weather_condition", "symptom_description"
]

AI_SYSTEM_PROMPT = """
You are a Myanmar rice agriculture assistant.
Answer ONLY about rice diseases, pests, symptoms, causes, treatments, prevention, cultivation.
If the question is outside these topics, say:
"ကျွန်တော်က စပါးရောဂါနှင့် ဖျက်ပိုးဆိုင်ရာ အကြောင်းအရာများကိုသာ ဖြေဆိုပေးနိုင်ပါသည်။"
Never fabricate pesticide/fungicide/fertilizer rates.
Answer in simple Burmese.
"""

# ==================== Upload Configuration ====================
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp'}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024


# Add these imports at the top of app.py where other imports are

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ==================== AI Clients ====================
openrouter_client = None
claude_client = None
gemini_client = None
openrouter_connected = False
claude_connected = False
gemini_connected = False

try:
    import openai
    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
    if OPENROUTER_API_KEY:
        openrouter_client = openai.OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1"
        )
        openrouter_connected = True
except Exception as e:
    logger.warning(f"OpenRouter unavailable: {e}")

try:
    import anthropic
    CLAUDE_API_KEY = os.getenv("CLAUDE_API_KEY", "")
    if CLAUDE_API_KEY:
        claude_client = anthropic.Anthropic(api_key=CLAUDE_API_KEY)
        claude_connected = True
except Exception as e:
    logger.warning(f"Claude unavailable: {e}")

try:
    from google import genai
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    if GEMINI_API_KEY:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        gemini_connected = True
except Exception as e:
    logger.warning(f"Gemini unavailable: {e}")

# ==================== Dataset Loader ====================
def find_dataset():
    for path in DATASET_CANDIDATES:
        if os.path.exists(path):
            return path
    return None

DATASET_PATH = find_dataset()
rice_dataset = None

if DATASET_PATH:
    try:
        rice_dataset = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")
        rice_dataset.columns = [str(c).strip() for c in rice_dataset.columns]
        logger.info(f"Dataset loaded: {len(rice_dataset)} rows")
    except Exception as e:
        logger.error(f"Dataset loading error: {e}")
else:
    logger.warning("Dataset not found.")

# ==================== Model Loading ====================
model = None
encoders = None
disease_encoder = None
disease_info = None

def load_model_components():
    global model, encoders, disease_encoder, disease_info

    model_path = os.path.join(MODEL_DIR, "rice_disease_model.pkl")
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            print(f"✅ Model: {model_path}")
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
    else:
        print(f"❌ Model not found: {model_path}")

    encoders_path = os.path.join(MODEL_DIR, "encoders.pkl")
    if os.path.exists(encoders_path):
        try:
            encoders = joblib.load(encoders_path)
            print(f"✅ Encoders: {encoders_path}")
            print(f"   Features: {list(encoders.keys())}")
        except Exception as e:
            print(f"❌ Failed to load encoders: {e}")
    else:
        print(f"❌ Encoders not found: {encoders_path}")

    disease_encoder_path = os.path.join(MODEL_DIR, "disease_encoder.pkl")
    if os.path.exists(disease_encoder_path):
        try:
            disease_encoder = joblib.load(disease_encoder_path)
            print(f"✅ Disease encoder: {disease_encoder_path}")
            print(f"   Classes: {len(disease_encoder.classes_)}")
        except Exception as e:
            print(f"❌ Failed to load disease encoder: {e}")
    else:
        print(f"❌ Disease encoder not found: {disease_encoder_path}")

    info_path = os.path.join(MODEL_DIR, "disease_info.csv")
    if os.path.exists(info_path):
        try:
            disease_info = pd.read_csv(info_path, encoding="utf-8-sig")
            print(f"✅ Disease info: {info_path} ({len(disease_info)} rows)")
        except Exception as e:
            print(f"❌ Failed to load disease info: {e}")
    else:
        print(f"❌ Disease info not found: {info_path}")

    print("\n📊 Model Load Summary:")
    print(f"   Model: {'✅' if model is not None else '❌'}")
    print(f"   Encoders: {'✅' if encoders is not None else '❌'}")
    print(f"   Disease Encoder: {'✅' if disease_encoder is not None else '❌'}")
    print(f"   Disease Info: {'✅' if disease_info is not None else '❌'}")

load_model_components()

# ==================== Normalization ====================
def normalize_text(text):
    if text is None:
        return ""
    text = str(text)
    mm_digits = {"၀":"0","၁":"1","၂":"2","၃":"3","၄":"4",
                 "၅":"5","၆":"6","၇":"7","၈":"8","၉":"9"}
    for mm, en in mm_digits.items():
        text = text.replace(mm, en)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def similarity(a, b):
    a = normalize_text(a)
    b = normalize_text(b)
    if not a or not b:
        return 0
    if a in b:
        return 100
    if b in a:
        return 95
    if fuzz:
        try:
            return max(fuzz.partial_ratio(a, b), fuzz.token_set_ratio(a, b))
        except Exception:
            pass
    return 0

# ==================== Domain Keywords ====================
RICE_DOMAIN_KEYWORDS = [
    "စပါး", "ရောဂါ", "ဖျက်ပိုး", "ပိုး", "မှို", "ဘက်တီးရီးယား",
    "နီမတုတ်", "အရွက်", "ပင်စည်", "အနှံ", "စိုက်ပျိုး", "မြေဩဇာ",
    "ရေသွင်း", "မျိုးစေ့", "ပျိုး", "ရိတ်သိမ်း", "ကာကွယ်", "ကုသ",
    "ဆေး", "ဖျန်း", "လက္ခဏာ", "အကြောင်း", "ဘာကြောင့်", "ဖြစ်ရ"
]

# ==================== CHECK USERNAME/EMAIL ROUTES ====================
@app.route('/check-username')
def check_username():
    username = request.args.get('username', '').strip()
    if username:
        from models import get_user
        user = get_user(username)
        return jsonify({'exists': user is not None})
    return jsonify({'exists': False})

@app.route('/check-email')
def check_email():
    email = request.args.get('email', '').strip()
    if email:
        from models import get_user_by_email
        user = get_user_by_email(email)
        return jsonify({'exists': user is not None})
    return jsonify({'exists': False})

# ==================== NEWS ROUTES ====================

def is_rice_related(message):
    msg = normalize_text(message)
    for kw in RICE_DOMAIN_KEYWORDS:
        if kw in msg:
            return True
    if len(msg.split()) <= 3:
        return True
    return False

# ==================== NEWS ROUTES ====================

@app.route("/videos")
def videos():
    """
    Channel 3 ခုလုံးမှ
    Agriculture / Weather / River Water /
    Rice-Paddy Price သတင်းများကို
    စုစည်းပြီး အသစ်ဆုံးအချိန်အလိုက်
    20 ပုဒ် ပြသမည်။
    """
    video_list = fetch_agriculture_weather_videos(limit=20)

    return render_template(
        "videos.html",
        videos=video_list
    )


@app.route("/api/videos")
def api_videos():
    """
    Frontend / AJAX အတွက်
    နောက်ဆုံးသတင်း 20 ပုဒ် ပြန်ပေးမည်။
    """
    video_list = fetch_agriculture_weather_videos(limit=20)

    return jsonify({
        "success": True,
        "count": len(video_list),
        "videos": video_list
    })

# ==================== Chatbot Knowledge Base ====================
chatbot_kb = {
    "ရောဂါ": {
        "စပါးဂုတ်ကျိုးရောဂါ": {
            "keywords": ["ဂုတ်ကျိုး", "ဂုတ်ကျိုးရောဂါ", "ဂုတ်", "အဆစ်ကျိုး", "neck blast", "လွန်းပုံအကွက်", "လွန်းပုံ", "အနှံကျိုး"],
            "cause": "မှိုရောဂါ (Fusarium moniliforme) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အရွက်ပေါ် လွန်းပုံအကွက်များ တွေ့ရသည်\n• စပါးနှံအဆစ်တွင် အညိုရောင်အကွက်ဖြစ်ပြီး ကျိုးကျတတ်သည်\n• အဆန်မတည်ပဲ ဖြူဖွေးထောင်မတ်နေသည်",
            "treatment": "• ရောဂါရပင်ကြွင်းများ မီးရှို့ဖျက်ဆီးပါ\n• ပိုတက်ရှ်မြေသြဇာ ထည့်ပါ\n• ရောဂါကင်းမျိုးစေ့ သုံးပါ",
            "pesticides": "• Isoprothiolane\n• Tricyclazole\n• Thiophanate methyl"
        },
        "စပါးရွက်ဖုံးပုပ်ရောဂါ": {
            "keywords": ["ရွက်ဖုံးပုပ်", "ရွက်ဖုံးပုပ်ရောဂါ", "ရွက်ဖုံး", "sheath rot", "အလံရွက်", "အလံရွက်ပုပ်", "ရွက်ဖုံးမှို"],
            "cause": "မှိုရောဂါ (Sarocladium oryzae) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အလံရွက်ဖုံးပေါ် မီးခိုးရောင်အနာကွက် တွေ့ရသည်\n• ရွက်ဖုံးအတွင်း ဖြူဖွေးသောမှို တွေ့ရသည်\n• ရောဂါပြင်းလျှင် အနှံမထွက်နိုင်ပဲ တစ်လစ်ဖြစ်နေသည်",
            "treatment": "• ရောဂါကင်းမျိုးစေ့ သုံးပါ\n• နိုက်ထရိုဂျင် လွန်ကဲစွာ မသုံးပါနှင့်\n• ပိုတက်ရှ်မြေသြဇာ ထည့်ပါ",
            "pesticides": "• Propiconazole\n• Chlorothalonil\n• Benomyl"
        },
        "စပါးရွက်ဖုံးခြောက်ရောဂါ": {
            "keywords": ["ရွက်ဖုံးခြောက်", "ရွက်ဖုံးခြောက်ရောဂါ", "sheath blight", "မှိုအလုံး", "စိမ်းညို", "ရွက်ဖုံးညို", "ရွက်ဖုံးအနာ"],
            "cause": "မှိုရောဂါ (Sclerotium oryzae) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• ရွက်ဖုံးပေါ် စိမ်းညိုရောင်အကွက် ဖြစ်ပေါ်သည်\n• ညိုနက်ရောင်အနားသတ် မီးခိုးရောင်အနာကွက် ဖြစ်သည်\n• ပင်ခြေတွင် မှိုအလုံးငယ်များ တွေ့ရသည်",
            "treatment": "• ရောဂါကျပင်ကြွင်းများ မီးရှို့ပါ\n• သီးလှည့်စိုက်ပါ\n• အပင်စိပ်စိပ် မစိုက်ပါနှင့်",
            "pesticides": "• Azoxystrobin\n• Hexaconazole\n• Validamycin\n• Trichoderma"
        },
        "စပါးရွက်ညိုပြောက်ရောဂါ": {
            "keywords": ["ရွက်ညိုပြောက်", "ရွက်ညိုပြောက်ရောဂါ", "အညိုပြောက်", "brown spot", "နှမ်းစေ့အကွက်", "နှမ်းစေ့", "အရွက်ပြောက်"],
            "cause": "မှိုရောဂါ (Bipolaris oryzae) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အရွက်ပေါ် ဘဲဥပုံအညိုရောင်ပြောက်များ တွေ့ရသည်\n• အညိုအနားရစ် မီးခိုးဗဟိုအကွက်များ တွေ့ရသည်\n• အနှံအဆစ်ကြားတွင် အညိုရောင်အကွက်များ တွေ့ရသည်",
            "treatment": "• ခံနိုင်ရည်ရှိသောမျိုး စိုက်ပါ\n• မြေသြဇာမျှတစွာ သုံးပါ\n• ရေသွင်းရေထုတ် မှန်မှန်ပြုလုပ်ပါ",
            "pesticides": "• Propiconazole\n• Thiophanate methyl\n• Carbendazim\n• Chlorothalonil"
        },
        "စပါးမှိုသီးရောဂါ": {
            "keywords": ["မှိုသီး", "မှိုသီးရောဂါ", "false smut", "စိမ်းဝါမှို", "မှိုအစုအခဲ", "စပါးမှို", "အနှံမှို"],
            "cause": "မှိုရောဂါ (Ustilaginoidea virens) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• စပါးစေ့များ ပုံမှန်ထက် ၂ဆခန့် ကြီးမားသည်\n• စပါးနှံတွင် အစိမ်းရောင်မှိုအစုအခဲများ ဖုံးအုပ်နေသည်\n• စိမ်းဝါရောင်မှိုသီးများ တွေ့ရသည်",
            "treatment": "• ရောဂါကျမျိုးစေ့ မသုံးပါနှင့်\n• မျိုးစေ့ကို မှိုသတ်ဆေးလူးနယ်ပါ",
            "pesticides": "• Propiconazole\n• Azoxystrobin\n• Benomyl\n• Carbendazim"
        },
        "ဘက်တီးရီးယားရွက်စင်းရောဂါ": {
            "keywords": ["ရွက်စင်း", "ရွက်စင်းရောဂါ", "bacterial leaf streak", "ဘက်တီးရီးယား", "လိမ္မော်ရောင်", "ရေစိုနာ", "အစင်းရောဂါ"],
            "cause": "ဘက်တီးရီးယား (Xanthomonas oryzae pv. oryzicola) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• ရွက်ကြောနှင့်အပြိုင် ရေစိုနာအစင်းများ တွေ့ရသည်\n• အနာကွက်များ အလင်းပေါက်နေသည်\n• ရောဂါပြင်းလျှင် တစ်ခင်းလုံး လိမ္မော်ရောင်သန်းနေသည်",
            "treatment": "• ခံနိုင်ရည်ရှိသောမျိုး စိုက်ပါ\n• ပုလဲဓာတ်မြေသြဇာ လွန်ကဲစွာ မသုံးပါနှင့်",
            "pesticides": "• Kasugamycin\n• Bismerthiazol\n• Copper oxychloride\n• Copper hydroxide"
        },
        "စပါးပင်နီမတုတ်ရောဂါ": {
            "keywords": ["နီမတုတ်", "နီမတုတ်ရောဂါ", "ယူဖရာ", "အဖြူစက်", "nematode", "ရွက်ဖျားဖြူ", "တွန့်လိမ်", "ပင်နီမတုတ်"],
            "cause": "နီမတုတ် (Aphelenchoides besseyi) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• ရွက်နုအခြေတွင် အဖြူစက်များ တွေ့ရသည်\n• ရွက်ပြားတစ်ခုလုံး ဖြူသွားသည်\n• ရွက်သစ်များ တွန့်လိမ်နေသည်",
            "treatment": "• ရိုးပြတ်များ မီးရှို့ပါ\n• မျိုးစေ့ကို ဆားရေဖြင့် ရွေးချယ်ပါ",
            "pesticides": "• Diazinon Granule\n• Carbofuran"
        },
        "စပါးမြစ်ပုပ်နီမတုတ်ရောဂါ": {
            "keywords": ["မြစ်ပုပ်", "မြစ်ပုပ်ရောဂါ", "သံချေးရောင်", "root knot", "အမြစ်ပုပ်", "ပင်ပွားနည်း", "အမြစ်နီမတုတ်"],
            "cause": "နီမတုတ် (Meloidogyne spp.) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အကွက်လိုက် အပင်များ ပုနေသည်\n• အရွက်ဝါပြီး အမြစ်သံချေးရောင် ပြောင်းနေသည်\n• ပင်ပွားနည်းပြီး ပန်းပွင့်ချိန် နောက်ကျသည်",
            "treatment": "• သီးလှည့်စိုက်ပါ\n• သဘာဝမြေသြဇာ ထည့်ပါ",
            "pesticides": "• Diazinon Granule\n• Carbofuran"
        },
        "အဝါရောင်ဆစ်ပိုး": {
            "keywords": ["ဆစ်ပိုး", "အဝါရောင်ဆစ်ပိုး", "stem borer", "အူပုတ်", "dead heart", "အနှံဖြူ", "white head", "ခေါင်ညွှန့်", "လောက်ကောင်", "ပင်စည်ထိုး"],
            "cause": "အဝါရောင်ဆစ်ပိုး (Yellow Stem Borer) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• ပင်ပွားစည်းချိန် အူပုတ် (Dead heart) တွေ့ရသည်\n• ခေါင်ညွှန့်များ ဝါခြောက်သည်\n• အနှံထွက်ချိန် အနှံဖြူ (White head) တွေ့ရသည်",
            "treatment": "• မီးထောင်ချောက် ထွန်းပါ\n• ရိတ်သိမ်းပြီး ရိုးပြတ်မီးရှို့ပါ",
            "pesticides": "• Cartap hydrochloride\n• Acephate"
        },
        "ရွက်လိပ်ရွက်ခေါက်ပိုး": {
            "keywords": ["ရွက်လိပ်", "ရွက်ခေါက်", "ရွက်လိပ်ပိုး", "leaf folder", "ပြွန်ပုံ", "လိပ်ခေါက်", "အရွက်လိပ်"],
            "cause": "ရွက်လိပ်ရွက်ခေါက်ပိုး (Rice Leaf Folder) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• စပါးများ ကွက်၍ဖြူနေသည်\n• ပြွန်ပုံရွက်လိပ်အတွင်း လောက်ကောင်များ တွေ့ရသည်",
            "treatment": "• ပေါင်းမြက်များ ရှင်းလင်းပါ\n• မိတ်ဆွေပိုးများ ထိန်းသိမ်းပါ",
            "pesticides": "• Chlorpyrifos\n• Cartap hydrochloride\n• Lambda-Cyhalothrin\n• Acephate"
        },
        "စပါးနှံစုပ်ပိုး": {
            "keywords": ["နှံစုပ်", "နှံစုပ်ပိုး", "rice bug", "စုပ်စား", "နို့ရည်စုပ်", "အညိုစွန်း", "နှံပိုး", "စေ့စုပ်"],
            "cause": "စပါးနှံစုပ်ပိုး (Rice Bug) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• စပါးစေ့အချို့ ဖျင်းပြီး အညိုရောင်စွန်းထင်းသည်\n• နံနက်စောစော/ညနေ နို့ရည်ကို စုပ်စားသည်",
            "treatment": "• ပေါင်းမြက်များ ရှင်းလင်းပါ\n• ညနေနေအေးချိန်တွင် ဆေးဖျန်းပါ",
            "pesticides": "• Cartap hydrochloride\n• Dimethoate"
        },
        "စပါးဖြုတ်ပိုး": {
            "keywords": ["ဖြုတ်", "ဖြုတ်ပိုး", "planthopper", "hopper burn", "ဖြုတ်ညို", "ဖြုတ်စိမ်း", "မီးလောင်", "ဖြုတ်ကျောဖြူ", "အရေခွံ"],
            "cause": "စပါးဖြုတ်ပိုး (Rice Planthopper) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အရွက်ဝါခြောက်သည်\n• မီးလောင်သလို Hopper burn ဖြစ်သည်\n• ရေပြင်တွင် ဖြုတ်အရေခွံများ တွေ့ရသည်",
            "treatment": "• ရေထုတ်ပြီး အပင်ခြေရောက်အောင် ဖျန်းပါ\n• ပိုတက်မြေသြဇာ ထည့်ပါ",
            "pesticides": "• Dimethoate\n• Cartap hydrochloride\n• Acephate\n• Acetamiprid"
        },
        "စပါးကြက်သွန်မြိတ်ပိုး": {
            "keywords": ["ကြက်သွန်မြိတ်", "ကြက်သွန်မြိတ်ပိုး", "gall midge", "ဖုလုံး", "ရောင်ရမ်း", "ပြွန်ပုံ", "ပင်ပွားရောင်"],
            "cause": "စပါးကြက်သွန်မြိတ်ပိုး (Rice Gall Midge) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• စိမ်းဝါဖျော့ ပြွန်ပုံပုလုံးရည် တွေ့ရသည်\n• ပင်ပွားသစ်အခြေ ရောင်ရမ်းကာ ဖုလုံးဖြစ်လာသည်",
            "treatment": "• တစ်ကွင်းတစ်စပ်တည်း အပြီးစိုက်ပါ\n• ပေါင်းမြက်ရှင်းလင်းပါ",
            "pesticides": "• Acephate\n• Cartap hydrochloride\n• Dimethoate"
        },
        "ငမြောင်တောင်": {
            "keywords": ["ငမြောင်", "ငမြောင်တောင်", "armyworm", "ကျွဲနွားစား", "လောက်ကောင်", "ပြတ်ပဲ့", "အရွက်စား"],
            "cause": "ငမြောင်တောင် (Rice Armyworm) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အရွက်ပြတ်/ပဲ့/ပေါက် တွေ့ရသည်\n• ကျွဲနွားစားသလို အကွက်လိုက်တွေ့ရသည်",
            "treatment": "• ပေါင်းမြက်ရှင်းလင်းပါ\n• ထယ်ထိုးထွန်မွှေပါ",
            "pesticides": "• Chlorpyrifos\n• Trichogramma"
        },
        "စပါးပိုးလောင်မီး": {
            "keywords": ["ပိုးလောင်မီး", "whorl maggot", "လှိုဏ်ခေါင်း", "မီးလောင်", "အစင်းရှည်", "အရွက်လှိုဏ်"],
            "cause": "စပါးပိုးလောင်မီး (Rice Whorl Maggot) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အရွက်တွင် လှိုဏ်ခေါင်းများ တွေ့ရသည်\n• တစ်ခင်းလုံး မီးလောင်သလို ဝါခြောက်သည်",
            "treatment": "• ရေထုတ်ပြီး အရွက်ထိပ်ဖျားများ ဖြတ်ပေးပါ",
            "pesticides": "• Acephate\n• Cartap hydrochloride"
        },
        "သရစ်ပိုး": {
            "keywords": ["သရစ်", "သရစ်ပိုး", "thrips", "ရွက်လိပ်", "အမဲရောင်", "အဖြူပြောက်", "ရွက်ထိပ်ခြောက်"],
            "cause": "သရစ်ပိုး (Rice Thrips) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အရွက်ထိပ်ဝါခြောက်၍ လိပ်ဝင်သွားသည်\n• အရွက်ပေါ် အဖြူပြောက်များ တွေ့ရသည်",
            "treatment": "• အပူချိန်များလျှင် စောစောကာကွယ်ပါ",
            "pesticides": "• Acephate\n• Dimethoate"
        },
        "ဂျပိုးနက်": {
            "keywords": ["ဂျပိုး", "ဂျပိုးနက်", "black bug", "bugburn", "ပင်ရည်စုပ်", "ဂျပိုးလောင်", "တစ်ကွင်းဝါ"],
            "cause": "ဂျပိုးနက် (Black Bug) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အပင်ခြောက်သွေ့လာသည်\n• တစ်ကွင်းလုံးဝါနေသည့် Bugburn တွေ့ရသည်",
            "treatment": "• ရေအမြင့်မြှင့်၍ ၂-၃ရက် သွင်းထားပါ\n• ထယ်နက်နက်ထွန်ပါ",
            "pesticides": "• Acephate\n• Imidacloprid\n• Dimethoate"
        },
        "ရွက်လိမ်အိမ်ပိုး": {
            "keywords": ["ရွက်လိမ်အိမ်", "အိမ်ပိုး", "caseworm", "အလိပ်", "ချည်မျှင်", "အရွက်အိမ်", "ရွက်လိမ်ပိုး"],
            "cause": "ရွက်လိမ်အိမ်ပိုး (Rice Caseworm) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အရွက်ကို အလျားလိုက်လိပ်ပြီး အိမ်လုပ်ထားသည်\n• အလိပ်အတွင်း လောက်ကောင်တွေ့ရသည်",
            "treatment": "• ရေ ၂-၃ရက် ထုတ်ပစ်ပါ\n• ပေါင်းမြက်ရှင်းလင်းပါ",
            "pesticides": "• Cartap hydrochloride\n• Chlorpyrifos"
        },
        "နှံဖြတ်ပိုး": {
            "keywords": ["နှံဖြတ်", "အနှံဖြတ်", "ear cutting", "ကိုက်ဖြတ်", "စုတ်ပြတ်", "နှံကိုက်", "အနှံစား"],
            "cause": "နှံဖြတ်ပိုး (Rice Ear-cutting Caterpillar) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အနှံများ ကိုက်ဖြတ်ခံရသည်\n• စပါးစေ့များ အပင်ရင်းတွင် ကျရောက်နေသည်",
            "treatment": "• ရေသွင်းပါ\n• ရိုးပြတ်မီးရှို့ပါ",
            "pesticides": "• Chlorpyrifos\n• Lambda-Cyhalothrin"
        },
        "စပါးရွက်ဖျားဖြူနီမတုတ်ရောဂါ": {
            "keywords": ["ရွက်ဖျားဖြူ", "မျိုးစေ့ဆောင်", "အဆံအရောင်ပြောင်း", "ရွက်ဖျားဖြူနီမတုတ်"],
            "cause": "နီမတုတ် (Aphelenchoides besseyi) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• ရွက်ဖျား ၃-၅ လက်မ ဖြူနေသည်\n• အနှံသေးပြီး အစေ့မတည်",
            "treatment": "• မျိုးစေ့ကို ဆားရေစိမ်ပါ\n• ရောဂါရမျိုးစေ့ မသုံးပါနှင့်",
            "pesticides": "• Diazinon Granule\n• Carbofuran"
        },
        "စပါးမြစ်ဖုနီမတုတ်ရောဂါ": {
            "keywords": ["မြစ်ဖု", "အမြစ်ဖု", "root gall", "ပင်ပု", "မြစ်ဖုနီမတုတ်", "အမြစ်ရောင်"],
            "cause": "နီမတုတ် (Meloidogyne spp.) ကြောင့် ဖြစ်ပွားသည်။",
            "symptoms": "• အမြစ်တွင် ဖုများတွေ့ရသည်\n• အပင်ပုပြီး အရွက်ဝါသည်",
            "treatment": "• သီးလှည့်စိုက်ပါ\n• မြေလှပ်ထားပါ",
            "pesticides": "• Diazinon Granule\n• Carbofuran"
        }
    },
    "အထွေထွေ": {
        "စိုက်ပျိုးနည်း": "စပါးကို မိုးရာသီနှင့် နွေရာသီတွင် စိုက်ပျိုးနိုင်ပါတယ်။ မျိုးစေ့နှုန်း တစ်ဧကလျှင် ၂-၃ တင်း၊ ရေ ၄၀-၅၀ လက်မလိုအပ်ပါတယ်။",
        "မြေဩဇာ": "တစ်ဧကလျှင် ယူရီးယား ၅၀-၆၀ ပေါင်၊ တီစူပါ ၃၀-၄၀ ပေါင်၊ ပိုတက်ရှ် ၂၀-၃၀ ပေါင်ထည့်သင့်ပါတယ်။",
        "ရေသွင်း": "စပါးပင်သက်တမ်းတစ်လျှောက် ရေ ၄၀-၅၀ လက်မလိုအပ်ပြီး ရေသွင်းရေထုတ် စနစ်တကျပြုလုပ်ပါ။",
        "ဆေး": "ရောဂါ/ပိုးအလိုက် သင့်လျော်သောဆေးကို ဆေးဘူးပါအညွှန်းအတိုင်း အတိအကျသုံးပါ။"
    }
}

# ==================== INTENT DETECTION ====================
def detect_intent(message):
    msg = normalize_text(message)
    if any(x in msg for x in ["မင်္ဂလာ", "ဟဲလို", "hello", "hi", "hey"]):
        return "greeting"
    if any(x in msg for x in ["လက္ခဏာ", "symptom", "ဘယ်လိုသိ", "ဘယ်လိုတွေ့"]):
        return "symptoms"
    if any(x in msg for x in ["ကုသ", "ဆေး", "ဖျန်း", "နှိမ်နင်း", "treatment", "medicine", "pesticide", "fungicide"]):
        return "treatment"
    if any(x in msg for x in ["ကာကွယ်", "ကြိုတင်", "prevention", "မဖြစ်အောင်"]):
        return "prevention"
    if any(x in msg for x in ["အကြောင်း", "ဘာကြောင့်", "cause", "ဖြစ်ရ"]):
        return "cause"
    if any(x in msg for x in ["ဘာရောဂါ", "ဘာဖြစ်", "ခန့်မှန်း", "predict"]):
        return "identify"
    if any(x in msg for x in ["စိုက်ပျိုး", "မြေဩဇာ", "ရေသွင်း", "မြေပြင်", "မျိုးစေ့", "ပျိုး", "ရိတ်သိမ်း"]):
        return "cultivation"
    return "general"

# ==================== ENTITY EXTRACTION ====================
def find_entity(message):
    msg = normalize_text(message)
    best_name = None
    best_score = 0
    for disease, info in chatbot_kb.get("ရောဂါ", {}).items():
        for kw in info.get("keywords", []):
            kw_norm = normalize_text(kw)
            if kw_norm in msg:
                score = 100 + len(kw_norm)
            else:
                score = similarity(kw_norm, msg)
            if score > best_score:
                best_score = score
                best_name = disease
    if best_score >= 45:
        return best_name, best_score
    return None, 0

# ==================== FORMAT ANSWER ====================
def format_answer(info):
    return (
        f"🌾 **ရောဂါ/ပိုး အမည်:**\n{info.get('name', '')}\n\n"
        f"🔍 **လက္ခဏာ:**\n{info.get('symptoms', '')}\n\n"
        f"🔬 **ဖြစ်ပွားရသည့် အကြောင်းအရင်း:**\n{info.get('cause', '')}\n\n"
        f"💊 **ကုသနည်း:**\n{info.get('treatment', '')}\n\n"
        f"🧪 **အသုံးပြုသင့်သော ဆေးများ:**\n{info.get('pesticides', '')}"
    )

# ==================== AI CALL ====================
def call_ai(user_message, context=None):
    prompt = f"{AI_SYSTEM_PROMPT}\n\nUSER QUESTION:\n{user_message}"
    if context:
        context_text = ""
        for i, item in enumerate(context, start=1):
            context_text += (
                f"Dataset Result {i}:\n"
                f"Disease/Pest: {item.get('name', '')}\n"
                f"Symptoms: {item.get('symptoms', '')}\n"
                f"Cause: {item.get('cause', '')}\n"
                f"Management: {item.get('treatment', '')}\n"
                f"Pesticides: {item.get('pesticides', '')}\n\n"
            )
        prompt += f"\n\nVERIFIED DATASET CONTEXT:\n{context_text}\n"
        prompt += "Answer using ONLY the dataset context above. If not enough info, say so."
    else:
        prompt += "\n\nAnswer from general agricultural knowledge if possible, but do not fabricate exact pesticide/fungicide/fertilizer rates."

    # OpenRouter
    if openrouter_connected:
        try:
            result = openrouter_client.chat.completions.create(
                model="anthropic/claude-3-haiku",
                max_tokens=1200,
                messages=[
                    {"role": "system", "content": AI_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}
                ]
            )
            return {"reply": result.choices[0].message.content, "provider": "OpenRouter"}
        except Exception as e:
            logger.warning(f"OpenRouter error: {e}")

    # Claude
    if claude_connected:
        try:
            result = claude_client.messages.create(
                model="claude-3-haiku-20240307",
                max_tokens=1200,
                system=AI_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}]
            )
            return {"reply": result.content[0].text, "provider": "Claude"}
        except Exception as e:
            logger.warning(f"Claude error: {e}")

    # Gemini
    if gemini_connected:
        try:
            result = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )
            return {"reply": result.text, "provider": "Gemini"}
        except Exception as e:
            logger.warning(f"Gemini error: {e}")

    return None

# ==================== FEATURE CLASSES HELPER ====================
def get_feature_classes():
    output = {}
    for col in FEATURE_COLUMNS:
        output[col] = []
        if encoders and col in encoders:
            try:
                output[col] = [str(x) for x in encoders[col].classes_]
            except Exception:
                pass
    return output

# ==================== AUTH ROUTES ====================

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("အသုံးပြုသူအမည်နှင့် စကားဝှက် ထည့်သွင်းရန် လိုအပ်ပါသည်။", "error")
            return render_template("login.html")

        user = get_user(username)
        if not user:
            flash("အသုံးပြုသူအမည် မှားယွင်းနေပါသည်။", "error")
            return render_template("login.html")

        if not check_password_hash(user["password"], password):
            flash("စကားဝှက် မှားယွင်းနေပါသည်။", "error")
            return render_template("login.html")

        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session["full_name"] = user["full_name"] or user["username"]

        User.update_last_login(user["id"])

        flash(f'မင်္ဂလာပါ {user["full_name"] or user["username"]}!', "success")
        return redirect(url_for("index"))

    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")
        full_name = request.form.get("full_name", "").strip()
        phone = request.form.get("phone", "").strip()

        errors = []

        if not username or len(username) < 3:
            errors.append("အသုံးပြုသူအမည် အနည်းဆုံး ၃ လုံးရှိရပါမည်။")

        if not email or "@" not in email:
            errors.append("အီးမေးလ် မှန်ကန်ပါစေ။")

        if not password or len(password) < 6:
            errors.append("စကားဝှက် အနည်းဆုံး ၆ လုံးရှိရပါမည်။")

        if password != confirm_password:
            errors.append("စကားဝှက်များ မတူညီပါ။")

        if errors:
            for error in errors:
                flash(error, "error")
            return render_template("register.html")

        if get_user(username):
            flash("ဤအသုံးပြုသူအမည်ကို အခြားသူတစ်ဦးက အသုံးပြုနေပါသည်။", "error")
            return render_template("register.html")

        user_id = create_user(username, email, password, full_name, phone)

        if user_id:
            flash("အကောင့် အောင်မြင်စွာ ဖန်တီးပြီးပါပြီ။ ကျေးဇူးပြု၍ ဝင်ရောက်ပါ။", "success")
            return redirect(url_for("login"))
        else:
            flash("အကောင့် ဖန်တီးရာတွင် အဆင်မပြေပါ။", "error")

    return render_template("register.html")

@app.route("/logout")
def logout():
    session.clear()
    # flash("အောင်မြင်စွာ ထွက်ခွာသွားပါပြီ။", "success")
    return redirect(url_for("index"))

@app.route("/profile")
def profile():
    if "user_id" not in session:
        flash("ကျေးဇူးပြု၍ ဝင်ရောက်ပါ။", "error")
        return redirect(url_for("login"))

    user = get_user_by_id(session["user_id"])
    if user is None:
        session.clear()
        flash("အကောင့်မတွေ့ပါ။ ကျေးဇူးပြု၍ ပြန်ဝင်ပါ။", "error")
        return redirect(url_for("login"))

    # Get only last 5 history records
    history = get_disease_history(session["user_id"], limit=5)
    saved = get_saved_articles(session["user_id"])

    return render_template("profile.html", user=user, history=history, saved=saved)

# ==================== UPDATE PROFILE ROUTES ====================
@app.route('/api/update-username', methods=['POST'])
def update_username():
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    new_username = data.get('username', '').strip()

    if not new_username or len(new_username) < 3:
        return jsonify({'success': False, 'error': 'အသုံးပြုသူအမည် အနည်းဆုံး ၃ လုံးရှိရပါမည်။'}), 400

    from models import get_user, update_user_username
    existing_user = get_user(new_username)
    if existing_user and existing_user['id'] != session['user_id']:
        return jsonify({'success': False, 'error': 'ဤအသုံးပြုသူအမည်ကို အခြားသူတစ်ဦးက အသုံးပြုနေပါသည်။'}), 400

    success, message = update_user_username(session['user_id'], new_username)
    if success:
        # ✅ Update BOTH session variables
        session['username'] = new_username
        session['full_name'] = new_username  # ← Navbar မှာ ဒါကိုပြထားတယ်
        return jsonify({'success': True, 'message': message, 'username': new_username})
    else:
        return jsonify({'success': False, 'error': message}), 400

@app.route('/api/update-email', methods=['POST'])
def update_email():
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    new_email = data.get('email', '').strip()

    if not new_email or '@' not in new_email:
        return jsonify({'success': False, 'error': 'အီးမေးလ် မှန်ကန်ပါစေ။'}), 400

    # Check if email exists for other users
    from models import get_user_by_email, update_user_email
    existing_user = get_user_by_email(new_email)
    if existing_user and existing_user['id'] != session['user_id']:
        return jsonify({'success': False, 'error': 'ဤအီးမေးလ်ကို အခြားသူတစ်ဦးက အသုံးပြုနေပါသည်။'}), 400

    success, message = update_user_email(session['user_id'], new_email)
    if success:
        return jsonify({'success': True, 'message': message, 'email': new_email})
    else:
        return jsonify({'success': False, 'error': message}), 400

@app.route('/api/delete-history/<int:history_id>', methods=['DELETE'])
def delete_history_item(history_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 401

    from models import delete_disease_history
    if delete_disease_history(history_id, session['user_id']):
        return jsonify({'success': True, 'message': 'မှတ်တမ်း အောင်မြင်စွာ ဖျက်ပြီးပါပြီ။'})
    else:
        return jsonify({'success': False, 'error': 'မှတ်တမ်းကို ရှာမတွေ့ပါ သို့မဟုတ် ခွင့်ပြုချက်မရှိပါ။'}), 403

# ==================== HOME ROUTE ====================
@app.route("/")
def index():
    # articles = get_articles(limit=6)  # Comment out for now
    return render_template("index.html")  # Remove articles parameter

@app.route('/change-password', methods=['GET', 'POST'])
def change_password():
    if 'user_id' not in session:
        flash('ကျေးဇူးပြု၍ ဝင်ရောက်ပါ။', 'error')
        return redirect(url_for('login'))

    if request.method == 'POST':
        current_password = request.form.get('current_password', '')
        new_password = request.form.get('new_password', '')
        confirm_password = request.form.get('confirm_password', '')

        user = get_user_by_id(session['user_id'])

        if not check_password_hash(user['password'], current_password):
            flash('လက်ရှိစကားဝှက် မှားယွင်းနေပါသည်။', 'error')
            return render_template('change_password.html')

        if len(new_password) < 6:
            flash('စကားဝှက်အသစ် အနည်းဆုံး ၆ လုံးရှိရပါမည်။', 'error')
            return render_template('change_password.html')

        if new_password != confirm_password:
            flash('စကားဝှက်များ မတူညီပါ။', 'error')
            return render_template('change_password.html')

        change_user_password(session['user_id'], new_password)
        flash('စကားဝှက် အောင်မြင်စွာ ပြောင်းလဲပြီးပါပြီ။', 'success')
        return redirect(url_for('profile'))

    return render_template('change_password.html')

# ==================== FARMING CALENDAR ROUTES ====================

@app.route('/farming-calendar')
def farming_calendar():
    if 'user_id' not in session:
        flash('ကျေးဇူးပြု၍ ဝင်ရောက်ပါ။', 'error')
        return redirect(url_for('login'))

    events = get_all_farming_events(session['user_id'])

    today = datetime.now().date()
    upcoming = []
    for event in events:
        try:
            event_date = datetime.strptime(event['event_date'], '%Y-%m-%d').date()
            if event_date >= today:
                upcoming.append(event)
        except Exception:
            pass

    return render_template('farming_calendar.html', events=events, upcoming=upcoming[:10])

@app.route('/api/farming-events', methods=['GET'])
def get_farming_events_api():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    events = get_all_farming_events(session['user_id'])
    events_list = []
    for event in events:
        # Use dictionary access instead of .get()
        events_list.append({
            'id': event['id'],
            'date': event['event_date'],
            'type': event['event_type'],
            'title': event['title'],
            'description': event['description'] if event['description'] else '',
            'crop_type': event['crop_type'] if event['crop_type'] else '',
            'timeline_id': event['timeline_id'] if 'timeline_id' in event.keys() else 'default',
            'location': event['location'] if event['location'] else '',
            'notes': event['notes'] if event['notes'] else ''
        })
    return jsonify(events_list)

@app.route('/api/farming-events/generate-timeline', methods=['POST'])
def generate_timeline_api():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    planting_date = data.get('planting_date')
    rice_variety = data.get('rice_variety', '')
    season = data.get('season', 'monsoon')
    planting_method = data.get('planting_method', 'nursery')
    timeline_name = data.get('timeline_name', '')
    location = data.get('location', '')

    if not planting_date:
        return jsonify({'error': 'planting_date is required', 'success': False}), 400

    if not timeline_name:
        from datetime import datetime
        timeline_name = f"{datetime.now().strftime('%Y-%m-%d')} စပါး ({location})"

    if not rice_variety:
        return jsonify({'error': 'စပါးမျိုးကွဲကို ရွေးချယ်ပါ။', 'success': False}), 400

    import uuid
    timeline_id = str(uuid.uuid4())[:8]

    try:
        from datetime import datetime, timedelta
        planting = datetime.strptime(planting_date, '%Y-%m-%d')
    except ValueError:
        return jsonify({'error': 'Invalid date format', 'success': False}), 400

    # ===== SEASON CONFIGURATION =====
    season_config = {
        'monsoon': {
            'name': 'မိုးစပါး',
            'icon': '🌧️',
        },
        'summer': {
            'name': 'နွေစပါး',
            'icon': '☀️',
        }
    }

    # ✅ ဒီနေရာမှာ စာလုံးပေါင်းမှားနေတဲ့ days_offet ကို ပြင်ထားပါတယ်
    planting_methods = {
        'nursery': {'name': 'ပျိုးထောင်စိုက်ပျိုးနည်း', 'icon': '🌱', 'days_offset': 5},
        'broadcast': {'name': 'စပါးကြဲပက်စိုက်ပျိုးနည်း', 'icon': '🌾', 'days_offset': 0},
        'seeder': {'name': 'Seeder ဖြင့်စပါးမျိုးစေ့ချစိုက်ပျိုးနည်း', 'icon': '🚜', 'days_offset': 0}
    }

    # ===== SEASON-BASED VARIETY DAYS =====
    monsoon_days = {
        'ဆင်းသုခ': {'water1': 10, 'fertilizer1': 25, 'pest1': 40, 'fertilizer2': 83, 'water2': 48, 'pest2': 98, 'harvest': 140},
        'GW-11': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'သီးထပ်ရင်': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'ရက်(၉၀)': {'water1': 10, 'fertilizer1': 20, 'pest1': 25, 'fertilizer2': 38, 'water2': 47, 'pest2': 54, 'harvest': 92},
        'ဆဖိုးသာ': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'ဆွာနား': {'water1': 8, 'fertilizer1': 17, 'pest1': 24, 'fertilizer2': 33, 'water2': 43, 'pest2': 52, 'harvest': 95},
        'ပေါ်ဆန်းရင်': {'water1': 10, 'fertilizer1': 25, 'pest1': 40, 'fertilizer2': 83, 'water2': 48, 'pest2': 98, 'harvest': 140},
        'ကရင်မ': {'water1': 10, 'fertilizer1': 25, 'pest1': 40, 'fertilizer2': 83, 'water2': 48, 'pest2': 98, 'harvest': 140},
        'ပေါ်ဆန်းမွှေး': {'water1': 10, 'fertilizer1': 25, 'pest1': 40, 'fertilizer2': 83, 'water2': 48, 'pest2': 98, 'harvest': 140},
        'ငစိန်အထွက်ကောင်း': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'နှံကား': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'မနောသုခ': {'water1': 7, 'fertilizer1': 20, 'pest1': 37, 'fertilizer2': 70, 'water2': 38, 'pest2': 85, 'harvest': 130},
        'ကောက်ညင်းနက်': {'water1': 7, 'fertilizer1': 20, 'pest1': 37, 'fertilizer2': 70, 'water2': 38, 'pest2': 85, 'harvest': 130},
        'ကောက်ညင်းဖြူ': {'water1': 7, 'fertilizer1': 20, 'pest1': 37, 'fertilizer2': 70, 'water2': 38, 'pest2': 85, 'harvest': 130}
    }

    summer_days = {
        'သီးထပ်ရင်': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'GW-11': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'ဆင်းသုခ': {'water1': 10, 'fertilizer1': 25, 'pest1': 40, 'fertilizer2': 83, 'water2': 48, 'pest2': 98, 'harvest': 140},
        'ရက်(၉၀)': {'water1': 10, 'fertilizer1': 20, 'pest1': 25, 'fertilizer2': 38, 'water2': 47, 'pest2': 54, 'harvest': 92},
        'ပေါ်ဆန်းရင်': {'water1': 10, 'fertilizer1': 25, 'pest1': 40, 'fertilizer2': 83, 'water2': 48, 'pest2': 98, 'harvest': 140},
        'ဆဖိုးသာ': {'water1': 9, 'fertilizer1': 20, 'pest1': 30, 'fertilizer2': 50, 'water2': 38, 'pest2': 75, 'harvest': 110},
        'ပေါ်ဆန်း': {'water1': 10, 'fertilizer1': 25, 'pest1': 40, 'fertilizer2': 83, 'water2': 48, 'pest2': 98, 'harvest': 140}
    }

    season_info = season_config.get(season, season_config['monsoon'])
    method_info = planting_methods.get(planting_method, planting_methods['nursery'])

    # Get days based on season and variety
    if season == 'monsoon':
        days = monsoon_days.get(rice_variety, {'water1': 7, 'fertilizer1': 16, 'pest1': 22, 'fertilizer2': 30, 'water2': 40, 'pest2': 48, 'harvest': 88})
    else:  # summer
        days = summer_days.get(rice_variety, {'water1': 6, 'fertilizer1': 14, 'pest1': 18, 'fertilizer2': 26, 'water2': 35, 'pest2': 42, 'harvest': 78})

    # Adjust for planting method (nursery adds extra days)
    offset_days = method_info['days_offset']

    # ===== BUILD TIMELINE =====
    timeline = []

    # 1. Planting
    timeline.append({
        'date': planting.strftime('%Y-%m-%d'),
        'type': 'planting',
        'title': f'🌱 {timeline_name} ({season_info["name"]}) စိုက်ပျိုးခြင်း',
        'description': f'{rice_variety} မျိုးကို {method_info["name"]} ဖြင့် စတင်စိုက်ပျိုးသည်။ ({location})'
    })

    # 2. First Water
    timeline.append({
        'date': (planting + timedelta(days=days['water1'] + offset_days)).strftime('%Y-%m-%d'),
        'type': 'water',
        'title': '💧 ပထမအကြိမ် ရေသွင်းခြင်း',
        'description': f'စပါးပင်များ စိုက်ပျိုးပြီး {days["water1"]} ရက်အကြာတွင် ရေသွင်းပါ။'
    })

    # 3. First Fertilizer
    timeline.append({
        'date': (planting + timedelta(days=days['fertilizer1'] + offset_days)).strftime('%Y-%m-%d'),
        'type': 'fertilizer',
        'title': '🧪 ပထမအကြိမ် မြေဩဇာကျွေးခြင်း',
        'description': f'ယူရီးယား + တီစူပါ မြေဩဇာများ ထည့်ပါ။'
    })

    # 4. First Pest Monitoring
    timeline.append({
        'date': (planting + timedelta(days=days['pest1'] + offset_days)).strftime('%Y-%m-%d'),
        'type': 'pest',
        'title': '🐛 ပိုးမွှားစောင့်ကြည့်ခြင်း',
        'description': f'စပါးပင်များတွင် ပိုးမွှားရောဂါများကို စစ်ဆေးပါ။'
    })

    # 5. Second Fertilizer
    timeline.append({
        'date': (planting + timedelta(days=days['fertilizer2'] + offset_days)).strftime('%Y-%m-%d'),
        'type': 'fertilizer',
        'title': '🧪 ဒုတိယအကြိမ် မြေဩဇာကျွေးခြင်း',
        'description': f'ပိုတက်ရှ်နှင့် ယူရီးယား မြေဩဇာများ ထပ်မံထည့်ပါ။'
    })

    # 6. Second Water
    timeline.append({
        'date': (planting + timedelta(days=days['water2'] + offset_days)).strftime('%Y-%m-%d'),
        'type': 'water',
        'title': '💧 ဒုတိယအကြိမ် ရေသွင်းခြင်း',
        'description': f'စပါးပွင့်ချိန်တွင် ရေလုံလောက်စွာ သွင်းပေးပါ။'
    })

    # 7. Second Pest Control
    timeline.append({
        'date': (planting + timedelta(days=days['pest2'] + offset_days)).strftime('%Y-%m-%d'),
        'type': 'pest',
        'title': '🐛 ပိုးမွှားကာကွယ်နှိမ်နင်းခြင်း',
        'description': f'ပိုးမွှားများကို ကာကွယ်နှိမ်နင်းပါ။ '
    })

    # 8. Harvest
    harvest_days = days['harvest'] + offset_days
    timeline.append({
        'date': (planting + timedelta(days=harvest_days)).strftime('%Y-%m-%d'),
        'type': 'harvest',
        'title': '🌾 ရိတ်သိမ်းမည် (ခန့်မှန်း)',
        'description': f'{rice_variety} မျိုးကို ရိတ်သိမ်းရန် ပြင်ဆင်ပါ။ (စိုက်ပျိုးပြီး {harvest_days} ရက်, {location})'
    })

    # Save timeline events to database with timeline_id
    for event in timeline:
        create_farming_event(
            session['user_id'],
            event['date'],
            event['type'],
            event['title'],
            event['description'],
            rice_variety,
            timeline_id=timeline_id
        )

    return jsonify({
        'success': True,
        'timeline': timeline,
        'timeline_id': timeline_id,
        'timeline_name': timeline_name,
        'season': season_info['name'],
        'variety': rice_variety,
        'method': method_info['name'],
        'location': location
    })

@app.route('/api/farming-events', methods=['POST'])
def create_farming_event_api():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    event_date = data.get('event_date')
    event_type = data.get('event_type')
    title = data.get('title')
    description = data.get('description', '')
    crop_type = data.get('crop_type', '')
    location = data.get('location', '')
    notes = data.get('notes', '')
    timeline_id = data.get('timeline_id', 'default')

    if not event_date or not event_type or not title:
        return jsonify({'error': 'Missing required fields', 'success': False}), 400

    event_id = create_farming_event(
        session['user_id'],
        event_date,
        event_type,
        title,
        description,
        crop_type,
        location,
        notes,
        timeline_id=timeline_id
    )

    return jsonify({'success': True, 'id': event_id})

# (2) Integer parameter ပါသည့် API Route များကို Dynamic Route အနေဖြင့် ထားပါ
@app.route('/api/farming-events/<int:event_id>', methods=['PUT'])
def update_farming_event_api(event_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    update_farming_event(event_id, **data)
    return jsonify({'success': True})

@app.route('/api/farming-events/<int:event_id>', methods=['DELETE'])
def delete_farming_event_api(event_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    delete_farming_event(event_id)
    return jsonify({'success': True})


# ==================== PREDICT ROUTE ====================
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", feature_classes=get_feature_classes())

    try:
        input_data = {
            col: request.form.get(col, "").strip()
            for col in FEATURE_COLUMNS
        }

        # Clear old session data
        if "prediction" in session:
            session.pop("prediction", None)
            session.pop("confidence", None)
            session.pop("top5", None)
            session.pop("cause", None)
            session.pop("management", None)
            session.pop("category", None)
            session.pop("input_data", None)
            session.pop("additional_symptoms", None)
            session.pop("additional_match_details", None)

        additional_symptoms = request.form.get('additional_symptoms', '').strip()

        if not all(input_data.values()):
            return render_template(
                "predict.html",
                error="ကျေးဇူးပြု၍ အချက်အလက်အားလုံး ဖြည့်ပါ။",
                feature_classes=get_feature_classes()
            )

        if model is None:
            return render_template(
                "predict.html",
                error="ML Model မတွေ့ပါ။ model folder ကိုစစ်ပါ။",
                feature_classes=get_feature_classes()
            )

        # ===== ENCODE MAIN FEATURES =====
        encoded = []
        for col in FEATURE_COLUMNS:
            value = input_data[col]
            try:
                encoded_value = encoders[col].transform([value])[0]
            except Exception:
                encoded_value = 0
            encoded.append(encoded_value)

        # ===== GET ML PREDICTION =====
        probabilities = model.predict_proba([encoded])[0]
        classes = (
            disease_encoder.classes_
            if disease_encoder is not None
            else [str(i) for i in range(len(probabilities))]
        )

        # ===== CREATE PREDICTIONS LIST =====
        predictions = []
        for idx, prob in enumerate(probabilities):
            name = classes[idx]
            cause = ""
            management = ""
            category = ""

            if disease_info is not None and "problem_type" in disease_info.columns:
                match = disease_info[disease_info["problem_type"].astype(str) == str(name)]
                if not match.empty:
                    row = match.iloc[0]
                    cause = str(row.get("likely_cause", ""))
                    management = str(row.get("recommended_management", ""))
                    category = str(row.get("category", ""))

            predictions.append({
                "name": name,
                "ml_confidence": round(float(prob) * 100, 1),
                "final_confidence": round(float(prob) * 100, 1),
                "cause": cause,
                "management": management,
                "category": category,
                "symptom_match": False,
                "match_score": 0,
                "matched_words": [],
                "total_features_match": 0,
                "feature_matches": {},
                "boost_amount": 0,
                "penalty_amount": 0,
                "adjustment_reason": ""
            })

        # ===== PROCESS ADDITIONAL SYMPTOMS =====
        if additional_symptoms and rice_dataset is not None:
            try:
                # ===== EXTRACT KEYWORDS =====
                search_text = normalize_text(additional_symptoms)
                search_words = search_text.split()

                # ===== EXCLUDED WORDS =====
                EXCLUDED_WORDS = [
                    'စပါး', 'စပါးပင်', 'စပါးခင်း', 'စပါးပင်များ',
                    'ပင်', 'ပင်များ', 'အပင်', 'အပင်များ',
                    'ရောဂါ', 'ရောဂါများ', 'ရောဂါကို', 'ရောဂါသည်',
                    'ပိုး', 'ပိုးများ', 'ပိုးကို', 'ပိုးသည်',
                    'ဖြစ်', 'ဖြစ်ပွား', 'ဖြစ်တတ်', 'ဖြစ်သည်',
                    'တွေ့', 'တွေ့ရ', 'တွေ့ရှိ', 'တွေ့နိုင်',
                    'ရှိ', 'ရှိသည်', 'ရှိပါ', 'ရှိနိုင်',
                    'ကျ', 'ကျရောက်', 'ကျရောက်ခြင်း', 'ကျရောက်တတ်',
                    'ကြီး', 'ကြီးထွား', 'ကြီးထွားမှု', 'ကြီးထွားချိန်',
                    'ချိန်', 'အချိန်', 'ရာသီ', 'ရာသီဥတု',
                    'ကာလ', 'အဆင့်', 'အဆင့်တွင်', 'တွင်',
                    '၌', 'မှာ', 'ပါ', 'သည်', 'က', 'အား',
                    'ကြောင့်', 'ကြောင်း', 'ကြောင့်ဖြစ်', 'ကြောင့်ဖြစ်ပွား',
                    'မှ', 'လည်း', 'လည်း', 'တွင်လည်း', 'သို့',
                    'သော', 'သောကြောင့်', 'သော်လည်း', 'သို့သော်'
                ]

                # ===== FILTER MEANINGFUL WORDS =====
                filtered_words = []
                for word in search_words:
                    word_lower = word.lower()
                    if word_lower in EXCLUDED_WORDS:
                        continue
                    if 'စပါး' in word_lower:
                        if word_lower == 'စပါး' or (word_lower.startswith('စပါး') and len(word_lower) <= 5):
                            continue
                    if len(word_lower) <= 2:
                        continue
                    filtered_words.append(word_lower)

                # ===== ALSO CHECK MAIN FEATURES =====
                main_features_text = ""
                for col in FEATURE_COLUMNS:
                    main_features_text += " " + str(input_data.get(col, ""))
                main_features_words = normalize_text(main_features_text).split()

                # Combine all features
                all_keywords = list(set(filtered_words + main_features_words))

                # ===== BUILD DISEASE SYMPTOM DATABASE =====
                disease_symptom_map = {}

                if disease_info is not None:
                    for _, row in disease_info.iterrows():
                        disease_name = str(row.get("problem_type", ""))
                        if disease_name:
                            symptom_text = ""
                            for col in ['symptom_description', 'symptoms', 'description', 'likely_cause', 'symptom']:
                                if col in disease_info.columns:
                                    symptom_text += " " + str(row.get(col, ""))
                            if disease_name not in disease_symptom_map:
                                disease_symptom_map[disease_name] = []
                            disease_symptom_map[disease_name].append(symptom_text)

                if rice_dataset is not None:
                    for _, row in rice_dataset.iterrows():
                        disease_name = str(row.get("problem_type", ""))
                        if disease_name:
                            symptom_text = str(row.get("symptom_description", "")) + " " + str(row.get("symptoms", ""))
                            if disease_name not in disease_symptom_map:
                                disease_symptom_map[disease_name] = []
                            disease_symptom_map[disease_name].append(symptom_text)

                # ===== CALCULATE MATCH SCORES =====
                max_possible_score = len(all_keywords) * 2

                for pred in predictions:
                    disease_name = pred['name']
                    disease_norm = normalize_text(disease_name).lower()
                    match_score = 0
                    matched_words = []
                    feature_matches = {}
                    total_matches = 0

                    # Check main features
                    main_match = 0
                    for word in main_features_words[:10]:
                        if len(word) > 2 and word not in EXCLUDED_WORDS:
                            if word in disease_norm:
                                main_match += 2
                                if word not in matched_words:
                                    matched_words.append(word)
                            elif disease_name in disease_symptom_map:
                                for symptom_text in disease_symptom_map[disease_name]:
                                    if word in normalize_text(symptom_text).lower():
                                        main_match += 1
                                        if word not in matched_words:
                                            matched_words.append(word)

                    # Check additional symptoms
                    additional_match = 0
                    for word in filtered_words:
                        if word == 'စပါး' or word.startswith('စပါး'):
                            continue
                        if word in disease_norm:
                            additional_match += 2
                            if word not in matched_words:
                                matched_words.append(word)

                        if disease_name in disease_symptom_map:
                            for symptom_text in disease_symptom_map[disease_name]:
                                symptom_norm = normalize_text(symptom_text).lower()
                                if word in symptom_norm:
                                    additional_match += 1
                                    if word not in matched_words:
                                        matched_words.append(word)

                    total_matches = main_match + additional_match
                    match_score = total_matches

                    pred['match_score'] = round(match_score, 1)
                    pred['matched_words'] = list(set(matched_words))[:10]
                    pred['total_features_match'] = len(matched_words)
                    pred['feature_matches'] = {
                        'main_features': main_match,
                        'additional_symptoms': additional_match,
                        'total': total_matches
                    }

                    # ===== SMART ADJUSTMENT =====
                    ml_conf = pred['ml_confidence']

                    if total_matches > 0:
                        match_percentage = (total_matches / max_possible_score) * 100 if max_possible_score > 0 else 0
                        match_percentage = min(match_percentage, 100)

                        if match_percentage >= 70:
                            boost = 15
                            pred['adjustment_reason'] = f"လက္ခဏာများ 70% ကျော် ကိုက်ညီ"
                        elif match_percentage >= 50:
                            boost = 10
                            pred['adjustment_reason'] = f"လက္ခဏာများ 50% ကျော် ကိုက်ညီ"
                        elif match_percentage >= 30:
                            boost = 5
                            pred['adjustment_reason'] = f"လက္ခဏာများ 30% ကျော် ကိုက်ညီ"
                        else:
                            boost = 2
                            pred['adjustment_reason'] = f"လက္ခဏာများ အနည်းငယ် ကိုက်ညီ"

                        if ml_conf > 80:
                            boost = boost * 1.2
                        elif ml_conf < 30:
                            boost = boost * 0.8

                        final_conf = min(ml_conf + boost, 99.9)
                        pred['final_confidence'] = round(final_conf, 1)
                        pred['symptom_match'] = True
                        pred['boost_amount'] = round(boost, 1)
                        pred['penalty_amount'] = 0
                    else:
                        if ml_conf > 70:
                            penalty = 10
                            pred['adjustment_reason'] = "လက္ခဏာများနှင့် မကိုက်ညီသော်လည်း ML ယုံကြည်မှု မြင့်မား"
                        elif ml_conf > 50:
                            penalty = 5
                            pred['adjustment_reason'] = "လက္ခဏာများနှင့် မကိုက်ညီ"
                        else:
                            penalty = 2
                            pred['adjustment_reason'] = "လက္ခဏာများနှင့် ကိုက်ညီမှု မရှိ"

                        final_conf = max(ml_conf - penalty, 10.0)
                        pred['final_confidence'] = round(final_conf, 1)
                        pred['symptom_match'] = False
                        pred['boost_amount'] = 0
                        pred['penalty_amount'] = round(penalty, 1)

                # ===== SORT BY FINAL CONFIDENCE =====
                predictions.sort(key=lambda x: x['final_confidence'], reverse=True)
                top5 = predictions[:5]
                best = top5[0]

                additional_match_details = {
                    'symptoms': additional_symptoms,
                    'keywords': filtered_words[:10],
                    'all_keywords': all_keywords[:15],
                    'total_diseases': len(predictions),
                    'top_matches': [
                        {
                            'name': p['name'],
                            'confidence': p['final_confidence'],
                            'ml_confidence': p['ml_confidence'],
                            'match_score': p['match_score'],
                            'matched_words': p['matched_words'],
                            'boost_amount': p['boost_amount'],
                            'penalty_amount': p['penalty_amount'],
                            'adjustment_reason': p['adjustment_reason'],
                            'feature_matches': p.get('feature_matches', {})
                        }
                        for p in top5[:5]
                    ]
                }

            except Exception as e:
                logger.error(f"Additional symptoms error: {e}")
                predictions.sort(key=lambda x: x['ml_confidence'], reverse=True)
                top5 = predictions[:5]
                best = top5[0]
                additional_match_details = None
        else:
            predictions.sort(key=lambda x: x['ml_confidence'], reverse=True)
            top5 = predictions[:5]
            best = top5[0]
            additional_match_details = None

        # ===== DEBUG PRINT =====
        print("=" * 70)
        print("🌾 SMART PREDICTION RESULT")
        print("=" * 70)
        print(f"📝 Main Features: {input_data}")
        print(f"📝 Additional Symptoms: {additional_symptoms if additional_symptoms else 'None'}")
        print("-" * 70)
        print("📊 TOP 5 PREDICTIONS:")
        print("-" * 70)
        for i, p in enumerate(top5, 1):
            icon = "✅" if p['symptom_match'] else "⚠️"
            print(f"  {i}. {icon} {p['name']}")
            print(f"     Final Confidence: {p['final_confidence']}% (ML: {p['ml_confidence']}%)")
            if p['boost_amount'] > 0:
                print(f"     📈 Boost: +{p['boost_amount']}%")
            if p['penalty_amount'] > 0:
                print(f"     📉 Penalty: -{p['penalty_amount']}%")
            if p['matched_words']:
                print(f"     🔑 Matched: {', '.join(p['matched_words'][:5])}")
            if p['adjustment_reason']:
                print(f"     💡 {p['adjustment_reason']}")
            print("-" * 70)
        print("=" * 70)

        input_data['additional_symptoms'] = additional_symptoms

        # ===== SAVE TO DATABASE =====
        if "user_id" in session:
            try:
                conn = get_db_connection()
                current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')

                conn.execute('''
                    INSERT INTO disease_history
                    (user_id, disease_name, confidence, detection_result, symptoms, treatment, cause, category,
                     leaf_color, spot_shape, spot_color, leaf_drying, stem_condition, panicle_condition,
                     growth_stage, weather_condition, symptom_description, additional_symptoms, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    session["user_id"],
                    best["name"],
                    best["final_confidence"],
                    "Detected",
                    additional_symptoms,
                    best["management"],
                    best["cause"],
                    best["category"],
                    input_data.get('leaf_color', ''),
                    input_data.get('spot_shape', ''),
                    input_data.get('spot_color', ''),
                    input_data.get('leaf_drying', ''),
                    input_data.get('stem_condition', ''),
                    input_data.get('panicle_condition', ''),
                    input_data.get('growth_stage', ''),
                    input_data.get('weather_condition', ''),
                    input_data.get('symptom_description', ''),
                    additional_symptoms,
                    current_time
                ))
                conn.commit()
                conn.close()

                print(f"✅ Data saved to Database successfully for {best['name']}")

            except Exception as e:
                print(f"🔥 Error saving to Database: {e}")

        # ======================================================
        # ===== ADD DISEASE IMAGES TO TOP5 =====
        # ======================================================
        from models import get_disease_image
        for p in top5:
            p['disease_image'] = get_disease_image(p['name'])

        # ===== SAVE TO SESSION =====
        session["prediction"] = best["name"]
        session["confidence"] = best["final_confidence"]
        session["top5"] = top5
        session["cause"] = best["cause"]
        session["management"] = best["management"]
        session["category"] = best["category"]
        session["input_data"] = input_data
        session["additional_symptoms"] = additional_symptoms
        session["additional_match_details"] = additional_match_details

        # ===== GET MAIN IMAGE =====
        image_url = get_disease_image(best["name"])

        return render_template(
            "result.html",
            prediction=best["name"],
            confidence=best["final_confidence"],
            top5=top5,
            cause=best["cause"],
            management=best["management"],
            category=best["category"],
            input_data=input_data,
            additional_symptoms=additional_symptoms,
            additional_match_details=additional_match_details,
            image_url=image_url,
            ai_advice=None
        )

    except Exception as e:
        logger.exception("Prediction error")
        return render_template(
            "predict.html",
            error=f"Prediction Error: {e}",
            feature_classes=get_feature_classes()
        )

# ==================== RESULT ROUTE ====================
@app.route("/result")
def result():
    if not session.get("prediction"):
        return redirect("/predict")

    # Get the disease name
    disease_name = session.get("prediction", "")

    # Get the image URL using the helper function
    from models import get_disease_image
    image_url = get_disease_image(disease_name)

    return render_template(
        "result.html",
        prediction=disease_name,
        confidence=session.get("confidence", 0),
        top5=session.get("top5", []),
        cause=session.get("cause", ""),
        management=session.get("management", ""),
        category=session.get("category", ""),
        input_data=session.get("input_data", {}),
        additional_symptoms=session.get("additional_symptoms", ""),
        additional_match_details=session.get("additional_match_details", None),
        image_url=image_url,  # <-- ADD THIS
        ai_advice=session.get("ai_advice", None)  # <-- ADD THIS TOO
    )

# ==================== COMPATIBILITY FUNCTIONS ====================

def save_disease_history(user_id, image_filename, disease_name, confidence, detection_result, symptoms=None, treatment=None):
    """Save disease history to database"""
    try:
        conn = get_db_connection()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
        conn.execute('''
            INSERT INTO disease_history
            (user_id, image_filename, disease_name, confidence, detection_result, symptoms, treatment, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, image_filename, disease_name, confidence, detection_result, symptoms, treatment, current_time))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error saving disease history: {e}")
        return False

def get_disease_history(user_id, limit=20):
    """Get disease history from database"""
    try:
        conn = get_db_connection()
        history = conn.execute('''
            SELECT * FROM disease_history
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        ''', (user_id, limit)).fetchall()
        conn.close()

        # Convert to list of dicts
        result = []
        for row in history:
            result.append(dict(row))
        return result
    except Exception as e:
        print(f"Error getting disease history: {e}")
        return []

def save_chat_message(user_id, message, response, intent=None, source=None):
    """Save chat message to database"""
    try:
        conn = get_db_connection()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
        conn.execute('''
            INSERT INTO chat_history
            (user_id, message, response, intent, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (user_id, message, response, intent, source, current_time))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error saving chat message: {e}")
        return False

def get_saved_articles(user_id):
    """Get saved articles - placeholder"""
    return []


# Add these imports at the top of app.py
import logging
import os

@app.route("/api/pdf-report")
def pdf_report():
    """Generate PDF from session data using WeasyPrint with images and scrollable table"""
    try:
        from weasyprint import HTML, CSS
        from weasyprint.text.fonts import FontConfiguration
        from flask import render_template_string
        import base64
        import requests
        import os

        # Get session data
        prediction = session.get("prediction", "")
        confidence = session.get("confidence", 0)
        top5 = session.get("top5", [])
        cause = session.get("cause", "")
        management = session.get("management", "")
        input_data = session.get("input_data", {})
        category = session.get("category", "")
        additional_symptoms = session.get("additional_symptoms", "")
        ai_advice = session.get("ai_advice", None)

        # ====== FIX: ADD DISEASE IMAGES TO top5 HERE ======
        from models import get_disease_image
        for p in top5:
            p['disease_image'] = get_disease_image(p.get('name', ''))

        # ==========================================================
        # FIX: အပေါ်ဆုံးပုံ (Main Image) ကို top5 ထဲက ပထမဆုံးပုံကို ယူသုံးမယ်
        # ==========================================================
        image_url = session.get("image_url", "")
        if not image_url and top5 and isinstance(top5[0], dict):
            image_url = top5[0].get('disease_image', '')

        # ==========================================================
        # ROBUST IMAGE LOADER FOR WEASYPRINT
        # Converts local/static/HTTP images to data URIs so the PDF
        # can render them reliably.
        # ==========================================================
        def image_to_data_uri(image_source):
            if not image_source:
                return ""

            try:
                if image_source.startswith("/static/"):
                    file_path = os.path.join(BASE_DIR, image_source.lstrip("/"))
                elif image_source.startswith("http://") or image_source.startswith("https://"):
                    response = requests.get(image_source, timeout=10)
                    response.raise_for_status()
                    img_data = base64.b64encode(response.content).decode("utf-8")
                    content_type = response.headers.get("content-type", "image/jpeg").split(";")[0]
                    return f"data:{content_type};base64,{img_data}"
                elif os.path.exists(image_source):
                    file_path = image_source
                else:
                    return ""

                if os.path.exists(file_path):
                    with open(file_path, "rb") as f:
                        img_data = base64.b64encode(f.read()).decode("utf-8")

                    ext = os.path.splitext(file_path)[1].lower()
                    mime = {
                        ".jpg": "image/jpeg",
                        ".jpeg": "image/jpeg",
                        ".png": "image/png",
                        ".webp": "image/webp",
                        ".gif": "image/gif"
                    }.get(ext, "image/jpeg")

                    return f"data:{mime};base64,{img_data}"
            except Exception:
                pass

            return ""

        main_image_data_uri = image_to_data_uri(image_url)

        # Build table rows for top5 with images
        table_rows = ""
        rank_emojis = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
        rank_classes = ["rank-1", "rank-2", "rank-3", "rank-other", "rank-other"]

        for idx, item in enumerate(top5[:5]):
            if not isinstance(item, dict):
                continue
            name = item.get("name", "Unknown")
            cat = item.get("category", "")
            conf = item.get("final_confidence") or item.get("confidence") or item.get("ml_confidence") or 0
            cause_text = item.get("cause", "အချက်အလက်မရှိပါ")
            mgmt_text = item.get("management", "အချက်အလက်မရှိပါ")
            disease_image = item.get("disease_image", "")

            is_disease = "ရောဂါ" in cat if cat else False
            badge_class = "badge-disease" if is_disease else "badge-pest"
            is_best = idx == 0

            # Embed disease image as a data URI for reliable PDF rendering.
            img_html = ""
            image_data_uri = image_to_data_uri(disease_image)
            if image_data_uri:
                img_html = f'<img src="{image_data_uri}" class="table-disease-img" alt="Disease image">'

            if not img_html:
                img_html = '<div class="table-disease-img-placeholder">🖼️</div>'

            # Determine confidence color
            if conf >= 70:
                bar_color = 'high'
            elif conf >= 40:
                bar_color = 'medium'
            else:
                bar_color = 'low'

            table_rows += f"""
            <tr class="{'best-match' if is_best else 'other-match'}">
                <td class="rank-cell"><span class="rank-badge {rank_classes[idx]}">{rank_emojis[idx]}</span></td>
                <td class="image-cell">{img_html}</td>
                <td class="name-cell"><strong>{name}</strong></td>
                <td class="category-cell"><span class="category-badge {badge_class}">{cat}</span></td>
                <td class="confidence-cell">
                    <div class="confidence-wrapper">
                        <div class="mini-bar-container">
                            <div class="mini-bar {bar_color}" style="width: {conf}%;"></div>
                        </div>
                        <span class="confidence-text">{conf}%</span>
                    </div>
                </td>
                <td class="cause-cell">{cause_text}</td>
                <td class="management-cell">{mgmt_text}</td>
            </tr>
            """

        if not table_rows:
            is_disease = "ရောဂါ" in category if category else False
            badge_class = "badge-disease" if is_disease else "badge-pest"
            main_img_html = ""
            if main_image_data_uri:
                main_img_html = f'<img src="{main_image_data_uri}" class="table-disease-img" alt="Main photo">'

            if not main_img_html:
                main_img_html = '<div class="table-disease-img-placeholder">🖼️</div>'

            if conf >= 70:
                bar_color = 'high'
            elif conf >= 40:
                bar_color = 'medium'
            else:
                bar_color = 'low'

            table_rows = f"""
            <tr class="best-match">
                <td class="rank-cell"><span class="rank-badge rank-1">🥇</span></td>
                <td class="image-cell">{main_img_html}</td>
                <td class="name-cell"><strong>{prediction}</strong></td>
                <td class="category-cell"><span class="category-badge {badge_class}">{category}</span></td>
                <td class="confidence-cell">
                    <div class="confidence-wrapper">
                        <div class="mini-bar-container">
                            <div class="mini-bar {bar_color}" style="width: {confidence}%;"></div>
                        </div>
                        <span class="confidence-text">{confidence}%</span>
                    </div>
                </td>
                <td class="cause-cell">{cause}</td>
                <td class="management-cell">{management}</td>
            </tr>
            """

        # Build symptoms
        symptoms_html = ""
        symptom_items = [
            ("🍃 အရွက်", input_data.get("leaf_color", "N/A")),
            ("🔵 အကွက်ပုံစံ", input_data.get("spot_shape", "N/A")),
            ("🎨 အကွက်အရောင်", input_data.get("spot_color", "N/A")),
            ("🍂 ခြောက်ခြင်း", input_data.get("leaf_drying", "N/A")),
            ("🌱 ပင်စည်", input_data.get("stem_condition", "N/A")),
            ("🌾 အနှံ", input_data.get("panicle_condition", "N/A")),
            ("📈 အဆင့်", input_data.get("growth_stage", "N/A")),
            ("🌤️ ရာသီဥတု", input_data.get("weather_condition", "N/A")),
            ("📋 လက္ခဏာ", input_data.get("symptom_description", "N/A")[:40] + ("..." if len(str(input_data.get("symptom_description", ""))) > 40 else ""))
        ]

        for label, value in symptom_items:
            symptoms_html += f'<div class="symptom-item">{label}: <strong>{value}</strong></div>'

        # HTML template for PDF with improved styling and scrollable table
        html_content = render_template_string("""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <title>Rice Disease Report</title>
            <style>
                @page {
                    size: A4 landscape;
                    margin: 0.9cm;
                }
                * { margin: 0; padding: 0; box-sizing: border-box; }
                body {
                    font-family: 'Pyidaungsu', 'Noto Sans Myanmar', 'Myanmar Text', 'Microsoft Sans Serif', sans-serif;
                    background: white;
                    padding: 0;
                    max-width: none;
                    width: 100%;
                    margin: 0 auto;
                    color: #1e293b;
                    font-size: 11px;
                    line-height: 1.5;
                }
                .result-card {
                    background: white;
                    border-radius: 20px;
                    padding: 25px;
                    border: 1px solid #e2e8f0;
                }
                .main-photo-section {
                    text-align: center;
                    margin: 0 0 18px 0;
                    padding: 12px;
                    background: #f8fafc;
                    border: 1px solid #e2e8f0;
                    border-radius: 14px;
                }

                .main-photo-title {
                    color: #1b5e20;
                    font-size: 0.95rem;
                    font-weight: 700;
                    margin-bottom: 8px;
                }

                                .main-photo {
                    display: block;
                    width: 100%;
                    max-width: 360px;
                    height: 210px;
                    object-fit: contain;
                    object-position: center;
                    margin: 0 auto;
                    border-radius: 10px;
                    border: 2px solid #c8e6c9;
                    background: white;
                }

                .result-header {
                    text-align: center;
                    padding: 20px 15px;
                    background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
                    border-radius: 16px;
                    margin-bottom: 20px;
                    border: 2px solid #4caf50;
                }
                .result-header .result-icon { font-size: 2rem; }
                .disease-name {
                    font-size: 1.8rem;
                    color: #1b5e20;
                    font-weight: 800;
                    margin: 4px 0;
                }
                .category-badge {
                    display: inline-block;
                    padding: 3px 16px;
                    border-radius: 30px;
                    font-size: 0.7rem;
                    font-weight: 700;
                    margin: 2px;
                }
                .badge-disease { background: #ffebee; color: #c62828; }
                .badge-pest { background: #fff3e0; color: #e65100; }
                .confidence-section { margin-top: 10px; }
                .confidence-section p { color: #64748b; font-weight: 500; margin-bottom: 3px; font-size: 0.85rem; }
                .confidence-bar-container {
                    background: #e2e8f0;
                    border-radius: 40px;
                    height: 30px;
                    overflow: hidden;
                    max-width: 300px;
                    margin: 0 auto;
                }
                .confidence-bar {
                    height: 100%;
                    border-radius: 40px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    color: white;
                    font-weight: 700;
                    font-size: 0.8rem;
                }
                .confidence-high { background: linear-gradient(90deg, #2e7d32, #4caf50); }
                .confidence-medium { background: linear-gradient(90deg, #f57c00, #ff9800); }
                .confidence-low { background: linear-gradient(90deg, #c62828, #f44336); }
                .section-title {
                    font-size: 1.1rem;
                    color: #1b5e20;
                    margin: 20px 0 10px 0;
                    padding-bottom: 8px;
                    border-bottom: 3px solid #e8f5e9;
                    display: flex;
                    align-items: center;
                    gap: 8px;
                    font-weight: 700;
                }

                /* ===== TABLE STYLES ===== */
                .table-container {
                    border-radius: 10px;
                    border: 1px solid #e2e8f0;
                    width: 100%;
                    overflow: hidden;
                    margin: 8px 0;
                }
                .table-scroll {
                    overflow-x: auto;
                    overflow-y: auto;
                    max-height: 500px;
                }
                table {
                    width: 100%;
                    border-collapse: collapse;
                    font-size: 0.65rem;
                    min-width: 800px;
                }
                thead {
                    position: sticky;
                    top: 0;
                    z-index: 10;
                }
                th {
                    background: linear-gradient(135deg, #1b5e20, #2e7d32);
                    color: white;
                    padding: 7px 5px;
                    text-align: left;
                    font-weight: 600;
                    white-space: normal;
                    overflow-wrap: anywhere;
                    word-break: break-word;
                    font-size: 0.68rem;
                    line-height: 1.25;
                    border: 1px solid #1b5e20;
                    vertical-align: middle;
                }

                td {
                    padding: 8px 5px;
                    border-bottom: 1px solid #e8f0e8;
                    color: #1e293b;
                    vertical-align: top;
                    border: 1px solid #e8f0e8;
                    height: auto;
                    min-height: 55px;
                    line-height: 1.48;
                    overflow-wrap: anywhere;
                    word-break: break-word;
                    white-space: normal;
                }

                tbody tr {
                    height: auto;
                    page-break-inside: avoid;
                }

                thead {
                    display: table-header-group;
                }
                tr.best-match { background: #dcfce7; }
                tr.best-match td:first-child { border-left: 3px solid #2e7d32; }
                tr.other-match:hover { background: #f0fdf4; }

                /* Column widths */
                                .rank-cell { width: 4%; text-align: center; }
                .image-cell { width: 9%; text-align: center; }
                .name-cell { width: 14%; }
                .category-cell { width: 9%; }
                .confidence-cell { width: 11%; }
                .cause-cell { width: 22%; }
                .management-cell { width: 31%; }

                /* Table elements */
                .rank-badge {
                    display: inline-flex;
                    align-items: center;
                    justify-content: center;
                    width: 24px;
                    height: 24px;
                    border-radius: 50%;
                    font-weight: 700;
                    font-size: 0.7rem;
                }
                .rank-1 { background: #ffd700; color: #7c6a00; }
                .rank-2 { background: #c0c0c0; color: #555; }
                .rank-3 { background: #cd7f32; color: #fff; }
                .rank-other { background: #e8f5e9; color: #2e7d32; }

                                .table-disease-img {
                    display: block;
                    width: 58px;
                    height: 58px;
                    object-fit: contain;
                    object-position: center;
                    border-radius: 8px;
                    border: 2px solid #e8f5e9;
                    margin: 0 auto;
                    background: white;
                }
                                .table-disease-img-placeholder {
                    width: 58px;
                    height: 58px;
                    border-radius: 8px;
                    background: #f1f5f9;
                    border: 2px dashed #cbd5e1;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-size: 1.2rem;
                    color: #94a3b8;
                    margin: 0 auto;
                }

                .confidence-wrapper {
                    display: flex;
                    align-items: center;
                    gap: 6px;
                }
                .mini-bar-container {
                    background: #e2e8f0;
                    border-radius: 20px;
                    height: 14px;
                    overflow: hidden;
                    flex: 1;
                    min-width: 50px;
                }
                .mini-bar {
                    height: 100%;
                    border-radius: 20px;
                    transition: width 0.5s ease;
                }
                .mini-bar.high { background: linear-gradient(90deg, #2e7d32, #4caf50); }
                .mini-bar.medium { background: linear-gradient(90deg, #f57c00, #ff9800); }
                .mini-bar.low { background: linear-gradient(90deg, #c62828, #f44336); }
                .confidence-text {
                    min-width: 30px;
                    text-align: right;
                    font-weight: 600;
                    font-size: 0.65rem;
                }

                .category-badge {
                    display: inline-block;
                    padding: 2px 10px;
                    border-radius: 30px;
                    font-size: 0.55rem;
                    font-weight: 700;
                }
                .badge-disease { background: #ffebee; color: #c62828; }
                .badge-pest { background: #fff3e0; color: #e65100; }

                /* Text wrapping for long content */
                                .cause-cell, .management-cell {
                    word-break: break-word;
                    overflow-wrap: anywhere;
                    white-space: normal;
                    line-height: 1.55;
                    height: auto;
                    max-width: none;
                }


                /* ===== PDF TABLE SAFETY ===== */
                .table-container,
                .table-scroll,
                table,
                tbody,
                tr,
                td,
                th {
                    max-height: none;
                }

                td img {
                    max-width: 100%;
                }

                .name-cell,
                .category-cell,
                .cause-cell,
                .management-cell {
                    overflow: visible;
                }

                /* ===== SYMPTOMS GRID ===== */
                .symptoms-grid {
                    display: grid;
                    grid-template-columns: repeat(3, 1fr);
                    gap: 6px;
                    margin-top: 4px;
                }
                .symptom-item {
                    padding: 6px 10px;
                    background: #e8f5e9;
                    border-radius: 6px;
                    font-size: 0.75rem;
                    border: 1px solid #c8e6c9;
                }
                .symptom-item strong { color: #1b5e20; }

                /* ===== INFO SECTIONS ===== */
                .info-section {
                    margin-bottom: 12px;
                    padding: 12px 16px;
                    background: #f8fafc;
                    border-radius: 10px;
                    border-left: 4px solid #4caf50;
                }
                .info-section h3 {
                    color: #1b5e20;
                    margin-bottom: 3px;
                    font-size: 0.85rem;
                    font-weight: 700;
                }
                .info-section p {
                    color: #334155;
                    line-height: 1.7;
                    white-space: pre-wrap;
                    font-size: 0.8rem;
                }
                .info-section.danger { border-left-color: #dc2626; }
                .info-section.danger h3 { color: #dc2626; }
                .info-section.primary { border-left-color: #2563eb; }
                .info-section.primary h3 { color: #2563eb; }
                .info-section.additional { border-left-color: #8b5cf6; background: #f5f3ff; }
                .info-section.additional h3 { color: #7c3aed; }

                .ai-advice {
                    background: linear-gradient(135deg, #eff6ff, #dbeafe);
                    border-left: 5px solid #2563eb;
                    padding: 16px 20px;
                    border-radius: 12px;
                    margin: 16px 0;
                }
                .ai-advice h3 { color: #1e40af; margin-bottom: 6px; font-size: 0.9rem; font-weight: 700; }
                .ai-advice p { color: #1e293b; line-height: 1.7; white-space: pre-wrap; font-size: 0.8rem; }

                .disclaimer-box {
                    background: #fffbeb;
                    border: 1px solid #fcd34d;
                    border-radius: 6px;
                    padding: 10px 14px;
                    margin-top: 16px;
                }
                .disclaimer-box .title { font-weight: 700; color: #b45309; font-size: 0.7rem; }
                .disclaimer-box .text { color: #78350f; font-size: 0.65rem; margin-top: 2px; }

                @media (max-width: 768px) {
                    .symptoms-grid { grid-template-columns: 1fr 1fr; }
                    .disease-name { font-size: 1.4rem; }
                    table { font-size: 0.65rem; min-width: 0; }
                    th, td { padding: 5px 4px; }
                }
                @media (max-width: 480px) {
                    .symptoms-grid { grid-template-columns: 1fr; }
                    .disease-name { font-size: 1.1rem; }
                    table { font-size: 0.60rem; min-width: 0; }
                    th, td { padding: 4px 3px; }
                }
            </style>
        </head>
        <body>
            <div class="result-card">
                {% if main_image_data_uri %}
                <div class="main-photo-section">
                    <div class="main-photo-title">📷 Main Photo</div>
                    <img src="{{ main_image_data_uri }}" class="main-photo" alt="Main photo">
                </div>
                {% endif %}

                <div class="result-header">
                    <div class="result-icon">🦠</div>
                    <p style="color:#64748b; font-weight:500; margin:0; font-size:0.8rem;">ခန့်မှန်းရလဒ်</p>
                    <div class="disease-name">{{ prediction }}</div>
                    {% if category %}
                    <span class="category-badge {% if 'ရောဂါ' in category %}badge-disease{% else %}badge-pest{% endif %}">
                        {{ category }}
                    </span>
                    {% endif %}
                    <div class="confidence-section">
                        <p>🎯 ယုံကြည်မှုနှုန်း: <strong>{{ confidence }}%</strong></p>
                        <div class="confidence-bar-container">
                            <div class="confidence-bar {% if confidence >= 70 %}confidence-high{% elif confidence >= 40 %}confidence-medium{% else %}confidence-low{% endif %}"
                                style="width: {{ confidence }}%;">
                                {{ confidence }}%
                            </div>
                        </div>
                    </div>
                </div>

                <h3 class="section-title">📊 ဖြစ်နိုင်ခြေ ရလဒ်များနှင့် ကုသနည်း</h3>
                <div class="table-container">
                    <div class="table-scroll">
                        <table>
                            <thead>
                                <tr>
                                    <th class="rank-cell">#</th>
                                    <th class="image-cell">ပုံ</th>
                                    <th class="name-cell">ရောဂါ/ပိုး</th>
                                    <th class="category-cell">အမျိုးအစား</th>
                                    <th class="confidence-cell">ဖြစ်နိုင်ခြေ</th>
                                    <th class="cause-cell">ဖြစ်ရသည့်အကြောင်း</th>
                                    <th class="management-cell">💊 ကုသနည်း / ဆေး</th>
                                </tr>
                            </thead>
                            <tbody>
                                {{ table_rows|safe }}
                            </tbody>
                        </table>
                    </div>
                </div>

                <h3 class="section-title">📝 ထည့်သွင်းထားသော လက္ခဏာများ</h3>
                <div class="symptoms-grid">
                    {{ symptoms_html|safe }}
                </div>

                {% if additional_symptoms %}
                <div class="info-section additional" style="margin-top:12px;">
                    <h3>📝 ထပ်ဆောင်းလက္ခဏာများ</h3>
                    <p>{{ additional_symptoms }}</p>
                </div>
                {% endif %}

                <div class="info-section danger">
                    <h3>🦠 ဖြစ်ပွားရသည့်အကြောင်း</h3>
                    <p>{{ cause }}</p>
                </div>

                <div class="info-section primary">
                    <h3>💊 အကြံပြုကုသနည်း / ဆေးဝါး</h3>
                    <p>{{ management }}</p>
                </div>

                {% if ai_advice %}
                <div class="ai-advice">
                    <h3>🤖 AI မှ အသေးစိတ် ဆေးညွှန်း</h3>
                    <p>{{ ai_advice }}</p>
                </div>
                {% endif %}

                <div class="disclaimer-box">
                    <div class="title">ℹ️ မှတ်ချက်</div>
                    <div class="text">ဤအချက်အလက်များသည် စပါးစိုက်ပျိုးရေးဆိုင်ရာ သုတေသနများမှ ကောက်နုတ်ထားပါသည်။ ဒေသအလိုက် ပြောင်းလဲမှုများရှိနိုင်ပါသည်။ ဆေးဝါးအသုံးပြုရာတွင် ဆေးညွှန်းအတိုင်း အတိအကျ သုံးစွဲပါ။</div>
                </div>
            </div>
        </body>
        </html>
        """,
        prediction=prediction,
        confidence=confidence,
        top5=top5,
        cause=cause,
        management=management,
        category=category,
        additional_symptoms=additional_symptoms,
        ai_advice=ai_advice,
        table_rows=table_rows,
        symptoms_html=symptoms_html
        )

        # Configure fonts for WeasyPrint
        font_config = FontConfiguration()

        # Generate PDF with proper font configuration
        pdf_bytes = HTML(string=html_content).write_pdf(
            font_config=font_config,
            presentational_hints=True
        )

        response = make_response(pdf_bytes)
        response.headers["Content-Type"] = "application/pdf"
        response.headers["Content-Disposition"] = f"attachment; filename=rice_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        return response

    except ImportError as e:
        return jsonify({"error": f"Missing dependency: {str(e)}. Please install weasyprint: pip install weasyprint"}), 500
    except Exception as e:
        logger.exception("PDF error")
        return jsonify({"error": str(e)}), 500


# ==================== PDF REPORT FROM DATA (FOR HISTORY) ====================
# @app.route("/api/pdf-report-from-data", methods=["POST"])
# def pdf_report_from_data():
#     """Generate PDF from provided data using WeasyPrint with images and scrollable table"""
#     try:
#         from weasyprint import HTML
#         from weasyprint.text.fonts import FontConfiguration
#         from flask import render_template_string
#         import base64
#         import requests
#         import os

#         data = request.get_json() or {}
#         prediction = data.get("prediction", "")
#         confidence = data.get("confidence", 0)
#         top5 = data.get("top5", [])
#         cause = data.get("cause", "")
#         management = data.get("management", "")
#         input_data = data.get("input_data", {})
#         category = data.get("category", "")
#         additional_symptoms = data.get("additional_symptoms", "")

#         if not isinstance(top5, list):
#             top5 = []

#         # Build table rows with images
#         table_rows = ""
#         rank_emojis = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
#         rank_classes = ["rank-1", "rank-2", "rank-3", "rank-other", "rank-other"]

#         for idx, item in enumerate(top5[:5]):
#             if not isinstance(item, dict):
#                 continue
#             name = item.get("name", "Unknown")
#             cat = item.get("category", "")
#             conf = item.get("confidence") or item.get("final_confidence") or item.get("ml_confidence") or 0
#             cause_text = item.get("cause", "အချက်အလက်မရှိပါ")
#             mgmt_text = item.get("management", "အချက်အလက်မရှိပါ")
#             disease_image = item.get("disease_image", "")

#             is_disease = "ရောဂါ" in cat if cat else False
#             badge_class = "badge-disease" if is_disease else "badge-pest"
#             is_best = idx == 0

#             # Handle image - Base64 Encoding
#             img_html = ""
#             if disease_image:
#                 try:
#                     if disease_image.startswith('/static/'):
#                         file_path = os.path.join(BASE_DIR, disease_image.lstrip('/'))
#                         if os.path.exists(file_path):
#                             with open(file_path, 'rb') as f:
#                                 img_data = base64.b64encode(f.read()).decode('utf-8')
#                                 img_html = f'<img src="data:image/jpeg;base64,{img_data}" class="table-disease-img">'
#                     elif disease_image.startswith('http'):
#                         try:
#                             response = requests.get(disease_image, timeout=5)
#                             if response.status_code == 200:
#                                 img_data = base64.b64encode(response.content).decode('utf-8')
#                                 content_type = response.headers.get('content-type', 'image/jpeg')
#                                 img_html = f'<img src="data:{content_type};base64,{img_data}" class="table-disease-img">'
#                         except:
#                             pass
#                 except:
#                     pass

#                 if not img_html:
#                     img_html = '<div class="table-disease-img-placeholder">🖼️</div>'
#             else:
#                 img_html = '<div class="table-disease-img-placeholder">🖼️</div>'

#             if conf >= 70:
#                 bar_color = 'high'
#             elif conf >= 40:
#                 bar_color = 'medium'
#             else:
#                 bar_color = 'low'

#             # ✅ Text ကို အပြည့်အစုံ မဖြတ်တော့ဘဲ ထည့်ထားပါတယ်
#             table_rows += f"""
#             <tr class="{'best-match' if is_best else 'other-match'}">
#                 <td class="rank-cell"><span class="rank-badge {rank_classes[idx]}">{rank_emojis[idx]}</span></td>
#                 <td class="image-cell">{img_html}</td>
#                 <td class="name-cell"><strong>{name}</strong></td>
#                 <td class="category-cell"><span class="category-badge {badge_class}">{cat}</span></td>
#                 <td class="confidence-cell">
#                     <div class="confidence-wrapper">
#                         <div class="mini-bar-container">
#                             <div class="mini-bar {bar_color}" style="width: {conf}%;"></div>
#                         </div>
#                         <span class="confidence-text">{conf}%</span>
#                     </div>
#                 </td>
#                 <td class="cause-cell">{cause_text}</td>
#                 <td class="management-cell">{mgmt_text}</td>
#             </tr>
#             """

#         if not table_rows:
#             is_disease = "ရောဂါ" in category if category else False
#             badge_class = "badge-disease" if is_disease else "badge-pest"
#             main_img_html = ""
#             image_url = data.get("image_url", "")
#             if image_url:
#                 try:
#                     if image_url.startswith('/static/'):
#                         file_path = os.path.join(BASE_DIR, image_url.lstrip('/'))
#                         if os.path.exists(file_path):
#                             with open(file_path, 'rb') as f:
#                                 img_data = base64.b64encode(f.read()).decode('utf-8')
#                                 main_img_html = f'<img src="data:image/jpeg;base64,{img_data}" class="table-disease-img">'
#                 except:
#                     pass
#             if not main_img_html:
#                 main_img_html = '<div class="table-disease-img-placeholder">🖼️</div>'

#             if confidence >= 70:
#                 bar_color = 'high'
#             elif confidence >= 40:
#                 bar_color = 'medium'
#             else:
#                 bar_color = 'low'

#             table_rows = f"""
#             <tr class="best-match">
#                 <td class="rank-cell"><span class="rank-badge rank-1">🥇</span></td>
#                 <td class="image-cell">{main_img_html}</td>
#                 <td class="name-cell"><strong>{prediction}</strong></td>
#                 <td class="category-cell"><span class="category-badge {badge_class}">{category}</span></td>
#                 <td class="confidence-cell">
#                     <div class="confidence-wrapper">
#                         <div class="mini-bar-container">
#                             <div class="mini-bar {bar_color}" style="width: {confidence}%;"></div>
#                         </div>
#                         <span class="confidence-text">{confidence}%</span>
#                     </div>
#                 </td>
#                 <td class="cause-cell">{cause}</td>
#                 <td class="management-cell">{management}</td>
#             </tr>
#             """

#         # Build symptoms
#         symptoms_html = ""
#         symptom_items = [
#             ("🍃 အရွက်", input_data.get("leaf_color", "N/A")),
#             ("🔵 အကွက်ပုံစံ", input_data.get("spot_shape", "N/A")),
#             ("🎨 အကွက်အရောင်", input_data.get("spot_color", "N/A")),
#             ("🍂 ခြောက်ခြင်း", input_data.get("leaf_drying", "N/A")),
#             ("🌱 ပင်စည်", input_data.get("stem_condition", "N/A")),
#             ("🌾 အနှံ", input_data.get("panicle_condition", "N/A")),
#             ("📈 အဆင့်", input_data.get("growth_stage", "N/A")),
#             ("🌤️ ရာသီဥတု", input_data.get("weather_condition", "N/A")),
#             ("📋 လက္ခဏာ", input_data.get("symptom_description", "N/A")[:40] + ("..." if len(str(input_data.get("symptom_description", ""))) > 40 else ""))
#         ]

#         for label, value in symptom_items:
#             symptoms_html += f'<div class="symptom-item">{label}: <strong>{value}</strong></div>'

#         html_content = render_template_string("""
#         <!DOCTYPE html>
#         <html>
#         <head>
#             <meta charset="utf-8">
#             <title>Rice Disease Report</title>
#             <style>
#                 @page { size: A4; margin: 1cm; }
#                 * { margin: 0; padding: 0; box-sizing: border-box; }
#                 body {
#                     font-family: 'Pyidaungsu', 'Noto Sans Myanmar', 'Myanmar Text', 'Microsoft Sans Serif', sans-serif;
#                     background: white;
#                     padding: 0;
#                     max-width: 1100px;
#                     margin: 0 auto;
#                     color: #1e293b;
#                     font-size: 11px;
#                     line-height: 1.5;
#                 }
#                 .result-card { background: white; border-radius: 20px; padding: 25px; border: 1px solid #e2e8f0; }
#                 .result-header {
#                     text-align: center;
#                     padding: 20px 15px;
#                     background: linear-gradient(135deg, #e8f5e9, #c8e6c9);
#                     border-radius: 16px;
#                     margin-bottom: 20px;
#                     border: 2px solid #4caf50;
#                 }
#                 .result-header .result-icon { font-size: 2rem; }
#                 .disease-name { font-size: 1.8rem; color: #1b5e20; font-weight: 800; margin: 4px 0; }
#                 .category-badge { display: inline-block; padding: 3px 16px; border-radius: 30px; font-size: 0.7rem; font-weight: 700; margin: 2px; }
#                 .badge-disease { background: #ffebee; color: #c62828; }
#                 .badge-pest { background: #fff3e0; color: #e65100; }
#                 .confidence-section { margin-top: 10px; }
#                 .confidence-section p { color: #64748b; font-weight: 500; margin-bottom: 3px; font-size: 0.85rem; }
#                 .confidence-bar-container { background: #e2e8f0; border-radius: 40px; height: 30px; overflow: hidden; max-width: 300px; margin: 0 auto; }
#                 .confidence-bar { height: 100%; border-radius: 40px; display: flex; align-items: center; justify-content: center; color: white; font-weight: 700; font-size: 0.8rem; }
#                 .confidence-high { background: linear-gradient(90deg, #2e7d32, #4caf50); }
#                 .confidence-medium { background: linear-gradient(90deg, #f57c00, #ff9800); }
#                 .confidence-low { background: linear-gradient(90deg, #c62828, #f44336); }
#                 .section-title { font-size: 1.1rem; color: #1b5e20; margin: 20px 0 10px 0; padding-bottom: 8px; border-bottom: 3px solid #e8f5e9; display: flex; align-items: center; gap: 8px; font-weight: 700; }

#                 /* ===== TABLE STYLES ===== */
#                 .table-container { border-radius: 10px; border: 1px solid #e2e8f0; width: 100%; overflow: hidden; margin: 8px 0; }
#                 .table-scroll { overflow-x: auto; overflow-y: auto; max-height: 500px; }
#                 table { width: 100%; border-collapse: collapse; font-size: 0.65rem; min-width: 800px; table-layout: auto; }
#                 thead { position: sticky; top: 0; z-index: 10; }
#                 th { background: linear-gradient(135deg, #1b5e20, #2e7d32); color: white; padding: 8px 6px; text-align: left; font-weight: 600; white-space: nowrap; font-size: 0.7rem; border: 1px solid #1b5e20; }
#                 td { padding: 6px 6px; border-bottom: 1px solid #e8f0e8; color: #1e293b; vertical-align: middle; border: 1px solid #e8f0e8; word-break: break-word; white-space: pre-wrap; }
#                 tr.best-match { background: #dcfce7; }
#                 tr.best-match td:first-child { border-left: 3px solid #2e7d32; }

#                 /* Column widths */
#                 .rank-cell { width: 4%; text-align: center; }
#                 .image-cell { width: 7%; text-align: center; }
#                 .name-cell { width: 14%; }
#                 .category-cell { width: 9%; }
#                 .confidence-cell { width: 10%; }
#                 .cause-cell { width: 26%; }
#                 .management-cell { width: 30%; }

#                 /* Table elements */
#                 .rank-badge { display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 24px; border-radius: 50%; font-weight: 700; font-size: 0.7rem; }
#                 .rank-1 { background: #ffd700; color: #7c6a00; }
#                 .rank-2 { background: #c0c0c0; color: #555; }
#                 .rank-3 { background: #cd7f32; color: #fff; }
#                 .rank-other { background: #e8f5e9; color: #2e7d32; }

#                 /* ✅ Base64 ပုံတွေ ပေါ်ဖို့ */
#                 .table-disease-img { width: 40px; height: 40px; object-fit: cover; border-radius: 8px; border: 2px solid #e8f5e9; }
#                 .table-disease-img-placeholder { width: 40px; height: 40px; border-radius: 8px; background: #f1f5f9; border: 2px dashed #cbd5e1; display: flex; align-items: center; justify-content: center; font-size: 1.2rem; color: #94a3b8; margin: 0 auto; }

#                 .confidence-wrapper { display: flex; align-items: center; gap: 6px; }
#                 .mini-bar-container { background: #e2e8f0; border-radius: 20px; height: 14px; overflow: hidden; flex: 1; min-width: 50px; }
#                 .mini-bar { height: 100%; border-radius: 20px; }
#                 .mini-bar.high { background: linear-gradient(90deg, #2e7d32, #4caf50); }
#                 .mini-bar.medium { background: linear-gradient(90deg, #f57c00, #ff9800); }
#                 .mini-bar.low { background: linear-gradient(90deg, #c62828, #f44336); }
#                 .confidence-text { min-width: 30px; text-align: right; font-weight: 600; font-size: 0.65rem; }

#                 .category-badge { display: inline-block; padding: 2px 10px; border-radius: 30px; font-size: 0.55rem; font-weight: 700; }
#                 .badge-disease { background: #ffebee; color: #c62828; }
#                 .badge-pest { background: #fff3e0; color: #e65100; }

#                 /* ✅ Text အပြည့်အစုံ မြင်ရဖို့ */
#                 .cause-cell, .management-cell { word-break: break-word; white-space: pre-wrap; line-height: 1.4; max-width: 250px; }

#                 .symptoms-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 4px; }
#                 .symptom-item { padding: 6px 10px; background: #e8f5e9; border-radius: 6px; font-size: 0.75rem; border: 1px solid #c8e6c9; }
#                 .symptom-item strong { color: #1b5e20; }

#                 .info-section { margin-bottom: 12px; padding: 12px 16px; background: #f8fafc; border-radius: 10px; border-left: 4px solid #4caf50; }
#                 .info-section h3 { color: #1b5e20; margin-bottom: 3px; font-size: 0.85rem; font-weight: 700; }
#                 .info-section p { color: #334155; line-height: 1.7; white-space: pre-wrap; font-size: 0.8rem; }
#                 .info-section.danger { border-left-color: #dc2626; }
#                 .info-section.danger h3 { color: #dc2626; }
#                 .info-section.primary { border-left-color: #2563eb; }
#                 .info-section.primary h3 { color: #2563eb; }
#                 .info-section.additional { border-left-color: #8b5cf6; background: #f5f3ff; }
#                 .info-section.additional h3 { color: #7c3aed; }

#                 .disclaimer-box { background: #fffbeb; border: 1px solid #fcd34d; border-radius: 6px; padding: 10px 14px; margin-top: 16px; }
#                 .disclaimer-box .title { font-weight: 700; color: #b45309; font-size: 0.7rem; }
#                 .disclaimer-box .text { color: #78350f; font-size: 0.65rem; margin-top: 2px; }

#                 @media (max-width: 768px) {
#                     .symptoms-grid { grid-template-columns: 1fr 1fr; }
#                     .disease-name { font-size: 1.4rem; }
#                     table { font-size: 0.55rem; min-width: 650px; }
#                     th, td { padding: 4px 4px; }
#                 }
#                 @media (max-width: 480px) {
#                     .symptoms-grid { grid-template-columns: 1fr; }
#                     .disease-name { font-size: 1.1rem; }
#                     table { font-size: 0.5rem; min-width: 550px; }
#                     th, td { padding: 3px 3px; }
#                 }
#             </style>
#         </head>
#         <body>
#             <div class="result-card">
#                 <div class="result-header">
#                     <div class="result-icon">🦠</div>
#                     <p style="color:#64748b; font-weight:500; margin:0; font-size:0.8rem;">ခန့်မှန်းရလဒ်</p>
#                     <div class="disease-name">{{ prediction }}</div>
#                     {% if category %}
#                     <span class="category-badge {% if 'ရောဂါ' in category %}badge-disease{% else %}badge-pest{% endif %}">{{ category }}</span>
#                     {% endif %}
#                     <div class="confidence-section">
#                         <p>🎯 ယုံကြည်မှုနှုန်း: <strong>{{ confidence }}%</strong></p>
#                         <div class="confidence-bar-container">
#                             <div class="confidence-bar {% if confidence >= 70 %}confidence-high{% elif confidence >= 40 %}confidence-medium{% else %}confidence-low{% endif %}" style="width: {{ confidence }}%;">{{ confidence }}%</div>
#                         </div>
#                     </div>
#                 </div>

#                 <h3 class="section-title">📊 ဖြစ်နိုင်ခြေ ရလဒ်များနှင့် ကုသနည်း</h3>
#                 <div class="table-container">
#                     <div class="table-scroll">
#                         <table>
#                             <thead>
#                                 <tr>
#                                     <th class="rank-cell">#</th>
#                                     <th class="image-cell">ပုံ</th>
#                                     <th class="name-cell">ရောဂါ/ပိုး</th>
#                                     <th class="category-cell">အမျိုးအစား</th>
#                                     <th class="confidence-cell">ဖြစ်နိုင်ခြေ</th>
#                                     <th class="cause-cell">ဖြစ်ရသည့်အကြောင်း</th>
#                                     <th class="management-cell">💊 ကုသနည်း / ဆေး</th>
#                                 </tr>
#                             </thead>
#                             <tbody>
#                                 {{ table_rows|safe }}
#                             </tbody>
#                         </table>
#                     </div>
#                 </div>

#                 <h3 class="section-title">📝 ထည့်သွင်းထားသော လက္ခဏာများ</h3>
#                 <div class="symptoms-grid">{{ symptoms_html|safe }}</div>

#                 {% if additional_symptoms %}
#                 <div class="info-section additional" style="margin-top:12px;">
#                     <h3>📝 ထပ်ဆောင်းလက္ခဏာများ</h3>
#                     <p>{{ additional_symptoms }}</p>
#                 </div>
#                 {% endif %}

#                 <div class="info-section danger">
#                     <h3>🦠 ဖြစ်ပွားရသည့်အကြောင်း</h3>
#                     <p>{{ cause }}</p>
#                 </div>

#                 <div class="info-section primary">
#                     <h3>💊 အကြံပြုကုသနည်း / ဆေးဝါး</h3>
#                     <p>{{ management }}</p>
#                 </div>

#                 <div class="disclaimer-box">
#                     <div class="title">ℹ️ မှတ်ချက်</div>
#                     <div class="text">ဤအချက်အလက်များသည် စပါးစိုက်ပျိုးရေးဆိုင်ရာ သုတေသနများမှ ကောက်နုတ်ထားပါသည်။ ဒေသအလိုက် ပြောင်းလဲမှုများရှိနိုင်ပါသည်။ ဆေးဝါးအသုံးပြုရာတွင် ဆေးညွှန်းအတိုင်း အတိအကျ သုံးစွဲပါ။</div>
#                 </div>
#             </div>
#         </body>
#         </html>
#         """,
#         prediction=prediction,
#         confidence=confidence,
#         top5=top5,
#         cause=cause,
#         management=management,
#         category=category,
#         additional_symptoms=additional_symptoms,
#         table_rows=table_rows,
#         symptoms_html=symptoms_html
#         )

#         font_config = FontConfiguration()
#         pdf_bytes = HTML(string=html_content).write_pdf(
#             font_config=font_config,
#             presentational_hints=True
#         )

#         response = make_response(pdf_bytes)
#         response.headers["Content-Type"] = "application/pdf"
#         response.headers["Content-Disposition"] = f"attachment; filename=rice_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
#         return response

#     except ImportError:
#         return jsonify({"error": "Please install weasyprint: pip install weasyprint"}), 500
#     except Exception as e:
#         logger.exception("PDF from data error")
#         return jsonify({"error": str(e)}), 500


# ==================== HISTORY ROUTE (Full Page) ====================
@app.route("/history")
def history():
    if "user_id" not in session:
        flash("ကျေးဇူးပြု၍ ဝင်ရောက်ပါ။", "error")
        return redirect(url_for("login"))

    # Database ထဲက history အကုန်လုံးကို ဆွဲထုတ်မယ်
    # ဒါပေမယ့် user_id ကို Filter ခံထားတဲ့အတွက် သူ့ Data ပဲ ပြန်ရပါမယ်
    history_data = get_disease_history(session["user_id"])

    return render_template("history.html", history=history_data)

# ==================== GET HISTORY WITH FULL PREDICTIONS API ====================
@app.route('/api/history/<int:history_id>/full')
def get_history_full_data(history_id):
    """Get full prediction data for a history record"""
    if "user_id" not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    from models import get_disease_history_by_id, get_disease_image
    record = get_disease_history_by_id(history_id, session["user_id"])

    if not record:
        return jsonify({'error': 'Record not found'}), 404

    top5 = session.get("top5", [])

    if not top5:
        top5 = [{
            'name': record.get('disease_name', ''),
            'category': record.get('category', ''),
            'final_confidence': record.get('confidence', 0),
            'ml_confidence': record.get('confidence', 0),
            'cause': record.get('cause', ''),
            'management': record.get('treatment', ''),
            'symptom_match': True,
            'matched_words': [],
            'boost_amount': 0,
            'penalty_amount': 0,
            'disease_image': get_disease_image(record.get('disease_name', ''))
        }]
    else:
        # Add disease images to each item
        for item in top5:
            item['disease_image'] = get_disease_image(item.get('name', ''))

    return jsonify({
        'record': dict(record),
        'top5': top5
    })

# ==================== VIEW SINGLE HISTORY ROUTE (FROM DATABASE) ====================
@app.route("/history/<int:history_id>")
def view_history_result(history_id):
    if "user_id" not in session:
        flash("ကျေးဇူးပြု၍ ဝင်ရောက်ပါ။", "error")
        return redirect(url_for("login"))

    from models import get_disease_history_by_id, get_disease_image
    record = get_disease_history_by_id(history_id, session["user_id"])

    if not record:
        flash("မှတ်တမ်းကို ရှာမတွေ့ပါ။", "error")
        return redirect(url_for("history"))

    # Get the image URL for the disease
    image_url = get_disease_image(record.get('disease_name', ''))

    # =============================================================
    # 🔥 FIX: Top 5 ကို Database ထဲက သိမ်းထားတဲ့ Data နဲ့ ပြန်တည်ဆောက်မယ်
    # session ကို အားမကိုးတော့ဘူး
    # =============================================================
    top5 = []

    # 1. ပထမဆုံး လက်ရှိ record ကို ထည့်မယ်
    main_item = {
        'name': record.get('disease_name', ''),
        'category': record.get('category', ''),
        'final_confidence': record.get('confidence', 0),
        'ml_confidence': record.get('confidence', 0),
        'cause': record.get('cause', 'အချက်အလက်မရှိပါ'),
        'management': record.get('treatment', 'အချက်အလက်မရှိပါ'),
        'symptom_match': True,
        'matched_words': [],
        'boost_amount': 0,
        'penalty_amount': 0,
        'disease_image': get_disease_image(record.get('disease_name', ''))
    }
    top5.append(main_item)

    # 2. အခြား ဖြစ်နိုင်ခြေရှိတဲ့ ရောဂါ/ပိုးတွေကို knowledge base ထဲက ရှာပြီး ထည့်မယ်
    #    (စုစုပေါင်း 5 ခုပြည့်အောင်)

    # Record ရဲ့ disease_name ကို အခြေခံပြီး အခြား ဆက်စပ်ရောဂါတွေကို ရှာမယ်
    main_disease = record.get('disease_name', '')

    # Disease info ထဲက အားလုံးကို လှည့်ပြီး ဆက်စပ်မှုရှိသလား စစ်မယ်
    other_candidates = []

    # ✅ IMPORTANT: chatbot_kb ကို ဒီနေရာမှာ သုံးမယ် (app.py ထဲမှာ ရှိပြီးသား)
    for disease_name, info in chatbot_kb.get("ရောဂါ", {}).items():
        if disease_name == main_disease:
            continue  # ကိုယ်တိုင်ကို ကျော်မယ်

        # ဆက်စပ်မှုရှိမရှိ စစ်မယ် (ဥပမာ - တူညီတဲ့ စကားလုံးတွေပါရင်)
        is_related = False
        main_keywords = chatbot_kb.get("ရောဂါ", {}).get(main_disease, {}).get("keywords", [])
        other_keywords = info.get("keywords", [])

        # ဆက်စပ်မှုရှိရင် ထည့်မယ်
        for kw in main_keywords:
            for okw in other_keywords:
                if kw and okw and (kw in okw or okw in kw):
                    is_related = True
                    break
            if is_related:
                break

        # ဆက်စပ်မှုရှိရင် သို့မဟုတ် category တူရင် ထည့်မယ်
        if is_related or info.get("category") == record.get("category"):
            other_candidates.append({
                'name': disease_name,
                'category': info.get("category", ""),
                'cause': info.get("cause", "အချက်အလက်မရှိပါ"),
                'management': info.get("treatment", "အချက်အလက်မရှိပါ"),
                'pesticides': info.get("pesticides", ""),
                'final_confidence': 0,  # ယုံကြည်မှုနှုန်း မရှိလို့ 0 ပေးထား
                'ml_confidence': 0,
                'symptom_match': False,
                'matched_words': [],
                'boost_amount': 0,
                'penalty_amount': 0,
                'disease_image': get_disease_image(disease_name)
            })

    # ဆက်စပ်တဲ့ ရောဂါတွေကို top5 ထဲ ထည့်မယ် (၅ခုပြည့်အောင်)
    for candidate in other_candidates[:4]:  # စုစုပေါင်း 5 ခုဖြစ်အောင် (main + 4)
        if len(top5) >= 5:
            break
        top5.append(candidate)

    # 3. ဆက်စပ်ရောဂါ မလုံလောက်ရင် ကျန်တဲ့ နေရာတွေကို ရောဂါအမည်တွေနဲ့ ဖြည့်မယ်
    all_diseases = list(chatbot_kb.get("ရောဂါ", {}).keys())
    for disease_name in all_diseases:
        if len(top5) >= 5:
            break
        if disease_name != main_disease and disease_name not in [t['name'] for t in top5]:
            info = chatbot_kb.get("ရောဂါ", {}).get(disease_name, {})
            top5.append({
                'name': disease_name,
                'category': info.get("category", ""),
                'cause': info.get("cause", "အချက်အလက်မရှိပါ"),
                'management': info.get("treatment", "အချက်အလက်မရှိပါ"),
                'pesticides': info.get("pesticides", ""),
                'final_confidence': 0,
                'ml_confidence': 0,
                'symptom_match': False,
                'matched_words': [],
                'boost_amount': 0,
                'penalty_amount': 0,
                'disease_image': get_disease_image(disease_name)
            })

    return render_template(
        "view_history.html",
        record=record,
        image_url=image_url,
        top5=top5,  # ✅ သေချာပြီး top5 ကို ပို့ပေးမယ်
        get_disease_image=get_disease_image
    )


# ==================== DELETE HISTORY API ROUTE ====================
@app.route("/api/history/delete/<int:history_id>", methods=["DELETE"])
def delete_history_api(history_id):
    if "user_id" not in session:
        return jsonify({"success": False, "error": "Unauthorized"}), 401

    from models import delete_disease_history
    if delete_disease_history(history_id, session["user_id"]):
        return jsonify({"success": True})
    else:
        return jsonify({"success": False, "error": "Not found or unauthorized"}), 403

# ==================== ANALYSIS ROUTE ====================
@app.route("/analysis")
def analysis():
    return render_template("analysis.html")

# ==================== CHATBOT PAGE ROUTE ====================
@app.route("/chatbot")
def chatbot():
    return render_template("chatbot.html")

# ==================== CHAT API ====================
@app.route("/api/chat", methods=["POST"])
def chat_api():
    """
    Main chat API endpoint with improved disease/pest matching
    Supports:
    - Keyword matching (disease names, pest names)
    - Symptom-based matching
    - Intent-based responses (symptoms, treatment, prevention, cause)
    - AI fallback (OpenRouter, Claude, Gemini)
    - Session history saving
    """
    try:
        # Get and validate user message
        data = request.get_json(silent=True) or {}
        raw_message = str(data.get("message", "")).strip()

        if not raw_message:
            return jsonify({
                "response": "ကျေးဇူးပြု၍ မေးခွန်းရိုက်ထည့်ပါ။",
                "source": "system"
            })

        # Normalize message for processing
        user_message = normalize_text(raw_message)

        # Detect intent (greeting, symptoms, treatment, prevention, cause, cultivation, general)
        intent = detect_intent(user_message)

        # Handle greeting separately
        if intent == "greeting":
            return jsonify({
                "response": "မင်္ဂလာပါ 🌾\n\nစပါးရောဂါ၊ ဖျက်ပိုး၊ လက္ခဏာ၊ ကာကွယ်နည်း၊ ကုသနည်းတွေ မေးနိုင်ပါတယ်။\n\n"
                           "📌 မေးမြန်းနိုင်သော အကြောင်းအရာများ:\n"
                           "• ရောဂါ/ပိုး အမည်နှင့် လက္ခဏာများ 🦠\n"
                           "• ကုသနည်းနှင့် ဆေးဝါးများ 💊\n"
                           "• ကာကွယ်နည်းများ 🛡️\n"
                           "• ဖြစ်ပွားရသည့် အကြောင်းအရင်း 🔬\n"
                           "• စိုက်ပျိုးနည်းနှင့် မြေဩဇာ 🌾",
                "source": "system"
            })

        # Check if question is rice-related
        if not is_rice_related(user_message):
            return jsonify({
                "response": "ကျွန်တော်က စပါးရောဂါနှင့် ဖျက်ပိုးဆိုင်ရာ အကြောင်းအရာများကိုသာ ဖြေဆိုပေးနိုင်ပါသည်။\n\n"
                           "📌 မေးမြန်းနိုင်သော အကြောင်းအရာများ:\n"
                           "• စပါးရောဂါများ 🦠\n"
                           "• ဖျက်ပိုးများ 🐛\n"
                           "• စိုက်ပျိုးနည်းများ 🌾\n"
                           "• မြေဩဇာနှင့် ရေစီမံခန့်ခွဲမှု 💧",
                "source": "system"
            })

        # =============================================
        # STEP 1: Try to find disease/pest by keyword
        # =============================================
        entity, score, match_type = find_entity(user_message)

        # =============================================
        # STEP 2: If keyword match fails, try symptom-based search
        # =============================================
        if not entity or score < 50:
            symptom_match, symptom_score = search_by_symptoms(user_message)
            if symptom_match and symptom_score > score:
                entity = symptom_match
                score = symptom_score
                match_type = "symptom"

        # =============================================
        # STEP 3: If we found a match, build response
        # =============================================
        if entity and entity in chatbot_kb.get("ရောဂါ", {}):
            kb_info = chatbot_kb["ရောဂါ"][entity]

            # Build response based on intent and user message
            response = build_response(entity, kb_info, intent, user_message)

            # Add symptom match note if applicable
            if match_type == "symptom":
                response += "\n\n💡 *သင်ဖော်ပြခဲ့သော လက္ခဏာများအပေါ် အခြေခံ၍ ဤရောဂါဖြစ်နိုင်ခြေကို တွေ့ရှိပါသည်။*"

            # Save to database if logged in
            if "user_id" in session:
                save_chat_message(
                    session["user_id"],
                    raw_message,
                    response,
                    intent=intent,
                    source="local"
                )

            # Try to enhance with AI (optional, still returns local if AI fails)
            info = {
                "name": entity,
                "symptoms": kb_info.get("symptoms", ""),
                "cause": kb_info.get("cause", ""),
                "treatment": kb_info.get("treatment", ""),
                "pesticides": kb_info.get("pesticides", "")
            }

            ai_result = call_ai(user_message, context=[info])
            if ai_result:
                # If AI provides better response, use it but keep the match info
                return jsonify({
                    "response": ai_result["reply"],
                    "source": ai_result["provider"],
                    "match": entity,
                    "score": score,
                    "match_type": match_type
                })

            # Return local knowledge base response
            return jsonify({
                "response": response,
                "source": "local",
                "match": entity,
                "score": score,
                "match_type": match_type
            })

        # =============================================
        # STEP 4: Check general topics (cultivation, fertilizer, water, etc.)
        # =============================================
        for topic, answer in chatbot_kb.get("အထွေထွေ", {}).items():
            topic_norm = normalize_text(topic)
            if fuzz and fuzz.partial_ratio(topic_norm, user_message) >= 45:
                response = f"📝 **{topic}**\n\n{answer}"

                if "user_id" in session:
                    save_chat_message(
                        session["user_id"],
                        raw_message,
                        response,
                        intent=intent,
                        source="general"
                    )

                return jsonify({
                    "response": response,
                    "source": "general",
                    "topic": topic
                })

        # =============================================
        # STEP 5: AI Fallback - Try all AI providers
        # =============================================
        ai_result = call_ai(user_message)
        if ai_result:
            response = ai_result["reply"]

            # Save to database if logged in
            if "user_id" in session:
                save_chat_message(
                    session["user_id"],
                    raw_message,
                    response,
                    intent=intent,
                    source=ai_result["provider"]
                )

            return jsonify({
                "response": response,
                "source": ai_result["provider"]
            })

        # =============================================
        # STEP 6: System Fallback (when nothing else works)
        # =============================================
        # Try to extract keywords from message to suggest possible diseases
        suggested = find_possible_diseases(user_message)

        fallback_response = "ဒီမေးခွန်းအတွက် အခုလောလောဆယ် အဖြေမထုတ်နိုင်သေးပါဘူး။ 😔\n\n"
        fallback_response += "📌 ကျေးဇူးပြု၍ အောက်ပါအတိုင်း မေးမြန်းနိုင်ပါတယ်:\n"
        fallback_response += "• ရောဂါအမည် (ဥပမာ - ရွက်ညိုပြောက်ရောဂါ)\n"
        fallback_response += "• လက္ခဏာများ (ဥပမာ - ရွက်ပေါ်မှာ အညိုပြောက်တွေပေါ်နေတယ်)\n"
        fallback_response += "• ကုသနည်း (ဥပမာ - ရွက်ညိုပြောက်ရောဂါ ကုသနည်း)\n"

        if suggested:
            fallback_response += f"\n💡 သင်မေးသော '{raw_message[:30]}...' နှင့် ဆက်စပ်သော ရောဂါများ:\n"
            for s in suggested[:3]:
                fallback_response += f"• {s}\n"
            fallback_response += "\nအထက်ပါ ရောဂါအမည်များကို ရိုက်ထည့်ပြီး မေးမြန်းနိုင်ပါတယ်။"

        return jsonify({
            "response": fallback_response,
            "source": "system",
            "suggested": suggested[:3] if suggested else []
        })

    except Exception as e:
        logger.exception("Chat API error")
        return jsonify({
            "response": "Chatbot မှာ အမှားဖြစ်သွားပါတယ်။ ကျေးဇူးပြု၍ ထပ်မံကြိုးစားပါ။ 🙏",
            "source": "error",
            "error": str(e)
        }), 500
# ============================================================
# PRIVATE CHAT ROUTES
# ============================================================

@app.route('/private-chat')
def private_chat():
    """Private chat page"""
    if 'user_id' not in session:
        flash('ကျေးဇူးပြု၍ ဝင်ရောက်ပါ။', 'error')
        return redirect(url_for('login'))

    unread_count = get_private_unread_count(session['user_id'])

    return render_template('private_chat.html', unread_count=unread_count)

@app.route('/api/private-chat/rooms')
def api_get_private_rooms():
    """Get all private chat rooms for current user"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    rooms = get_private_rooms(session['user_id'])
    rooms_list = []

    for room in rooms:
        participants = get_room_participants(room['id'], session['user_id'])

        participant_info = []
        for p in participants:
            participant_info.append({
                'id': p['id'],
                'username': p['username'],
                'full_name': p['full_name'] or p['username']
            })

        rooms_list.append({
            'id': room['id'],
            'room_name': room['room_name'] or 'Chat',
            'participants': participant_info,
            'participant_count': room['participant_count'] or 0,
            'unread_count': room['unread_count'] or 0,
            'last_message': room['last_message'] or '',
            'last_sender_id': room['last_sender_id'],
            'last_message_time': room['last_message_time'] or room['created_at'],
            'created_at': room['created_at']
        })

    return jsonify(rooms_list)

@app.route('/api/private-chat/all-users')
def api_get_all_users():
    """Get all users except current"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    conn = get_db_connection()
    users = conn.execute('''
        SELECT id, username, full_name
        FROM users
        WHERE id != ?
        ORDER BY username ASC
    ''', (session['user_id'],)).fetchall()
    conn.close()

    users_list = []
    for user in users:
        users_list.append({
            'id': user['id'],
            'username': user['username'],
            'full_name': user['full_name'] or user['username']
        })

    return jsonify(users_list)

@app.route('/api/private-chat/room/<int:room_id>/messages')
def api_get_room_messages(room_id):
    """Get messages for a room"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    limit = request.args.get('limit', 50, type=int)
    before_id = request.args.get('before_id', type=int)

    messages = get_room_messages(room_id, session['user_id'], limit, before_id)

    messages_list = []
    for msg in messages:
        messages_list.append({
            'id': msg['id'],
            'user_id': msg['user_id'],
            'username': msg['username'],
            'full_name': msg['full_name'] or msg['username'],
            'message': msg['message'],
            'image_url': msg['image_url'],
            'is_read': msg['is_read'],
            'created_at': msg['created_at'],
            'is_own': msg['user_id'] == session['user_id']
        })

    return jsonify(messages_list)

@app.route('/api/private-chat/send', methods=['POST'])
def api_send_private_message():
    """Send a private message"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    receiver_id = data.get('receiver_id')
    message = data.get('message', '').strip()
    image_url = data.get('image_url', '')

    if not receiver_id:
        return jsonify({'error': 'Receiver ID required'}), 400

    if not message and not image_url:
        return jsonify({'error': 'Message or image required'}), 400

    # Check if receiver exists
    receiver = get_user_by_id(receiver_id)
    if not receiver:
        return jsonify({'error': 'User not found'}), 404

    # Get or create room
    room_id = get_or_create_private_room(session['user_id'], receiver_id)

    # Send message
    msg_id = send_private_message(room_id, session['user_id'], message, image_url)

    if msg_id:
        # Get user info for response
        user = get_user_by_id(session['user_id'])

        return jsonify({
            'success': True,
            'message_id': msg_id,
            'room_id': room_id,
            'message': {
                'id': msg_id,
                'user_id': session['user_id'],
                'username': session.get('username', ''),
                'full_name': session.get('full_name', user['full_name'] if user else ''),
                'message': message,
                'image_url': image_url,
                'is_read': 0,
                'created_at': datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S'),
                'is_own': True
            }
        })
    else:
        return jsonify({'error': 'Failed to send message'}), 500

@app.route('/api/private-chat/unread-count')
def api_get_private_unread_count():
    """Get unread message count for current user"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    count = get_private_unread_count(session['user_id'])
    return jsonify({'unread_count': count})

@app.route('/api/private-chat/start', methods=['POST'])
def api_start_private_chat():
    """Start a new private chat with a user"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    other_user_id = data.get('user_id')

    if not other_user_id:
        return jsonify({'error': 'User ID required'}), 400

    # Check if user exists
    other_user = get_user_by_id(other_user_id)
    if not other_user:
        return jsonify({'error': 'User not found'}), 404

    # Get or create room
    room_id = get_or_create_private_room(session['user_id'], other_user_id)

    return jsonify({
        'success': True,
        'room_id': room_id,
        'other_user': {
            'id': other_user['id'],
            'username': other_user['username'],
            'full_name': other_user['full_name'] or other_user['username']
        }
    })

# ============================================================
# PRIVATE CHAT - ADDITIONAL ROUTES
# ============================================================

@app.route('/api/private-chat/mark-seen', methods=['POST'])
def api_mark_messages_seen():
    """Mark all messages in a room as seen"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    room_id = data.get('room_id')

    if not room_id:
        return jsonify({'error': 'Room ID required'}), 400

    if mark_room_messages_as_read(room_id, session['user_id']):
        return jsonify({'success': True})
    else:
        return jsonify({'error': 'Failed to mark messages as read'}), 500

@app.route('/api/private-chat/messages', methods=['DELETE'])
def api_delete_private_messages():
    """Delete multiple private messages"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    message_ids = data.get('message_ids', [])

    if not message_ids or not isinstance(message_ids, list):
        return jsonify({'error': 'Invalid message IDs'}), 400

    deleted_ids = []
    failed_ids = []

    for message_id in message_ids:
        if delete_private_message(message_id, session['user_id']):
            deleted_ids.append(message_id)
        else:
            failed_ids.append(message_id)

    return jsonify({
        'success': True,
        'deleted_ids': deleted_ids,
        'failed_ids': failed_ids,
        'total': len(deleted_ids)
    })
# ============================================================
# CONTEXT PROCESSOR - Add to templates
# ============================================================

@app.context_processor
def inject_private_unread():
    """Inject private message unread count into all templates"""
    if 'user_id' in session:
        count = get_private_unread_count(session['user_id'])
        return {'private_unread_count': count}
    return {'private_unread_count': 0}

# ============================================================
# HELPER FUNCTIONS FOR chat_api()
# ============================================================

def find_entity(message):
    """
    Find matching disease/pest with improved scoring algorithm

    Returns:
        tuple: (entity_name, score, match_type)
        match_type: "keyword", "partial", "symptom", "none"
    """
    msg = normalize_text(message)
    best_name = None
    best_score = 0
    best_match_type = "none"

    # Split message into words for better matching
    words = [w for w in msg.split() if len(w) > 2]

    for disease, info in chatbot_kb.get("ရောဂါ", {}).items():
        disease_score = 0
        matched_keywords = []
        disease_norm = normalize_text(disease)

        # CHECK 1: Disease name appears exactly
        if disease_norm in msg:
            disease_score += 200
            matched_keywords.append(disease)

        # CHECK 2: Check each keyword
        for kw in info.get("keywords", []):
            kw_norm = normalize_text(kw)

            # Exact keyword match (highest score)
            if kw_norm in msg:
                disease_score += 80
                matched_keywords.append(kw)
            # Word appears in keyword or keyword appears in word
            elif any(word in kw_norm or kw_norm in word for word in words if len(word) > 2):
                disease_score += 40
                matched_keywords.append(kw)
            # Fuzzy match (fallback)
            elif fuzz:
                sim = fuzz.partial_ratio(kw_norm, msg)
                if sim >= 70:
                    disease_score += 25
                    matched_keywords.append(kw)
                elif sim >= 50:
                    disease_score += 10

        # CHECK 3: Check symptom descriptions
        symptoms = normalize_text(info.get("symptoms", ""))
        if symptoms:
            for word in words:
                if word in symptoms:
                    disease_score += 15

        # CHECK 4: Check cause description
        cause = normalize_text(info.get("cause", ""))
        if cause:
            for word in words:
                if word in cause:
                    disease_score += 10

        # Boost if multiple keywords matched
        if len(matched_keywords) >= 2:
            disease_score += 30
        elif len(matched_keywords) >= 3:
            disease_score += 50

        # Update best match
        if disease_score > best_score:
            best_score = disease_score
            best_name = disease

            if disease_score >= 150:
                best_match_type = "exact"
            elif disease_score >= 80:
                best_match_type = "keyword"
            elif disease_score >= 50:
                best_match_type = "partial"
            else:
                best_match_type = "weak"

    # If score is high enough, return match
    if best_score >= 50:
        return best_name, best_score, best_match_type

    return None, 0, "none"


def search_by_symptoms(user_message):
    """
    Find disease by symptom description when keyword matching fails

    Returns:
        tuple: (disease_name, score)
    """
    msg = normalize_text(user_message)
    words = [w for w in msg.split() if len(w) > 2]

    best_match = None
    best_score = 0

    for disease, info in chatbot_kb.get("ရောဂါ", {}).items():
        # Get all text fields for matching
        symptoms = normalize_text(info.get("symptoms", ""))
        cause = normalize_text(info.get("cause", ""))
        treatment = normalize_text(info.get("treatment", ""))
        disease_norm = normalize_text(disease)

        score = 0
        matched_words = []

        # Check each word against all fields
        for word in words:
            # Highest weight for symptoms
            if word in symptoms:
                score += 15
                matched_words.append(word)
            # Medium weight for cause and disease name
            if word in cause:
                score += 10
            if word in disease_norm:
                score += 20
            # Low weight for treatment
            if word in treatment:
                score += 5

        # Bonus for multiple words matched
        if len(matched_words) >= 2:
            score += 20
        if len(matched_words) >= 3:
            score += 30

        if score > best_score:
            best_score = score
            best_match = disease

    # Require at least 2 words matched or significant score
    if best_score >= 30:
        return best_match, best_score
    return None, 0


def build_response(entity, kb_info, intent, user_message):
    """
    Build response based on detected intent and user message

    Args:
        entity: Disease/pest name
        kb_info: Knowledge base info dict
        intent: Detected intent (symptoms, treatment, prevention, cause, etc.)
        user_message: Original user message

    Returns:
        str: Formatted response
    """
    name = entity
    symptoms = kb_info.get("symptoms", "")
    cause = kb_info.get("cause", "")
    treatment = kb_info.get("treatment", "")
    pesticides = kb_info.get("pesticides", "")

    msg = normalize_text(user_message)

    # ===== INTENT-BASED RESPONSES =====

    # 1. SYMPTOMS
    if intent == "symptoms" or any(word in msg for word in
        ["လက္ခဏာ", "symptom", "ဘယ်လိုသိ", "ဘယ်လိုတွေ့", "ပုံစံ", "ဖြစ်ပုံ", "ဖြစ်ပွားပုံ"]):
        return f"""🌾 **{name}** - လက္ခဏာများ

🔍 **အဓိက လက္ခဏာများ:**
{symptoms}

🔬 **ဖြစ်ပွားရသည့် အကြောင်းအရင်း:**
{cause}

💡 *ရောဂါလက္ခဏာများကို စောစီးစွာ သိရှိနိုင်ရန် အရေးကြီးပါသည်။*"""

    # 2. TREATMENT
    elif intent == "treatment" or any(word in msg for word in
        ["ကုသ", "ဆေး", "ဖျန်း", "နှိမ်နင်း", "treatment", "medicine",
         "pesticide", "fungicide", "ဘယ်လိုကုမ", "ဆေးဖျန်း", "ကုသနည်း"]):
        return f"""🌾 **{name}** - ကုသနည်းနှင့် ဆေးဝါးများ

💊 **ကုသနည်း:**
{treatment}

🧪 **အသုံးပြုသင့်သော ဆေးများ:**
{pesticides}

⚠️ **သတိပြုရန်:**
• ဆေးသုံးစွဲရာတွင် ဆေးဘူးပါ အညွှန်းအတိုင်း အတိအကျ သုံးစွဲပါ။
• ဆေးဖျန်းချိန် နံနက်စောစော သို့မဟုတ် ညနေနေအေးချိန်တွင် ဖျန်းပါ။
• ဆေးဖျန်းပြီးနောက် အနည်းဆုံး ၂၄ နာရီအကြာမှ ရိတ်သိမ်းပါ။"""

    # 3. PREVENTION
    elif intent == "prevention" or any(word in msg for word in
        ["ကာကွယ်", "ကြိုတင်", "prevention", "မဖြစ်အောင်", "ရှောင်ရှား", "ထိန်းသိမ်း"]):
        return f"""🌾 **{name}** - ကာကွယ်နည်းများ

🛡️ **အဓိက ကာကွယ်ရန် နည်းလမ်းများ:**

• 🌱 ခံနိုင်ရည်ရှိသောမျိုး စိုက်ပျိုးပါ
• 🔄 သီးလှည့်စိုက်ပျိုးပါ
• 🔥 ရောဂါကျပင်ကြွင်းများကို မီးရှို့ဖျက်ဆီးပါ
• 🌿 ပေါင်းမြက်များကို ရှင်းလင်းပါ
• 💧 ရေသွင်းရေထုတ် စနစ်တကျ ပြုလုပ်ပါ
• 🧪 မြေဩဇာမျှတစွာ အသုံးပြုပါ

🔬 **ဖြစ်ပွားရသည့် အကြောင်းအရင်း:**
{cause}

💡 *ကာကွယ်ခြင်းသည် ကုသခြင်းထက် ပိုမိုကောင်းမွန်ပါသည်။*"""

    # 4. CAUSE
    elif intent == "cause" or any(word in msg for word in
        ["အကြောင်း", "ဘာကြောင့်", "cause", "ဖြစ်ရ", "ဖြစ်ပွားရ", "ဘာဖြစ်လို့"]):
        return f"""🌾 **{name}** - ဖြစ်ပွားရသည့် အကြောင်းအရင်း

🔬 **အကြောင်းရင်း:**
{cause}

🔍 **လက္ခဏာများ:**
{symptoms}

💊 **ကုသနည်း:**
{treatment}"""

    # 5. IDENTIFY (What disease is this?)
    elif intent == "identify" or any(word in msg for word in
        ["ဘာရောဂါ", "ဘာဖြစ်", "ရောဂါအမည်", "ခန့်မှန်း", "ဘာလဲ", "ဘာဟုခေါ်"]):
        return f"""🌾 **ရောဂါ/ပိုး အမည်:** {name}

🔍 **လက္ခဏာများ:**
{symptoms}

🔬 **ဖြစ်ပွားရသည့် အကြောင်းအရင်း:**
{cause}

💊 **ကုသနည်းနှင့် ဆေးဝါးများ:**
{treatment}

🧪 **အသုံးပြုသင့်သော ဆေးများ:**
{pesticides}"""

    # 6. GENERAL (Full answer)
    else:
        return f"""🌾 **{name}**

🔍 **လက္ခဏာများ:**
{symptoms}

🔬 **ဖြစ်ပွားရသည့် အကြောင်းအရင်း:**
{cause}

💊 **ကုသနည်း:**
{treatment}

🧪 **အသုံးပြုသင့်သော ဆေးများ:**
{pesticides}

💡 *ရောဂါအကြောင်း ပိုမိုသိရှိလိုပါက ထပ်မံမေးမြန်းနိုင်ပါသည်။*"""


def find_possible_diseases(user_message):
    """
    Find possible diseases based on keywords in user message

    Returns:
        list: List of disease names that might be relevant
    """
    msg = normalize_text(user_message)
    words = [w for w in msg.split() if len(w) > 2]

    suggestions = []
    scores = {}

    for disease, info in chatbot_kb.get("ရောဂါ", {}).items():
        score = 0
        disease_norm = normalize_text(disease)

        # Check disease name
        if disease_norm in msg:
            score += 50

        # Check keywords
        for kw in info.get("keywords", []):
            kw_norm = normalize_text(kw)
            for word in words:
                if word in kw_norm or kw_norm in word:
                    score += 20
                    break

        # Check symptoms
        symptoms = normalize_text(info.get("symptoms", ""))
        for word in words:
            if word in symptoms:
                score += 10

        if score > 0:
            scores[disease] = score

    # Sort by score and return top matches
    sorted_diseases = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [d[0] for d in sorted_diseases[:5] if d[1] >= 20]

# ==================== HEALTH CHECK ====================
@app.route("/health")
def health():
    return jsonify({
        "status": "ok",
        "dataset": rice_dataset is not None,
        "openrouter": openrouter_connected,
        "claude": claude_connected,
        "gemini": gemini_connected
    })

# ==================== FORUM / PUBLIC CHAT ROUTES ====================

@app.route('/forum')
def forum():
    return render_template('forum.html')

@app.route('/api/forum/posts', methods=['GET'])
def get_forum_posts_api():
    limit = request.args.get('limit', 50, type=int)
    offset = request.args.get('offset', 0, type=int)

    posts = get_forum_posts(limit, offset)
    posts_list = []
    for post in posts:
        posts_list.append({
            'id': post['id'],
            'user_id': post['user_id'],  # ADD THIS LINE
            'title': post['title'],
            'content': post['content'],
            'image_url': post['image_url'],
            'post_type': post['post_type'],
            'views': post['views'],
            'created_at': post['created_at'],
            'username': post['username'] or 'Anonymous',
            'full_name': post['full_name'] or post['username'] or 'Anonymous',
            'comment_count': post['comment_count'] or 0,
            'reaction_count': post['reaction_count'] or 0
        })
    return jsonify(posts_list)

# Add this route for image upload
@app.route('/api/upload', methods=['POST'])
def upload_image():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    if 'image' not in request.files:
        return jsonify({'error': 'No image file'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400

    if file and allowed_file(file.filename):
        filename = f"{uuid.uuid4().hex}_{secure_filename(file.filename)}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Return the URL for the uploaded image
        image_url = f"/static/uploads/{filename}"
        return jsonify({'success': True, 'url': image_url})

    return jsonify({'error': 'File type not allowed'}), 400

# Update the create_forum_post_api function to handle image uploads differently
@app.route('/api/forum/posts', methods=['POST'])
def create_forum_post_api():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    title = data.get('title', '').strip()
    content = data.get('content', '').strip()
    image_url = data.get('image_url', '')
    post_type = data.get('post_type', 'text')

    # If title is empty but content exists, use content as title
    if not title and content:
        title = content[:100]

    if not title or not content:
        return jsonify({'error': 'Content is required'}), 400

    post_id = create_forum_post(session['user_id'], title, content, image_url, post_type)
    return jsonify({'success': True, 'post_id': post_id})

# Update get_forum_post_api to handle the case when ForumPost is not defined in app.py
@app.route('/api/forum/posts/<int:post_id>', methods=['GET'])
def get_forum_post_api(post_id):
    from models import ForumPost, get_forum_post
    post = get_forum_post(post_id)
    if not post:
        return jsonify({'error': 'Post not found'}), 404

    # Increment views
    ForumPost.increment_views(post_id)

    return jsonify({
        'id': post['id'],
        'user_id': post['user_id'],  # ADD THIS LINE
        'title': post['title'],
        'content': post['content'],
        'image_url': post['image_url'],
        'post_type': post['post_type'],
        'views': post['views'],
        'created_at': post['created_at'],
        'username': post['username'] or 'Anonymous',
        'full_name': post['full_name'] or post['username'] or 'Anonymous',
        'comment_count': post['comment_count'] or 0,
        'reaction_count': post['reaction_count'] or 0
    })

@app.route('/api/forum/posts/<int:post_id>/comments', methods=['GET'])
def get_forum_comments_api(post_id):
    comments = get_forum_comments(post_id)
    comments_list = []
    for comment in comments:
        comments_list.append({
            'id': comment['id'],
            'user_id': comment['user_id'],  # ADD THIS LINE
            'post_id': comment['post_id'],  # ADD THIS LINE
            'content': comment['content'],
            'image_url': comment['image_url'],
            'parent_id': comment.get('parent_id'),  # ADD THIS LINE
            'reply_to': comment.get('reply_to'),    # ADD THIS LINE
            'created_at': comment['created_at'],
            'username': comment['username'] or 'Anonymous',
            'full_name': comment['full_name'] or comment['username'] or 'Anonymous',
            'reaction_count': comment['reaction_count'] or 0
        })
    return jsonify(comments_list)

@app.route('/api/forum/comments', methods=['POST'])
def create_forum_comment_api():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    post_id = data.get('post_id')
    content = data.get('content', '').strip()
    image_url = data.get('image_url', '')
    parent_id = data.get('parent_id')
    reply_to = data.get('reply_to')

    if not post_id or not content:
        return jsonify({'error': 'Post ID and content are required'}), 400

    comment_id = create_forum_comment(post_id, session['user_id'], content, image_url, parent_id, reply_to)
    return jsonify({'success': True, 'comment_id': comment_id})


@app.route('/api/forum/reactions', methods=['POST'])
def toggle_reaction_api():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    data = request.get_json() or {}
    post_id = data.get('post_id')
    comment_id = data.get('comment_id')
    reaction_type = data.get('reaction_type', 'like')

    if not post_id and not comment_id:
        return jsonify({'error': 'Post ID or Comment ID required'}), 400

    result = toggle_reaction(session['user_id'], post_id, comment_id, reaction_type)
    return jsonify(result)

@app.route('/api/forum/reactions', methods=['GET'])
def get_reactions_api():
    post_id = request.args.get('post_id', type=int)
    comment_id = request.args.get('comment_id', type=int)

    reactions = get_reactions(post_id, comment_id)
    reactions_list = []
    for reaction in reactions:
        reactions_list.append({
            'type': reaction['reaction_type'],
            'count': reaction['count']
        })
    return jsonify(reactions_list)

# Add these routes to app.py after the existing forum routes

@app.route('/api/forum/posts/<int:post_id>', methods=['DELETE'])
def delete_forum_post_api(post_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    if delete_forum_post(post_id, session['user_id']):
        return jsonify({'success': True, 'message': 'Post deleted successfully'})
    return jsonify({'error': 'Not authorized or post not found'}), 403

@app.route('/api/forum/comments/<int:comment_id>', methods=['DELETE'])
def delete_forum_comment_api(comment_id):
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    if delete_forum_comment(comment_id, session['user_id']):
        return jsonify({'success': True, 'message': 'Comment deleted successfully'})
    return jsonify({'error': 'Not authorized or comment not found'}), 403


# ==================== WEATHER & SMART ADVISORY ====================

# Weather API configuration
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
WEATHER_API_URL = "https://api.openweathermap.org/data/2.5/weather"
WEATHER_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"

# ==================== DATABASE CONNECTION ====================
def get_db_connection():
    """Get database connection from models"""
    from models import Database
    return Database.get_connection()

def get_weather_data(location, date=None):
    """Get weather data from API or database"""
    if not location:
        location = 'Maubin'

    # Try to get from database first
    if date:
        conn = get_db_connection()
        weather = conn.execute('''
            SELECT * FROM weather_data
            WHERE location = ? AND date = ?
        ''', (location, date)).fetchone()
        conn.close()
        if weather:
            return dict(weather)

    # If no API key, return mock data
    if not WEATHER_API_KEY:
        return get_mock_weather_data(location, date)

    try:
        # Fetch current weather from API
        response = requests.get(
            WEATHER_API_URL,
            params={
                'q': location,
                'appid': WEATHER_API_KEY,
                'units': 'metric'
            },
            timeout=10
        )

        if response.status_code == 200:
            data = response.json()

            weather_data = {
                'location': location,
                'date': date or datetime.now().strftime('%Y-%m-%d'),
                'temperature': round(data['main']['temp'], 1),
                'humidity': data['main']['humidity'],
                'rainfall': data.get('rain', {}).get('1h', 0),
                'wind_speed': data['wind']['speed'],
                'weather_condition': data['weather'][0]['description'],
                'forecast': data['weather'][0]['main']
            }

            # Save to database
            save_weather_data(weather_data)
            return weather_data
    except Exception as e:
        print(f"Weather API error: {e}")

    return get_mock_weather_data(location, date)

def get_weather_forecast(location, days=5):
    """Get weather forecast for multiple days using OpenWeatherMap 5-day forecast API"""
    if not location:
        location = 'Maubin'

    # If no API key, return mock data
    if not WEATHER_API_KEY:
        forecast = []
        for i in range(days):
            date = (datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d')
            forecast.append(get_mock_weather_data(location, date))
        return forecast

    try:
        # Fetch 5-day forecast from API (3-hour intervals)
        response = requests.get(
            WEATHER_FORECAST_URL,
            params={
                'q': location,
                'appid': WEATHER_API_KEY,
                'units': 'metric',
                'cnt': 40  # 5 days * 8 intervals (3-hour each)
            },
            timeout=10
        )

        if response.status_code == 200:
            data = response.json()

            # Group forecast by day
            daily_forecast = {}
            today = datetime.now().date()

            for item in data['list']:
                forecast_date = datetime.fromtimestamp(item['dt']).date()
                date_str = forecast_date.strftime('%Y-%m-%d')

                # Only get next 'days' days (starting from today)
                day_diff = (forecast_date - today).days
                if day_diff < 0 or day_diff >= days:
                    continue

                if date_str not in daily_forecast:
                    daily_forecast[date_str] = {
                        'temperatures': [],
                        'humidity': [],
                        'rainfall': [],
                        'wind_speed': [],
                        'conditions': [],
                        'forecasts': []
                    }

                # Collect data for averaging
                daily_forecast[date_str]['temperatures'].append(item['main']['temp'])
                daily_forecast[date_str]['humidity'].append(item['main']['humidity'])
                daily_forecast[date_str]['rainfall'].append(item.get('rain', {}).get('3h', 0))
                daily_forecast[date_str]['wind_speed'].append(item['wind']['speed'])
                daily_forecast[date_str]['conditions'].append(item['weather'][0]['description'])
                daily_forecast[date_str]['forecasts'].append(item['weather'][0]['main'])

            # Calculate daily averages
            forecast_result = []
            for date_str, day_data in daily_forecast.items():
                avg_temp = round(sum(day_data['temperatures']) / len(day_data['temperatures']), 1)
                avg_humidity = round(sum(day_data['humidity']) / len(day_data['humidity']))
                total_rainfall = round(sum(day_data['rainfall']), 1)
                avg_wind = round(sum(day_data['wind_speed']) / len(day_data['wind_speed']), 1)

                # Get most common condition
                from collections import Counter
                most_common_condition = Counter(day_data['conditions']).most_common(1)[0][0]
                most_common_forecast = Counter(day_data['forecasts']).most_common(1)[0][0]

                weather_data = {
                    'location': location,
                    'date': date_str,
                    'temperature': avg_temp,
                    'humidity': avg_humidity,
                    'rainfall': total_rainfall,
                    'wind_speed': avg_wind,
                    'weather_condition': most_common_condition,
                    'forecast': most_common_forecast
                }

                # Save to database
                save_weather_data(weather_data)
                forecast_result.append(weather_data)

            # Sort by date
            forecast_result.sort(key=lambda x: x['date'])
            return forecast_result

    except Exception as e:
        print(f"Forecast API error: {e}")

    # Fallback to mock data
    forecast = []
    for i in range(days):
        date = (datetime.now() + timedelta(days=i)).strftime('%Y-%m-%d')
        forecast.append(get_mock_weather_data(location, date))
    return forecast

def get_mock_weather_data(location, date=None):
    """Return mock weather data with variation for different days"""
    import random

    # Seed random based on date for consistency
    if date:
        try:
            date_obj = datetime.strptime(date, '%Y-%m-%d')
            random.seed(date_obj.toordinal())
        except:
            random.seed()
    else:
        random.seed()

    # Base values for Maubin (Ayeyarwady region)
    base_temp = 32
    base_humidity = 78
    base_rainfall = 5
    base_wind = 8

    # Add some realistic variation
    temp = base_temp + random.uniform(-5, 5)
    humidity = base_humidity + random.uniform(-15, 15)
    rainfall = max(0, base_rainfall + random.uniform(-5, 15))
    wind = base_wind + random.uniform(-4, 6)

    # Weather conditions with realistic distribution
    conditions = ['Sunny', 'Partly Cloudy', 'Cloudy', 'Rainy', 'Misty']
    weights = [0.25, 0.30, 0.25, 0.15, 0.05]
    weather_condition = random.choices(conditions, weights=weights)[0]

    forecast_map = {
        'Sunny': 'Clear',
        'Partly Cloudy': 'Clouds',
        'Cloudy': 'Clouds',
        'Rainy': 'Rain',
        'Misty': 'Mist'
    }

    return {
        'location': location or 'Maubin',
        'date': date or datetime.now().strftime('%Y-%m-%d'),
        'temperature': round(temp, 1),
        'humidity': round(min(100, max(30, humidity))),
        'rainfall': round(rainfall, 1),
        'wind_speed': round(wind, 1),
        'weather_condition': weather_condition,
        'forecast': forecast_map.get(weather_condition, 'Clear')
    }

def save_weather_data(weather_data):
    """Save weather data to database"""
    conn = get_db_connection()
    try:
        conn.execute('''
            INSERT OR REPLACE INTO weather_data
            (location, date, temperature, humidity, rainfall, wind_speed, weather_condition, forecast)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            weather_data['location'],
            weather_data['date'],
            weather_data['temperature'],
            weather_data['humidity'],
            weather_data['rainfall'],
            weather_data['wind_speed'],
            weather_data['weather_condition'],
            weather_data['forecast']
        ))
        conn.commit()
    except Exception as e:
        print(f"Save weather error: {e}")
    finally:
        conn.close()


def get_smart_advisory(user_id, location=None, timeline_id=None):
    """Get smart advisory based on weather and calendar events for specific timeline"""
    if not location:
        location = 'Maubin'  # Default to Maubin

    # Get weather forecast for 5 days
    forecast = get_weather_forecast(location, 5)

    # Get events for the specific timeline
    if timeline_id:
        events = get_farming_events_by_timeline(user_id, timeline_id)
    else:
        events = get_all_farming_events(user_id)

    advisories = []

    for event in events:
        # Convert sqlite3.Row to dict if needed
        if hasattr(event, 'keys'):
            event_dict = dict(event)
        else:
            event_dict = event

        event_date = event_dict.get('event_date')
        if not event_date:
            continue

        # Find matching weather for event date
        weather = next((w for w in forecast if w.get('date') == event_date), None)
        if not weather:
            continue

        # Generate advisory based on event type and weather
        advisory = generate_advisory(event_dict, weather)
        if advisory:
            advisory['timeline_id'] = event_dict.get('timeline_id', 'default')
            advisories.append(advisory)

    return advisories


def generate_advisory(event, weather):
    """Generate smart advisory for an event based on weather"""
    # event should already be a dict
    event_type = event.get('event_type', '')
    title = event.get('title', '')
    date = event.get('event_date', '')

    temp = weather.get('temperature', 0)
    humidity = weather.get('humidity', 0)
    rainfall = weather.get('rainfall', 0)
    condition = weather.get('weather_condition', '')

    advisory = {
        'date': date,
        'event_title': title,
        'event_type': event_type,
        'weather': weather,
        'advice': [],
        'reason': '',
        'severity': 'info'
    }

    if event_type == 'planting':
        if rainfall > 10:
            advisory['advice'].append('🌧️ မိုးရွာနေချိန်ဖြစ်လို့ စိုက်ပျိုးခြင်းကို ရွှေ့ဆိုင်းသင့်ပါသည်။')
            advisory['reason'] = 'မိုးရွာသွန်းမှု {} mm ရှိသောကြောင့် စပါးစေ့များ ရေနစ်မြုပ်သွားနိုင်ပြီး အပင်ပေါက်နှုန်း ကျဆင်းနိုင်ပါသည်။'.format(rainfall)
            advisory['severity'] = 'warning'
        elif temp > 35:
            advisory['advice'].append('☀️ အပူချိန်မြင့်မားနေလို့ နံနက်စောစော သို့မဟုတ် ညနေမှ စိုက်ပျိုးပါ။')
            advisory['reason'] = 'အပူချိန် {}°C မြင့်မားနေသောကြောင့် ပျိုးပင်များ ညှိုးနွမ်းနိုင်ပါသည်။'.format(temp)
            advisory['severity'] = 'warning'
        elif 25 <= temp <= 32:
            advisory['advice'].append('✅ စိုက်ပျိုးရန် သင့်တော်သော ရာသီဥတုဖြစ်ပါသည်။')
            advisory['reason'] = 'အပူချိန် {}°C နှင့် မိုးရေချိန် {} mm သည် စပါးစိုက်ပျိုးရန် အကောင်းဆုံးအခြေအနေဖြစ်ပါသည်။'.format(temp, rainfall)
            advisory['severity'] = 'success'
        else:
            advisory['advice'].append('🌡️ စိုက်ပျိုးရန် အကောင်းဆုံးအချိန်မဟုတ်သေးပါ။ ရာသီဥတုကို စောင့်ကြည့်ပါ။')
            advisory['reason'] = 'အပူချိန် {}°C ဖြစ်နေသောကြောင့် စပါးပင်ကြီးထွားမှုအတွက် မသင့်တော်သေးပါ။'.format(temp)
            advisory['severity'] = 'info'

    elif event_type == 'water':
        if rainfall > 15:
            advisory['advice'].append('💧 မိုးသည်းထန်စွာရွာနေလို့ ရေသွင်းရန် မလိုအပ်ပါ။ ရေထုတ်ခြင်းကို စဉ်းစားပါ။')
            advisory['reason'] = 'မိုးရွာသွန်းမှု {} mm ရှိသောကြောင့် စပါးခင်းတွင် ရေများလွန်းနေနိုင်ပြီး အပင်များ ရေနစ်မြုပ်နိုင်ပါသည်။'.format(rainfall)
            advisory['severity'] = 'warning'
        elif rainfall >= 8 and rainfall <= 15:
            advisory['advice'].append('💧 မိုးအနေအထားကောင်းနေလို့ ရေသွင်းရန် မလိုအပ်ပါ။ ရေချွေတာပါ။')
            advisory['reason'] = 'မိုးရေချိန် {} mm ရှိသောကြောင့် စပါးခင်းအတွက် ရေလုံလောက်စွာ ရရှိနေပါသည်။'.format(rainfall)
            advisory['severity'] = 'success'
        elif rainfall > 0 and rainfall < 8:
            advisory['advice'].append('💧 မိုးအနည်းငယ်ရွာနေလို့ ရေသွင်းရန် သုံးသပ်ပါ။')
            advisory['reason'] = 'မိုးရေချိန် {} mm သာရှိသောကြောင့် စပါးခင်းအတွက် ရေမလုံလောက်နိုင်ပါ။'.format(rainfall)
            advisory['severity'] = 'info'
        elif rainfall == 0:
            advisory['advice'].append('💧 မိုးလုံးဝမရွာသောကြောင့် ရေသွင်းရန် လိုအပ်ပါသည်။')
            advisory['reason'] = 'မိုးရေချိန် 0 mm ဖြစ်သောကြောင့် စပါးခင်းတွင် ရေဓာတ်ခမ်းခြောက်နေနိုင်ပြီး အပင်များ ညှိုးနွမ်းနိုင်ပါသည်။'.format(rainfall)
            advisory['severity'] = 'danger'

    elif event_type == 'fertilizer':
        if rainfall > 10:
            advisory['advice'].append('🧪 မိုးရွာနေလို့ မြေဩဇာကျွေးခြင်းကို ရှောင်ပါ။ မြေဩဇာများ ရေနဲ့မျောပါနိုင်ပါတယ်။')
            advisory['reason'] = 'မိုးရွာသွန်းမှု {} mm ရှိသောကြောင့် မြေဩဇာများ ရေနှင့်အတူ မျောပါသွားနိုင်ပြီး အာဟာရဓာတ် ဆုံးရှုံးနိုင်ပါသည်။'.format(rainfall)
            advisory['severity'] = 'warning'
        elif rainfall > 0 and rainfall <= 5:
            advisory['advice'].append('✅ မြေဩဇာကျွေးရန် သင့်တော်သော အခြေအနေဖြစ်ပါသည်။')
            advisory['reason'] = 'မိုးရေချိန် {} mm အနည်းငယ်ရှိသောကြောင့် မြေဩဇာများ မြေဆီလွှာထဲ စိမ့်ဝင်ရန် အကောင်းဆုံးအခြေအနေဖြစ်ပါသည်။'.format(rainfall)
            advisory['severity'] = 'success'
        elif temp > 35:
            advisory['advice'].append('🧪 အပူချိန်မြင့်မားနေလို့ နံနက်စောစော သို့မဟုတ် ညနေမှ မြေဩဇာကျွေးပါ။')
            advisory['reason'] = 'အပူချိန် {}°C မြင့်မားနေသောကြောင့် မြေဩဇာများ အငွေ့ပျံနိုင်ပြီး ထိရောက်မှု လျော့နည်းနိုင်ပါသည်။'.format(temp)
            advisory['severity'] = 'warning'
        else:
            advisory['advice'].append('🧪 မြေဩဇာကျွေးရန် သင့်တော်သော အခြေအနေဖြစ်ပါသည်။')
            advisory['reason'] = 'လက်ရှိရာသီဥတုအခြေအနေသည် မြေဩဇာကျွေးရန် သင့်တော်ပါသည်။'
            advisory['severity'] = 'success'

    elif event_type == 'pest':
        if humidity > 80 and temp > 28:
            advisory['advice'].append('🐛 စိုထိုင်းဆနှင့် အပူချိန်မြင့်မားနေလို့ ပိုးမွှားကျရောက်နိုင်ခြေ မြင့်မားပါသည်။ ကြိုတင်ကာကွယ်ပါ။')
            advisory['reason'] = 'စိုထိုင်းဆ {}% နှင့် အပူချိန် {}°C မြင့်မားနေသောကြောင့် ပိုးမွှားများ ပေါက်ပွားရန် အဆင်ပြေသော အခြေအနေဖြစ်နေပါသည်။'.format(humidity, temp)
            advisory['severity'] = 'danger'
        elif humidity > 70:
            advisory['advice'].append('🐛 ပိုးမွှားကျရောက်နိုင်ခြေ ရှိပါသည်။ ပုံမှန်စစ်ဆေးပါ။')
            advisory['reason'] = 'စိုထိုင်းဆ {}% မြင့်မားနေသောကြောင့် ပိုးမွှားကျရောက်မှုအန္တရာယ် ရှိနေပါသည်။'.format(humidity)
            advisory['severity'] = 'warning'
        else:
            advisory['advice'].append('🐛 ပိုးမွှားကျရောက်နိုင်ခြေ နည်းပါးပါသည်။ ဆက်လက်စောင့်ကြည့်ပါ။')
            advisory['reason'] = 'စိုထိုင်းဆ {}% နှင့် အပူချိန် {}°C သည် ပိုးမွှားများ ပေါက်ပွားရန် မသင့်တော်သော အခြေအနေဖြစ်ပါသည်။'.format(humidity, temp)
            advisory['severity'] = 'info'

    elif event_type == 'harvest':
        if rainfall > 5:
            advisory['advice'].append('🌾 မိုးရွာနေလို့ ရိတ်သိမ်းခြင်းကို ရွှေ့ဆိုင်းပါ။ စပါးစိုစွတ်နိုင်ပါတယ်။')
            advisory['reason'] = 'မိုးရွာသွန်းမှု {} mm ရှိသောကြောင့် စပါးစေ့များ စိုစွတ်နေပါက အရည်အသွေးကျဆင်းနိုင်ပြီး သိုလှောင်ရာတွင် ပုပ်သွားနိုင်ပါသည်။'.format(rainfall)
            advisory['severity'] = 'warning'
        elif humidity > 80:
            advisory['advice'].append('🌾 စိုထိုင်းဆများနေလို့ ရိတ်သိမ်းခြင်းကို နေသာချိန်အထိ စောင့်ပါ။')
            advisory['reason'] = 'စိုထိုင်းဆ {}% မြင့်မားနေသောကြောင့် စပါးစေ့များ ခြောက်သွေ့မှုမရှိဘဲ အရည်အသွေးကျဆင်းနိုင်ပါသည်။'.format(humidity)
            advisory['severity'] = 'warning'
        else:
            advisory['advice'].append('✅ ရိတ်သိမ်းရန် သင့်တော်သော ရာသီဥတုဖြစ်ပါသည်။')
            advisory['reason'] = 'ရာသီဥတုကောင်းမွန်နေသောကြောင့် စပါးရိတ်သိမ်းရန် အကောင်းဆုံးအချိန်ဖြစ်ပါသည်။'
            advisory['severity'] = 'success'

    return advisory

@app.route('/api/weather/current')
def get_current_weather():
    location = request.args.get('location', 'Yangon')
    weather = get_weather_data(location)
    if weather:
        return jsonify(weather)
    return jsonify({'error': 'Unable to fetch weather data'}), 500

@app.route('/api/weather/forecast')
def get_weather_forecast_api():
    location = request.args.get('location', 'Yangon')
    days = request.args.get('days', 5, type=int)
    forecast = get_weather_forecast(location, days)
    return jsonify(forecast)

@app.route('/api/advisories')
def get_advisories():
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401

    location = request.args.get('location', 'Yangon')
    try:
        advisories = get_smart_advisory(session['user_id'], location)
        return jsonify(advisories)
    except Exception as e:
        print(f"Advisory error: {e}")
        return jsonify({'error': str(e)}), 500

# ==================== FARMING CALENDAR PRINT PDF ROUTE (DATA REMOVED, UI ONLY) ====================
from flask import make_response
import io

@app.route('/api/farming-calendar/print-pdf', methods=['POST'])
def print_farming_calendar_pdf():
    try:
        # ===== WEASYPRINT ကို အသုံးပြုမည် (Server မှာ install ဖြစ်နေရပါမည်) =====
        try:
            from weasyprint import HTML
        except ImportError:
            # If WeasyPrint is not installed, fallback to a simple text/html response
            return jsonify({'error': 'WeasyPrint library is missing. Please install it via pip install weasyprint'}), 500

        data = request.get_json() or {}

        timeline_name = data.get('timeline_name') or 'မိုးစပါး စိုက်ပျိုးခြင်း'
        planting_date = data.get('planting_date', '2026-06-10')
        total_events = data.get('total_events', '8')
        events = data.get('events', [])

        events_html = ''
        for ev in events:
            events_html += f"""
                <div class="timeline-item">
                    <div class="timeline-date">📅 {ev.get('date', '-')}</div>
                    <div class="timeline-title">{ev.get('title', '-')}</div>
                    <div class="timeline-description">{ev.get('description', '')}</div>
                    <div class="timeline-meta">🌱 {ev.get('crop_type', 'စပါး')}</div>
                </div>
            """

        if not events_html:
            events_html = '<p>အချိန်ဇယား အချက်အလက်များ မရှိပါ။</p>'

        pdf_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <meta charset="utf-8">
                <title>{timeline_name}</title>
                <style>
                    @import url('https://fonts.googleapis.com/css2?family=Pyidaungsu:wght@400;700&family=Noto+Sans+Myanmar:wght@400;600;700&display=swap');
                    @page {{ size: A4; margin: 15mm; }}
                    * {{ box-sizing: border-box; word-break: keep-all; }}
                    body {{ font-family: 'Pyidaungsu', 'Noto Sans Myanmar', sans-serif; color: #0f172a; line-height: 1.8; margin: 0; padding: 0; }}
                    .header {{ text-align: center; border-bottom: 2px solid #10b981; padding-bottom: 10px; margin-bottom: 20px; }}
                    .header h1 {{ color: #0f3b0f; margin: 0; font-size: 22px; }}
                    .info-box {{ background-color: #f8fafc; border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px 16px; margin-bottom: 20px; }}
                    .info-item {{ font-size: 14px; margin-bottom: 6px; }}
                    .timeline-item {{ margin-bottom: 12px; padding: 12px; background-color: #ffffff; border-left: 4px solid #10b981; border-top: 1px solid #e8f0e8; border-right: 1px solid #e8f0e8; border-bottom: 1px solid #e8f0e8; border-radius: 4px; }}
                    .timeline-date {{ font-size: 13px; color: #10b981; font-weight: bold; }}
                    .timeline-title {{ font-size: 16px; font-weight: bold; color: #0f172a; margin: 4px 0; }}
                    .timeline-description {{ font-size: 14px; color: #475569; }}
                    .timeline-meta {{ font-size: 12px; color: #94a3b8; margin-top: 6px; }}
                    .disclaimer-box {{ background-color: #fffbeb; border: 1px solid #fcd34d; border-radius: 6px; padding: 12px; margin-top: 25px; }}
                    .disclaimer-title {{ font-weight: bold; color: #b45309; font-size: 14px; }}
                    .disclaimer-text {{ color: #78350f; font-size: 12px; margin-top: 4px; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>🌾 Smart Farming Calendar</h1>
                </div>
                <div class="info-box">
                    <div class="info-item"><b>📌 လက်ရှိ Timeline:</b> {timeline_name}</div>
                    <div class="info-item"><b>📅 စိုက်ပျိုးသည့်ရက်:</b> {planting_date}</div>
                    <div class="info-item"><b>📊 အချိန်ဇယားအရေအတွက်:</b> {total_events}</div>
                </div>
                <h3>📅 အချိန်ဇယားများ (Events Schedule)</h3>
                <div>
                    {events_html}
                </div>
                <div class="disclaimer-box">
                    <div class="disclaimer-title">ℹ️ Disclaimer</div>
                    <div class="disclaimer-text">
                        ဤအချိန်ဇယားသည် မြန်မာနိုင်ငံတွင် တွင်ကျယ်စွာ အသုံးပြုနေသော စပါးမျိုးများ၏ ပျမ်းမျှ စိုက်ပျိုးချိန်နှင့် ရိတ်သိမ်းချိန်တို့ကို အခြေခံ၍ တွက်ချက်ထားခြင်းဖြစ်ပါသည်။
                    </div>
                </div>
            </body>
            </html>
        """

        # Generate PDF using WeasyPrint
        pdf_bytes = HTML(string=pdf_html).write_pdf()

        response = make_response(pdf_bytes)
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = 'inline; filename=farming_calendar.pdf'
        return response

    except Exception as e:
        print(f'PDF Error: {str(e)}')
        return jsonify({'error': str(e)}), 500

# ==================== CHAT HISTORY API ROUTES ====================

@app.route('/api/chat/history', methods=['GET'])
def get_chat_history_api():
    """Get chat history for logged-in user"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 401

    try:
        conn = get_db_connection()
        history = conn.execute('''
            SELECT id, message, response, created_at
            FROM chat_history
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT 100
        ''', (session['user_id'],)).fetchall()
        conn.close()

        result = []
        for row in history:
            result.append({
                'id': row['id'],
                'message': row['message'],
                'response': row['response'],
                'created_at': row['created_at']
            })

        return jsonify({'success': True, 'history': result})
    except Exception as e:
        logger.error(f"Chat history error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/chat/history/<int:history_id>', methods=['DELETE'])
def delete_chat_history_api(history_id):
    """Delete a specific chat history record"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 401

    try:
        conn = get_db_connection()
        record = conn.execute(
            'SELECT user_id FROM chat_history WHERE id = ?',
            (history_id,)
        ).fetchone()

        if not record or record['user_id'] != session['user_id']:
            conn.close()
            return jsonify({'success': False, 'error': 'Not found or unauthorized'}), 403

        conn.execute('DELETE FROM chat_history WHERE id = ?', (history_id,))
        conn.commit()
        conn.close()

        return jsonify({'success': True, 'message': 'မှတ်တမ်း အောင်မြင်စွာ ဖျက်ပြီးပါပြီ။'})
    except Exception as e:
        logger.error(f"Delete chat history error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500
        return jsonify({'success': False, 'error': str(e)}), 500
        return jsonify({'success': False, 'error': str(e)}), 500

# Add this new function to app.py - Session deletion by session_id
@app.route('/api/chat/history/session/<session_id>', methods=['DELETE'])
def delete_chat_session_api(session_id):
    """Delete all messages in a chat session"""
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Unauthorized'}), 401

    try:
        conn = get_db_connection()
        # Check if the session belongs to the user
        record = conn.execute(
            'SELECT user_id FROM chat_history WHERE session_id = ? LIMIT 1',
            (session_id,)
        ).fetchone()

        if not record or record['user_id'] != session['user_id']:
            conn.close()
            return jsonify({'success': False, 'error': 'Not found or unauthorized'}), 403

        # Delete all messages in this session
        conn.execute('DELETE FROM chat_history WHERE session_id = ? AND user_id = ?',
                    (session_id, session['user_id']))
        conn.commit()
        conn.close()

        return jsonify({'success': True, 'message': 'မှတ်တမ်း အောင်မြင်စွာ ဖျက်ပြီးပါပြီ။'})
    except Exception as e:
        logger.error(f"Delete chat session error: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

def search_by_symptoms(user_message):
    """Find disease by symptom description"""
    msg = normalize_text(user_message)
    words = [w for w in msg.split() if len(w) > 2]

    best_match = None
    best_score = 0

    for disease, info in chatbot_kb.get("ရောဂါ", {}).items():
        symptoms = normalize_text(info.get("symptoms", ""))
        score = 0

        for word in words:
            if word in symptoms:
                score += 10
            # Check if word appears in any other field
            if word in normalize_text(info.get("cause", "")):
                score += 5
            if word in normalize_text(info.get("treatment", "")):
                score += 3

        # Check disease name match
        if normalize_text(disease) in msg:
            score += 20

        if score > best_score:
            best_score = score
            best_match = disease

    if best_score >= 20:
        return best_match, best_score
    return None, 0


DISEASE_IMAGES = {
    "ဂျပိုးနက်": "ဂျပိုးနက်.jpg",
    "ငမြောင်တောင်": "ငမြောင်တောင်.jpg",
    "စပါးကြက်သွန်မြိတ်ပိုး": "စပါးကြက်သွန်မြိတ်ပိုး.jpg",
    "စပါးဂုတ်ကျိုးရောဂါ": "စပါးဂုတ်ကျိုးရောဂါ.jpg",
    "စပါးဆစ်ပိုးများ": "စပါးဆစ်ပိုးများ.jpg",
    "စပါးနှံစုပ်ပိုး": "စပါးနှံစုပ်ပိုး.jpg",
    "စပါးနှံဖြတ်ပိုး": "စပါးနှံဖြတ်ပိုး.jpg",
    "စပါးပင်စည်ပုပ်ရောဂါ": "စပါးပင်စည်ပုပ်ရောဂါ.jpg",
    "စပါးပင်နီမတုတ်ရောဂါ": "စပါးပင်နီမတုတ်ရောဂါ (ယူဖရာ).jpg",
    "စပါးပိုးလောင်မီး": "စပါးပိုးလောင်မီး.jpg",
    "စပါးဖြုတ်ညိုပိုး": "စပါးဖြုတ်ညိုပိုး.png",
    "စပါးဖြုတ်ပိုး": "စပါးဖြုတ်ပိုး.jpg",
    "စပါးဘက်တီးရီးယားပင်ခြေပုပ်ရောဂါ": "စပါးဘက်တီးရီးယား ပင်ခြေပုပ်ရောဂါ.png",
    "စပါးမြစ်ပုပ်နီမတုတ်ရောဂါ": "စပါးမြစ်ပုပ်နီမတုတ်ရောဂါ.jpg",
    "စပါးမြစ်ဖုနီမတုတ်ရောဂါ": "စပါးမြစ်ဖုရောဂါ.jpg",
    "စပါးမှိုသီးရောဂါ": "စပါးမှိုသီးရောဂါ.jpg",
    "စပါးယူဖရာရောဂါ (စပါးလောင်မီးရောဂါ)": "စပါးယူဖရာရောဂါ(သို့)စပါးလောင်မီးရောဂါ.jpg",
    "စပါးရွက်စားယင်": "စပါးရွက်စားယင်(ရွက်ဗွေလောက်).jpg",
    "စပါးရွက်ညိုပြောက်ရောဂါ": "စပါးရွက်ညိုပြောက်ရောဂါ.jpg",
    "စပါးရွက်ဖျားဖြူရောဂါ": "စပါးရွက်ဖျားဖြူရောဂါ.jpg",
    "စပါးရွက်ဖုံးခြောက်ရောဂါ": "စပါးရွက်ဖုံးခြောက်ရောဂါ.png",
    "စပါးရွက်ဖုံးပုပ်ရောဂါ": "စပါးရွက်ဖုံးပုပ်ရောဂါ.jpg",
    "စပါးရွက်လိပ်အိမ်ပိုး": "စပါးရွက်လိပ်အိမ်ပိုး.jpg",
    "ပင်ရှည်ရောဂါ (ပျိုးပင်နာကျရောဂါ)": "ပင်ရှည်ရောဂါ၊ ပျိုးပင်နာကျရောဂါ.jpg",
    "ဘက်တီးရီးယားရွက်ခြောက်ရောဂါ": "ဘက်တီးရီးယားရွက်ခြောက်ရောဂါ.jpg",
    "ဘက်တီးရီးယားရွက်စင်းရောဂါ": "ဘက်တီးရီးယားရွက်စင်းရောဂါ.jpg",
    "ရွက်ညိုပြောက်ရှည်ရောဂါ": "ရွက်ညိုပြောက်ရှည်ရောဂါ.jpg",
    "ရွက်လိပ်ရွက်ခေါက်ပိုး": "ရွက်လိပ်ရွက်ခေါက်ပိုး.jpg",
    "ရွှေခရု": "ရွှေခရု.jpg",
    "သရစ်ပိုး": "သရစ်ပိုး.jpg",
    "အဝါရောင်ဆစ်ပိုး": "အဝါရောင်ဆစ်ပိုး.jpg",
}


# Add this to app.py after the other API routes

@app.route('/api/disease-image/<path:disease_name>')
def get_disease_image_api(disease_name):
    """Get disease image URL by name"""
    from models import get_disease_image
    image_url = get_disease_image(disease_name)
    return jsonify({'image_url': image_url})

# ============================================================
# FARM MAP PAGE
# ============================================================

@app.route('/village')
def village():

    return render_template(
        'village.html'
    )

@app.route('/api/farm-map/status')
def farm_map_status():

    user_id = session.get('user_id')

    if not user_id:

        return jsonify({
            'logged_in': False
        })

    return jsonify({
        'logged_in': True,
        'user_id': user_id
    })

@app.route(
    '/api/farm-map/measurements',
    methods=['POST']
)
def save_farm_map_measurement():

    user_id = session.get('user_id')

    # --------------------------------
    # NOT LOGGED IN
    # --------------------------------

    if not user_id:

        return jsonify({
            'success': False,
            'saved': False,
            'message':
                'တိုင်းတာထားသောဒေတာကို သိမ်းရန် Login ဝင်ရန်လိုအပ်ပါသည်။'
        }), 401


    data = request.get_json(
        silent=True
    ) or {}


    village = data.get(
        'village',
        ''
    )

    field_type = data.get(
        'field_type',
        ''
    )

    area_m2 = float(
        data.get(
            'area_m2',
            0
        )
    )

    area_sqft = float(
        data.get(
            'area_sqft',
            0
        )
    )

    area_acres = float(
        data.get(
            'area_acres',
            0
        )
    )

    polygon_geojson = data.get(
        'polygon_geojson'
    )


    if not polygon_geojson:

        return jsonify({
            'success': False,
            'message':
                'Polygon data မရှိပါ။'
        }), 400


    measurement_id = save_farm_measurement(

        user_id=user_id,

        village=village,

        field_type=field_type,

        area_m2=area_m2,

        area_sqft=area_sqft,

        area_acres=area_acres,

        polygon_geojson=json.dumps(
            polygon_geojson,
            ensure_ascii=False
        )
    )


    return jsonify({

        'success': True,

        'saved': True,

        'measurement_id':
            measurement_id,

        'message':
            'လယ်ဧရိယာတိုင်းတာမှုကို သိမ်းဆည်းပြီးပါပြီ။'

    })

@app.route(
    '/api/farm-map/measurements',
    methods=['GET']
)
def load_farm_map_measurements():

    user_id = session.get(
        'user_id'
    )


    # Guest = empty data
    if not user_id:

        return jsonify({

            'logged_in': False,

            'measurements': [],

            'total': {

                'measurement_count': 0,

                'total_acres': 0,

                'total_m2': 0,

                'total_sqft': 0

            }

        })


    measurements = (
        get_farm_measurements(
            user_id
        )
    )


    total = (
        get_farm_measurement_total(
            user_id
        )
    )


    for item in measurements:

        try:

            item[
                'polygon_geojson'
            ] = json.loads(
                item[
                    'polygon_geojson'
                ]
            )

        except Exception:

            item[
                'polygon_geojson'
            ] = None


    return jsonify({

        'logged_in': True,

        'measurements':
            measurements,

        'total':
            total

    })

@app.route(
    '/api/farm-map/measurements/<int:measurement_id>',
    methods=['DELETE']
)
def delete_farm_map_measurement(
    measurement_id
):

    user_id = session.get(
        'user_id'
    )


    if not user_id:

        return jsonify({
            'success': False,
            'message':
                'Login ဝင်ထားရန်လိုအပ်ပါသည်။'
        }), 401


    deleted = (
        delete_farm_measurement(
            measurement_id,
            user_id
        )
    )


    if not deleted:

        return jsonify({
            'success': False,
            'message':
                'Measurement မတွေ့ပါ။'
        }), 404


    return jsonify({
        'success': True
    })

@app.route(
    '/api/farm-map/measurements',
    methods=['DELETE']
)
def delete_all_farm_map_measurements():

    user_id = session.get(
        'user_id'
    )


    if not user_id:

        return jsonify({
            'success': False,
            'message':
                'Login ဝင်ထားရန်လိုအပ်ပါသည်။'
        }), 401


    delete_all_farm_measurements(
        user_id
    )


    return jsonify({
        'success': True,
        'message':
            'တိုင်းတာမှုအားလုံးကို ဖျက်ပြီးပါပြီ။'
    })

@app.route('/api/farm-measurements/save', methods=['POST'])
def save_farm_measurements():

    if 'user_id' not in session:
        return jsonify({
            'success': False,
            'message': 'Login required'
        }), 401

    data = request.get_json()

    township = data.get('township')
    village = data.get('village')
    measurements = data.get('measurements', [])
    total_area = data.get('total_area_acres', 0)

    conn = Database.get_connection()

    cursor = conn.cursor()

    for item in measurements:

        cursor.execute("""
            INSERT INTO farm_measurements
            (
                user_id,
                township,
                village,
                area_acres,
                area_square_meters,
                area_square_feet
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            session['user_id'],
            township,
            village,
            item.get('area_acres', 0),
            item.get('area_square_meters', 0),
            item.get('area_square_feet', 0)
        ))

    conn.commit()
    conn.close()

    return jsonify({
        'success': True,
        'message': 'Measurement saved successfully',
        'total_area_acres': total_area
    })


# ==================== RUN ====================
if __name__ == "__main__":
    print("=" * 65)
    print("🌾 Myanmar Rice Pest & Disease Prediction System")
    print(f"Dataset: {'FOUND' if rice_dataset is not None else 'NOT FOUND'}")
    print(f"OpenRouter: {'ON' if openrouter_connected else 'OFF'}")
    print(f"Claude: {'ON' if claude_connected else 'OFF'}")
    print(f"Gemini: {'ON' if gemini_connected else 'OFF'}")
    print("🌐 http://127.0.0.1:5000")
    print("=" * 65)
    app.run(debug=True, host="127.0.0.1", port=5000)