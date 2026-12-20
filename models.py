# models.py
import sqlite3
import os
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import pytz

# ============================================================
# DISEASE IMAGES MAPPING
# ============================================================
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

DATABASE_PATH = os.path.join(os.path.dirname(__file__), 'instance', 'ricecultivation.db')

# Set Myanmar timezone
MYANMAR_TZ = pytz.timezone('Asia/Yangon')

class Database:
    @staticmethod
    def get_connection():
        os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def init_db():
        conn = Database.get_connection()
        cursor = conn.cursor()

        # ============================================================
        # USERS TABLE
        # ============================================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL,
                full_name TEXT,
                phone TEXT,
                role TEXT DEFAULT 'user',
                is_active INTEGER DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_login TIMESTAMP
            )
        ''')

        # ============================================================
        # FARMING CALENDAR TABLE (with timeline_id)
        # ============================================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS farming_calendar (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                event_date DATE NOT NULL,
                event_type TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                crop_type TEXT,
                location TEXT,
                notes TEXT,
                timeline_id TEXT DEFAULT 'default',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')

        # Check if timeline_id column exists, if not add it (for existing databases)
        try:
            cursor.execute('SELECT timeline_id FROM farming_calendar LIMIT 1')
        except sqlite3.OperationalError:
            cursor.execute('ALTER TABLE farming_calendar ADD COLUMN timeline_id TEXT DEFAULT "default"')
            print("✅ Added timeline_id column to farming_calendar table")

        # ============================================================
        # PUBLIC CHAT / FORUM TABLES
        # ============================================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS forum_posts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                image_url TEXT,
                post_type TEXT DEFAULT 'text',
                views INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS forum_comments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                content TEXT NOT NULL,
                image_url TEXT,
                parent_id INTEGER DEFAULT NULL,
                reply_to TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (post_id) REFERENCES forum_posts(id),
                FOREIGN KEY (user_id) REFERENCES users(id),
                FOREIGN KEY (parent_id) REFERENCES forum_comments(id)
            )
        ''')

        # Check if parent_id column exists in forum_comments, if not add it
        try:
            cursor.execute('SELECT parent_id FROM forum_comments LIMIT 1')
        except sqlite3.OperationalError:
            cursor.execute('ALTER TABLE forum_comments ADD COLUMN parent_id INTEGER DEFAULT NULL')
            print("✅ Added parent_id column to forum_comments table")

        try:
            cursor.execute('SELECT reply_to FROM forum_comments LIMIT 1')
        except sqlite3.OperationalError:
            cursor.execute('ALTER TABLE forum_comments ADD COLUMN reply_to TEXT')
            print("✅ Added reply_to column to forum_comments table")

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS forum_reactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                post_id INTEGER,
                comment_id INTEGER,
                user_id INTEGER NOT NULL,
                reaction_type TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (post_id) REFERENCES forum_posts(id),
                FOREIGN KEY (comment_id) REFERENCES forum_comments(id),
                FOREIGN KEY (user_id) REFERENCES users(id),
                CHECK (post_id IS NOT NULL OR comment_id IS NOT NULL)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS forum_follows (
                user_id INTEGER NOT NULL,
                post_id INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (user_id, post_id),
                FOREIGN KEY (user_id) REFERENCES users(id),
                FOREIGN KEY (post_id) REFERENCES forum_posts(id)
            )
        ''')

        # ============================================================
        # WEATHER DATA TABLES
        # ============================================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weather_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location TEXT,
                date DATE NOT NULL,
                temperature REAL,
                humidity REAL,
                rainfall REAL,
                wind_speed REAL,
                weather_condition TEXT,
                forecast TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(location, date)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS weather_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                alert_type TEXT,
                message TEXT,
                severity TEXT,
                is_read INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')

        # ============================================================
        # DISEASE HISTORY TABLE
        # ============================================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS disease_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                disease_name TEXT NOT NULL,
                confidence REAL,
                detection_result TEXT,
                symptoms TEXT,
                treatment TEXT,
                cause TEXT,
                category TEXT,
                leaf_color TEXT,
                spot_shape TEXT,
                spot_color TEXT,
                leaf_drying TEXT,
                stem_condition TEXT,
                panicle_condition TEXT,
                growth_stage TEXT,
                weather_condition TEXT,
                symptom_description TEXT,
                additional_symptoms TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')

        # ============================================================
        # CHAT HISTORY TABLE
        # ============================================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                session_id TEXT NOT NULL,
                message TEXT NOT NULL,
                response TEXT NOT NULL,
                intent TEXT,
                source TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')

        # For existing databases, add session_id column
        try:
            cursor.execute('SELECT session_id FROM chat_history LIMIT 1')
        except sqlite3.OperationalError:
            cursor.execute('ALTER TABLE chat_history ADD COLUMN session_id TEXT DEFAULT "default"')
            print("✅ Added session_id column to chat_history table")

        # ============================================================
        # PRIVATE CHAT TABLES
        # ============================================================
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS private_chat_rooms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_name TEXT,
                created_by INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (created_by) REFERENCES users(id)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS private_chat_participants (
                room_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                joined_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_read_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (room_id, user_id),
                FOREIGN KEY (room_id) REFERENCES private_chat_rooms(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS private_chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                room_id INTEGER NOT NULL,
                user_id INTEGER NOT NULL,
                message TEXT NOT NULL,
                image_url TEXT,
                is_read INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (room_id) REFERENCES private_chat_rooms(id),
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
        ''')

        # Add indexes for better performance
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_private_messages_room
            ON private_chat_messages (room_id, created_at)
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_private_participants_user
            ON private_chat_participants (user_id)
        ''')

        # ============================================================
        # FARM MEASUREMENTS
        # ============================================================

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS farm_measurements (
            id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER NOT NULL,

            township TEXT NOT NULL,

            village TEXT,

            area_acres REAL DEFAULT 0,

            area_square_meters REAL DEFAULT 0,

            area_square_feet REAL DEFAULT 0,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id)
            REFERENCES users(id)
        );
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS
            idx_farm_measurements_user
            ON farm_measurements(user_id)
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS
            idx_farm_measurements_village
            ON farm_measurements(village)
        ''')

        conn.commit()
        conn.close()
        print("✅ Database initialized successfully!")


# ============================================================
# USER CLASS
# ============================================================
class User:
    @staticmethod
    def create(username, email, password, full_name=None, phone=None):
        conn = Database.get_connection()
        cursor = conn.cursor()
        try:
            hashed_password = generate_password_hash(password)
            current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
            cursor.execute('''
                INSERT INTO users (username, email, password, full_name, phone, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (username, email, hashed_password, full_name, phone, current_time, current_time))
            conn.commit()
            user_id = cursor.lastrowid
            conn.close()
            return user_id
        except sqlite3.IntegrityError:
            conn.close()
            return None

    @staticmethod
    def get_by_username(username):
        conn = Database.get_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        return user

    @staticmethod
    def get_by_email(email):
        conn = Database.get_connection()
        user = conn.execute('SELECT * FROM users WHERE email = ?', (email,)).fetchone()
        conn.close()
        return user

    @staticmethod
    def get_by_id(user_id):
        conn = Database.get_connection()
        user = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
        conn.close()
        return user

    @staticmethod
    def update_last_login(user_id):
        conn = Database.get_connection()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
        conn.execute('UPDATE users SET last_login = ? WHERE id = ?', (current_time, user_id))
        conn.commit()
        conn.close()

    @staticmethod
    def update_profile(user_id, full_name=None, phone=None):
        conn = Database.get_connection()
        cursor = conn.cursor()
        updates = []
        params = []
        if full_name:
            updates.append("full_name = ?")
            params.append(full_name)
        if phone:
            updates.append("phone = ?")
            params.append(phone)
        if updates:
            current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
            updates.append("updated_at = ?")
            params.append(current_time)
            params.append(user_id)
            cursor.execute(f'''
                UPDATE users
                SET {', '.join(updates)}
                WHERE id = ?
            ''', params)
            conn.commit()
        conn.close()
        return True

    @staticmethod
    def change_password(user_id, new_password):
        conn = Database.get_connection()
        hashed_password = generate_password_hash(new_password)
        conn.execute('UPDATE users SET password = ? WHERE id = ?', (hashed_password, user_id))
        conn.commit()
        conn.close()
        return True

    @staticmethod
    def update_username(user_id, new_username):
        conn = Database.get_connection()
        try:
            existing = conn.execute(
                'SELECT id FROM users WHERE username = ? AND id != ?',
                (new_username, user_id)
            ).fetchone()
            if existing:
                conn.close()
                return False, "ဤအသုံးပြုသူအမည်ကို အခြားသူတစ်ဦးက အသုံးပြုနေပါသည်။"

            current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
            conn.execute(
                'UPDATE users SET username = ?, updated_at = ? WHERE id = ?',
                (new_username, current_time, user_id)
            )
            conn.commit()
            conn.close()
            return True, "အသုံးပြုသူအမည် အောင်မြင်စွာ ပြောင်းလဲပြီးပါပြီ။"
        except sqlite3.IntegrityError:
            conn.close()
            return False, "ဤအသုံးပြုသူအမည်ကို အခြားသူတစ်ဦးက အသုံးပြုနေပါသည်။"

    @staticmethod
    def update_email(user_id, new_email):
        conn = Database.get_connection()
        try:
            existing = conn.execute(
                'SELECT id FROM users WHERE email = ? AND id != ?',
                (new_email, user_id)
            ).fetchone()
            if existing:
                conn.close()
                return False, "ဤအီးမေးလ်ကို အခြားသူတစ်ဦးက အသုံးပြုနေပါသည်။"

            current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
            conn.execute(
                'UPDATE users SET email = ?, updated_at = ? WHERE id = ?',
                (new_email, current_time, user_id)
            )
            conn.commit()
            conn.close()
            return True, "အီးမေးလ် အောင်မြင်စွာ ပြောင်းလဲပြီးပါပြီ။"
        except sqlite3.IntegrityError:
            conn.close()
            return False, "ဤအီးမေးလ်ကို အခြားသူတစ်ဦးက အသုံးပြုနေပါသည်။"

    @staticmethod
    def get_all_users(limit=100):
        conn = Database.get_connection()
        users = conn.execute('''
            SELECT id, username, email, full_name, phone, role,
                   created_at, last_login, is_active
            FROM users
            ORDER BY created_at DESC
            LIMIT ?
        ''', (limit,)).fetchall()
        conn.close()
        return users

    @staticmethod
    def get_user_count():
        conn = Database.get_connection()
        count = conn.execute('SELECT COUNT(*) as total FROM users').fetchone()
        conn.close()
        return count['total'] if count else 0

    @staticmethod
    def delete_user(user_id):
        conn = Database.get_connection()
        conn.execute('DELETE FROM users WHERE id = ?', (user_id,))
        conn.commit()
        conn.close()
        return True

    @staticmethod
    def activate_user(user_id):
        conn = Database.get_connection()
        conn.execute('UPDATE users SET is_active = 1 WHERE id = ?', (user_id,))
        conn.commit()
        conn.close()
        return True

    @staticmethod
    def deactivate_user(user_id):
        conn = Database.get_connection()
        conn.execute('UPDATE users SET is_active = 0 WHERE id = ?', (user_id,))
        conn.commit()
        conn.close()
        return True


# ============================================================
# FARMING CALENDAR CLASS
# ============================================================
class FarmingCalendar:
    @staticmethod
    def create(user_id, event_date, event_type, title, description=None, crop_type=None, location=None, notes=None, timeline_id='default'):
        conn = Database.get_connection()
        cursor = conn.cursor()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute('''
            INSERT INTO farming_calendar (user_id, event_date, event_type, title, description, crop_type, location, notes, timeline_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, event_date, event_type, title, description, crop_type, location, notes, timeline_id, current_time, current_time))
        conn.commit()
        calendar_id = cursor.lastrowid
        conn.close()
        return calendar_id

    @staticmethod
    def get_by_user(user_id, limit=50):
        conn = Database.get_connection()
        events = conn.execute('''
            SELECT * FROM farming_calendar
            WHERE user_id = ?
            ORDER BY event_date ASC
            LIMIT ?
        ''', (user_id, limit)).fetchall()
        conn.close()
        return events

    @staticmethod
    def get_by_timeline(user_id, timeline_id):
        conn = Database.get_connection()
        events = conn.execute('''
            SELECT * FROM farming_calendar
            WHERE user_id = ? AND timeline_id = ?
            ORDER BY event_date ASC
        ''', (user_id, timeline_id)).fetchall()
        conn.close()
        return events

    @staticmethod
    def get_by_user_and_date(user_id, start_date, end_date):
        conn = Database.get_connection()
        events = conn.execute('''
            SELECT * FROM farming_calendar
            WHERE user_id = ?
            AND event_date BETWEEN ? AND ?
            ORDER BY event_date ASC
        ''', (user_id, start_date, end_date)).fetchall()
        conn.close()
        return events

    @staticmethod
    def get_by_id(calendar_id):
        conn = Database.get_connection()
        event = conn.execute('SELECT * FROM farming_calendar WHERE id = ?', (calendar_id,)).fetchone()
        conn.close()
        return event

    @staticmethod
    def update(calendar_id, **kwargs):
        conn = Database.get_connection()
        cursor = conn.cursor()
        updates = []
        params = []
        for key, value in kwargs.items():
            if value is not None and key != 'id':
                updates.append(f"{key} = ?")
                params.append(value)
        if updates:
            current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
            updates.append("updated_at = ?")
            params.append(current_time)
            params.append(calendar_id)
            cursor.execute(f'''
                UPDATE farming_calendar
                SET {', '.join(updates)}
                WHERE id = ?
            ''', params)
            conn.commit()
        conn.close()
        return True

    @staticmethod
    def delete(calendar_id):
        conn = Database.get_connection()
        conn.execute('DELETE FROM farming_calendar WHERE id = ?', (calendar_id,))
        conn.commit()
        conn.close()
        return True

    @staticmethod
    def get_all(user_id):
        conn = Database.get_connection()
        events = conn.execute('''
            SELECT * FROM farming_calendar
            WHERE user_id = ?
            ORDER BY event_date ASC
        ''', (user_id,)).fetchall()
        conn.close()
        return events

    @staticmethod
    def get_all_timelines(user_id):
        conn = Database.get_connection()
        timelines = conn.execute('''
            SELECT DISTINCT timeline_id FROM farming_calendar
            WHERE user_id = ?
            ORDER BY timeline_id
        ''', (user_id,)).fetchall()
        conn.close()
        return timelines

    @staticmethod
    def delete_by_timeline(user_id, timeline_id):
        conn = Database.get_connection()
        conn.execute('DELETE FROM farming_calendar WHERE user_id = ? AND timeline_id = ?', (user_id, timeline_id))
        conn.commit()
        conn.close()
        return True


# ============================================================
# HELPER FUNCTIONS - USERS
# ============================================================

def init_database():
    Database.init_db()

def get_user(username):
    return User.get_by_username(username)

def get_user_by_email(email):
    return User.get_by_email(email)

def get_user_by_id(user_id):
    return User.get_by_id(user_id)

def create_user(username, email, password, full_name=None, phone=None):
    return User.create(username, email, password, full_name, phone)

def verify_user(username, password):
    user = get_user(username)
    if user and check_password_hash(user["password"], password):
        return user
    return None

def update_last_login(user_id):
    User.update_last_login(user_id)

def update_user_profile(user_id, full_name=None, phone=None):
    return User.update_profile(user_id, full_name, phone)

def change_user_password(user_id, new_password):
    return User.change_password(user_id, new_password)

def update_user_username(user_id, new_username):
    return User.update_username(user_id, new_username)

def update_user_email(user_id, new_email):
    return User.update_email(user_id, new_email)

def get_all_users(limit=100):
    return User.get_all_users(limit)

def get_user_count():
    return User.get_user_count()

def delete_user(user_id):
    return User.delete_user(user_id)

def activate_user(user_id):
    return User.activate_user(user_id)

def deactivate_user(user_id):
    return User.deactivate_user(user_id)


# ============================================================
# HELPER FUNCTIONS - FARMING CALENDAR
# ============================================================

def create_farming_event(user_id, event_date, event_type, title, description=None, crop_type=None, location=None, notes=None, timeline_id='default'):
    return FarmingCalendar.create(user_id, event_date, event_type, title, description, crop_type, location, notes, timeline_id)

def get_farming_events(user_id, limit=50):
    return FarmingCalendar.get_by_user(user_id, limit)

def get_farming_events_by_timeline(user_id, timeline_id):
    return FarmingCalendar.get_by_timeline(user_id, timeline_id)

def get_farming_events_by_date(user_id, start_date, end_date):
    return FarmingCalendar.get_by_user_and_date(user_id, start_date, end_date)

def get_farming_event_by_id(calendar_id):
    return FarmingCalendar.get_by_id(calendar_id)

def update_farming_event(calendar_id, **kwargs):
    return FarmingCalendar.update(calendar_id, **kwargs)

def delete_farming_event(calendar_id):
    return FarmingCalendar.delete(calendar_id)

def get_all_farming_events(user_id):
    return FarmingCalendar.get_all(user_id)

def get_all_timelines(user_id):
    return FarmingCalendar.get_all_timelines(user_id)

def delete_timeline(user_id, timeline_id):
    return FarmingCalendar.delete_by_timeline(user_id, timeline_id)


# ============================================================
# DISEASE HISTORY FUNCTIONS
# ============================================================

def save_disease_history(user_id, image_filename, disease_name, confidence, detection_result, symptoms=None, treatment=None):
    try:
        conn = Database.get_connection()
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
    try:
        conn = Database.get_connection()
        history = conn.execute('''
            SELECT * FROM disease_history
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
        ''', (user_id, limit)).fetchall()
        conn.close()

        result = []
        for row in history:
            result.append(dict(row))
        return result
    except Exception as e:
        print(f"Error getting disease history: {e}")
        return []

def get_disease_history_by_id(history_id, user_id):
    try:
        conn = Database.get_connection()
        record = conn.execute('''
            SELECT * FROM disease_history
            WHERE id = ? AND user_id = ?
        ''', (history_id, user_id)).fetchone()
        conn.close()
        return dict(record) if record else None
    except Exception as e:
        print(f"Error getting disease history by ID: {e}")
        return None

def delete_disease_history(history_id, user_id):
    try:
        conn = Database.get_connection()
        record = conn.execute('SELECT user_id FROM disease_history WHERE id = ?', (history_id,)).fetchone()
        if record and record['user_id'] == user_id:
            conn.execute('DELETE FROM disease_history WHERE id = ?', (history_id,))
            conn.commit()
            conn.close()
            return True
        conn.close()
        return False
    except Exception as e:
        print(f"Error deleting disease history: {e}")
        return False


# ============================================================
# CHAT HISTORY FUNCTIONS
# ============================================================

def get_chat_history(user_id, limit=50, session_id=None):
    try:
        conn = Database.get_connection()

        if session_id:
            history = conn.execute('''
                SELECT id, session_id, message, response, intent, source, created_at
                FROM chat_history
                WHERE user_id = ? AND session_id = ?
                ORDER BY created_at ASC
                LIMIT ?
            ''', (user_id, session_id, limit)).fetchall()
        else:
            history = conn.execute('''
                SELECT
                    session_id,
                    MIN(id) as id,
                    MIN(created_at) as created_at,
                    (SELECT message FROM chat_history WHERE session_id = ch.session_id ORDER BY created_at ASC LIMIT 1) as first_message,
                    COUNT(*) as message_count
                FROM chat_history ch
                WHERE user_id = ?
                GROUP BY session_id
                ORDER BY created_at DESC
                LIMIT ?
            ''', (user_id, limit)).fetchall()

        conn.close()

        result = []
        for row in history:
            result.append(dict(row))
        return result
    except Exception as e:
        print(f"Error getting chat history: {e}")
        return []

def get_chat_session_messages(user_id, session_id):
    try:
        conn = Database.get_connection()
        messages = conn.execute('''
            SELECT id, message, response, intent, source, created_at
            FROM chat_history
            WHERE user_id = ? AND session_id = ?
            ORDER BY created_at ASC
        ''', (user_id, session_id)).fetchall()
        conn.close()
        return [dict(row) for row in messages]
    except Exception as e:
        print(f"Error getting chat session: {e}")
        return []

def save_chat_message(user_id, message, response, intent=None, source=None, session_id=None):
    try:
        conn = Database.get_connection()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')

        if not session_id:
            session_id = f"session_{datetime.now(MYANMAR_TZ).strftime('%Y%m%d_%H%M%S')}_{user_id}"

        conn.execute('''
            INSERT INTO chat_history
            (user_id, session_id, message, response, intent, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, session_id, message, response, intent, source, current_time))
        conn.commit()
        conn.close()
        return session_id
    except Exception as e:
        print(f"Error saving chat message: {e}")
        return None


# ============================================================
# ARTICLE FUNCTIONS (Placeholder)
# ============================================================

def get_articles(category=None, limit=50):
    return []

def get_article_by_id(article_id):
    return None

def save_article(user_id, article_id):
    return True

def unsave_article(user_id, article_id):
    return True

def is_article_saved(user_id, article_id):
    return False

def get_saved_articles(user_id):
    return []


# ============================================================
# FORUM / PUBLIC CHAT CLASSES
# ============================================================

class ForumPost:
    @staticmethod
    def create(user_id, title, content, image_url=None, post_type='text'):
        conn = Database.get_connection()
        cursor = conn.cursor()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute('''
            INSERT INTO forum_posts (user_id, title, content, image_url, post_type, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (user_id, title, content, image_url, post_type, current_time, current_time))
        conn.commit()
        post_id = cursor.lastrowid
        conn.close()
        return post_id

    @staticmethod
    def get_all(limit=50, offset=0):
        conn = Database.get_connection()
        posts = conn.execute('''
            SELECT p.*, u.username, u.full_name,
                   (SELECT COUNT(*) FROM forum_comments WHERE post_id = p.id) as comment_count,
                   (SELECT COUNT(*) FROM forum_reactions WHERE post_id = p.id) as reaction_count
            FROM forum_posts p
            LEFT JOIN users u ON p.user_id = u.id
            ORDER BY p.created_at DESC
            LIMIT ? OFFSET ?
        ''', (limit, offset)).fetchall()
        conn.close()
        return posts

    @staticmethod
    def get_by_id(post_id):
        conn = Database.get_connection()
        post = conn.execute('''
            SELECT p.*, u.username, u.full_name,
                   (SELECT COUNT(*) FROM forum_comments WHERE post_id = p.id) as comment_count,
                   (SELECT COUNT(*) FROM forum_reactions WHERE post_id = p.id) as reaction_count
            FROM forum_posts p
            LEFT JOIN users u ON p.user_id = u.id
            WHERE p.id = ?
        ''', (post_id,)).fetchone()
        conn.close()
        return post

    @staticmethod
    def increment_views(post_id):
        conn = Database.get_connection()
        conn.execute('UPDATE forum_posts SET views = views + 1 WHERE id = ?', (post_id,))
        conn.commit()
        conn.close()

    @staticmethod
    def delete(post_id, user_id):
        conn = Database.get_connection()
        post = conn.execute('SELECT user_id FROM forum_posts WHERE id = ?', (post_id,)).fetchone()
        if post and post['user_id'] == user_id:
            conn.execute('DELETE FROM forum_comments WHERE post_id = ?', (post_id,))
            conn.execute('DELETE FROM forum_reactions WHERE post_id = ?', (post_id,))
            conn.execute('DELETE FROM forum_posts WHERE id = ?', (post_id,))
            conn.commit()
            conn.close()
            return True
        conn.close()
        return False


class ForumComment:
    @staticmethod
    def create(post_id, user_id, content, image_url=None, parent_id=None, reply_to=None):
        conn = Database.get_connection()
        cursor = conn.cursor()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute('''
            INSERT INTO forum_comments (post_id, user_id, content, image_url, parent_id, reply_to, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (post_id, user_id, content, image_url, parent_id, reply_to, current_time, current_time))
        conn.commit()
        comment_id = cursor.lastrowid
        conn.close()
        return comment_id

    @staticmethod
    def get_by_post(post_id, limit=50):
        conn = Database.get_connection()
        comments = conn.execute('''
            SELECT c.*, u.username, u.full_name,
                   (SELECT COUNT(*) FROM forum_reactions WHERE comment_id = c.id) as reaction_count
            FROM forum_comments c
            LEFT JOIN users u ON c.user_id = u.id
            WHERE c.post_id = ?
            ORDER BY c.created_at ASC
            LIMIT ?
        ''', (post_id, limit)).fetchall()
        conn.close()

        result = []
        for comment in comments:
            result.append({
                'id': comment['id'],
                'post_id': comment['post_id'],
                'user_id': comment['user_id'],
                'content': comment['content'],
                'image_url': comment['image_url'],
                'parent_id': comment['parent_id'] if 'parent_id' in comment.keys() else None,
                'reply_to': comment['reply_to'] if 'reply_to' in comment.keys() else None,
                'created_at': comment['created_at'],
                'username': comment['username'],
                'full_name': comment['full_name'],
                'reaction_count': comment['reaction_count']
            })
        return result

    @staticmethod
    def delete(comment_id, user_id):
        conn = Database.get_connection()
        comment = conn.execute('SELECT user_id FROM forum_comments WHERE id = ?', (comment_id,)).fetchone()
        if comment and comment['user_id'] == user_id:
            conn.execute('DELETE FROM forum_comments WHERE parent_id = ?', (comment_id,))
            conn.execute('DELETE FROM forum_reactions WHERE comment_id = ?', (comment_id,))
            conn.execute('DELETE FROM forum_comments WHERE id = ?', (comment_id,))
            conn.commit()
            conn.close()
            return True
        conn.close()
        return False

    @staticmethod
    def delete_all_by_post(post_id):
        conn = Database.get_connection()
        conn.execute('DELETE FROM forum_comments WHERE post_id = ?', (post_id,))
        conn.commit()
        conn.close()
        return True


class ForumReaction:
    @staticmethod
    def toggle(user_id, post_id=None, comment_id=None, reaction_type='like'):
        conn = Database.get_connection()
        cursor = conn.cursor()

        if post_id:
            existing = cursor.execute('''
                SELECT id FROM forum_reactions
                WHERE user_id = ? AND post_id = ? AND reaction_type = ?
            ''', (user_id, post_id, reaction_type)).fetchone()
        else:
            existing = cursor.execute('''
                SELECT id FROM forum_reactions
                WHERE user_id = ? AND comment_id = ? AND reaction_type = ?
            ''', (user_id, comment_id, reaction_type)).fetchone()

        if existing:
            cursor.execute('DELETE FROM forum_reactions WHERE id = ?', (existing['id'],))
            conn.commit()
            conn.close()
            return {'action': 'removed'}
        else:
            if post_id:
                cursor.execute('''
                    INSERT INTO forum_reactions (user_id, post_id, reaction_type)
                    VALUES (?, ?, ?)
                ''', (user_id, post_id, reaction_type))
            else:
                cursor.execute('''
                    INSERT INTO forum_reactions (user_id, comment_id, reaction_type)
                    VALUES (?, ?, ?)
                ''', (user_id, comment_id, reaction_type))
            conn.commit()
            conn.close()
            return {'action': 'added'}

    @staticmethod
    def get_reactions(post_id=None, comment_id=None):
        conn = Database.get_connection()
        if post_id:
            reactions = conn.execute('''
                SELECT reaction_type, COUNT(*) as count,
                       GROUP_CONCAT(DISTINCT user_id) as user_ids
                FROM forum_reactions
                WHERE post_id = ?
                GROUP BY reaction_type
            ''', (post_id,)).fetchall()
        else:
            reactions = conn.execute('''
                SELECT reaction_type, COUNT(*) as count,
                       GROUP_CONCAT(DISTINCT user_id) as user_ids
                FROM forum_reactions
                WHERE comment_id = ?
                GROUP BY reaction_type
            ''', (comment_id,)).fetchall()
        conn.close()
        return reactions


# ============================================================
# FORUM HELPER FUNCTIONS
# ============================================================

def create_forum_post(user_id, title, content, image_url=None, post_type='text'):
    return ForumPost.create(user_id, title, content, image_url, post_type)

def get_forum_posts(limit=50, offset=0):
    return ForumPost.get_all(limit, offset)

def get_forum_post(post_id):
    return ForumPost.get_by_id(post_id)

def delete_forum_post(post_id, user_id):
    return ForumPost.delete(post_id, user_id)

def create_forum_comment(post_id, user_id, content, image_url=None, parent_id=None, reply_to=None):
    return ForumComment.create(post_id, user_id, content, image_url, parent_id, reply_to)

def get_forum_comments(post_id, limit=50):
    return ForumComment.get_by_post(post_id, limit)

def delete_forum_comment(comment_id, user_id):
    return ForumComment.delete(comment_id, user_id)

def toggle_reaction(user_id, post_id=None, comment_id=None, reaction_type='like'):
    return ForumReaction.toggle(user_id, post_id, comment_id, reaction_type)

def get_reactions(post_id=None, comment_id=None):
    return ForumReaction.get_reactions(post_id, comment_id)


# ============================================================
# PRIVATE CHAT CLASSES
# ============================================================

class PrivateChatRoom:
    @staticmethod
    def create(created_by, room_name=None):
        conn = Database.get_connection()
        cursor = conn.cursor()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')

        cursor.execute('''
            INSERT INTO private_chat_rooms (room_name, created_by, created_at)
            VALUES (?, ?, ?)
        ''', (room_name, created_by, current_time))
        conn.commit()
        room_id = cursor.lastrowid
        conn.close()
        return room_id

    @staticmethod
    def add_participant(room_id, user_id):
        conn = Database.get_connection()
        cursor = conn.cursor()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')

        try:
            cursor.execute('''
                INSERT INTO private_chat_participants (room_id, user_id, joined_at)
                VALUES (?, ?, ?)
            ''', (room_id, user_id, current_time))
            conn.commit()
            conn.close()
            return True
        except sqlite3.IntegrityError:
            conn.close()
            return False

    @staticmethod
    def get_rooms_for_user(user_id):
        conn = Database.get_connection()
        rooms = conn.execute('''
            SELECT
                r.id,
                r.room_name,
                r.created_by,
                r.created_at,
                (SELECT COUNT(*) FROM private_chat_participants WHERE room_id = r.id) as participant_count,
                (SELECT COUNT(*) FROM private_chat_messages WHERE room_id = r.id AND is_read = 0 AND user_id != ?) as unread_count,
                (SELECT message FROM private_chat_messages WHERE room_id = r.id ORDER BY created_at DESC LIMIT 1) as last_message,
                (SELECT user_id FROM private_chat_messages WHERE room_id = r.id ORDER BY created_at DESC LIMIT 1) as last_sender_id,
                (SELECT created_at FROM private_chat_messages WHERE room_id = r.id ORDER BY created_at DESC LIMIT 1) as last_message_time
            FROM private_chat_rooms r
            JOIN private_chat_participants p ON r.id = p.room_id
            WHERE p.user_id = ?
            ORDER BY last_message_time DESC, r.created_at DESC
        ''', (user_id, user_id)).fetchall()
        conn.close()
        return rooms

    @staticmethod
    def get_room_participants(room_id, exclude_user_id=None):
        conn = Database.get_connection()
        if exclude_user_id:
            participants = conn.execute('''
                SELECT u.id, u.username, u.full_name, p.joined_at
                FROM private_chat_participants p
                JOIN users u ON p.user_id = u.id
                WHERE p.room_id = ? AND u.id != ?
            ''', (room_id, exclude_user_id)).fetchall()
        else:
            participants = conn.execute('''
                SELECT u.id, u.username, u.full_name, p.joined_at
                FROM private_chat_participants p
                JOIN users u ON p.user_id = u.id
                WHERE p.room_id = ?
            ''', (room_id,)).fetchall()
        conn.close()
        return participants

    @staticmethod
    def get_room_messages(room_id, user_id, limit=50, before_id=None):
        conn = Database.get_connection()

        # Mark messages as read for this user
        conn.execute('''
            UPDATE private_chat_messages
            SET is_read = 1
            WHERE room_id = ? AND user_id != ? AND is_read = 0
        ''', (room_id, user_id))
        conn.commit()

        if before_id:
            messages = conn.execute('''
                SELECT m.*, u.username, u.full_name
                FROM private_chat_messages m
                JOIN users u ON m.user_id = u.id
                WHERE m.room_id = ? AND m.id < ?
                ORDER BY m.created_at DESC
                LIMIT ?
            ''', (room_id, before_id, limit)).fetchall()
        else:
            messages = conn.execute('''
                SELECT m.*, u.username, u.full_name
                FROM private_chat_messages m
                JOIN users u ON m.user_id = u.id
                WHERE m.room_id = ?
                ORDER BY m.created_at DESC
                LIMIT ?
            ''', (room_id, limit)).fetchall()

        conn.close()
        return messages[::-1]  # Return in chronological order

    @staticmethod
    def send_message(room_id, user_id, message, image_url=None):
        conn = Database.get_connection()
        cursor = conn.cursor()
        current_time = datetime.now(MYANMAR_TZ).strftime('%Y-%m-%d %H:%M:%S')

        cursor.execute('''
            INSERT INTO private_chat_messages (room_id, user_id, message, image_url, created_at)
            VALUES (?, ?, ?, ?, ?)
        ''', (room_id, user_id, message, image_url, current_time))
        conn.commit()
        msg_id = cursor.lastrowid
        conn.close()
        return msg_id

    @staticmethod
    def get_or_create_private_room(user1_id, user2_id):
        """Get existing private room between two users or create new one"""
        conn = Database.get_connection()

        # Check if room already exists between these two users
        room = conn.execute('''
            SELECT r.id
            FROM private_chat_rooms r
            JOIN private_chat_participants p1 ON r.id = p1.room_id AND p1.user_id = ?
            JOIN private_chat_participants p2 ON r.id = p2.room_id AND p2.user_id = ?
            WHERE (SELECT COUNT(*) FROM private_chat_participants WHERE room_id = r.id) = 2
        ''', (user1_id, user2_id)).fetchone()

        if room:
            conn.close()
            return room['id']

        conn.close()

        # Create new room
        room_id = PrivateChatRoom.create(user1_id)
        PrivateChatRoom.add_participant(room_id, user1_id)
        PrivateChatRoom.add_participant(room_id, user2_id)
        return room_id

    @staticmethod
    def get_unread_count(user_id):
        """Get total unread messages for a user"""
        conn = Database.get_connection()
        count = conn.execute('''
            SELECT COUNT(*) as count
            FROM private_chat_messages m
            JOIN private_chat_participants p ON m.room_id = p.room_id
            WHERE p.user_id = ? AND m.user_id != ? AND m.is_read = 0
        ''', (user_id, user_id)).fetchone()
        conn.close()
        return count['count'] if count else 0

    @staticmethod
    def delete_message(message_id, user_id):
        """Delete a message (only if user is the sender)"""
        conn = Database.get_connection()
        cursor = conn.cursor()

        # Check if user is the sender of the message
        message = cursor.execute('''
            SELECT user_id FROM private_chat_messages WHERE id = ?
        ''', (message_id,)).fetchone()

        if message and message['user_id'] == user_id:
            # Delete the message
            cursor.execute('DELETE FROM private_chat_messages WHERE id = ?', (message_id,))
            conn.commit()
            conn.close()
            return True

        conn.close()
        return False

    @staticmethod
    def mark_messages_as_read(room_id, user_id):
        """Mark all messages in a room as read for a specific user"""
        conn = Database.get_connection()
        conn.execute('''
            UPDATE private_chat_messages
            SET is_read = 1
            WHERE room_id = ? AND user_id != ? AND is_read = 0
        ''', (room_id, user_id))
        conn.commit()
        conn.close()
        return True

    @staticmethod
    def get_unread_count_for_room(room_id, user_id):
        """Get unread count for a specific room"""
        conn = Database.get_connection()
        count = conn.execute('''
            SELECT COUNT(*) as count
            FROM private_chat_messages
            WHERE room_id = ? AND user_id != ? AND is_read = 0
        ''', (room_id, user_id)).fetchone()
        conn.close()
        return count['count'] if count else 0

# ============================================================
# Add these helper functions
# ============================================================

def delete_private_message(message_id, user_id):
    return PrivateChatRoom.delete_message(message_id, user_id)

def mark_room_messages_as_read(room_id, user_id):
    return PrivateChatRoom.mark_messages_as_read(room_id, user_id)

def get_room_unread_count(room_id, user_id):
    return PrivateChatRoom.get_unread_count_for_room(room_id, user_id)

# ============================================================
# PRIVATE CHAT HELPER FUNCTIONS
# ============================================================

def create_private_room(created_by, room_name=None):
    return PrivateChatRoom.create(created_by, room_name)

def add_room_participant(room_id, user_id):
    return PrivateChatRoom.add_participant(room_id, user_id)

def get_private_rooms(user_id):
    return PrivateChatRoom.get_rooms_for_user(user_id)

def get_room_participants(room_id, exclude_user_id=None):
    return PrivateChatRoom.get_room_participants(room_id, exclude_user_id)

def get_room_messages(room_id, user_id, limit=50, before_id=None):
    return PrivateChatRoom.get_room_messages(room_id, user_id, limit, before_id)

def send_private_message(room_id, user_id, message, image_url=None):
    return PrivateChatRoom.send_message(room_id, user_id, message, image_url)

def get_or_create_private_room(user1_id, user2_id):
    return PrivateChatRoom.get_or_create_private_room(user1_id, user2_id)

def get_private_unread_count(user_id):
    return PrivateChatRoom.get_unread_count(user_id)

def get_disease_image(disease_name):
    """Get image URL for a disease"""
    filename = DISEASE_IMAGES.get(disease_name, "")
    if filename:
        return f"/static/disease_img/{filename}"
    return None

# ============================================================
# FARM MEASUREMENT FUNCTIONS
# ============================================================

def save_farm_measurement(
    user_id,
    village,
    field_type,
    area_m2,
    area_sqft,
    area_acres,
    polygon_geojson
):
    conn = Database.get_connection()

    current_time = datetime.now(
        MYANMAR_TZ
    ).strftime('%Y-%m-%d %H:%M:%S')

    cursor = conn.cursor()

    cursor.execute('''
        INSERT INTO farm_measurements (
            user_id,
            region,
            township,
            village,
            field_type,
            area_m2,
            area_sqft,
            area_acres,
            polygon_geojson,
            measured_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        user_id,
        'ဧရာဝတီတိုင်းဒေသကြီး',
        'မအူပင်မြို့နယ်',
        village,
        field_type,
        area_m2,
        area_sqft,
        area_acres,
        polygon_geojson,
        current_time
    ))

    conn.commit()

    measurement_id = cursor.lastrowid

    conn.close()

    return measurement_id


def get_farm_measurements(user_id):
    conn = Database.get_connection()

    rows = conn.execute('''
        SELECT *
        FROM farm_measurements
        WHERE user_id = ?
        ORDER BY measured_at DESC
    ''', (user_id,)).fetchall()

    conn.close()

    return [dict(row) for row in rows]


def get_farm_measurement_total(user_id):
    conn = Database.get_connection()

    row = conn.execute('''
        SELECT
            COUNT(*) AS measurement_count,
            COALESCE(SUM(area_acres), 0) AS total_acres,
            COALESCE(SUM(area_m2), 0) AS total_m2,
            COALESCE(SUM(area_sqft), 0) AS total_sqft
        FROM farm_measurements
        WHERE user_id = ?
    ''', (user_id,)).fetchone()

    conn.close()

    return dict(row)


def delete_farm_measurement(
    measurement_id,
    user_id
):
    conn = Database.get_connection()

    cursor = conn.cursor()

    cursor.execute('''
        DELETE FROM farm_measurements
        WHERE id = ?
        AND user_id = ?
    ''', (
        measurement_id,
        user_id
    ))

    deleted = cursor.rowcount > 0

    conn.commit()

    conn.close()

    return deleted


def delete_all_farm_measurements(user_id):
    conn = Database.get_connection()

    conn.execute('''
        DELETE FROM farm_measurements
        WHERE user_id = ?
    ''', (user_id,))

    conn.commit()

    conn.close()

    return True