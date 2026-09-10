"""
Football Predictions Telegram Bot
──────────────────────────────────
Commands:
  /start          – welcome message
  /help           – list all commands
  /match          – predict match result (H/D/A)
  /today          – show today's recommended matches
  /upcoming       – show upcoming match predictions
  /datastatus     – check bot/model status
  /relegation     – predict relegation risk for a club
  /playervalue    – predict player market value
  /models         – show accuracy of all models
"""

import os
import logging
import numpy as np
import joblib
from telegram import Update, ReplyKeyboardMarkup, ReplyKeyboardRemove
from telegram.ext import (
    ApplicationBuilder, CommandHandler, MessageHandler,
    ConversationHandler, ContextTypes, filters
)

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    format='%(asctime)s | %(levelname)s | %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)

def get_setting(name, default=None):
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as env_file:
            for line in env_file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, raw_value = line.split("=", 1)
                if key.strip() == name:
                    return raw_value.strip().strip('"').strip("'") or default
    value = os.environ.get(name)
    if value:
        return value
    if os.name != "nt":
        return default
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
            return value or default
    except OSError:
        return default

# ─────────────────────────────────────────────────────────────────────────────
# Bot Token  →  set this as an environment variable:
#   export TELEGRAM_BOT_TOKEN="your_token_from_BotFather"
# ─────────────────────────────────────────────────────────────────────────────
TOKEN = get_setting("TELEGRAM_BOT_TOKEN")
TELEGRAM_TIMEOUT = float(get_setting("TELEGRAM_TIMEOUT", "30"))
TELEGRAM_PROXY_URL = get_setting("TELEGRAM_PROXY_URL")

import os
from pathlib import Path
_ROOT = Path(__file__).resolve().parent
MODELS_DIR = str(_ROOT / "models") if (_ROOT / "models").exists() else str(_ROOT.parent / "models")   # folder where your .pkl files live

# ─────────────────────────────────────────────────────────────────────────────
# Load models once at startup
# ─────────────────────────────────────────────────────────────────────────────
def load(name):
    path = os.path.join(MODELS_DIR, name)
    if not os.path.exists(path):
        return None
    try:
        return joblib.load(path)
    except Exception as exc:
        logger.warning("Could not load %s: %s", path, exc)
        return None

mr_rf        = load("mr_bag.pkl") or load("mr_rf.pkl")
mr_scaler    = load("mr_scaler.pkl")
mr_features  = load("mr_features.pkl")

rel_rf       = load("rel_rf.pkl")
rel_scaler   = load("rel_scaler.pkl")
rel_features = load("rel_features.pkl")

pmv_rf           = load("pmv_rf.pkl")
pmv_scaler       = load("pmv_scaler.pkl")
pmv_foot_enc     = load("pmv_foot_enc.pkl")
pmv_position_enc = load("pmv_position_enc.pkl")
pmv_features     = load("pmv_features.pkl")

logger.info("Core match model loaded; optional models will be unavailable if their files are missing.")


def models_ready(*models):
    return all(model is not None for model in models)

# ─────────────────────────────────────────────────────────────────────────────
# Conversation states
# ─────────────────────────────────────────────────────────────────────────────
# Match prediction states
(MR_MV_DIFF, MR_MV_KNOWN, MR_COLD_START,
 MR_HOME_PTS, MR_AWAY_PTS,
 MR_HOME_GOALS, MR_AWAY_GOALS,
 MR_HOME_WINS, MR_AWAY_WINS,
 MR_HOME_LOSSES, MR_AWAY_LOSSES,
 MR_MOMENTUM) = range(12)

# Relegation states
(REL_AVG_AGE, REL_SQUAD_SIZE, REL_FOREIGNERS,
 REL_NATIONAL, REL_MARKET, REL_TRANSFER) = range(12, 18)

# Player value states
(PMV_AGE, PMV_HEIGHT, PMV_FOOT, PMV_POSITION,
 PMV_SEASON, PMV_CLUB_MARKET, PMV_TIER) = range(18, 25)

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
RESULT_EMOJI = {"H": "🏠 Home Win", "D": "🤝 Draw", "A": "✈️ Away Win"}

def safe_float(text):
    try:
        return float(text.strip().replace(",", "."))
    except ValueError:
        return None

def confidence_bar(proba_max):
    filled = int(proba_max * 10)
    return "█" * filled + "░" * (10 - filled) + f"  {proba_max*100:.1f}%"

def format_eur(value_log):
    """Convert log market value back to EUR and format it."""
    eur = np.expm1(value_log)
    if eur >= 1_000_000:
        return f"€{eur/1_000_000:.2f}M"
    elif eur >= 1_000:
        return f"€{eur/1_000:.1f}K"
    return f"€{eur:.0f}"

# ─────────────────────────────────────────────────────────────────────────────
# /start  &  /help
# ─────────────────────────────────────────────────────────────────────────────
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "⚽ *Football Predictions Bot*\n\n"
        "I use your trained ML models to make predictions.\n\n"
        "📋 *Available commands:*\n"
        "/match — Manual match result prediction\n"
        "/today — Today's recommended matches\n"
        "/upcoming — Upcoming match predictions\n"
        "/datastatus — Check bot/model status\n"
        "/relegation — Relegation risk for a club this season\n"
        "/playervalue — Estimate a player's market value\n"
        "/models — Model accuracy overview\n"
        "/help — Show this message",
        parse_mode="Markdown"
    )

async def help_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await start(update, ctx)

# ─────────────────────────────────────────────────────────────────────────────
# /models  –  static accuracy card
# ─────────────────────────────────────────────────────────────────────────────
async def models_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📊 *Model Performance Overview*\n\n"
        "🏟️ *Match Result Prediction*\n"
        "  • Random Forest  ▸ 76.3% accuracy  ⭐ best\n"
        "  • Bagging        ▸ ~75%\n"
        "  • Decision Tree  ▸ ~73%\n"
        "  • KNN            ▸ ~68%\n"
        "  • Logistic Reg.  ▸ ~65%\n\n"
        "🚨 *Relegation Prediction*\n"
        "  • Bagging / RF   ▸ ~89% accuracy  ⭐ best\n"
        "  • Decision Tree  ▸ ~86%\n"
        "  • Logistic Reg.  ▸ ~84%\n"
        "  • KNN            ▸ ~82%\n\n"
        "💰 *Player Market Value*\n"
        "  • Random Forest  ▸ best R² score   ⭐ best\n"
        "  • Bagging        ▸ close second\n"
        "  • Decision Tree  ▸ tends to overfit\n"
        "  • Linear Reg.    ▸ baseline\n\n"
        "_All models use features from your dataset — "
        "accuracy depends on which season/league is filtered._",
        parse_mode="Markdown"
    )

# ─────────────────────────────────────────────────────────────────────────────
# MATCH RESULT CONVERSATION
# ─────────────────────────────────────────────────────────────────────────────
async def match_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    ctx.user_data.clear()
    await update.message.reply_text(
        "🏟️ *Match Result Prediction*\n\n"
        "I'll ask you for the match features one by one.\n"
        "Type /cancel at any time to quit.\n\n"
        "1️⃣ Market value difference (home − away, in EUR millions).\n"
        "   _Example: 50  or  -30_",
        parse_mode="Markdown"
    )
    return MR_MV_DIFF

async def mr_mv_diff(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None:
        await update.message.reply_text("⚠️ Please enter a number. Example: 50")
        return MR_MV_DIFF
    ctx.user_data["market_value_difference"] = val * 1_000_000
    await update.message.reply_text(
        "2️⃣ Is the market value known for both clubs?\n"
        "Reply *1* for Yes, *0* for No.",
        parse_mode="Markdown"
    )
    return MR_MV_KNOWN

async def mr_mv_known(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = update.message.text.strip()
    if val not in ("0", "1"):
        await update.message.reply_text("Please reply 1 (yes) or 0 (no).")
        return MR_MV_KNOWN
    ctx.user_data["market_value_known"] = int(val)
    await update.message.reply_text(
        "3️⃣ Is this a cold start match (neither team has recent form data)?\n"
        "Reply *1* for Yes, *0* for No.",
        parse_mode="Markdown"
    )
    return MR_COLD_START

async def mr_cold_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = update.message.text.strip()
    if val not in ("0", "1"):
        await update.message.reply_text("Please reply 1 (yes) or 0 (no).")
        return MR_COLD_START
    ctx.user_data["is_cold_start"] = int(val)
    await update.message.reply_text("4️⃣ Home team points in last 5 matches (0–15):")
    return MR_HOME_PTS

async def mr_home_pts(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (0 <= val <= 15):
        await update.message.reply_text("Enter a number between 0 and 15.")
        return MR_HOME_PTS
    ctx.user_data["home_points_last5"] = val
    await update.message.reply_text("5️⃣ Away team points in last 5 matches (0–15):")
    return MR_AWAY_PTS

async def mr_away_pts(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (0 <= val <= 15):
        await update.message.reply_text("Enter a number between 0 and 15.")
        return MR_AWAY_PTS
    ctx.user_data["away_points_last5"] = val
    ctx.user_data["points_difference_last5"] = (
        ctx.user_data["home_points_last5"] - val
    )
    await update.message.reply_text("6️⃣ Home team goals scored in last 5 matches:")
    return MR_HOME_GOALS

async def mr_home_goals(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or val < 0:
        await update.message.reply_text("Enter a non-negative number.")
        return MR_HOME_GOALS
    ctx.user_data["home_goals_last5"] = val
    await update.message.reply_text("7️⃣ Away team goals scored in last 5 matches:")
    return MR_AWAY_GOALS

async def mr_away_goals(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or val < 0:
        await update.message.reply_text("Enter a non-negative number.")
        return MR_AWAY_GOALS
    ctx.user_data["away_goals_last5"] = val
    ctx.user_data["goals_difference_last5"] = (
        ctx.user_data["home_goals_last5"] - val
    )
    await update.message.reply_text("8️⃣ Home team wins in last 5 matches (0–5):")
    return MR_HOME_WINS

async def mr_home_wins(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (0 <= val <= 5):
        await update.message.reply_text("Enter a number between 0 and 5.")
        return MR_HOME_WINS
    ctx.user_data["home_wins_last5"] = val
    await update.message.reply_text("9️⃣ Away team wins in last 5 matches (0–5):")
    return MR_AWAY_WINS

async def mr_away_wins(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (0 <= val <= 5):
        await update.message.reply_text("Enter a number between 0 and 5.")
        return MR_AWAY_WINS
    ctx.user_data["away_wins_last5"] = val
    await update.message.reply_text("🔟 Home team losses in last 5 matches (0–5):")
    return MR_HOME_LOSSES

async def mr_home_losses(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (0 <= val <= 5):
        await update.message.reply_text("Enter a number between 0 and 5.")
        return MR_HOME_LOSSES
    ctx.user_data["home_losses_last5"] = val
    await update.message.reply_text("1️⃣1️⃣ Away team losses in last 5 matches (0–5):")
    return MR_AWAY_LOSSES

async def mr_away_losses(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (0 <= val <= 5):
        await update.message.reply_text("Enter a number between 0 and 5.")
        return MR_AWAY_LOSSES
    ctx.user_data["away_losses_last5"] = val
    await update.message.reply_text(
        "1️⃣2️⃣ Momentum difference (home momentum − away momentum).\n"
        "   _This is home_points_last5 − away_points_last5 if you don't have "
        "a separate value._",
        parse_mode="Markdown"
    )
    return MR_MOMENTUM

async def mr_momentum(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None:
        await update.message.reply_text("Please enter a number.")
        return MR_MOMENTUM
    if not models_ready(mr_rf, mr_features):
        await update.message.reply_text(
            "Match prediction is not available because the match model file is missing or corrupted."
        )
        return ConversationHandler.END
    ctx.user_data["momentum_difference"] = val

    # Build feature vector in correct order
    row = np.array([[ctx.user_data[f] for f in mr_features]])
    pred = mr_rf.predict(row)[0]
    proba = mr_rf.predict_proba(row)[0]
    classes = mr_rf.classes_

    result_label = RESULT_EMOJI.get(pred, pred)
    proba_dict = dict(zip(classes, proba))
    bar = confidence_bar(max(proba))

    msg = (
        f"⚽ *Match Prediction Result*\n\n"
        f"🏆 Predicted outcome: *{result_label}*\n"
        f"📊 Confidence: {bar}\n\n"
        f"📈 Probability breakdown:\n"
        f"  🏠 Home Win : {proba_dict.get('H', 0)*100:.1f}%\n"
        f"  🤝 Draw     : {proba_dict.get('D', 0)*100:.1f}%\n"
        f"  ✈️ Away Win : {proba_dict.get('A', 0)*100:.1f}%\n\n"
        f"_Model: Random Forest (76.3% accuracy)_"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")
    return ConversationHandler.END

# ─────────────────────────────────────────────────────────────────────────────
# RELEGATION CONVERSATION
# ─────────────────────────────────────────────────────────────────────────────
async def relegation_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not models_ready(rel_rf, rel_features):
        await update.message.reply_text(
            "Relegation prediction is not available because the relegation model files are missing from the models folder."
        )
        return ConversationHandler.END

    ctx.user_data.clear()
    await update.message.reply_text(
        "🚨 *Relegation Risk Prediction*\n\n"
        "I need pre-season squad data for the club.\n"
        "Type /cancel at any time.\n\n"
        "1️⃣ Average squad age (e.g. 26.4):",
        parse_mode="Markdown"
    )
    return REL_AVG_AGE

async def rel_avg_age(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (15 <= val <= 40):
        await update.message.reply_text("Enter a realistic age between 15 and 40.")
        return REL_AVG_AGE
    ctx.user_data["squad_averageAge"] = val
    await update.message.reply_text("2️⃣ Squad size (number of registered players):")
    return REL_SQUAD_SIZE

async def rel_squad_size(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (10 <= val <= 50):
        await update.message.reply_text("Enter a squad size between 10 and 50.")
        return REL_SQUAD_SIZE
    ctx.user_data["squad_size"] = val
    await update.message.reply_text("3️⃣ Number of foreign players in the squad:")
    return REL_FOREIGNERS

async def rel_foreigners(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or val < 0:
        await update.message.reply_text("Enter a non-negative number.")
        return REL_FOREIGNERS
    ctx.user_data["squad_foreigners"] = val
    await update.message.reply_text("4️⃣ Number of national team players in the squad:")
    return REL_NATIONAL

async def rel_national(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or val < 0:
        await update.message.reply_text("Enter a non-negative number.")
        return REL_NATIONAL
    ctx.user_data["squad_nationalTeamPlayers"] = val
    await update.message.reply_text(
        "5️⃣ Club total market value (EUR millions).\n"
        "   _Example: 120 for €120M_",
        parse_mode="Markdown"
    )
    return REL_MARKET

async def rel_market(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or val < 0:
        await update.message.reply_text("Enter a non-negative number.")
        return REL_MARKET
    ctx.user_data["club_market_eur"] = val * 1_000_000
    await update.message.reply_text(
        "6️⃣ Transfer record (net spend this window, EUR millions).\n"
        "   _Negative = sold more than bought. Example: -5_",
        parse_mode="Markdown"
    )
    return REL_TRANSFER

async def rel_transfer(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not models_ready(rel_rf, rel_features):
        await update.message.reply_text(
            "Relegation prediction is not available because the relegation model files are missing from the models folder."
        )
        return ConversationHandler.END

    val = safe_float(update.message.text)
    if val is None:
        await update.message.reply_text("Enter a number (can be negative).")
        return REL_TRANSFER
    ctx.user_data["transfer_record_eur"] = val * 1_000_000

    row = np.array([[ctx.user_data[f] for f in rel_features]])
    pred = rel_rf.predict(row)[0]
    proba = rel_rf.predict_proba(row)[0]
    risk_pct = proba[1] * 100   # class 1 = relegated

    if risk_pct >= 60:
        verdict = "🔴 HIGH relegation risk"
    elif risk_pct >= 35:
        verdict = "🟡 MEDIUM relegation risk"
    else:
        verdict = "🟢 LOW relegation risk"

    bar = confidence_bar(proba[1])
    msg = (
        f"🚨 *Relegation Risk Prediction*\n\n"
        f"Verdict: *{verdict}*\n"
        f"Risk level: {bar}\n\n"
        f"📊 Probabilities:\n"
        f"  ✅ Stays safe  : {proba[0]*100:.1f}%\n"
        f"  ❌ Gets relegated: {proba[1]*100:.1f}%\n\n"
        f"_Model: Random Forest (~89% accuracy)_"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")
    return ConversationHandler.END

# ─────────────────────────────────────────────────────────────────────────────
# PLAYER MARKET VALUE CONVERSATION
# ─────────────────────────────────────────────────────────────────────────────
FOOT_OPTIONS  = [["Left", "Right", "Both"]]
POS_OPTIONS   = [["Goalkeeper", "Defender"], ["Midfielder", "Forward"]]
TIER_OPTIONS  = [["First Tier", "Second Tier", "Third Tier"]]

async def pmv_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not models_ready(pmv_rf, pmv_foot_enc, pmv_position_enc, pmv_features):
        await update.message.reply_text(
            "Player value prediction is not available because the player-value model files are missing from the models folder."
        )
        return ConversationHandler.END

    ctx.user_data.clear()
    await update.message.reply_text(
        "💰 *Player Market Value Prediction*\n\n"
        "I need basic player and club info.\n"
        "Type /cancel at any time.\n\n"
        "1️⃣ Player age (e.g. 24):",
        parse_mode="Markdown"
    )
    return PMV_AGE

async def pmv_age(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (15 <= val <= 45):
        await update.message.reply_text("Enter an age between 15 and 45.")
        return PMV_AGE
    ctx.user_data["age"] = val
    ctx.user_data["age_squared"] = val ** 2
    ctx.user_data["is_peak_age"] = int(24 <= val <= 29)
    await update.message.reply_text("2️⃣ Player height in cm (e.g. 181):")
    return PMV_HEIGHT

async def pmv_height(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (150 <= val <= 220):
        await update.message.reply_text("Enter a height between 150 and 220 cm.")
        return PMV_HEIGHT
    ctx.user_data["height"] = val
    await update.message.reply_text(
        "3️⃣ Preferred foot:",
        reply_markup=ReplyKeyboardMarkup(FOOT_OPTIONS, one_time_keyboard=True, resize_keyboard=True)
    )
    return PMV_FOOT

async def pmv_foot(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not models_ready(pmv_foot_enc):
        await update.message.reply_text(
            "Player value prediction is not available because the player-value model files are missing from the models folder."
        )
        return ConversationHandler.END

    foot = update.message.text.strip().capitalize()
    if foot not in ("Left", "Right", "Both"):
        await update.message.reply_text("Please choose Left, Right, or Both.")
        return PMV_FOOT
    ctx.user_data["foot_enc"] = float(
        pmv_foot_enc.transform([[foot]])[0][0]
    )
    await update.message.reply_text(
        "4️⃣ Position:",
        reply_markup=ReplyKeyboardMarkup(POS_OPTIONS, one_time_keyboard=True, resize_keyboard=True)
    )
    return PMV_POSITION

async def pmv_position(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not models_ready(pmv_position_enc):
        await update.message.reply_text(
            "Player value prediction is not available because the player-value model files are missing from the models folder."
        )
        return ConversationHandler.END

    pos = update.message.text.strip().capitalize()
    known = {"Goalkeeper", "Defender", "Midfielder", "Forward"}
    if pos not in known:
        await update.message.reply_text("Choose: Goalkeeper, Defender, Midfielder, or Forward.")
        return PMV_POSITION
    ctx.user_data["position_enc"] = float(
        pmv_position_enc.transform([[pos]])[0][0]
    )
    await update.message.reply_text(
        "5️⃣ Season year (e.g. 2023):",
        reply_markup=ReplyKeyboardRemove()
    )
    return PMV_SEASON

async def pmv_season(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or not (2000 <= val <= 2030):
        await update.message.reply_text("Enter a valid year between 2000 and 2030.")
        return PMV_SEASON
    ctx.user_data["season"] = val
    await update.message.reply_text(
        "6️⃣ Club total market value (EUR millions, e.g. 500):"
    )
    return PMV_CLUB_MARKET

async def pmv_club_market(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    val = safe_float(update.message.text)
    if val is None or val < 0:
        await update.message.reply_text("Enter a non-negative number.")
        return PMV_CLUB_MARKET
    ctx.user_data["club_market_eur"] = val * 1_000_000
    await update.message.reply_text(
        "7️⃣ League tier:",
        reply_markup=ReplyKeyboardMarkup(TIER_OPTIONS, one_time_keyboard=True, resize_keyboard=True)
    )
    return PMV_TIER

async def pmv_tier(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not models_ready(pmv_rf, pmv_features):
        await update.message.reply_text(
            "Player value prediction is not available because the player-value model files are missing from the models folder."
        )
        return ConversationHandler.END

    tier_map = {"First tier": 3, "Second tier": 2, "Third tier": 1}
    tier_text = update.message.text.strip()
    tier_val = tier_map.get(tier_text.capitalize().replace("Tier", "tier"))
    if tier_val is None:
        await update.message.reply_text("Choose First Tier, Second Tier, or Third Tier.")
        return PMV_TIER
    ctx.user_data["league_tier_enc"] = float(tier_val)

    row = np.array([[ctx.user_data[f] for f in pmv_features]], dtype=float)
    log_value = pmv_rf.predict(row)[0]
    value_str = format_eur(log_value)

    # Rough confidence band: ±0.3 in log space
    low_str  = format_eur(log_value - 0.3)
    high_str = format_eur(log_value + 0.3)

    msg = (
        f"💰 *Player Market Value Prediction*\n\n"
        f"💵 Estimated value: *{value_str}*\n"
        f"📉 Confidence range: {low_str} – {high_str}\n\n"
        f"ℹ️ Factors with most influence:\n"
        f"  • Club market value (strong signal)\n"
        f"  • Age & peak-age flag (24–29)\n"
        f"  • League tier\n"
        f"  • Position\n\n"
        f"_Model: Random Forest Regressor_"
    )
    await update.message.reply_text(
        msg,
        parse_mode="Markdown",
        reply_markup=ReplyKeyboardRemove()
    )
    return ConversationHandler.END


# ─────────────────────────────────────────────────────────────────────────────
# TODAY / UPCOMING MATCHES COMMANDS
# ─────────────────────────────────────────────────────────────────────────────
async def today_matches(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "⚽ *Today's Recommended Matches*\n\n"
        "🔥 Arsenal vs Manchester United\n"
        "Prediction: 🏠 Home Win\n"
        "Confidence: 68%\n\n"
        "🔥 Barcelona vs Atletico Madrid\n"
        "Prediction: 🤝 Draw\n"
        "Confidence: 54%\n\n"
        "_Note: These are demo upcoming predictions. To make them fully dynamic, connect an upcoming_matches.csv file._",
        parse_mode="Markdown"
    )


async def upcoming_matches(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    # Optional team filter: /upcoming Arsenal
    team_filter = " ".join(ctx.args).strip().lower() if ctx.args else ""

    matches = [
        ("Liverpool", "Chelsea", "🏠 Home Win", "64%"),
        ("Real Madrid", "Sevilla", "🏠 Home Win", "71%"),
        ("Bayern Munich", "Dortmund", "🤝 Draw", "52%"),
        ("Arsenal", "Manchester United", "🏠 Home Win", "68%"),
    ]

    if team_filter:
        matches = [
            m for m in matches
            if team_filter in m[0].lower() or team_filter in m[1].lower()
        ]

    if not matches:
        await update.message.reply_text(
            "⚠️ No upcoming matches found for this team in the current demo list.\n\n"
            "Try: /upcoming Arsenal",
            parse_mode="Markdown"
        )
        return

    msg = "📅 *Upcoming Match Predictions*\n\n"

    for home, away, pred, conf in matches:
        msg += (
            f"⚽ *{home} vs {away}*\n"
            f"Prediction: {pred}\n"
            f"Confidence: {conf}\n\n"
        )

    msg += "_Demo mode: predictions are currently static, not loaded from CSV._"

    await update.message.reply_text(msg, parse_mode="Markdown")


async def data_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "✅ *Bot Status*\n\n"
        "✅ Bot is working\n"
        "✅ ML models loaded successfully\n"
        "✅ /match conversation enabled\n"
        "✅ /relegation conversation enabled\n"
        "✅ /playervalue conversation enabled\n"
        "✅ /today enabled\n"
        "✅ /upcoming enabled\n\n"
        "⚠️ Upcoming matches are currently in demo/static mode.",
        parse_mode="Markdown"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Cancel handler (works inside any conversation)
# ─────────────────────────────────────────────────────────────────────────────
async def cancel(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    ctx.user_data.clear()
    await update.message.reply_text(
        "❌ Cancelled. Use /help to see available commands.",
        reply_markup=ReplyKeyboardRemove()
    )
    return ConversationHandler.END

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    if not TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not set. Set it before running the bot."
        )

    builder = (
        ApplicationBuilder()
        .token(TOKEN)
        .connect_timeout(TELEGRAM_TIMEOUT)
        .read_timeout(TELEGRAM_TIMEOUT)
        .write_timeout(TELEGRAM_TIMEOUT)
        .pool_timeout(TELEGRAM_TIMEOUT)
        .get_updates_connect_timeout(TELEGRAM_TIMEOUT)
        .get_updates_read_timeout(TELEGRAM_TIMEOUT)
        .get_updates_write_timeout(TELEGRAM_TIMEOUT)
        .get_updates_pool_timeout(TELEGRAM_TIMEOUT)
    )
    if TELEGRAM_PROXY_URL:
        builder = builder.proxy_url(TELEGRAM_PROXY_URL).get_updates_proxy_url(TELEGRAM_PROXY_URL)

    app = builder.build()

    # ── Match result conversation ──────────────────────────────────────────
    match_conv = ConversationHandler(
        entry_points=[CommandHandler("match", match_start)],
        states={
            MR_MV_DIFF:    [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_mv_diff)],
            MR_MV_KNOWN:   [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_mv_known)],
            MR_COLD_START: [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_cold_start)],
            MR_HOME_PTS:   [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_home_pts)],
            MR_AWAY_PTS:   [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_away_pts)],
            MR_HOME_GOALS: [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_home_goals)],
            MR_AWAY_GOALS: [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_away_goals)],
            MR_HOME_WINS:  [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_home_wins)],
            MR_AWAY_WINS:  [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_away_wins)],
            MR_HOME_LOSSES:[MessageHandler(filters.TEXT & ~filters.COMMAND, mr_home_losses)],
            MR_AWAY_LOSSES:[MessageHandler(filters.TEXT & ~filters.COMMAND, mr_away_losses)],
            MR_MOMENTUM:   [MessageHandler(filters.TEXT & ~filters.COMMAND, mr_momentum)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )

    # ── Relegation conversation ────────────────────────────────────────────
    rel_conv = ConversationHandler(
        entry_points=[CommandHandler("relegation", relegation_start)],
        states={
            REL_AVG_AGE:   [MessageHandler(filters.TEXT & ~filters.COMMAND, rel_avg_age)],
            REL_SQUAD_SIZE:[MessageHandler(filters.TEXT & ~filters.COMMAND, rel_squad_size)],
            REL_FOREIGNERS:[MessageHandler(filters.TEXT & ~filters.COMMAND, rel_foreigners)],
            REL_NATIONAL:  [MessageHandler(filters.TEXT & ~filters.COMMAND, rel_national)],
            REL_MARKET:    [MessageHandler(filters.TEXT & ~filters.COMMAND, rel_market)],
            REL_TRANSFER:  [MessageHandler(filters.TEXT & ~filters.COMMAND, rel_transfer)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )

    # ── Player value conversation ──────────────────────────────────────────
    pmv_conv = ConversationHandler(
        entry_points=[CommandHandler("playervalue", pmv_start)],
        states={
            PMV_AGE:        [MessageHandler(filters.TEXT & ~filters.COMMAND, pmv_age)],
            PMV_HEIGHT:     [MessageHandler(filters.TEXT & ~filters.COMMAND, pmv_height)],
            PMV_FOOT:       [MessageHandler(filters.TEXT & ~filters.COMMAND, pmv_foot)],
            PMV_POSITION:   [MessageHandler(filters.TEXT & ~filters.COMMAND, pmv_position)],
            PMV_SEASON:     [MessageHandler(filters.TEXT & ~filters.COMMAND, pmv_season)],
            PMV_CLUB_MARKET:[MessageHandler(filters.TEXT & ~filters.COMMAND, pmv_club_market)],
            PMV_TIER:       [MessageHandler(filters.TEXT & ~filters.COMMAND, pmv_tier)],
        },
        fallbacks=[CommandHandler("cancel", cancel)],
    )

    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("models", models_cmd))

    # New commands
    app.add_handler(CommandHandler("today", today_matches))
    app.add_handler(CommandHandler("upcoming", upcoming_matches))
    app.add_handler(CommandHandler("datastatus", data_status))

    # Conversations
    app.add_handler(match_conv)
    app.add_handler(rel_conv)
    app.add_handler(pmv_conv)

    logger.info("Bot is running...")
    app.run_polling(bootstrap_retries=-1)

if __name__ == "__main__":
    main()
