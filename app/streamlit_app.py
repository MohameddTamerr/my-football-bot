from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path

import joblib
import numpy as np
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = (BASE_DIR / "models") if (BASE_DIR / "models").exists() else (BASE_DIR.parent / "models")
UPCOMING_CSV_CANDIDATES = [
    BASE_DIR.parent / "data" / "upcoming_matches.csv",
    BASE_DIR.parent / "Data" / "upcoming_matches.csv",
    BASE_DIR / "Data" / "upcoming_matches.csv",
    BASE_DIR / "data" / "upcoming_matches.csv",
    BASE_DIR / "upcoming_matches.csv",
]

MATCH_HEURISTIC_FEATURES = [
    "market_value_difference",
    "market_value_known",
    "is_cold_start",
    "home_points_last5",
    "away_points_last5",
    "points_difference_last5",
    "home_goals_last5",
    "away_goals_last5",
    "goals_difference_last5",
    "home_wins_last5",
    "away_wins_last5",
    "home_losses_last5",
    "away_losses_last5",
    "momentum_difference",
]

RESULT_LABELS = {"H": "Home Win", "D": "Draw", "A": "Away Win"}


def inject_styles():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(15,157,113,0.10), transparent 28%),
                linear-gradient(180deg, #f5efe2 0%, #f1eadc 100%);
        }
        .block-container {
            padding-top: 1.9rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fffaf1 0%, #f5edde 100%);
            border-right: 1px solid rgba(16,33,26,0.08);
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.2rem;
        }
        [data-baseweb="tab-list"] {
            gap: 0.4rem;
        }
        [data-baseweb="tab"] {
            background: rgba(255,253,248,0.7);
            border-radius: 999px 999px 0 0;
            padding-left: 0.85rem;
            padding-right: 0.85rem;
        }
        .hero {
            background:
                radial-gradient(circle at top right, rgba(255,255,255,0.9), transparent 34%),
                linear-gradient(135deg, rgba(15,157,113,0.16), rgba(255,248,239,0.92));
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 26px;
            padding: 1.65rem 1.7rem;
            margin-bottom: 0.9rem;
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: flex-start;
        }
        .hero-kicker {
            display: inline-block;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: #587367;
            margin-bottom: 0.5rem;
        }
        .hero-copy h1 {
            margin: 0;
            font-size: 2.15rem;
            line-height: 1.02;
        }
        .hero-copy p {
            margin: 0.45rem 0 0 0;
            color: #42524a;
            max-width: 700px;
        }
        .hero-meta {
            min-width: 230px;
            background: rgba(255,253,248,0.78);
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 18px;
            padding: 0.9rem 1rem;
        }
        .hero-meta-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #698177;
        }
        .hero-meta-value {
            margin-top: 0.35rem;
            font-size: 1rem;
            font-weight: 700;
            color: #10211a;
        }
        .hero-meta-note {
            margin-top: 0.3rem;
            color: #55645c;
            font-size: 0.88rem;
        }
        .status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
            margin: 0.15rem 0 1.2rem 0;
        }
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.42rem 0.78rem;
            border-radius: 999px;
            font-size: 0.82rem;
            border: 1px solid transparent;
            background: rgba(255,253,248,0.84);
        }
        .status-ok {
            color: #0f6d4f;
            border-color: rgba(15,109,79,0.12);
            background: #edf8f2;
        }
        .status-warn {
            color: #8d5a00;
            border-color: rgba(141,90,0,0.12);
            background: #fbf1cf;
        }
        .status-info {
            color: #325b73;
            border-color: rgba(50,91,115,0.12);
            background: #e8f2f7;
        }
        .metric-card {
            background: #fffdf8;
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            box-shadow: 0 10px 24px rgba(16,33,26,0.05);
            min-height: 152px;
            position: relative;
            overflow: hidden;
        }
        .metric-card::after {
            content: "";
            position: absolute;
            inset: 0 auto 0 0;
            width: 4px;
            background: linear-gradient(180deg, #0f9d71, rgba(15,157,113,0.15));
        }
        .metric-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #5f6f66;
        }
        .metric-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #10211a;
            margin-top: 0.25rem;
        }
        .metric-note {
            font-size: 0.9rem;
            color: #55645c;
            margin-top: 0.25rem;
        }
        .result-card {
            background: #10211a;
            color: #f7f2e8;
            border-radius: 22px;
            padding: 1.1rem 1.2rem;
            margin: 0.3rem 0 0.8rem 0;
        }
        .result-card h3 {
            margin: 0 0 0.35rem 0;
            font-size: 1.25rem;
        }
        .result-card p {
            margin: 0.25rem 0;
        }
        .section-panel {
            background: rgba(255,253,248,0.72);
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 22px;
            padding: 1rem 1.1rem;
            margin-top: 1rem;
        }
        .section-panel h3 {
            margin: 0 0 0.65rem 0;
            font-size: 1rem;
        }
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.85rem;
            margin-top: 0.5rem;
        }
        .feature-card {
            background: #fffdf8;
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 18px;
            padding: 1rem;
        }
        .feature-title {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6a7a72;
        }
        .feature-value {
            margin-top: 0.45rem;
            font-size: 1.15rem;
            font-weight: 700;
            color: #10211a;
        }
        .feature-note {
            margin-top: 0.4rem;
            font-size: 0.9rem;
            color: #55645c;
        }
        .mini-fixture {
            background: #fffdf8;
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 18px;
            padding: 0.95rem 1rem;
            min-height: 132px;
        }
        .mini-fixture-time {
            font-size: 0.8rem;
            color: #6d7d75;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .mini-fixture-match {
            margin-top: 0.45rem;
            font-weight: 700;
            color: #10211a;
        }
        .mini-fixture-note {
            margin-top: 0.45rem;
            color: #55645c;
            font-size: 0.9rem;
        }
        .fixture-card {
            background: #fffdf8;
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.45rem;
        }
        .fixture-head {
            display: flex;
            justify-content: space-between;
            gap: 0.75rem;
            align-items: flex-start;
        }
        .fixture-card h4 {
            margin: 0 0 0.35rem 0;
        }
        .fixture-date {
            color: #687971;
            font-size: 0.86rem;
        }
        .outcome-pill {
            display: inline-flex;
            align-items: center;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
        }
        .outcome-home {
            background: #e8f5ef;
            color: #0f6d4f;
        }
        .outcome-draw {
            background: #eef2f4;
            color: #425b69;
        }
        .outcome-away {
            background: #f2ecfb;
            color: #5b3e90;
        }
        .source-pill {
            display: inline-block;
            margin-top: 0.45rem;
            font-size: 0.8rem;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            background: #e8f5ef;
            color: #0f6d4f;
        }
        .probability-stack {
            display: grid;
            gap: 0.38rem;
            margin: 0.65rem 0 1rem 0;
        }
        .prob-row {
            display: grid;
            grid-template-columns: 78px 1fr 56px;
            gap: 0.55rem;
            align-items: center;
        }
        .prob-label {
            font-size: 0.82rem;
            color: #5a6b63;
        }
        .prob-track {
            height: 8px;
            background: #ece5d8;
            border-radius: 999px;
            overflow: hidden;
        }
        .prob-fill {
            height: 100%;
            border-radius: 999px;
        }
        .prob-home {
            background: linear-gradient(90deg, #0f9d71, #4ec38d);
        }
        .prob-draw {
            background: linear-gradient(90deg, #8397a4, #aab9c1);
        }
        .prob-away {
            background: linear-gradient(90deg, #6b56ad, #9277dc);
        }
        .prob-value {
            font-size: 0.82rem;
            text-align: right;
            color: #46564f;
        }
        .note-list {
            margin: 0;
            padding-left: 1.1rem;
            color: #45554d;
        }
        .note-list li {
            margin-bottom: 0.35rem;
        }
        .sidebar-card {
            background: rgba(255,253,248,0.82);
            border: 1px solid rgba(16,33,26,0.08);
            border-radius: 18px;
            padding: 0.9rem 0.95rem;
            margin-bottom: 0.8rem;
        }
        .sidebar-card h4 {
            margin: 0 0 0.45rem 0;
            font-size: 0.95rem;
        }
        .sidebar-card p {
            margin: 0.25rem 0;
            color: #55645c;
            font-size: 0.88rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def parse_datetime(raw: str) -> datetime | None:
    if not raw:
        return None

    raw = str(raw).strip()
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            pass

    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


def to_float(value, default: float = 0.0) -> float:
    try:
        text = str(value).strip().replace(",", ".")
        if text == "":
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def normalize_upcoming_row(raw_row: dict[str, object]) -> dict[str, object]:
    row = {}
    for key, value in raw_row.items():
        if key is None:
            continue
        normalized = str(key).strip().lower().replace(" ", "_")
        row[normalized] = value
    return row


def format_display_path(path: Path | None) -> str:
    if path is None:
        return "Not connected"
    try:
        return str(path.relative_to(BASE_DIR)).replace("\\", "/")
    except ValueError:
        return path.name


def format_fixture_datetime(raw: str) -> str:
    parsed = parse_datetime(raw)
    if parsed is None:
        return raw or "Unknown date"
    return parsed.strftime("%d %b %Y | %H:%M")


@st.cache_resource(show_spinner=False)
def load_assets():
    def load_model(name: str):
        path = MODELS_DIR / name
        if not path.exists():
            return None, f"{name} missing"
        try:
            return joblib.load(path), None
        except Exception as exc:
            return None, f"{name} failed to load: {exc}"

    match_model, match_error = load_model("mr_bag.pkl")
    match_features, feature_error = load_model("mr_features.pkl")

    return {
        "match_model": match_model,
        "match_model_error": match_error,
        "match_features": match_features,
        "match_features_error": feature_error,
    }


@st.cache_data(show_spinner=False)
def load_fixture_rows():
    csv_path = next((path for path in UPCOMING_CSV_CANDIDATES if path.exists()), None)
    if csv_path is None:
        return None, [], "Upcoming CSV not found"

    rows = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw_row in reader:
            rows.append(normalize_upcoming_row(raw_row))
    return csv_path, rows, None


def match_model_ready(assets) -> bool:
    return assets["match_model"] is not None and assets["match_features"] is not None


def get_sorted_fixture_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    def sort_key(row):
        raw_date = str(row.get("match_date", row.get("date", ""))).strip()
        parsed = parse_datetime(raw_date)
        return parsed or datetime.max

    return sorted(rows, key=sort_key)


def get_row_teams(row: dict[str, object]) -> tuple[str, str]:
    home = str(row.get("home_team", row.get("home", "Unknown Home"))).strip()
    away = str(row.get("away_team", row.get("away", "Unknown Away"))).strip()
    return home, away


def collect_match_metrics(source: dict[str, object]) -> dict[str, float]:
    home_points = to_float(source.get("home_points_last5"))
    away_points = to_float(source.get("away_points_last5"))
    home_goals = to_float(source.get("home_goals_last5"))
    away_goals = to_float(source.get("away_goals_last5"))
    home_wins = to_float(source.get("home_wins_last5"))
    away_wins = to_float(source.get("away_wins_last5"))
    home_losses = to_float(source.get("home_losses_last5"))
    away_losses = to_float(source.get("away_losses_last5"))

    return {
        "market_value_difference": to_float(source.get("market_value_difference")),
        "market_value_known": to_float(source.get("market_value_known")),
        "is_cold_start": to_float(source.get("is_cold_start")),
        "home_points_last5": home_points,
        "away_points_last5": away_points,
        "points_difference_last5": to_float(
            source.get("points_difference_last5"), home_points - away_points
        ),
        "home_goals_last5": home_goals,
        "away_goals_last5": away_goals,
        "goals_difference_last5": to_float(
            source.get("goals_difference_last5"), home_goals - away_goals
        ),
        "home_wins_last5": home_wins,
        "away_wins_last5": away_wins,
        "home_losses_last5": home_losses,
        "away_losses_last5": away_losses,
        "momentum_difference": to_float(
            source.get("momentum_difference"), home_points - away_points
        ),
    }


def heuristic_missing_features(source: dict[str, object]) -> list[str]:
    missing = []
    for feature in MATCH_HEURISTIC_FEATURES:
        value = source.get(feature)
        if value is None or str(value).strip() == "":
            missing.append(feature)
    return missing


def heuristic_match_prediction(source: dict[str, object]):
    metrics = collect_match_metrics(source)

    score = 0.0
    score += metrics["points_difference_last5"] / 15.0
    score += metrics["goals_difference_last5"] / 10.0
    score += (metrics["home_wins_last5"] - metrics["away_wins_last5"]) / 5.0
    score -= (metrics["home_losses_last5"] - metrics["away_losses_last5"]) / 6.0
    score += metrics["momentum_difference"] / 18.0

    if metrics["market_value_known"] >= 0.5:
        market_diff_millions = metrics["market_value_difference"] / 1_000_000.0
        score += max(min(market_diff_millions / 250.0, 0.75), -0.75)

    if metrics["is_cold_start"] >= 0.5:
        score *= 0.75

    home_share = 1.0 / (1.0 + np.exp(-2.2 * score))
    draw_prob = max(0.12, min(0.30, 0.26 - abs(score) * 0.12))
    remaining = 1.0 - draw_prob
    home_prob = remaining * home_share
    away_prob = remaining - home_prob

    probabilities = {
        "H": float(home_prob),
        "D": float(draw_prob),
        "A": float(away_prob),
    }
    pred = max(probabilities, key=probabilities.get)

    return pred, {
        "probabilities": probabilities,
        "confidence": float(max(probabilities.values())),
        "source": "heuristic",
    }


def classifier_prediction(source: dict[str, object], assets):
    if match_model_ready(assets):
        features = assets["match_features"]
        model = assets["match_model"]
        missing = []
        values = []

        for feature in features:
            if feature not in source or str(source[feature]).strip() == "":
                missing.append(feature)
                values.append(0.0)
                continue
            values.append(to_float(source[feature]))

        if missing:
            return None, None, missing

        row = np.array([values], dtype=float)
        pred = model.predict(row)[0]
        proba = model.predict_proba(row)[0]
        probabilities = {
            label: float(value)
            for label, value in zip(model.classes_, proba)
        }
        return pred, {
            "probabilities": {
                "H": probabilities.get("H", 0.0),
                "D": probabilities.get("D", 0.0),
                "A": probabilities.get("A", 0.0),
            },
            "confidence": float(max(probabilities.values())),
            "source": "model",
        }, []

    missing = heuristic_missing_features(source)
    if missing:
        return None, None, missing
    pred, prediction = heuristic_match_prediction(source)
    return pred, prediction, []


def get_fixture_predictions(rows: list[dict[str, object]], assets, limit: int | None = None):
    selected = rows if limit is None else rows[:limit]
    items = []
    for row in selected:
        result, prediction, missing = classifier_prediction(row, assets)
        items.append(
            {
                "row": row,
                "result": result,
                "prediction": prediction,
                "missing": missing,
            }
        )
    return items


def build_prediction_snapshot(rows: list[dict[str, object]], assets, limit: int = 12) -> dict[str, object]:
    predictions = get_fixture_predictions(rows, assets, limit=limit)
    counts = {"H": 0, "D": 0, "A": 0}
    best_item = None
    fallback_count = 0

    for item in predictions:
        if item["missing"]:
            continue
        counts[item["result"]] = counts.get(item["result"], 0) + 1
        if item["prediction"]["source"] == "heuristic":
            fallback_count += 1
        if best_item is None or item["prediction"]["confidence"] > best_item["prediction"]["confidence"]:
            best_item = item

    return {
        "counts": counts,
        "best_item": best_item,
        "fallback_count": fallback_count,
    }


def get_future_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    today = date.today()
    future_rows = []
    for row in get_sorted_fixture_rows(rows):
        raw_date = str(row.get("match_date", row.get("date", ""))).strip()
        parsed = parse_datetime(raw_date)
        if parsed is None or parsed.date() >= today:
            future_rows.append(row)
    return future_rows


def display_metric_card(label: str, value: str, note: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_status_strip(assets, csv_path: Path | None, fixture_rows: list[dict[str, object]]):
    csv_state = "Connected" if csv_path else "Missing CSV"
    csv_class = "status-ok" if csv_path else "status-warn"
    model_state = "ML ready" if match_model_ready(assets) else "Fallback mode"
    model_class = "status-ok" if match_model_ready(assets) else "status-warn"
    row_state = f"{len(fixture_rows)} fixtures loaded"

    st.markdown(
        f"""
        <div class="status-strip">
            <div class="status-pill {model_class}">Prediction engine: {model_state}</div>
            <div class="status-pill {csv_class}">Dataset: {csv_state}</div>
            <div class="status-pill status-info">Source: {format_display_path(csv_path)}</div>
            <div class="status-pill status-info">{row_state}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_result_card(title: str, prediction, source_label: str):
    probabilities = prediction["probabilities"]
    st.markdown(
        f"""
        <div class="result-card">
            <h3>{title}</h3>
            <p>Prediction: <strong>{RESULT_LABELS.get(prediction['result'], prediction['result'])}</strong></p>
            <p>Confidence: <strong>{prediction['confidence'] * 100:.1f}%</strong></p>
            <p>Home: {probabilities['H'] * 100:.1f}% | Draw: {probabilities['D'] * 100:.1f}% | Away: {probabilities['A'] * 100:.1f}%</p>
            <p>{source_label}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_probability_rows(probabilities: dict[str, float]):
    rows = [
        ("Home", probabilities["H"]),
        ("Draw", probabilities["D"]),
        ("Away", probabilities["A"]),
    ]
    for label, value in rows:
        cols = st.columns([0.18, 0.64, 0.18])
        with cols[0]:
            st.caption(label)
        with cols[1]:
            st.progress(value)
        with cols[2]:
            st.caption(f"{value * 100:.1f}%")


def render_sidebar(assets, csv_path: Path | None, fixture_rows: list[dict[str, object]]):
    future_rows = get_future_rows(fixture_rows)
    snapshot = build_prediction_snapshot(future_rows, assets, limit=8)

    with st.sidebar:
        st.markdown("### Control Room")
        mode_text = "ML classifier active" if match_model_ready(assets) else "Weighted fallback active"
        st.markdown(
            f"""
            <div class="sidebar-card">
                <h4>System State</h4>
                <p>{mode_text}</p>
                <p>Dataset: {format_display_path(csv_path)}</p>
                <p>Fixtures available: {len(fixture_rows)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if snapshot["best_item"] is not None:
            best_row = snapshot["best_item"]["row"]
            home, away = get_row_teams(best_row)
            best_conf = snapshot["best_item"]["prediction"]["confidence"] * 100
            st.markdown(
                f"""
                <div class="sidebar-card">
                    <h4>Strongest Call</h4>
                    <p><strong>{home} vs {away}</strong></p>
                    <p>{RESULT_LABELS.get(snapshot["best_item"]["result"], snapshot["best_item"]["result"])}</p>
                    <p>{best_conf:.1f}% confidence</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="sidebar-card">
                <h4>Prediction Split</h4>
                <p>Home wins: {snapshot['counts']['H']}</p>
                <p>Draws: {snapshot['counts']['D']}</p>
                <p>Away wins: {snapshot['counts']['A']}</p>
                <p>Fallback calls: {snapshot['fallback_count']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_overview(assets, fixture_rows):
    st.subheader("Overview")
    future_rows = get_future_rows(fixture_rows)
    snapshot = build_prediction_snapshot(future_rows, assets, limit=12)

    cols = st.columns(4)
    with cols[0]:
        display_metric_card(
            "Match Engine",
            "ML Ready" if match_model_ready(assets) else "Fallback",
            "Random-forest path if assets load, otherwise weighted form heuristic.",
        )
    with cols[1]:
        display_metric_card(
            "Upcoming Rows",
            str(len(fixture_rows)),
            "Rows loaded from the dynamic upcoming matches CSV.",
        )
    with cols[2]:
        display_metric_card(
            "Prediction Split",
            f"{snapshot['counts']['H']}-{snapshot['counts']['D']}-{snapshot['counts']['A']}",
            "Home / Draw / Away calls in the near-term prediction window.",
        )
    with cols[3]:
        best_conf = snapshot["best_item"]["prediction"]["confidence"] * 100 if snapshot["best_item"] else None
        display_metric_card(
            "Best Confidence",
            f"{best_conf:.1f}%" if best_conf is not None else "N/A",
            "Highest-confidence forecast currently visible to the dashboard.",
        )

    highlight_cols = st.columns([1.35, 1])
    with highlight_cols[0]:
        best_item = snapshot["best_item"]
        if best_item is not None:
            home, away = get_row_teams(best_item["row"])
            raw_date = str(best_item["row"].get("match_date", best_item["row"].get("date", ""))).strip()
            prediction = best_item["prediction"]
            result = RESULT_LABELS.get(best_item["result"], best_item["result"])
            st.markdown(
                f"""
                <div class="section-panel">
                    <h3>Forecast Spotlight</h3>
                    <div class="feature-value">{home} vs {away}</div>
                    <div class="feature-note">{format_fixture_datetime(raw_date)}</div>
                    <div class="feature-note" style="margin-top:0.7rem;">
                        Best current call: <strong>{result}</strong> at <strong>{prediction['confidence'] * 100:.1f}%</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_probability_rows(prediction["probabilities"])
        else:
            st.info("No forecast spotlight available yet.")

    with highlight_cols[1]:
        artifact_cards = [
            (
                "Model Artifact",
                "Present" if (MODELS_DIR / "mr_bag.pkl").exists() else "Missing",
                "Serialized classifier file detected on disk.",
            ),
            (
                "Feature Artifact",
                "Loaded" if assets["match_features"] is not None else "Missing",
                "Required for true ML inference mode.",
            ),
            (
                "Fallback Usage",
                str(snapshot["fallback_count"]),
                "Predictions currently relying on the heuristic engine.",
            ),
            (
                "Review Window",
                str(len(future_rows[:12])),
                "Fixtures scanned for short-horizon overview metrics.",
            ),
        ]
        feature_rows = [st.columns(2), st.columns(2)]
        for idx, (title, value, note) in enumerate(artifact_cards):
            row = idx // 2
            col = idx % 2
            with feature_rows[row][col]:
                st.markdown(
                    f"""
                    <div class="feature-card">
                        <div class="feature-title">{title}</div>
                        <div class="feature-value">{value}</div>
                        <div class="feature-note">{note}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    next_rows = future_rows[:3]
    if next_rows:
        st.markdown("### Next Fixtures")
        st.caption("Closest fixtures from the connected upcoming dataset.")
        columns = st.columns(len(next_rows))
        for column, row in zip(columns, next_rows):
            home, away = get_row_teams(row)
            raw_date = str(row.get("match_date", row.get("date", "Unknown date"))).strip()
            result, prediction, missing = classifier_prediction(row, assets)
            if missing:
                note = f"Waiting for {missing[0]}"
            else:
                note = f"{RESULT_LABELS.get(result, result)} | {prediction['confidence'] * 100:.1f}% confidence"

            with column:
                st.markdown(
                    f"""
                    <div class="mini-fixture">
                        <div class="mini-fixture-time">{format_fixture_datetime(raw_date)}</div>
                        <div class="mini-fixture-match">{home} vs {away}</div>
                        <div class="mini-fixture-note">{note}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    notes = []
    if assets["match_model_error"]:
        notes.append(f"Match model issue: {assets['match_model_error']}")
    if assets["match_features_error"]:
        notes.append(f"Feature list issue: {assets['match_features_error']}")
    if not notes:
        notes.append("All required match prediction assets are available.")

    note_items = "".join(f"<li>{note}</li>" for note in notes)
    st.markdown(
        f"""
        <div class="section-panel">
            <h3>Operational Notes</h3>
            <ul class="note-list">{note_items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_match_predictor(assets):
    st.subheader("Match Predictor")
    st.caption("Manual prediction using the ML model when available, otherwise a weighted fallback heuristic.")

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            market_value_difference = st.number_input(
                "Market value difference (EUR)",
                value=0.0,
                step=1_000_000.0,
            )
            market_value_known = st.selectbox("Market value known", [1.0, 0.0], format_func=lambda x: "Yes" if x else "No")
            is_cold_start = st.selectbox("Cold start", [0.0, 1.0], format_func=lambda x: "No" if x == 0 else "Yes")
            home_points_last5 = st.number_input("Home points last 5", min_value=0.0, max_value=15.0, value=7.0)
            away_points_last5 = st.number_input("Away points last 5", min_value=0.0, max_value=15.0, value=7.0)
        with col2:
            home_goals_last5 = st.number_input("Home goals last 5", min_value=0.0, max_value=25.0, value=6.0)
            away_goals_last5 = st.number_input("Away goals last 5", min_value=0.0, max_value=25.0, value=6.0)
            home_wins_last5 = st.number_input("Home wins last 5", min_value=0.0, max_value=5.0, value=2.0)
            away_wins_last5 = st.number_input("Away wins last 5", min_value=0.0, max_value=5.0, value=2.0)
        with col3:
            home_losses_last5 = st.number_input("Home losses last 5", min_value=0.0, max_value=5.0, value=2.0)
            away_losses_last5 = st.number_input("Away losses last 5", min_value=0.0, max_value=5.0, value=2.0)
            points_difference_last5 = st.number_input(
                "Points difference last 5",
                value=home_points_last5 - away_points_last5,
            )
            goals_difference_last5 = st.number_input(
                "Goals difference last 5",
                value=home_goals_last5 - away_goals_last5,
            )
            momentum_difference = st.number_input(
                "Momentum difference",
                value=home_points_last5 - away_points_last5,
            )

        predict_now = st.button("Predict Match", use_container_width=True)

    if predict_now:
        source = {
            "market_value_difference": market_value_difference,
            "market_value_known": market_value_known,
            "is_cold_start": is_cold_start,
            "home_points_last5": home_points_last5,
            "away_points_last5": away_points_last5,
            "points_difference_last5": points_difference_last5,
            "home_goals_last5": home_goals_last5,
            "away_goals_last5": away_goals_last5,
            "goals_difference_last5": goals_difference_last5,
            "home_wins_last5": home_wins_last5,
            "away_wins_last5": away_wins_last5,
            "home_losses_last5": home_losses_last5,
            "away_losses_last5": away_losses_last5,
            "momentum_difference": momentum_difference,
        }
        result, prediction, missing = classifier_prediction(source, assets)
        if missing:
            st.error(f"Cannot predict. Missing feature example: {missing[0]}")
            return

        prediction["result"] = result
        source_label = "Model source: trained classifier" if prediction["source"] == "model" else "Model source: fallback heuristic"
        result_cols = st.columns([1.08, 0.92])
        with result_cols[0]:
            display_result_card("Predicted Outcome", prediction, source_label)
        with result_cols[1]:
            st.markdown("#### Probability Profile")
            render_probability_rows(prediction["probabilities"])
            st.caption("Distribution shown from the loaded estimator or the weighted fallback engine.")


def render_upcoming_predictions(assets, fixture_rows):
    st.subheader("Upcoming Predictions")
    filter_cols = st.columns([1.2, 0.9, 0.8, 0.8])
    with filter_cols[0]:
        team_filter = st.text_input("Filter by team", placeholder="Bayern, Dortmund, Barcelona...")
    with filter_cols[1]:
        only_future = st.toggle("Only future fixtures", value=True)
    with filter_cols[2]:
        card_limit = st.slider("Cards", min_value=4, max_value=24, value=12, step=4)
    with filter_cols[3]:
        sort_mode = st.selectbox("Sort by", ["Kickoff", "Confidence"])

    filtered_rows = []
    today = date.today()
    for row in get_sorted_fixture_rows(fixture_rows):
        home, away = get_row_teams(row)
        raw_date = str(row.get("match_date", row.get("date", ""))).strip()
        parsed = parse_datetime(raw_date)

        if only_future and parsed and parsed.date() < today:
            continue
        if team_filter:
            query = team_filter.strip().lower()
            if query not in home.lower() and query not in away.lower():
                continue
        filtered_rows.append(row)

    if not filtered_rows:
        st.warning("No upcoming fixtures matched the current filter.")
        return

    items = get_fixture_predictions(filtered_rows, assets)
    if sort_mode == "Confidence":
        items.sort(
            key=lambda item: item["prediction"]["confidence"] if item["prediction"] and not item["missing"] else -1,
            reverse=True,
        )

    visible_items = items[:card_limit]
    summary = build_prediction_snapshot([item["row"] for item in visible_items], assets, limit=len(visible_items))
    summary_cols = st.columns(4)
    with summary_cols[0]:
        st.metric("Visible Fixtures", len(visible_items))
    with summary_cols[1]:
        st.metric("Home Calls", summary["counts"]["H"])
    with summary_cols[2]:
        st.metric("Draw Calls", summary["counts"]["D"])
    with summary_cols[3]:
        st.metric("Away Calls", summary["counts"]["A"])

    for start in range(0, len(visible_items), 2):
        row_cols = st.columns(2)
        pair = visible_items[start:start + 2]
        for column, item in zip(row_cols, pair):
            home, away = get_row_teams(item["row"])
            raw_date = str(item["row"].get("match_date", item["row"].get("date", "Unknown date"))).strip()

            with column:
                if item["missing"]:
                    st.markdown(
                        f"""
                        <div class="fixture-card">
                            <div class="fixture-head">
                                <div>
                                    <h4>{home} vs {away}</h4>
                                    <div class="fixture-date">{format_fixture_datetime(raw_date)}</div>
                                </div>
                                <div class="outcome-pill outcome-draw">Pending</div>
                            </div>
                            <p>Missing data example: {item['missing'][0]}</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    continue

                result = item["result"]
                prediction = item["prediction"]
                outcome_class = {
                    "H": "outcome-home",
                    "D": "outcome-draw",
                    "A": "outcome-away",
                }.get(result, "outcome-draw")
                source_badge = (
                    "<div class='source-pill'>Fallback heuristic</div>"
                    if prediction["source"] == "heuristic"
                    else "<div class='source-pill'>ML classifier</div>"
                )
                st.markdown(
                    f"""
                    <div class="fixture-card">
                        <div class="fixture-head">
                            <div>
                                <h4>{home} vs {away}</h4>
                                <div class="fixture-date">{format_fixture_datetime(raw_date)}</div>
                            </div>
                            <div class="outcome-pill {outcome_class}">{RESULT_LABELS.get(result, result)}</div>
                        </div>
                        <p><strong>{prediction['confidence'] * 100:.1f}% confidence</strong></p>
                        {source_badge}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                render_probability_rows(prediction["probabilities"])


def render_model_center(assets, fixture_rows):
    st.subheader("Model Center")
    status_cols = st.columns(3)
    with status_cols[0]:
        st.metric("Model Artifact", "Present" if (MODELS_DIR / "mr_bag.pkl").exists() else "Missing")
    with status_cols[1]:
        st.metric("Feature Artifact", "Loaded" if assets["match_features"] is not None else "Missing")
    with status_cols[2]:
        st.metric("Inference Mode", "ML" if match_model_ready(assets) else "Fallback")

    files = sorted(MODELS_DIR.glob("*.pkl"))
    if not files:
        st.error("No model files found in the models directory.")
    else:
        rows = []
        for file in files:
            rows.append(
                {
                    "file": file.name,
                    "size_mb": round(file.stat().st_size / (1024 * 1024), 2),
                    "status": "loaded" if file.name == "mr_features.pkl" and assets["match_features"] is not None else (
                        "loaded" if file.name == "mr_bag.pkl" and assets["match_model"] is not None else "present"
                    ),
                }
            )
        st.dataframe(rows, use_container_width=True)

    st.write("Upcoming fixture sample")
    preview = fixture_rows[:5]
    if preview:
        st.dataframe(preview, use_container_width=True)
    else:
        st.info("No upcoming fixture rows available.")


def main():
    st.set_page_config(
        page_title="Football Prediction Center",
        page_icon="⚽",
        layout="wide",
    )
    inject_styles()

    assets = load_assets()
    csv_path, fixture_rows, csv_error = load_fixture_rows()
    render_sidebar(assets, csv_path, fixture_rows if not csv_error else [])

    st.markdown(
        """
        <div class="hero">
            <div class="hero-copy">
                <div class="hero-kicker">Match Intelligence Workspace</div>
                <h1>Football Prediction Center</h1>
                <p>Operational dashboard for manual match calls, dynamic upcoming fixtures, and model-readiness monitoring.</p>
            </div>
            <div class="hero-meta">
                <div class="hero-meta-label">Current Mode</div>
                <div class="hero-meta-value">Live Fixture Workspace</div>
                <div class="hero-meta-note">Built to stay usable even when serialized model artifacts fail to load.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if csv_error:
        st.warning(csv_error)
        fixture_rows = []

    display_status_strip(assets, csv_path, fixture_rows)

    tabs = st.tabs([
        "Overview",
        "Match Predictor",
        "Upcoming Predictions",
        "Model Center",
    ])

    with tabs[0]:
        render_overview(assets, fixture_rows)
    with tabs[1]:
        render_match_predictor(assets)
    with tabs[2]:
        render_upcoming_predictions(assets, fixture_rows)
    with tabs[3]:
        render_model_center(assets, fixture_rows)


if __name__ == "__main__":
    main()
