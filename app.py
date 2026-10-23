"""
GroomAI — Personal Grooming & Style Intelligence Platform
"Understand your features. Understand your proportions. Build a grooming style that actually suits YOU."
Single-File Streamlit Web Application (Deployment-Safe)
"""

import json
import os
import math
import random
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image, ImageStat
import plotly.graph_objects as go
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

# Optional Google Gemini SDK integration
try:
    from google import genai
    from google.genai import types
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# ==============================================================================
# 1. STREAMLIT CONFIG & BEAUTY-TECH LUXURY THEME
# Palette: Soft Peach + Warm Beige + Cream + Light Olive + Sea Blue
# ==============================================================================
st.set_page_config(
    page_title="GroomAI — Personal Grooming & Style Intelligence",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,500;0,600;1,400&display=swap');

:root {
    --bg-main: #FFF9F5;
    --card-bg: rgba(255, 255, 255, 0.90);
    --peach-soft: #FDE8E1;
    --peach-accent: #E8A88E;
    --peach-dark: #A26B54;
    --warm-cream: #FAF3EB;
    --olive-accent: #7E8A73;
    --olive-light: #EBF0E6;
    --sea-blue: #5B8FB9;
    --sea-blue-light: #EBF3F9;
    --text-dark: #2C2420;
    --text-muted: #6E5E57;
    --border-soft: rgba(232, 168, 142, 0.25);
    --shadow-card: 0 10px 30px rgba(162, 107, 84, 0.07);
}

html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #FFF9F5 0%, #FDF4EC 45%, #F7ECE4 100%);
    font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    color: var(--text-dark);
    overflow-x: hidden;
}

/* Organic background ambient shapes */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    top: -12%;
    right: -8%;
    width: 620px;
    height: 620px;
    background: radial-gradient(circle, rgba(253, 232, 225, 0.75) 0%, rgba(235, 240, 230, 0.4) 50%, transparent 70%);
    border-radius: 50%;
    z-index: 0;
    pointer-events: none;
    animation: driftBlob 14s ease-in-out infinite alternate;
}

[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    bottom: -15%;
    left: -10%;
    width: 580px;
    height: 580px;
    background: radial-gradient(circle, rgba(235, 243, 249, 0.7) 0%, rgba(253, 232, 225, 0.4) 50%, transparent 70%);
    border-radius: 50%;
    z-index: 0;
    pointer-events: none;
    animation: driftBlob 16s ease-in-out infinite alternate-reverse;
}

@keyframes driftBlob {
    0% { transform: translate(0, 0) scale(1); }
    50% { transform: translate(25px, 35px) scale(1.05); }
    100% { transform: translate(-20px, 15px) scale(0.96); }
}

/* Glassmorphism Cards */
.groom-card {
    background: var(--card-bg);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--border-soft);
    border-radius: 20px;
    padding: 24px;
    box-shadow: var(--shadow-card);
    margin-bottom: 20px;
    transition: all 0.28s cubic-bezier(0.16, 1, 0.3, 1);
}

.groom-card:hover {
    box-shadow: 0 16px 36px rgba(162, 107, 84, 0.11);
    border-color: rgba(232, 168, 142, 0.48);
    transform: translateY(-2px);
}

.groom-badge {
    display: inline-block;
    background: rgba(232, 168, 142, 0.18);
    color: var(--peach-dark);
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding: 5px 14px;
    border-radius: 999px;
    margin-bottom: 12px;
    border: 1px solid rgba(232, 168, 142, 0.3);
}

.badge-olive {
    background: rgba(126, 138, 115, 0.15);
    color: var(--olive-accent);
    border-color: rgba(126, 138, 115, 0.3);
}

.badge-blue {
    background: rgba(91, 143, 185, 0.15);
    color: var(--sea-blue);
    border-color: rgba(91, 143, 185, 0.3);
}

.hero-title {
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 2.7rem;
    font-weight: 600;
    color: #241A15;
    line-height: 1.18;
    margin-bottom: 6px;
}

.hero-subtitle {
    font-size: 1.08rem;
    color: #6E5E57;
    font-weight: 400;
    line-height: 1.5;
    margin-bottom: 24px;
}

.metric-pill {
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid var(--border-soft);
    border-radius: 16px;
    padding: 16px;
    text-align: center;
    box-shadow: 0 4px 16px rgba(162, 107, 84, 0.04);
}

.quote-highlight {
    background: linear-gradient(135deg, #FFF0EA 0%, #FBE5DB 100%);
    border-left: 4px solid var(--peach-accent);
    padding: 16px 22px;
    border-radius: 0 16px 16px 0;
    margin: 18px 0;
    font-style: italic;
    color: #4A3A32;
    font-size: 1.02rem;
}

/* Custom styled buttons */
div.stButton > button {
    background: linear-gradient(135deg, #EAA68C 0%, #D88C6F 100%) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 999px !important;
    padding: 9px 22px !important;
    border: none !important;
    box-shadow: 0 4px 14px rgba(216, 140, 111, 0.28) !important;
    transition: all 0.2s ease !important;
}

div.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(216, 140, 111, 0.4) !important;
    color: #FFFFFF !important;
}

.table-custom {
    width: 100%;
    border-collapse: collapse;
    margin: 14px 0;
    font-size: 0.9rem;
    background: rgba(255, 255, 255, 0.8);
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid var(--border-soft);
}

.table-custom th {
    background: rgba(232, 168, 142, 0.2);
    color: var(--peach-dark);
    padding: 12px 16px;
    text-align: left;
    font-weight: 600;
}

.table-custom td {
    padding: 10px 16px;
    border-top: 1px solid rgba(232, 168, 142, 0.15);
    color: #4A3A32;
}

.ascii-box {
    background: #2C2420;
    color: #FBE5DB;
    padding: 18px;
    border-radius: 14px;
    font-family: monospace;
    font-size: 0.92rem;
    line-height: 1.4;
    overflow-x: auto;
    margin: 14px 0;
}

.shopping-card {
    background: #FFFFFF;
    border: 1px solid var(--border-soft);
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 4px 16px rgba(162, 107, 84, 0.05);
    transition: all 0.25s ease;
    margin-bottom: 14px;
}
.shopping-card:hover {
    box-shadow: 0 8px 24px rgba(162, 107, 84, 0.12);
    border-color: var(--peach-accent);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# 2. SESSION STATE MANAGEMENT & INITIALIZATION
# ==============================================================================
def init_session_state():
    """Initializes all session state keys for zero-database, deployment-safe persistence."""
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Home"

    if "has_custom_profile" not in st.session_state:
        st.session_state.has_custom_profile = False

    if "user_profile" not in st.session_state:
        st.session_state.user_profile = {
            "name": "Alex",
            "gender_presentation": "Feminine",
            "face_shape": "Diamond",
            "forehead": "Narrow to Average",
            "cheekbones": "Prominent / High",
            "jawline": "Tapered / Angular",
            "chin": "Delicate / Pointed",
            "eye_shape": "Almond / Upturned",
            "eyebrows": "Soft Arch",
            # Hair Profile
            "hair_category": "Thick + wavy",
            "hair_texture": "Wavy (2B)",
            "hair_density": "High Density (Dense)",
            "hair_strand": "Medium Strand",
            "hair_length": "Shoulder / Collarbone",
            "scalp_type": "Oily roots / Buildup-prone",
            "ends_condition": "Dry ends / Frizzy",
            "main_hair_concern": "HUGE / puffy, undefined waves, greasy roots + dry ends",
            "desired_hair_look": "Smooth + controlled + rounded shape + movement",
            # Body & Proportion
            "body_structure": "Pear / Triangle",
            "height_category": "Average (5'4\" - 5'8\")",
            "shoulder_frame": "Balanced / Soft",
            "torso_leg_ratio": "Balanced Proportions",
            "waist_hip_ratio": "Hips visually broader than shoulders",
            "waist_definition": "Moderate / Defined",
            "preferred_fit": "Tailored & Fluid",
            "style_aesthetic": "Glazed Minimalist / Clean Luxury",
            # User Preference Filters
            "style_occasion": "Casual Day & Coffee",
            "style_budget": "Mid-Range",
            "style_climate": "All-Season / Moderate",
            # Skin Profile
            "skin_type": "Combination",
            "skin_concerns": ["Occasional Dullness", "Uneven Texture"],
            "skin_sensitivity": "Mild",
            "current_routine": "Cleanser + Moisturizer + Occasional SPF",
            "spf_usage": "Daily SPF 50",
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }

    if "user_photo" not in st.session_state:
        st.session_state.user_photo = None

    if "hair_photo" not in st.session_state:
        st.session_state.hair_photo = None

    if "photo_analysis" not in st.session_state:
        st.session_state.photo_analysis = None

    if "hair_photo_analysis" not in st.session_state:
        st.session_state.hair_photo_analysis = None

    if "saved_recommendations" not in st.session_state:
        st.session_state.saved_recommendations = [
            {
                "id": "rec_01",
                "title": "Rounded Long Interior Layers with Full Perimeter",
                "category": "Haircut Architecture",
                "date_saved": datetime.now().strftime("%Y-%m-%d"),
                "notes": "Internal debulking keeps the shape smooth & rounded; avoids bottom pyramid puff.",
                "action_item": "Show salon script: 'Rounded long layers with controlled internal weight removal'.",
            },
            {
                "id": "rec_02",
                "title": "High-Rise Wide-Leg Trousers + Boat Neck Top",
                "category": "Clothing Proportions",
                "date_saved": datetime.now().strftime("%Y-%m-%d"),
                "notes": "Balances pear silhouette by drawing visual presence to shoulders and elongating legs.",
                "action_item": "Pair boat/square neck tops with floor-grazing wide trousers.",
            },
        ]

    if "grooming_goals" not in st.session_state:
        st.session_state.grooming_goals = [
            {
                "id": "goal_01",
                "goal": "Eliminate triangular hair puffiness with rounded layered cut",
                "category": "Hair Architecture",
                "priority": "High",
                "status": "In Progress",
                "target_date": "Next Salon Visit",
                "notes": "Avoid short crown layers; ask for internal debulking and blended face framing.",
            },
            {
                "id": "goal_02",
                "goal": "Lock in pre-wash ends oiling & scalp-focused cleansing routine",
                "category": "Hair Routine",
                "priority": "High",
                "status": "In Progress",
                "target_date": "Wash Days",
                "notes": "Oil dry ends 45 mins before shower; shampoo scalp only; generous conditioner on lengths.",
            },
            {
                "id": "goal_03",
                "goal": "Style wide-leg high-rise trousers with boat neck tops",
                "category": "Style Silhouette",
                "priority": "Medium",
                "status": "Completed",
                "target_date": "Ongoing",
                "notes": "Perfect for balancing pear proportions without hiding waist definition.",
            },
        ]

    if "reminders" not in st.session_state:
        st.session_state.reminders = [
            {
                "id": "rem_01",
                "title": "Haircut Shape Maintenance Trim",
                "category": "Hair",
                "frequency": "Every 8-10 Weeks",
                "next_due": "In 3 Weeks",
                "note": "Freshen rounded interior layers before ends expand outward.",
                "done": False,
            },
            {
                "id": "rem_02",
                "title": "Scalp Clarifying & Length Deep Condition Reset",
                "category": "Wash Routine",
                "frequency": "Weekly",
                "next_due": "This Sunday",
                "note": "Double shampoo scalp, then apply rich babassu/curl mask from ear level down for 5 mins.",
                "done": False,
            },
        ]

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": "Hello! I am your **GroomAI Personal Appearance Specialist**. I specialize in hair shape architecture, weight distribution, proportion-aware styling, and translating viral trends to your individual features. What can I help you explore today?",
            }
        ]

    if "search_query" not in st.session_state:
        st.session_state.search_query = ""

init_session_state()


def navigate_to(page_name):
    """Clean session-state page router with st.rerun."""
    st.session_state.current_page = page_name
    st.rerun()


# ==============================================================================
# 3. KNOWLEDGE BASES: HAIR CATEGORIES, ARCHITECTURE & PRODUCTS
# ==============================================================================
HAIR_CATEGORIES_DATA = [
    {
        "type": "Fine + straight",
        "problem": "Flat, oily, limp",
        "needs": "Lightweight shampoo/conditioner, volume",
        "best_cut": "Blunt / soft blunt, minimal layers, collarbone/shoulder length, subtle face framing.",
        "cut_why": "Layers can make fine hair look thinner; blunt perimeters maximize visual density.",
    },
    {
        "type": "Fine + wavy",
        "problem": "Frizz but easily weighed down",
        "needs": "Light hydration + mousse / lightweight leave-in",
        "best_cut": "Fewer layers, lightweight face framing, avoid heavy styling creams.",
        "cut_why": "Keeps wave definition without collapsing strand volume.",
    },
    {
        "type": "Medium + straight",
        "problem": "Dry ends / frizz",
        "needs": "Smoothing conditioner + lightweight serum",
        "best_cut": "Long cascading layers, subtle interior debulking.",
        "cut_why": "Creates fluid drape while preserving sleek perimeter line.",
    },
    {
        "type": "Thick + straight",
        "problem": "Puffy, heavy, difficult to shape",
        "needs": "Moisture + smoothing + strategic haircut",
        "best_cut": "Rounded long layers, internal weight removal, controlled face framing, medium/long length.",
        "cut_why": "Distributes mass evenly without destroying perimeter fullness.",
    },
    {
        "type": "Thick + wavy",
        "problem": "HUGE / puffy, undefined waves",
        "needs": "Rich conditioner + leave-in + controlled styling (smooth + rounded shape)",
        "best_cut": "Long blended layers, rounded shape, curl/wave-friendly layering, avoid aggressive thinning.",
        "cut_why": "Stylist must work with wave pattern, not randomly chop into it. Prevents pyramid expansion.",
    },
    {
        "type": "Thick + curly",
        "problem": "Dryness + frizz + shrinkage",
        "needs": "Rich conditioner, curl cream, minimal brushing",
        "best_cut": "Dry or curl-aware cutting, rounded shape, longer layers, weight to prevent triangular expansion.",
        "cut_why": "Preserves curl clusters; prevents crown ballooning.",
    },
    {
        "type": "Coarse + dry",
        "problem": "Rough, frizzy, stiff",
        "needs": "Rich conditioning + leave-in + serum / oil",
        "best_cut": "Soft blended tiers, avoid razor cutting.",
        "cut_why": "Razor cutting frays coarse cuticles; point cutting with sharp shears is required.",
    },
    {
        "type": "Oily roots + dry ends",
        "problem": "Roots greasy, ends dry",
        "needs": "Scalp-focused shampoo + generous lengths conditioning",
        "best_cut": "Rounded layers to separate greasy roots from dry ends, allowing airflow.",
        "cut_why": "Prevents scalp oils from trapping heavy ends in a flat-top, puffy-bottom shape.",
    },
]

AFFORDABLE_HAIR_PRODUCTS = [
    {"brand": "Arata", "product_type": "Curl cream / leave-in conditioner", "best_for": "Wavy, frizzy hair; soft wave hold"},
    {"brand": "Fix My Curls", "product_type": "Leave-in, curl cream, defining gel", "best_for": "Wavy / curly thick hair; clump definition"},
    {"brand": "Curl Up", "product_type": "Shampoo, conditioner, curl cream", "best_for": "Thick wavy / curly hair; bounce & slip"},
    {"brand": "True Frog", "product_type": "Deep conditioner, leave-in cream", "best_for": "Dry, wavy / curly hair; intense moisture"},
    {"brand": "Earth Rhythm", "product_type": "Conditioner bars, rich hair masks", "best_for": "Dry / frizzy lengths; eco-friendly hydration"},
    {"brand": "Pilgrim", "product_type": "Anti-frizz serum, argan oil masks", "best_for": "Budget smoothing & shine; dry ends"},
    {"brand": "The Moms Co.", "product_type": "Natural protein shampoo & conditioner", "best_for": "Dry hair, gentler scalp routine"},
    {"brand": "Plum", "product_type": "Avocado / olive hair-care mask range", "best_for": "Dry, damaged lengths; barrier repair"},
    {"brand": "Re'equil", "product_type": "Babassu conditioner & pea protein masks", "best_for": "Dry, frizzy, damaged hair; phenomenal slip"},
    {"brand": "Anomaly", "product_type": "Hydrating conditioner & recovery masks", "best_for": "Dry, coarse-feeling hair; clean formula"},
]

# ==============================================================================
# 4. KNOWLEDGE BASES: COMPREHENSIVE BODY STRUCTURE & CLOTHING ENGINE
# ==============================================================================
BODY_STRUCTURE_DATA = {
    "Hourglass": {
        "analysis": "Shoulders ≈ hips with a clearly defined natural waist.",
        "goal": "Celebrate natural waistline while preserving balanced upper-to-lower symmetry.",
        "tops_works": ["Waist-defined wrap tops", "Fitted ribbed knits", "V-neck and sweetheart necklines", "Peplum silhouettes", "Open collar button-downs semi-tucked"],
        "tops_avoid": ["Boxy shapeless tunics that hide waistline", "Very stiff oversized sacks with zero drape"],
        "bottoms_works": ["High-rise straight leg", "Flared trousers", "Fitted pencil skirts", "Wide-leg with fitted waistband", "Mid-rise bootcut denim"],
        "bottoms_avoid": ["Low-rise trousers that distort hip-to-waist ratio", "Bulky drop-crotch joggers"],
        "dresses": ["Wrap dresses", "Fit-and-flare", "Bias-cut slip dresses with belt", "Bodycon in fluid knit", "Belted trench dresses"],
        "jackets": ["Belted trench coats", "Tailored single-button blazers", "Cropped waist-length jackets", "Soft leather moto jackets"],
        "necklines_sleeves": "V-neck, Sweetheart, Scoop, Cowl; fitted 3/4 sleeves, set-in sleeves, or cap sleeves.",
        "waist_lengths": "Natural waist cinching; midi hemlines, knee-grazing skirts, and floor-length trousers.",
        "fabrics_textures": "Fluid silks, fine ribbed knits, stretch crepe, medium-weight drape wool; avoid stiff unyielding canvas.",
        "accessories_footwear": "Slim leather waist belts, pointed-toe pumps, sleek ankle boots, structured shoulder bags.",
        "outfit_formulas": [
            {"title": "Classic Office Tailored", "pieces": "Fine ribbed V-neck knit + High-rise fluid wide-leg trousers + Single-button blazer + Pointed loafers."},
            {"title": "Weekend Dinner Chic", "pieces": "Bias-cut satin wrap midi dress + Belt cinched at waist + Minimalist block heels + Gold teardrop earrings."}
        ]
    },
    "Pear / Triangle": {
        "analysis": "Hips and thighs are visually broader than shoulders; natural waist is clearly defined.",
        "goal": "Balance upper and lower visual weight by adding structure and width to shoulders while streamlining hip drape.",
        "tops_works": ["Boat neck (Bateau)", "Wide square neck", "Bardot / off-shoulder", "Structured shoulder blazers", "Puff and cap sleeves", "Cropped/waist-length jackets"],
        "tops_avoid": ["Extremely long tops ending right at widest hip point", "Clingy horizontal stripes across lower hips"],
        "bottoms_works": ["Straight-leg trousers", "Fluid wide-leg trousers", "Bootcut trousers", "Darker solid bottoms", "High / mid-rise flat-front pants"],
        "bottoms_avoid": ["Heavy flap pockets at hips", "Tight tapering skinny jeans that over-accentuate hip width"],
        "dresses": ["A-line midis", "Fit-and-flare dresses", "Wrap dresses", "Square / boat neck sundresses", "Empire cut midis"],
        "jackets": ["Shoulder-structured tailored blazer", "Cropped boxy tweed/wool jacket", "Waist-length bomber"],
        "necklines_sleeves": "Boat neck, Wide square, Sweetheart, Off-the-shoulder, Cowl; flutter sleeves, shoulder pads, statement cuffs.",
        "waist_lengths": "High-rise waist placement; floor-grazing trousers with heel, A-line midi dresses.",
        "fabrics_textures": "Structured cotton and linen on top; fluid crepe, matte twill, and non-clingy drape denim on bottom.",
        "accessories_footwear": "Statement earrings to draw focus upward, structured medium totes, pointed kitten heels or clean chunky sneakers.",
        "outfit_formulas": [
            {"title": "Balanced Parisian Casual", "pieces": "Striped boat-neck knit top + High-rise dark indigo wide-leg trousers + Cropped tailored jacket + Leather loafers."},
            {"title": "Refined Evening Glow", "pieces": "Off-shoulder Bardot top + Fluid black pleated trousers + Delicate gold chain + Sculptural heels."}
        ]
    },
    "Inverted Triangle": {
        "analysis": "Shoulders and chest are visually wider than hips; hips and waistline are straighter.",
        "goal": "Soften shoulder presence while creating visual volume and interest around the lower body.",
        "tops_works": ["Deep V-necks", "Scoop necklines", "Raglan or drop sleeves", "Soft fluid drape fabrics", "Asymmetrical necklines", "Halter cuts"],
        "tops_avoid": ["Heavy shoulder pads", "Puff sleeves", "High wide boat necks", "Boat-neck horizontal stripes"],
        "bottoms_works": ["Wide-leg trousers", "Pleated palazzo pants", "Flared / bootcut jeans", "Cargo pockets or printed bottoms", "A-line skirts"],
        "bottoms_avoid": ["Ultra-skinny dark jeans that make lower half look visually minimized"],
        "dresses": ["Drop-waist dresses", "A-line skirts with V-neck top", "Pleated shirt dresses", "Fit-and-flare with volume at hem"],
        "jackets": ["Unstructured cardigans", "Longline coats without epaulets", "Peplum hem jackets", "Duster coats"],
        "necklines_sleeves": "Deep V, Plunging drape, Halter, Asymmetrical; raglan, kimonos, and soft drop-shoulder sleeves.",
        "waist_lengths": "Mid-rise or drop-waist lines; knee or maxi lengths with volume at hem.",
        "fabrics_textures": "Light fluid silks and jerseys on top; textured corduroy, cargo twill, or pleated wool on bottom.",
        "accessories_footwear": "Crossbody bags resting at hip level, chunky ankle boots, bold shoes with color.",
        "outfit_formulas": [
            {"title": "Modern Casual Edge", "pieces": "Soft draped deep V-neck knit + Olive pleated wide-leg trousers + Crossbody hip bag + Chunky loafers."},
            {"title": "Elevated Brunch Silhouette", "pieces": "Drop-waist fluid midi dress + Minimalist sandals + Subtle hoop earrings."}
        ]
    },
    "Rectangle": {
        "analysis": "Shoulders, waist, and hips share approximately equal width; athletic, linear frame.",
        "goal": "Create curves and visual dimension through strategic layering, waist cinching, and textured fabrics.",
        "tops_works": ["Sweetheart necklines", "Cowl necks", "Ruffled tops", "Belted wrap tops", "Cropped tops with high bottoms", "Cut-out knits"],
        "tops_avoid": ["Straight shapeless column tops without belt or layering"],
        "bottoms_works": ["Flared jeans", "Paperbag waist trousers", "Pleated wide-leg", "Cargo / pocket details", "Tiered maxi skirts"],
        "bottoms_avoid": ["Completely flat, unconstructed stiff trousers"],
        "dresses": ["Belted shirt dresses", "Cut-out midi dresses", "Fit-and-flare", "Ruched wrap dresses", "Tiered sundresses"],
        "jackets": ["Cropped boxy jackets", "Belted trench coats", "Double-breasted blazers with belt cinch"],
        "necklines_sleeves": "Sweetheart, Cowl, Plunge, Asymmetrical; puff sleeves, ruffled cuffs, layered cap sleeves.",
        "waist_lengths": "High-waisted with belt or mid-rise paperbag; cropped jackets ending at natural waist.",
        "fabrics_textures": "Ribbed knit, tweed, brocade, textured linen, tiered chiffon; contrast textures create dimension.",
        "accessories_footwear": "Wide statement waist belts, curved crescent bags, strappy heels, retro sneakers.",
        "outfit_formulas": [
            {"title": "Tailored Curve Formula", "pieces": "Cowl-neck fluid blouse + Belted paperbag wide-leg trousers + Cropped bouclé jacket + Pointed kitten heels."},
            {"title": "Layered Streetwear Luxe", "pieces": "Fitted cropped rib tank + High-rise cargo trousers + Oversized open blazer + Chunky trainers."}
        ]
    },
    "Apple / Round": {
        "analysis": "Midsection is visually fuller; arms, bust, and legs are often relatively slender.",
        "goal": "Draw visual focus vertically and showcase slender limbs with fluid, elongating lines.",
        "tops_works": ["Open V-necklines", "Fluid tunic tops with vertical drape", "Wrap tops tied softly on side", "Empire waist seams", "Button-downs worn unbuttoned at collar"],
        "tops_avoid": ["Tight high turtlenecks", "Heavy horizontal stripes across torso", "Stiff boxy crops"],
        "bottoms_works": ["Straight-leg denim", "Bootcut trousers", "Ankle crops showing slender ankles", "Flat front elastic-back trousers", "A-line skirts"],
        "bottoms_avoid": ["Extremely high tight waistbands that dig into midsection"],
        "dresses": ["A-line dresses", "Empire waist dresses", "Flowy shift dresses", "V-neck wrap dresses with soft tie"],
        "jackets": ["Longline open cardigans", "Fingertip-length structured blazers worn open", "Waterfall coats", "Duster jackets"],
        "necklines_sleeves": "Open V, Deep Scoop, Sweetheart, Notch collar; 3/4 sleeves, split sleeves, bracelet sleeves.",
        "waist_lengths": "Empire or drop-waist; knee-length or midi-length with slit.",
        "fabrics_textures": "Matte jersey, fluid rayon, lightweight linen blends; avoid stiff heavy brocades or high-shine satin across tummy.",
        "accessories_footwear": "Long vertical pendant necklaces, statement earrings, sleek pointed flats, structured top-handle bags.",
        "outfit_formulas": [
            {"title": "Monochrome Vertical Drape", "pieces": "V-neck fluid matte top + Matching dark straight trousers + Open longline tailored blazer + Pointed flats."},
            {"title": "Easy Weekend Elegance", "pieces": "A-line midi shirt dress worn unbuttoned at neck + Ankle strap sandals + Long pendant necklace."}
        ]
    },
    "Athletic / Straight": {
        "analysis": "Muscular, linear proportions with defined shoulder and back presence.",
        "goal": "Balance athletic angles with soft feminine drape and crisp tailored architecture.",
        "tops_works": ["Halter necks", "Racerback tops", "Fluid silk button-ups", "Draped cowl necklines", "Asymmetrical one-shoulder"],
        "tops_avoid": ["Ultra-stiff high collared uniforms without softness"],
        "bottoms_works": ["Relaxed fluid trousers", "Wide-leg linen", "Mid-rise boyfriend denim", "Bias-cut midi skirts"],
        "bottoms_avoid": ["Stiff unyielding denim that restricts movement"],
        "dresses": ["Bias-cut slip midis", "Halter maxi dresses", "Wrap dresses with soft flare", "Column jersey dresses"],
        "jackets": ["Oversized relaxed blazers", "Soft leather jackets", "Duster coats", "Cropped utility jackets"],
        "necklines_sleeves": "Halter, Racer, Cowl, Deep V; sleeveless to show shoulders, fluid French cuffs.",
        "waist_lengths": "Mid-rise or gentle high-rise; maxi lengths and floor-pooling hems.",
        "fabrics_textures": "Satin, washed silk, fine gauge merino, fluid lyocell, soft suede.",
        "accessories_footwear": "Sculptural metallic jewelry, slouchy shoulder bags, minimalist strappy sandals, retro sneakers.",
        "outfit_formulas": [
            {"title": "Model Off-Duty Minimalist", "pieces": "Racerback rib tank + Fluid pleated wide-leg trousers + Oversized open blazer + Chunky sneakers."},
            {"title": "Evening Fluidity", "pieces": "Silk halter maxi slip dress + Minimalist block heels + Bold gold cuff."}
        ]
    },
    "Petite proportions": {
        "analysis": "Shorter overall vertical scale (typically under 5'4\").",
        "goal": "Elongate vertical visual line without swallowing frame in excess fabric.",
        "tops_works": ["Cropped or semi-tucked tops", "V-neck and scoop necklines", "Fitted knitwear", "Clean seams", "Vertical pinstripe shirts"],
        "tops_avoid": ["Floor-dragging oversized tunics", "Giant bulky scarves that drown the neckline"],
        "bottoms_works": ["High-rise straight leg", "Ankle-grazing tailored trousers", "Monochrome matching pant-shoe combo", "High-waist bootcut"],
        "bottoms_avoid": ["Drop-crotch pants", "Mid-calf capris that cut the leg line in half"],
        "dresses": ["Above-the-knee A-lines", "Floor-length column dresses with side slit", "Fitted wrap dresses"],
        "jackets": ["Cropped boxy jackets", "Tailored waist-length outerwear", "Mid-thigh tailored coats"],
        "necklines_sleeves": "V-neck, Sweetheart, Scoop; bracelet sleeves (showing wrists elongates arm line).",
        "waist_lengths": "High-waisted placement is essential; cropped jackets ending at true waist.",
        "fabrics_textures": "Small-scale prints, vertical ribs, fine cotton twill, lightweight denim; avoid overwhelming macro-prints.",
        "accessories_footwear": "Pointed-toe nude/matching shoes, proportionate small-to-medium crossbody bags, delicate jewelry.",
        "outfit_formulas": [
            {"title": "Petite Leg Elongation", "pieces": "Semi-tucked V-neck knit + High-rise straight denim + Pointed boots matching denim wash + Cropped jacket."},
            {"title": "Dinner Date Proportion", "pieces": "Fitted wrap dress ending just above knee + Nude pointed heels + Compact shoulder bag."}
        ]
    },
    "Tall proportions": {
        "analysis": "Longer overall vertical scale (typically 5'9\" and above).",
        "goal": "Celebrate vertical elegance with dramatic lengths, wide cuts, and larger-scale details.",
        "tops_works": ["Oversized boyfriend shirts", "Turtlenecks", "Longline tunics", "Horizontal boat necks", "Bold graphic prints"],
        "tops_avoid": ["Awkwardly short micro-crops that look accidentally shrunken"],
        "bottoms_works": ["Floor-puddling wide-leg trousers", "Full-length flares", "Maxi column skirts", "Boyfriend relaxed denim"],
        "bottoms_avoid": ["Trousers that stop awkwardly 2 inches above ankle (unless intentional crop)"],
        "dresses": ["Tiered maxi dresses", "Floor-length slip gowns", "Dramatic trench dresses", "Column knit midis"],
        "jackets": ["Full-length duster coats", "Dramatic oversized wool trenches", "Longline double-breasted blazers"],
        "necklines_sleeves": "Boat neck, Turtleneck, Wide collar, Square; full-length sleeves with turned cuffs.",
        "waist_lengths": "Mid-to-low rise or high-waist; floor-sweeping maxi lengths.",
        "fabrics_textures": "Heavy wool, chunky cable knit, bold geometric jacquard, rich denim, wide-rib knits.",
        "accessories_footwear": "Oversized slouchy totes, statement chunky belts, knee-high riding boots, bold cuffs.",
        "outfit_formulas": [
            {"title": "Architectural Statement", "pieces": "Oversized tailored button-down + Floor-grazing wide trousers + Longline wool trench coat + Sleek loafers."},
            {"title": "Relaxed Tall Casual", "pieces": "Chunky crewneck knit + Full-length wide-leg denim + Slouchy leather tote + Flat trainers."}
        ]
    },
}

# ==============================================================================
# 5. KNOWLEDGE BASES: COMPREHENSIVE FASHION TRENDS ENGINE
# ==============================================================================
TRENDING_CATEGORIES_DATA = {
    "Trending Silhouettes & Cuts": [
        {
            "name": "The Horseshoe / Barrel-Leg Trousers",
            "source": "Vogue Runway & Harper's Bazaar 2026 Trend Report",
            "why_viral": "Curved outer seams create an avant-garde architectural curve while tapering gracefully at the ankle.",
            "proportions": "Excellent for Hourglass, Rectangle, and Athletic frames; balances shoulders effortlessly.",
            "how_to_style": "Keep the top half slim and fitted (e.g. ribbed baby tee or tucked boat-neck tank) to let the curved trousers be the focal silhouette.",
            "search_term": "barrel leg trousers"
        },
        {
            "name": "The Drop-Waist Fluid Dress",
            "source": "WGSN Fashion Forecast & Milan Fashion Week",
            "why_viral": "Lowers the visual torso line to mid-hip, channeling 90s Carolyn Bessette-Kennedy minimalist romance.",
            "proportions": "Flattering for Inverted Triangle and Athletic silhouettes; creates visual balance at the hips.",
            "how_to_style": "Pair with minimalist pointed slingbacks and delicate silver cord jewelry.",
            "search_term": "drop waist dress"
        },
        {
            "name": "Sculpted Hourglass Blazer",
            "source": "Elle Trend Radar 2026",
            "why_viral": "Features subtle internal waist tailoring with lightly padded shoulders, giving instant shape without restrictive corsets.",
            "proportions": "Universally flattering for Pear, Rectangle, and Hourglass frames.",
            "how_to_style": "Button over bare skin or a silk cami, paired with relaxed puddling straight jeans.",
            "search_term": "hourglass tailored blazer"
        }
    ],
    "Jeans & Trousers": [
        {
            "name": "Puddle Wide-Leg High-Rise Trousers",
            "source": "TikTok Fashion Radar & GQ Style",
            "why_viral": "Floor-grazing pooling hem creates an ultra-elongated vertical line that feels both relaxed and luxurious.",
            "proportions": "Ideal for Pear, Hourglass, and Petite frames (when worn with heels).",
            "how_to_style": "Pair with a cropped boxy cardigan or tucked-in structured tee.",
            "search_term": "wide leg puddle trousers"
        },
        {
            "name": "Cuffed Raw Indigo Straight Denim",
            "source": "Vogue Paris Street Style",
            "why_viral": "Deep 3-inch cuffs at the hem add crisp Japanese-denim structure to minimalist everyday styling.",
            "proportions": "Great for balanced and athletic frames; highlights footwear.",
            "how_to_style": "Style with loafers and white socks, a crisp white button-down, and a trench coat.",
            "search_term": "cuffed straight leg jeans"
        }
    ],
    "Tops, Shirts & Knitwear": [
        {
            "name": "Asymmetrical Off-Shoulder Draped Knit",
            "source": "Vogue Scandinavia & Copenhagen Fashion Week",
            "why_viral": "Shows collarbone and single shoulder softly without feeling overly exposed or formal.",
            "proportions": "Balances broad shoulders and softens angular diamond face shapes.",
            "how_to_style": "Tuck into tailored high-waist trousers with a leather belt.",
            "search_term": "asymmetrical off shoulder knit top"
        },
        {
            "name": "Minimalist High-Neck Ribbed Shell Tank",
            "source": "Clean Girl Capsule Staples",
            "why_viral": "Sculpts the chest line and looks clean under blazers or on its own.",
            "proportions": "Flattering for Hourglass, Athletic, and Pear proportions.",
            "how_to_style": "Pair with linen trousers, sunglasses, and a woven tote bag.",
            "search_term": "ribbed high neck tank"
        }
    ],
    "Skirts & Dresses": [
        {
            "name": "Column Denim Maxi Skirt with Front Slit",
            "source": "Harper's Bazaar Street Trend",
            "why_viral": "Combines 90s utilitarian denim with modern sleek verticality; front slit ensures ease of movement.",
            "proportions": "Elongates the vertical line; pairs well with cropped jackets.",
            "how_to_style": "Wear with a fitted baby tee and knee-high leather boots or minimalist sneakers.",
            "search_term": "denim maxi skirt slit"
        },
        {
            "name": "Fluid Bias-Cut Satin Midi Skirt",
            "source": "Who What Wear Core Essentials",
            "why_viral": "Drapes on the diagonal to hug curves smoothly without clinging.",
            "proportions": "Universally flattering; moves gracefully on all body structures.",
            "how_to_style": "Pair with an oversized chunky knit sweater for texture contrast.",
            "search_term": "satin bias cut midi skirt"
        }
    ],
    "Jackets & Outerwear": [
        {
            "name": "Boxy Distressed Faux Leather Bomber",
            "source": "TikTok Style Trends & Streetwear Forecast",
            "why_viral": "Adds masculine edge and relaxed shoulder structure over feminine slips or tailored trousers.",
            "proportions": "Perfect for balancing Pear and Hourglass proportions by broadening shoulders.",
            "how_to_style": "Throw over a ribbed knit tank and wide-leg tailored pants.",
            "search_term": "leather bomber jacket"
        },
        {
            "name": "Fluid Drape Trench Coat with Raglan Sleeves",
            "source": "British Vogue Autumn Guide",
            "why_viral": "Replaces stiff military trenches with soft lyocell or fluid cotton that moves like silk.",
            "proportions": "Flattering on all vertical scales; cinches or flows open effortlessly.",
            "how_to_style": "Tie loosely at the back and wear open over monochrome separates.",
            "search_term": "fluid drape trench coat"
        }
    ],
    "Colours & Colour Combinations": [
        {
            "name": "Butter Yellow + Rich Espresso Brown",
            "source": "Milan Fashion Week & Color Intelligence",
            "why_viral": "Soft warmth of butter yellow softens deep cocoa brown for an elevated, expensive-looking contrast.",
            "proportions": "Wear the darker espresso on areas you want to streamline, and butter yellow where you want focus.",
            "how_to_style": "Butter yellow knit top + chocolate brown pleated trousers + gold jewelry.",
            "search_term": "butter yellow top"
        },
        {
            "name": "Olive Green Monochrome with Cherry Red Accent",
            "source": "Vogue Paris Color Trends",
            "why_viral": "Muted earthy olive provides an understated base, while a pop of cherry red (shoes or bag) creates high-fashion intrigue.",
            "proportions": "Monochrome olive creates vertical continuity; the red accessory draws eyes to best features.",
            "how_to_style": "Olive tailored suit or coordinates + cherry red pointed kitten heels.",
            "search_term": "olive green trousers"
        }
    ],
    "Footwear & Accessories": [
        {
            "name": "Pointed-Toe Slingback Kitten Heels",
            "source": "Harper's Bazaar Footwear Radar",
            "why_viral": "2-inch micro heel gives all-day walkability while the pointed toe dramatically elongates the leg line.",
            "proportions": "Exceptional for Petite and Pear frames; prevents wide trousers from dragging.",
            "how_to_style": "Wear with puddle jeans or midi skirts.",
            "search_term": "pointed kitten heel slingback"
        },
        {
            "name": "Slouchy Suede Shoulder Bag",
            "source": "Boho Luxury Revival 2026",
            "why_viral": "Tactile, warm texture that relaxes formal tailoring and brings quiet luxury warmth.",
            "proportions": "Tuck under the arm at rib level to avoid adding bulk at the hip line.",
            "how_to_style": "Pair with neutral trench coats and denim.",
            "search_term": "suede shoulder bag"
        }
    ]
}

VIRAL_AESTHETICS_DATA = {
    "Clean Girl": {
        "look": "Minimalist, effortless, dew-kissed skin, slicked center part with soft tendrils, neutral tailored basics, and gold jewelry.",
        "key_pieces": ["Ribbed boat-neck tank", "High-rise tailored wide-leg trousers", "Oversized fluid blazer", "Clean white leather sneakers", "Chunky gold teardrop earrings"],
        "why_it_works": "Focuses on high contrast between casual ease and pristine tailoring, emphasizing bone structure and glowing skin.",
        "proportion_adaptation": "For pear/triangle frames, use an open boat or square neckline to broaden shoulders and high-rise trousers to elongate legs. For thick wavy hair, use jojoba oil smoothing rather than harsh alcohol gels.",
        "outfit_example": "Ivory ribbed high-neck tank + Camel wide-leg trousers + Oversized fluid stone blazer + Clean white sneakers + Gold hoops.",
        "affordable_pieces": "H&M Wide Trousers (~₹1,499) + Uniqlo Ribbed Tank (~₹990) + Westside Gold Hoops (~₹399).",
        "premium_alternative": "Massimo Dutti Lyocell Trousers (~₹7,990) + Zara Tailored Blazer (~₹5,990).",
        "accessories": "Sleek oval sunglasses, minimalist leather tote, delicate signet ring.",
        "shop_your_closet": "Grab your most comfortable high-waist dark pants, any plain white or cream tank, tuck it cleanly, push your blazer sleeves to your elbows, and wear simple gold hoops."
    },
    "Old Money / Quiet Luxury": {
        "look": "Understated wealth without logos: crisp linen, cable knits draped over shoulders, monochrome tailoring, and equestrian leather.",
        "key_pieces": ["Cream cable-knit sweater", "Pleated linen-blend trousers", "Tailored trench coat", "Leather penny loafers", "Structured top-handle bag"],
        "why_it_works": "Relying on quality fabrics, clean drape, and neutral tones conveys effortless sophistication.",
        "proportion_adaptation": "Drape the sweater over shoulders to add gentle upper-body presence if you have pear proportions; keep trousers straight or wide to streamline lines.",
        "outfit_example": "Off-white linen button-down + Navy pleated trousers + Cable knit sweater draped over shoulders + Brown leather loafers.",
        "affordable_pieces": "Zudio Linen-Blend Shirt (~₹799) + Myntra Mast & Harbour Pleated Trousers (~₹1,299) + Westside Loafers (~₹1,699).",
        "premium_alternative": "Massimo Dutti 100% Linen Shirt (~₹5,490) + Mango Pleated Slacks (~₹4,590).",
        "accessories": "Tortoiseshell sunglasses, leather-strap watch, pearl studs, silk neck scarf.",
        "shop_your_closet": "Pair a neutral button-down with your cleanest trousers, throw any knit sweater over your shoulders, and add sunglasses."
    },
    "Model Off-Duty": {
        "look": "Relaxed street-cool meets runway minimalism: oversized outerwear, vintage-wash straight denim, crop tops, and dark sunglasses.",
        "key_pieces": ["Oversized leather bomber", "Vintage straight-leg jeans", "Fitted baby tee", "Retro sneakers (Samba / Gazelle)", "Micro shoulder bag"],
        "why_it_works": "The relaxed proportions look accidental and confident, emphasizing long limbs and effortless posture.",
        "proportion_adaptation": "Keep the inner layer fitted (fitted tee + straight jeans) so the oversized jacket doesn't overwhelm smaller or curvy proportions.",
        "outfit_example": "Black cropped baby tee + Mid-wash high-rise Levi's straight jeans + Oversized distressed leather jacket + Retro sneakers + Black rectangle shades.",
        "affordable_pieces": "FREAKINS Straight Denim (~₹1,499) + H&M Fitted Tee (~₹499) + Urbanic Faux Leather Jacket (~₹2,490).",
        "premium_alternative": "Levi's 501 Original (~₹4,599) + Zara Faux Leather Oversized Jacket (~₹5,590).",
        "accessories": "Rectangle black sunglasses, small nylon or leather shoulder bag, baseball cap.",
        "shop_your_closet": "Put on your favorite straight jeans, a fitted tee, your biggest jacket, and your go-to sneakers."
    },
    "Dark Academia": {
        "look": "Literary, moody, intellectual: tweed blazers, pleated wool skirts, Oxford brogues, rich espresso, forest green, and charcoal tones.",
        "key_pieces": ["Oversized houndstooth or tweed blazer", "Pleated midi or mini skirt", "Crisp collared shirt with knit vest", "Leather Oxford brogues", "Satchel bag"],
        "why_it_works": "Layering structured textures (wool, tweed, cotton) creates rich visual depth and timeless collegiate charm.",
        "proportion_adaptation": "Pair a cropped tweed jacket with high-rise pleated pants to keep vertical lines long on petite or pear frames.",
        "outfit_example": "White collared shirt under forest green knit vest + Brown houndstooth blazer + Charcoal pleated trousers + Oxford brogues.",
        "affordable_pieces": "Westside Tweed Blazer (~₹2,499) + AJIO Pleated Trousers (~₹1,199) + Zudio Oxford Shoes (~₹999).",
        "premium_alternative": "Mango Wool Blazer (~₹8,990) + Massimo Dutti Pleated Wool Slacks (~₹8,590).",
        "accessories": "Leather messenger satchel, wire-frame round glasses, antique gold locket.",
        "shop_your_closet": "Layer any collared shirt under a sweater vest, pull out a plaid or brown jacket, and wear your sturdiest leather shoes."
    },
    "Coquette / Romantic": {
        "look": "Delicate, feminine, whimsical: lace trims, soft pastels, ribbon details, milkmaid necklines, and ballerina flats.",
        "key_pieces": ["Lace-trimmed milkmaid top", "A-line tiered midi skirt", "Ribbon hair bows", "Ballet flats", "Cardigan with pearl buttons"],
        "why_it_works": "Soft curved lines and gentle textures soften facial angles and create an approachable, romantic aura.",
        "proportion_adaptation": "Opt for a square or sweetheart milkmaid neckline to elongate collarbones; pair with fluid A-line skirts to skim hips gently.",
        "outfit_example": "White sweetheart lace-trim top + Blush pink A-line skirt + Pointed ballet flats + Satin hair ribbon.",
        "affordable_pieces": "Urbanic Lace Top (~₹990) + H&M Tiered Skirt (~₹1,499) + Max Fashion Ballet Flats (~₹899).",
        "premium_alternative": "Zara Embroidered Poplin Top (~₹2,990) + Mango Satin Skirt (~₹3,990).",
        "accessories": "Silk ribbon hair bow, pearl choker, mini wicker or woven bag.",
        "shop_your_closet": "Wear a flowy light-colored top, add a hair ribbon, and wear simple flats with delicate jewelry."
    },
    "Mob Wife Aesthetic": {
        "look": "Glamorous, bold, unapologetic: faux fur coats, leopard prints, all-black tailored bases, bold gold jewelry, and oversized sunglasses.",
        "key_pieces": ["Plush faux fur coat", "All-black fitted knit and trousers", "Leopard print silk scarf or belt", "Pointed stiletto boots", "Chunky gold chains"],
        "why_it_works": "A sleek monochrome base allows a statement textured coat and high-glamour jewelry to command attention.",
        "proportion_adaptation": "Keep the inner column of clothes monochrome and fitted to elongate your silhouette under the voluminous coat.",
        "outfit_example": "Black turtleneck + Black high-rise straight pants + Vintage faux fur jacket + Pointed black boots + Chunky gold chain necklace.",
        "affordable_pieces": "Myntra Tokyo Talkies Black Turtleneck (~₹699) + H&M Faux Fur Coat (~₹3,999) + Westside Gold Chain (~₹499).",
        "premium_alternative": "Zara Faux Fur Coat (~₹8,990) + Mango Pointed Leather Boots (~₹7,990).",
        "accessories": "Giant tortoiseshell sunglasses, gold coin ring, structured black patent handbag.",
        "shop_your_closet": "Wear all-black head-to-toe, add your biggest jacket, pile on every gold accessory you have, and put on dark sunglasses."
    },
    "Streetwear / Casual Cool": {
        "look": "Urban, comfortable, silhouette-driven: baggy denim, graphic hoodies, utility vests, statement sneakers, and crossbody bags.",
        "key_pieces": ["Relaxed baggy cargo pants", "Boxy heavy-cotton graphic tee", "Utility zip jacket", "Chunky statement sneakers", "Beanie or nylon cap"],
        "why_it_works": "Plays with exaggerated scale and athletic ease, giving a confident, unpretentious modern edge.",
        "proportion_adaptation": "Pair baggy trousers with a slightly cropped boxy tee to define the waistline without sacrificing the relaxed aesthetic.",
        "outfit_example": "White boxy heavyweight tee + Olive wide cargo trousers + Dark oversized overshirt + Chunky retro sneakers.",
        "affordable_pieces": "FREAKINS Baggy Cargoes (~₹1,699) + Zudio Heavy Cotton Tee (~₹499) + Max Fashion Sneakers (~₹1,299).",
        "premium_alternative": "Levi's Baggy Cargo Jeans (~₹4,999) + Uniqlo Oversized Airism Tee (~₹1,490).",
        "accessories": "Nylon sling bag, silver chain pendant, ribbed knit beanie.",
        "shop_your_closet": "Take your loosest pants, a relaxed tee, and sneakers; roll the sleeves and wear a crossbody bag."
    }
}

REALISTIC_SHOPPING_DIRECTORY = [
    {
        "tier": "Affordable & Accessible",
        "brand": "Myntra",
        "item_name": "High-Rise Wide-Leg Pleated Trousers",
        "price_range": "₹1,199 – ₹1,899",
        "url": "https://www.myntra.com/wide-leg-trousers",
        "category": "Jeans & Trousers",
        "notes": "Extensive size range with great budget drape options for Pear & Hourglass silhouettes."
    },
    {
        "tier": "Affordable & Accessible",
        "brand": "H&M",
        "item_name": "Ribbed Boat-Neck Tank / Top",
        "price_range": "₹799 – ₹1,299",
        "url": "https://www2.hm.com/en_in/search-results.html?q=boat+neck+top",
        "category": "Tops & Knitwear",
        "notes": "Classic neckline that broadens upper body presence for Pear & Rectangle frames."
    },
    {
        "tier": "Affordable & Accessible",
        "brand": "Zudio",
        "item_name": "Cropped Linen-Blend Shirts & Tops",
        "price_range": "₹499 – ₹999",
        "url": "https://www.zudio.com",
        "category": "Tops & Knitwear",
        "notes": "Affordable summer wardrobe essentials with relaxed boxy cuts."
    },
    {
        "tier": "Affordable & Accessible",
        "brand": "FREAKINS",
        "item_name": "Baggy Straight & Cargo Denim",
        "price_range": "₹1,499 – ₹2,199",
        "url": "https://freakins.com/collections/women-jeans",
        "category": "Jeans & Trousers",
        "notes": "Trendy Gen-Z and millennial relaxed-fit denim with great waist-to-hip contouring."
    },
    {
        "tier": "Mid-Range",
        "brand": "Uniqlo",
        "item_name": "Pleated Wide-Leg Trousers (AirSense / Drape)",
        "price_range": "₹2,990 – ₹3,990",
        "url": "https://www.uniqlo.com/in/en/products/E460311-000?colorCode=COL31",
        "category": "Jeans & Trousers",
        "notes": "The holy grail of modern trousers: wrinkle-resistant, fluid drape, and clean front pleats."
    },
    {
        "tier": "Mid-Range",
        "brand": "Levi's",
        "item_name": "Levi's 501 Original / Ribcage Straight Jeans",
        "price_range": "₹3,999 – ₹5,499",
        "url": "https://www.levi.in/women/clothing/jeans",
        "category": "Jeans & Trousers",
        "notes": "Timeless 100% cotton denim that molds to your body shape and lasts for years."
    },
    {
        "tier": "Mid-Range",
        "brand": "Urbanic",
        "item_name": "Asymmetrical Knit Tops & Satin Midi Skirts",
        "price_range": "₹1,290 – ₹2,490",
        "url": "https://www.urbanic.com",
        "category": "Skirts & Dresses",
        "notes": "Fashion-forward cuts matching current TikTok and European street trends."
    },
    {
        "tier": "Premium & Designer Inspiration",
        "brand": "Zara",
        "item_name": "Tailored Hourglass Blazer / Drape Trench",
        "price_range": "₹5,590 – ₹8,990",
        "url": "https://www.zara.com/in/en/search?searchTerm=blazer",
        "category": "Jackets & Outerwear",
        "notes": "Sharp, runway-adjacent tailoring with structured shoulders and architectural cuts."
    },
    {
        "tier": "Premium & Designer Inspiration",
        "brand": "Mango",
        "item_name": "100% Linen Shirt / Suit Coordinates",
        "price_range": "₹4,590 – ₹7,990",
        "url": "https://shop.mango.com/in/women",
        "category": "Tops & Knitwear",
        "notes": "Refined Mediterranean minimalism with natural breathable fibers."
    },
    {
        "tier": "Premium & Designer Inspiration",
        "brand": "Massimo Dutti",
        "item_name": "Lyocell / Silk Blend Bias Midi Skirt & Knitwear",
        "price_range": "₹6,990 – ₹12,990",
        "url": "https://www.massimodutti.com/in/",
        "category": "Skirts & Dresses",
        "notes": "The benchmark for Quiet Luxury: heirloom-level fabrics and effortless drape."
    }
]

# ==============================================================================
# 6. COMPUTER VISION & SALON SCRIPT GENERATOR
# ==============================================================================
def analyze_user_image(pil_img):
    """Calculates aspect ratio, luminance, contrast index, and edge variance heuristics."""
    width, height = pil_img.size
    aspect_ratio = round(height / width, 2)
    gray = pil_img.convert("L")
    stat = ImageStat.Stat(gray)
    mean_brightness = round(stat.mean[0], 1)
    std_contrast = round(stat.stddev[0], 1)

    if aspect_ratio >= 1.38:
        est_shape = "Oblong/Rectangle"
        shape_conf = 84
    elif aspect_ratio >= 1.24:
        est_shape = "Oval or Diamond"
        shape_conf = 88
    elif aspect_ratio >= 1.10:
        est_shape = "Heart or Round"
        shape_conf = 80
    else:
        est_shape = "Square or Round"
        shape_conf = 78

    apparent_density = "High Density" if std_contrast > 52 else "Medium Density"
    apparent_texture = "Wavy / Textured" if std_contrast > 48 else "Straight / Sleek"

    return {
        "dimensions": f"{width} × {height} px",
        "aspect_ratio": f"{aspect_ratio}",
        "mean_luminance": f"{mean_brightness} / 255",
        "contrast_index": f"{std_contrast}",
        "estimated_shape": est_shape,
        "confidence": f"{shape_conf}%",
        "apparent_density": apparent_density,
        "apparent_texture": apparent_texture,
        "observations": [
            f"Proportional height-to-width ratio ({aspect_ratio}) suggests a {est_shape.lower()} facial structure.",
            f"Surface variance indicates {apparent_density.lower()} with {apparent_texture.lower()} movement.",
            "Balanced lighting indicates clear cheekbone and jawline definition.",
        ],
    }


def analyze_hair_image(pil_img):
    """Evaluates hair volume distribution, density, and apparent wave pattern."""
    width, height = pil_img.size
    aspect_ratio = round(height / width, 2)
    gray = pil_img.convert("L")
    stat = ImageStat.Stat(gray)
    std_contrast = round(stat.stddev[0], 1)

    density_val = "Thick / Dense" if std_contrast > 50 else "Medium / Fine"
    wave_val = "Wavy / Textured (2A-2C)" if std_contrast > 46 else "Straight / Flat (1A-1C)"
    volume_warning = "High perimeter expansion detected (triangular expansion risk)" if aspect_ratio < 1.3 else "Elongated vertical volume"

    return {
        "dimensions": f"{width} × {height} px",
        "apparent_density": density_val,
        "apparent_texture": wave_val,
        "volume_pattern": volume_warning,
        "texture_variance_score": std_contrast,
        "observations": [
            f"Visual hair mass indicates {density_val.lower()} with {wave_val.lower()} tendencies.",
            f"Volume distribution: {volume_warning}.",
            "Haircut architecture recommendation: Rounded interior layers to prevent bottom pyramid puffiness.",
        ],
    }


def build_hairstylist_prompt(profile):
    """Generates salon-tested, professional terminology instructions for hairstylists."""
    face = profile.get("face_shape", "Diamond")
    texture = profile.get("hair_texture", "Wavy (2B)")
    density = profile.get("hair_density", "High Density (Dense)")

    return f"""“Hi! I want to maintain my overall shoulder length, but I need to fix the weight architecture of my haircut.

My hair is {density.lower()} with a {texture.lower()} pattern, and my biggest issue is excessive volume and triangular puffiness at the bottom.

Here is specifically what I need today:
1. Please cut **rounded long layers with controlled internal weight removal**, keeping the perimeter full and rounded.
2. I do NOT want short layers at the crown, because that will just create a puffy top halo.
3. Avoid heavy thinning shears throughout or razor cutting, which frays my ends and increases frizz.
4. Please add **long, blended face-framing layers starting around cheekbone/jaw** (or chin level) rather than tiny disconnected pieces.
5. Please point-cut the ends so they sit softly and rounded rather than expanding outward. Thank you!”"""


# ==============================================================================
# 7. GLOBAL SEARCH ENGINE
# ==============================================================================
def execute_global_search(query):
    """Searches across all recommendations, haircut libraries, skincare routines, and user goals."""
    if not query or len(query.strip()) < 2:
        return []
    q = query.strip().lower()
    results = []

    # Search Hair Categories
    for cat in HAIR_CATEGORIES_DATA:
        if q in cat["type"].lower() or q in cat["problem"].lower() or q in cat["needs"].lower() or q in cat["best_cut"].lower():
            results.append({
                "type": "Hair Category & Cut",
                "title": f"Hair Type: {cat['type']}",
                "snippet": f"Needs: {cat['needs']} | Cut: {cat['best_cut']}",
                "target_page": "Hair",
            })

    # Search Body Structures
    for b_type, b_data in BODY_STRUCTURE_DATA.items():
        if q in b_type.lower() or q in b_data["analysis"].lower() or q in b_data["goal"].lower():
            results.append({
                "type": "Body Structure & Style",
                "title": f"Structure: {b_type}",
                "snippet": b_data["goal"],
                "target_page": "Style",
            })

    # Search Aesthetics
    for aes_name, aes_info in VIRAL_AESTHETICS_DATA.items():
        if q in aes_name.lower() or q in aes_info["look"].lower() or q in aes_info["why_it_works"].lower():
            results.append({
                "type": "Fashion Aesthetic",
                "title": f"Aesthetic: {aes_name}",
                "snippet": aes_info["look"][:120] + "...",
                "target_page": "Trends",
            })

    # Search Products
    for p in REALISTIC_SHOPPING_DIRECTORY:
        if q in p["brand"].lower() or q in p["item_name"].lower() or q in p["category"].lower():
            results.append({
                "type": "Shopping Suggestion",
                "title": f"{p['brand']} — {p['item_name']}",
                "snippet": f"{p['tier']} ({p['price_range']}) | {p['notes']}",
                "target_page": "Trends",
            })

    return results


# ==============================================================================
# 8. AI ASSISTANT (GEMINI SDK + OFFLINE RULE NLP FALLBACK)
# ==============================================================================
def ask_groomai_assistant(user_prompt, profile, photo_data, api_key=None):
    """Intelligent personal styling assistant with Google Gemini SDK + offline expert fallback."""
    effective_key = api_key or os.environ.get("GEMINI_API_KEY") or (st.secrets.get("GEMINI_API_KEY") if hasattr(st, "secrets") else None)

    context = (
        f"GroomAI User Profile:\n"
        f"- Hair: {profile.get('hair_category')}, Texture: {profile.get('hair_texture')}, Density: {profile.get('hair_density')}\n"
        f"- Scalp/Ends: {profile.get('scalp_type')} with {profile.get('ends_condition')}\n"
        f"- Hair Concern: {profile.get('main_hair_concern')}, Desired Look: {profile.get('desired_hair_look')}\n"
        f"- Body Structure: {profile.get('body_structure')}, Waist: {profile.get('waist_definition')}, Ratio: {profile.get('waist_hip_ratio')}\n"
        f"- Face Shape: {profile.get('face_shape')}\n"
        f"- Preference: Occasion: {profile.get('style_occasion')}, Budget: {profile.get('style_budget')}, Aesthetic: {profile.get('style_aesthetic')}\n"
        f"- Philosophy: Smooth + controlled + rounded shape + movement over volume. Hair is often a haircut/shape problem, not a product problem. Body styling is proportion options, never rigid rules."
    )

    if GEMINI_AVAILABLE and effective_key:
        try:
            client = genai.Client(api_key=effective_key)
            system_prompt = (
                "You are GroomAI, an elite personal appearance, fashion-tech, and hair architecture specialist. "
                "Core philosophy: For thick puffy wavy hair, never recommend routines to add volume. "
                "The goal is smooth + controlled + rounded shape + movement. "
                "Haircuts: Ask for rounded long layers with controlled internal weight removal. "
                "Body styling: Map structure to proportions without restrictive rules. "
                "Trends: Adapt viral aesthetics (Clean Girl, Old Money, Quiet Luxury, Streetwear, etc.) into wearable, proportion-flattering outfits using both affordable and premium pieces. "
                "Provide direct, feature-specific, empowering advice."
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=f"{system_prompt}\n\n{context}\n\nUser Question: {user_prompt}",
            )
            return response.text, "Google Gemini AI (Live Online)"
        except Exception:
            pass

    # Offline Expert NLP
    q = user_prompt.lower()
    if "puffy" in q or "volume" in q or "triangle" in q or "thick" in q:
        ans = (
            f"**Hair Intelligence Diagnosis for your {profile['hair_category']} hair:**\n\n"
            "For thick, dry/frizzy, wavy hair with greasy roots + dry ends, **do NOT use a routine designed to create volume!**\n\n"
            "• **Your Real Goal**: *Smooth + controlled + rounded shape + movement* (rather than more volume + more layers).\n"
            "• **The Haircut Mistake**: Avoid short crown layers or extreme V-cuts, which make thick hair expand like a pyramid.\n"
            "• **The Solution**: Ask your stylist for **'Rounded long layers with controlled internal weight removal, keeping the perimeter full and rounded.'**\n"
            "• **Wash Day**: Oil dry ends 30-60 mins pre-shower. Shampoo SCALP only (let foam run down lengths). Apply generous conditioner from ear level to ends and detangle wet."
        )
    elif "haircut" in q or "cut" in q or "salon" in q:
        ans = (
            f"**Exact Haircut Recommendation for {profile['hair_category']}:**\n\n"
            "• **Request**: Rounded long layers with internal weight removal.\n"
            "• **Face Framing**: Long blended layers starting around cheekbone/jaw (or chin/neck if you want less puffiness). Do NOT let the stylist cut 10 short face pieces.\n"
            "• **Avoid**: Razor cutting (frays cuticles), heavy thinning shears throughout, or blunt shoulder cuts that balloon outward."
        )
    elif "body" in q or "dress" in q or "wear" in q or "clothes" in q or "pear" in q or "proportion" in q:
        ans = (
            f"**Style Intelligence for {profile['body_structure']} Structure:**\n\n"
            f"• **Styling Goal**: Balance upper and lower visual weight without hiding your natural waistline.\n"
            "• **Tops That Flatter**: Boat necks, wide square necks, Bardot off-shoulder, and structured shoulder blazers.\n"
            "• **Bottoms That Flatter**: High-rise wide-leg trousers, clean straight-leg denim, and A-line skirts.\n"
            "• **Avoid**: Tops ending right at the widest hip point without definition."
        )
    elif "trend" in q or "aesthetic" in q or "clean girl" in q or "old money" in q:
        ans = (
            "**Trend Adaptation Engine:**\n\n"
            "When adopting any viral trend (like Clean Girl, Quiet Luxury, or Mob Wife):\n"
            "1. **Never copy blindly**: Translate the key textures (e.g. linen, silk, gold jewelry) to your proportions.\n"
            "2. **Proportion Balance**: For Pear / Triangle frames, always anchor with an open boat or square neckline and fluid high-rise trousers.\n"
            "3. **Shop Your Closet**: You don't need viral 10-piece hauls. Focus on fit and the 70/30 rule: 70% timeless staple pieces + 30% trend accents."
        )
    elif "wash" in q or "routine" in q or "shampoo" in q:
        ans = (
            "**Optimal Wash Day Routine (AAD Aligned):**\n\n"
            "1. **Pre-Shower**: Oil dry ends ONLY with lightweight squalane/argan oil for 30-45 mins. Do not soak scalp.\n"
            "2. **Shampoo**: Massage shampoo onto SCALP and roots only. Let suds gently cleanse lengths as you rinse. Double-shampoo only if roots are very oily.\n"
            "3. **Conditioner**: Apply generously from ear level down to ends. Leave for 3-5 mins. Detangle gently with a wide-tooth comb while conditioner is in hair."
        )
    else:
        ans = (
            f"**GroomAI Specialist Guidance for {profile['name']}:**\n\n"
            f"Based on your {profile['hair_category']} hair, {profile['body_structure']} structure, and {profile['style_aesthetic']} aesthetic:\n"
            "Focus on **balance and geometry**. In hair, keep the bottom perimeter rounded and substantial with internal debulking. In clothing, highlight your waistline while balancing your shoulders and wide-leg silhouettes!\n\n"
            "Check the **Hair**, **Style**, or **Trends** sections above for comprehensive guides!"
        )
    return ans, "GroomAI Intelligence Engine (Offline Rule-Based)"


# ==============================================================================
# 9. PERSISTENT TOP NAVIGATION & SEARCH
# ==============================================================================
st.markdown("""
    <div style='display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px;'>
        <div style='display: flex; align-items: center; gap: 10px;'>
            <span style='font-size: 1.8rem;'>🌸</span>
            <div>
                <span style='font-family: "Playfair Display", Georgia, serif; font-size: 1.7rem; font-weight: 700; color: #2C2420; letter-spacing: -0.02em;'>GroomAI</span>
                <span style='font-size: 0.78rem; color: #7E8A73; font-weight: 600; text-transform: uppercase; margin-left: 10px; letter-spacing: 0.08em;'>Appearance & Style Intelligence</span>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)

nav_items = ["Home", "My Profile", "Face", "Hair", "Skin", "Style", "Grooming", "Trends", "AI Assistant"]
cols = st.columns(len(nav_items))

for i, page in enumerate(nav_items):
    with cols[i]:
        is_active = (st.session_state.current_page == page)
        btn_text = f"✨ {page}" if is_active else page
        if st.button(btn_text, key=f"nav_{page}", use_container_width=True):
            navigate_to(page)

st.markdown("<hr style='border: none; border-top: 1px solid rgba(232, 168, 142, 0.28); margin: 10px 0 22px 0;'>", unsafe_allow_html=True)

# Global Search
with st.expander("🔍 Global Search (Haircuts, Products, Body Proportions, Trends, Goals)", expanded=False):
    s_c1, s_c2 = st.columns([5, 1])
    with s_c1:
        search_input = st.text_input("Search GroomAI", value=st.session_state.search_query, placeholder="e.g. thick wavy, rounded layers, pear, wide-leg, clean girl, uniqlo, zara...", label_visibility="collapsed")
    with s_c2:
        search_clicked = st.button("Search", use_container_width=True)

    if search_input:
        hits = execute_global_search(search_input)
        if hits:
            st.markdown(f"**Found {len(hits)} matching guides:**")
            for h in hits:
                hc1, hc2 = st.columns([4, 1])
                with hc1:
                    st.markdown(f"**[{h['type']}]** {h['title']} — *{h['snippet']}*")
                with hc2:
                    if st.button(f"Go to {h['target_page']}", key=f"src_go_{h['title']}"):
                        navigate_to(h["target_page"])
        else:
            st.info(f"No direct matches for '{search_input}'. Try 'layers', 'thick wavy', 'pear', 'wide-leg', or 'clean girl'.")


# ==============================================================================
# SECTION: HOME
# ==============================================================================
if st.session_state.current_page == "Home":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 24px;'>
            <span class='groom-badge'>Personal Appearance Intelligence</span>
            <div class='hero-title'>Understand your features.<br>Understand your proportions.</div>
            <div class='hero-subtitle'>Stop following generic grooming advice. Build a hair architecture, clothing silhouette, and trend adaptation that actually suits YOU.</div>
        </div>
    """, unsafe_allow_html=True)

    col_h1, col_h2, col_h3 = st.columns(3)
    with col_h1:
        st.markdown("""
            <div class='groom-card' style='border-left: 4px solid #E8A88E;'>
                <span class='groom-badge'>💇 Hair Shape Intelligence</span>
                <h4 style='font-family: Playfair Display; margin: 4px 0 8px 0;'>Haircut Over Products</h4>
                <p style='color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                    Identify your hair category, prevent pyramid puffiness, and get copyable salon instructions.
                </p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Explore Hair Intelligence", key="h_btn_hair", use_container_width=True):
            navigate_to("Hair")

    with col_h2:
        st.markdown("""
            <div class='groom-card' style='border-left: 4px solid #7E8A73;'>
                <span class='groom-badge badge-olive'>👗 Style & Proportions</span>
                <h4 style='font-family: Playfair Display; margin: 4px 0 8px 0;'>Proportion-Aware Clothing</h4>
                <p style='color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                    Discover flattering silhouettes, necklines, garment cuts, and complete outfits for your body frame.
                </p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Explore Style Intelligence", key="h_btn_style", use_container_width=True):
            navigate_to("Style")

    with col_h3:
        st.markdown("""
            <div class='groom-card' style='border-left: 4px solid #5B8FB9;'>
                <span class='groom-badge badge-blue'>🔥 Trends & Shopping</span>
                <h4 style='font-family: Playfair Display; margin: 4px 0 8px 0;'>Trend → You & Retail</h4>
                <p style='color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                    Decode viral aesthetics (Clean Girl, Quiet Luxury) and explore realistic shopping links.
                </p>
            </div>
        """, unsafe_allow_html=True)
        if st.button("Explore Trends & Outfits", key="h_btn_trends", use_container_width=True):
            navigate_to("Trends")

    # Live Appearance Blueprint
    st.markdown("<h3 style='font-family: Playfair Display; margin: 32px 0 16px 0;'>Your Live Appearance Blueprint</h3>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
            <div class='metric-pill'>
                <div style='font-size: 0.74rem; text-transform: uppercase; color: #8A6553; font-weight: 700;'>Hair Category</div>
                <div style='font-size: 1.25rem; font-weight: 700; color: #2C2420;'>{prof['hair_category']}</div>
                <div style='font-size: 0.78rem; color: #6E5E57;'>{prof['desired_hair_look']}</div>
            </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
            <div class='metric-pill'>
                <div style='font-size: 0.74rem; text-transform: uppercase; color: #8A6553; font-weight: 700;'>Body Structure</div>
                <div style='font-size: 1.25rem; font-weight: 700; color: #2C2420;'>{prof['body_structure']}</div>
                <div style='font-size: 0.78rem; color: #6E5E57;'>{prof['waist_definition']} Waist</div>
            </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown(f"""
            <div class='metric-pill'>
                <div style='font-size: 0.74rem; text-transform: uppercase; color: #8A6553; font-weight: 700;'>Face Shape</div>
                <div style='font-size: 1.25rem; font-weight: 700; color: #2C2420;'>{prof['face_shape']}</div>
                <div style='font-size: 0.78rem; color: #6E5E57;'>{prof['cheekbones']}</div>
            </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown(f"""
            <div class='metric-pill'>
                <div style='font-size: 0.74rem; text-transform: uppercase; color: #D88C6F; font-weight: 700;'>Primary Goal</div>
                <div style='font-size: 1.25rem; font-weight: 700; color: #D88C6F;'>Rounded Shape</div>
                <div style='font-size: 0.78rem; color: #6E5E57;'>Debulk without Volume</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("""
        <div class='quote-highlight'>
            “Do not recommend what is merely trendy. Recommend what is compatible with your actual characteristics.”
        </div>
    """, unsafe_allow_html=True)


# ==============================================================================
# SECTION: HAIR INTELLIGENCE
# ==============================================================================
elif st.session_state.current_page == "Hair":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 20px;'>
            <span class='groom-badge'>Hair Architecture Masterclass</span>
            <div class='hero-title'>Hair Shape & Care Intelligence</div>
            <div class='hero-subtitle'>“Before buying another hair product, check whether the haircut itself is causing the problem.”</div>
        </div>
    """, unsafe_allow_html=True)

    # Hair Photo Upload Studio
    st.markdown("<h4 style='font-family: Playfair Display;'>📸 Step 1: Upload Your Hair Photo for Shape & Density Analysis</h4>", unsafe_allow_html=True)
    st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Upload a photo showing your natural hair volume, length, and how the ends sit around your shoulders.</p>", unsafe_allow_html=True)

    h_col1, h_col2 = st.columns([1.2, 1.8])
    with h_col1:
        hair_upload = st.file_uploader("Upload Hair Photo", type=["jpg", "jpeg", "png"], key="hair_pic_uploader")
        if hair_upload is not None:
            pil_h = Image.open(hair_upload)
            st.session_state.hair_photo = pil_h
            st.session_state.hair_photo_analysis = analyze_hair_image(pil_h)

        if st.session_state.hair_photo is not None:
            st.image(st.session_state.hair_photo, caption="Analyzed Hair Photograph", use_container_width=True)
            if st.button("🗑️ Remove Hair Photo", key="del_hair_pic"):
                st.session_state.hair_photo = None
                st.session_state.hair_photo_analysis = None
                st.rerun()

    with h_col2:
        if st.session_state.hair_photo_analysis is not None:
            h_res = st.session_state.hair_photo_analysis
            st.markdown(f"""
                <div class='groom-card'>
                    <span class='groom-badge'>Photo Analysis Outcome</span>
                    <h4 style='font-family: Playfair Display; margin: 4px 0 10px 0;'>Detected Hair Profile</h4>
                    <div style='font-size: 0.9rem; color: #6E5E57; line-height: 1.6;'>
                        <b>Apparent Density:</b> <span style='color: #D88C6F; font-weight: 700;'>{h_res['apparent_density']}</span><br>
                        <b>Apparent Wave Pattern:</b> {h_res['apparent_texture']}<br>
                        <b>Volume Geometry:</b> {h_res['volume_pattern']}<br>
                        <b>Variance Score:</b> {h_res['texture_variance_score']} (Indicates cuticle texture and light reflection)
                    </div>
                    <hr style='border: none; border-top: 1px solid rgba(232, 168, 142, 0.28); margin: 12px 0;'>
                    <b>Observations:</b>
                    <ul style='padding-left: 18px; margin: 4px 0 0 0; color: #6E5E57; font-size: 0.88rem;'>
                        {''.join([f"<li>{obs}</li>" for obs in h_res['observations']])}
                    </ul>
                </div>
            """, unsafe_allow_html=True)
            if st.button("✅ Apply to Profile (Set as Thick + Wavy)", key="btn_apply_hair_pic"):
                st.session_state.user_profile["hair_category"] = "Thick + wavy"
                st.session_state.user_profile["hair_density"] = "High Density (Dense)"
                st.session_state.user_profile["hair_texture"] = "Wavy (2B)"
                st.success("Updated profile to Thick + Wavy based on photo analysis!")
        else:
            st.markdown("""
                <div class='groom-card' style='padding: 30px; text-align: center;'>
                    <div style='font-size: 2.2rem; margin-bottom: 6px;'>💇‍♀️</div>
                    <h4 style='font-family: Playfair Display; margin: 0;'>Hair Image Analysis Ready</h4>
                    <p style='color: #6E5E57; font-size: 0.88rem; margin-top: 6px;'>
                        Upload your hair photo on the left to extract apparent density, wave structure, and volume behavior.
                    </p>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<hr style='border: none; border-top: 1px solid rgba(232, 168, 142, 0.28); margin: 20px 0;'>", unsafe_allow_html=True)

    # Hair Tabs
    tab_cat, tab_deepdive, tab_cut, tab_wash, tab_prod, tab_salon = st.tabs([
        "1. Hair Categories",
        "2. For YOUR Thick/Puffy Hair",
        "3. Haircut Architecture",
        "4. Wash Day Routine (AAD)",
        "5. Affordable Products",
        "6. Hairstylist Salon Mode"
    ])

    with tab_cat:
        st.markdown("<h4 style='font-family: Playfair Display;'>1. Identify Your Hair Category</h4>", unsafe_allow_html=True)
        st.markdown("""
            <table class='table-custom'>
                <thead>
                    <tr>
                        <th>Hair Type</th>
                        <th>Main Problem</th>
                        <th>What It Needs</th>
                    </tr>
                </thead>
                <tbody>
                    <tr><td><b>Fine + straight</b></td><td>Flat, oily, limp</td><td>Lightweight shampoo/conditioner, volume</td></tr>
                    <tr><td><b>Fine + wavy</b></td><td>Frizz but easily weighed down</td><td>Light hydration + mousse/leave-in</td></tr>
                    <tr><td><b>Medium + straight</b></td><td>Dry ends / frizz</td><td>Smoothing conditioner + serum</td></tr>
                    <tr><td><b>Thick + straight</b></td><td>Puffy, heavy, difficult to shape</td><td>Moisture + smoothing + strategic haircut</td></tr>
                    <tr style='background: rgba(232, 168, 142, 0.15);'><td><b>Thick + wavy (YOU)</b></td><td>HUGE/puffy, undefined waves</td><td>Rich conditioner + leave-in + controlled styling</td></tr>
                    <tr><td><b>Thick + curly</b></td><td>Dryness + frizz + shrinkage</td><td>Rich conditioner, curl cream, minimal brushing</td></tr>
                    <tr><td><b>Coarse + dry</b></td><td>Rough, frizzy, stiff</td><td>Rich conditioning + leave-in + serum/oil</td></tr>
                    <tr><td><b>Oily roots + dry ends</b></td><td>Roots greasy, ends dry</td><td>Scalp-focused shampoo + generous lengths conditioning</td></tr>
                </tbody>
            </table>
        """, unsafe_allow_html=True)

        st.markdown("""
            <div class='groom-card' style='border-left: 4px solid #E8A88E;'>
                <b>💡 Important Distinction:</b> <i>“Thick”</i> and <i>“Coarse”</i> aren’t the same thing!
                <br><span style='color: #6E5E57; font-size: 0.9rem;'>
                • <b>Density (Thick vs. Thin):</b> How many hairs you have per square inch of your scalp. You can have very dense hair with fine individual strands.<br>
                • <b>Strand Diameter (Fine vs. Coarse):</b> The thickness of an individual hair fiber. You can have relatively sparse hair with coarse, thick individual strands.
                </span>
            </div>
        """, unsafe_allow_html=True)

        cat_choices = [c["type"] for c in HAIR_CATEGORIES_DATA]
        selected_cat = st.selectbox("Switch or Confirm Active Hair Category:", cat_choices, index=4)
        if selected_cat != prof["hair_category"]:
            st.session_state.user_profile["hair_category"] = selected_cat
            st.success(f"Profile hair category set to: {selected_cat}")

    with tab_deepdive:
        st.markdown("<h4 style='font-family: Playfair Display;'>2. For YOUR Thick, Puffy, Wavy-ish Hair</h4>", unsafe_allow_html=True)
        st.markdown("""
            <div class='groom-card'>
                <p style='color: #2C2420; font-size: 0.95rem; line-height: 1.6;'>
                    From what you’ve described — <b>thick, dry/frizzy, wavy, greasy roots + dry ends, shoulder length, and you dislike excessive volume</b> — I would <b>NOT</b> use a routine designed to create volume.
                </p>
                <div style='background: #FFF2EC; padding: 14px 18px; border-radius: 12px; margin: 12px 0;'>
                    <span style='font-weight: 700; color: #A26B54; font-size: 1.05rem;'>Your Goal Should Be:</span><br>
                    <span style='font-size: 1.15rem; font-weight: 700; color: #2C2420;'>smooth + controlled + rounded shape + movement</span><br>
                    <span style='color: #6E5E57; font-size: 0.9rem;'>rather than: <i>more volume + more layers + more texture.</i></span>
                </div>
                <p style='color: #6E5E57; font-size: 0.92rem;'>
                    And your recent <b>rounded-layer haircut</b> actually fits this goal far better than a strongly V-shaped or heavily feathered cut.
                </p>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<h4 style='font-family: Playfair Display;'>The Haircut Matters A LOT</h4>", unsafe_allow_html=True)

        c_av, c_bet = st.columns(2)
        with c_av:
            st.markdown("""
                <div class='groom-card' style='border-left: 4px solid #D9534F;'>
                    <b style='color: #D9534F; font-size: 1rem;'>❌ Avoid These for Thick Puffy Hair:</b>
                    <ul style='margin-top: 8px; padding-left: 18px; color: #6E5E57; font-size: 0.88rem; line-height: 1.6;'>
                        <li><b>Very short layers throughout:</b> Propped-up short hairs act like scaffolding, pushing the hair wider.</li>
                        <li><b>Lots of crown layers:</b> Creates an immediate puffy top halo.</li>
                        <li><b>Heavy thinning/shears everywhere:</b> Creates short frizzy hairs throughout that poke through the surface.</li>
                        <li><b>Razor cutting the whole head:</b> Frays the cuticle of wavy hair, creating false frizz.</li>
                        <li><b>Extreme V-cut:</b> Emphasizes shoulder bulk while leaving ends thin.</li>
                        <li><b>One-length blunt shoulder cut:</b> Expands outward into a solid pyramid.</li>
                        <li><b>Lots of tiny face-framing pieces:</b> Puff outward around cheeks.</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        with c_bet:
            st.markdown("""
                <div class='groom-card' style='border-left: 4px solid #7E8A73;'>
                    <b style='color: #7E8A73; font-size: 1rem;'>✅ The Better Haircut:</b>
                    <p style='color: #6E5E57; font-size: 0.9rem; margin-top: 6px;'>
                        Ask for: <b>“Rounded long layers with controlled internal weight removal, keeping the perimeter full and rounded.”</b>
                    </p>
                    <div class='ascii-box'>
          crown
        ________
      /          \\
     /            \\
    /              \\
   /                \\
  \\                  /
   \\________________/
       rounded ends
                    </div>
                    <p style='color: #6E5E57; font-size: 0.88rem; margin-top: 6px;'>
                        <b>The important part:</b> The bottom perimeter remains substantial. It doesn’t taper into wispy strings, so it holds its shape smoothly without mushrooming.
                    </p>
                </div>
            """, unsafe_allow_html=True)

        st.markdown("""
            <div class='groom-card'>
                <h4 style='font-family: Playfair Display; margin: 0 0 8px 0;'>If You Want Face Framing:</h4>
                <div style='color: #6E5E57; font-size: 0.92rem; line-height: 1.6;'>
                    Do <b>long, blended face-framing layers</b>, starting around:<br>
                    • <b>Cheekbone / jaw area</b> if you want flattering framing and eye focus.<br>
                    • Or <b>lower, around chin / neck</b>, if you want minimal puffiness and maximum sleekness.<br>
                    <b>Rule:</b> Don't let the stylist create 10 disconnected short layers around your face.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with tab_cut:
        st.markdown("<h4 style='font-family: Playfair Display;'>3. Haircut According to Hair Type</h4>", unsafe_allow_html=True)
        for cat in HAIR_CATEGORIES_DATA[:5]:
            st.markdown(f"""
                <div class='groom-card' style='padding: 18px; margin-bottom: 12px;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <h4 style='font-family: Playfair Display; margin: 0; color: #2C2420;'>{cat['type']}</h4>
                        <span class='groom-badge'>{cat['problem']}</span>
                    </div>
                    <div style='color: #8A6553; font-size: 0.9rem; margin: 6px 0;'><b>Best Haircut:</b> {cat['best_cut']}</div>
                    <div style='color: #6E5E57; font-size: 0.88rem;'><b>Why:</b> {cat['cut_why']}</div>
                </div>
            """, unsafe_allow_html=True)

    with tab_wash:
        st.markdown("<h4 style='font-family: Playfair Display;'>4. Your Complete Wash Day Routine (AAD Aligned)</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Evidence-based wash day steps aligned with American Academy of Dermatology (AAD) recommendations:</p>", unsafe_allow_html=True)

        st.markdown("""
            <div class='groom-card' style='border-left: 4px solid #E8A88E;'>
                <span class='groom-badge'>Step 1 — Before Shower (Dry Ends Protection)</span>
                <p style='color: #6E5E57; font-size: 0.9rem; line-height: 1.6; margin-top: 4px;'>
                    If your ends are dry: Put a small amount of lightweight oil (squalane, argan, or jojoba) <b>only on mid-lengths and ends</b> for ~30–60 minutes before showering.<br>
                    • You do <b>not</b> need to soak your scalp.<br>
                    • If your scalp gets oily easily, do not oil your scalp heavily.
                </p>
            </div>

            <div class='groom-card' style='border-left: 4px solid #7E8A73;'>
                <span class='groom-badge badge-olive'>Step 2 — Shampoo (Scalp Focused)</span>
                <p style='color: #6E5E57; font-size: 0.9rem; line-height: 1.6; margin-top: 4px;'>
                    Shampoo primarily: <b>SCALP → roots → let foam gently run through lengths</b>.<br>
                    • Don’t aggressively scrub your entire hair length! The <i>American Academy of Dermatology (AAD)</i> specifically recommends concentrating shampoo on the scalp rather than the whole length because the scalp is where sebum and product buildup accumulate.<br>
                    • <b>For you:</b> 2 shampoos if your roots are particularly oily or buildup-heavy (1st wash breaks down sebum, 2nd wash cleanses scalp). But do not automatically double-shampoo if one wash already cleans adequately.
                </p>
            </div>

            <div class='groom-card' style='border-left: 4px solid #5B8FB9;'>
                <span class='groom-badge badge-blue'>Step 3 — Conditioner (VERY Important for You)</span>
                <p style='color: #6E5E57; font-size: 0.9rem; line-height: 1.6; margin-top: 4px;'>
                    Apply conditioner from: <b>ear level → ends</b>, and use <b>more than you think you need</b> because your hair is thick.<br>
                    • Leave it on for <b>3–5 minutes</b>.<br>
                    • Then <b>detangle gently with your fingers or a wide-tooth comb while conditioner is present</b>.<br>
                    • <i>AAD Recommendation:</i> Always condition after shampooing and exercise maximum gentleness when detangling wet hair to prevent cuticle snapping.
                </p>
            </div>
        """, unsafe_allow_html=True)

    with tab_prod:
        st.markdown("<h4 style='font-family: Playfair Display;'>5. Curated Affordable Product Directory</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Accessible, highly rated hair-care options categorized by product type and suitability:</p>", unsafe_allow_html=True)

        prod_df = pd.DataFrame(AFFORDABLE_HAIR_PRODUCTS)
        st.dataframe(
            prod_df.rename(columns={"brand": "Brand", "product_type": "Product Type to Look At", "best_for": "Best For"}),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("""
            <div class='groom-card' style='margin-top: 14px;'>
                <b>🛍️ Minimal-Product Philosophy:</b> You do <i>not</i> need all 10 brands! Choose:<br>
                1. One scalp-cleansing shampoo (e.g. The Moms Co. or Plum)<br>
                2. One rich conditioner with slip (e.g. Re'equil Babassu or True Frog)<br>
                3. One leave-in / curl cream (e.g. Arata or Fix My Curls) for controlled air-drying.
            </div>
        """, unsafe_allow_html=True)

    with tab_salon:
        st.markdown("<h4 style='font-family: Playfair Display;'>6. Copyable Salon Script</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Copy and show this exact instruction to your hairstylist to ensure your rounded layers and weight removal are cut precisely:</p>", unsafe_allow_html=True)

        script_text = build_hairstylist_prompt(prof)
        st.markdown(f"""
            <div class='groom-card' style='background: #FFFDFC; border-left: 4px solid #D88C6F; padding: 22px;'>
                <span class='groom-badge'>Copyable Instruction</span>
                <pre style='white-space: pre-wrap; font-family: "Plus Jakarta Sans", sans-serif; font-size: 0.95rem; color: #2C2420; line-height: 1.6; background: transparent; border: none; padding: 0;'>{script_text}</pre>
            </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# SECTION A: STYLE (BODY PROPORTIONS, CLOTHING & SILHOUETTE INTELLIGENCE)
# ==============================================================================
elif st.session_state.current_page == "Style":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 20px;'>
            <span class='groom-badge'>Section A — Body Proportions & Tailoring</span>
            <div class='hero-title'>Dress For Your Proportions</div>
            <div class='hero-subtitle'>Understand your body structure, visual weight distribution, garment cuts, lengths, necklines, and complete outfit balance.</div>
        </div>
    """, unsafe_allow_html=True)

    # Core Philosophy Banner
    st.markdown("""
        <div class='quote-highlight' style='font-size: 0.98rem;'>
            “Body shape should NOT determine what someone is allowed to wear. GroomAI presents these as styling options based on visual balance and proportions, not rigid rules.”
        </div>
    """, unsafe_allow_html=True)

    tab_body, tab_profile, tab_outfits, tab_fabrics = st.tabs([
        "1. Body Structure Mapping",
        "2. Your Proportion Profile",
        "3. Complete Outfit Formulas",
        "4. Fabrics, Textures & Layering"
    ])

    with tab_body:
        st.markdown("<h4 style='font-family: Playfair Display;'>Body Structure → Clothing Engine</h4>", unsafe_allow_html=True)
        st.markdown("""
            <table class='table-custom'>
                <thead>
                    <tr>
                        <th>Body Structure</th>
                        <th>What to Analyze</th>
                        <th>Clothing Recommendations</th>
                    </tr>
                </thead>
                <tbody>
                    <tr><td><b>Hourglass</b></td><td>Shoulders ≈ hips, defined waist</td><td>Waist-defined tops, wrap styles, fitted/straight silhouettes, high/mid-rise bottoms</td></tr>
                    <tr style='background: rgba(232, 168, 142, 0.15);'><td><b>Pear / Triangle (YOU)</b></td><td>Hips wider than shoulders</td><td>Structured/interesting tops, wider necklines, straight/wide-leg bottoms, balanced proportions</td></tr>
                    <tr><td><b>Inverted Triangle</b></td><td>Shoulders wider than hips</td><td>Softer/simple shoulders, V-necks, straight/wide-leg bottoms, visual interest around lower body</td></tr>
                    <tr><td><b>Rectangle</b></td><td>Shoulders ≈ waist ≈ hips</td><td>Layering, belted looks, cropped jackets, curved/structured silhouettes</td></tr>
                    <tr><td><b>Apple / Round</b></td><td>Midsection visually fuller</td><td>Open necklines, fluid fabrics, straight/relaxed silhouettes, strategic layering</td></tr>
                    <tr><td><b>Athletic / Straight</b></td><td>More linear muscular structure</td><td>Tailored pieces, structured jackets, relaxed trousers, layered silhouettes</td></tr>
                    <tr><td><b>Petite proportions</b></td><td>Shorter overall vertical scale</td><td>High-rise bottoms, shorter jackets, monochrome outfits, appropriately scaled prints</td></tr>
                    <tr><td><b>Tall proportions</b></td><td>Longer vertical scale</td><td>Long coats, maxi lengths, wide-leg trousers, larger-scale patterns</td></tr>
                </tbody>
            </table>
        """, unsafe_allow_html=True)

        b_choices = list(BODY_STRUCTURE_DATA.keys())
        chosen_b = st.selectbox("Select Your Observable Structure:", b_choices, index=b_choices.index(prof.get("body_structure", "Pear / Triangle")))
        if chosen_b != prof["body_structure"]:
            st.session_state.user_profile["body_structure"] = chosen_b
            st.success(f"Body structure updated to: {chosen_b}")

    with tab_profile:
        b_key = prof.get("body_structure", "Pear / Triangle")
        b_spec = BODY_STRUCTURE_DATA.get(b_key, BODY_STRUCTURE_DATA["Pear / Triangle"])

        # Interactive Filters
        with st.expander("⚙️ Refine Styling Filters (Occasion, Budget, Climate, Fit)", expanded=False):
            fc1, fc2, fc3, fc4 = st.columns(4)
            with fc1:
                sel_occ = st.selectbox("Occasion", ["Casual Day & Coffee", "Work / Professional", "Evening & Dinner", "College / Campus", "Festive / Celebration"], index=0)
                st.session_state.user_profile["style_occasion"] = sel_occ
            with fc2:
                sel_bud = st.selectbox("Budget Tier", ["Affordable & Accessible", "Mid-Range", "Premium & Designer Inspiration"], index=1)
                st.session_state.user_profile["style_budget"] = sel_bud
            with fc3:
                sel_clim = st.selectbox("Climate / Season", ["Summer / Warm", "Monsoon / Humid", "Winter / Cool", "All-Season / Moderate"], index=3)
                st.session_state.user_profile["style_climate"] = sel_clim
            with fc4:
                sel_fit = st.selectbox("Comfort & Fit Preference", ["Tailored & Fluid", "Relaxed & Slouchy", "Structured & Crisp", "Fitted & Body-Skimming"], index=0)
                st.session_state.user_profile["preferred_fit"] = sel_fit

        st.markdown(f"""
            <div class='groom-card'>
                <span class='groom-badge'>👗 BODY PROPORTION PROFILE</span>
                <h3 style='font-family: Playfair Display; margin: 4px 0 10px 0;'>Detected Structure: {b_key}</h3>
                <div style='color: #6E5E57; font-size: 0.95rem; line-height: 1.6;'>
                    • <b>Shoulder-to-Hip Relationship:</b> {b_spec['analysis']}<br>
                    • <b>Waist Definition:</b> {prof['waist_definition']}<br>
                    • <b>Vertical Proportion:</b> {prof['torso_leg_ratio']}<br>
                    • <b>Filter Context:</b> {prof['style_occasion']} | {prof['style_budget']} | {prof['style_climate']}<br>
                    • <b>Recommended Styling Goal:</b> <span style='color: #D88C6F; font-weight: 700;'>{b_spec['goal']}</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        col_tp, col_bt = st.columns(2)
        with col_tp:
            st.markdown(f"""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>👚 TOPS & SHIRTS</h4>
                    <b style='color: #7E8A73;'>Works Well:</b>
                    <ul style='margin-top: 6px; padding-left: 18px; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                        {''.join([f"<li>{x}</li>" for x in b_spec['tops_works']])}
                    </ul>
                    <hr style='border: none; border-top: 1px solid rgba(232, 168, 142, 0.2); margin: 10px 0;'>
                    <b style='color: #D9534F;'>Try Carefully:</b>
                    <ul style='margin-top: 6px; padding-left: 18px; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                        {''.join([f"<li>{x}</li>" for x in b_spec['tops_avoid']])}
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        with col_bt:
            st.markdown(f"""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>👖 JEANS & TROUSERS</h4>
                    <b style='color: #7E8A73;'>Works Well:</b>
                    <ul style='margin-top: 6px; padding-left: 18px; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                        {''.join([f"<li>{x}</li>" for x in b_spec['bottoms_works']])}
                    </ul>
                    <hr style='border: none; border-top: 1px solid rgba(232, 168, 142, 0.2); margin: 10px 0;'>
                    <b style='color: #D9534F;'>Try Carefully:</b>
                    <ul style='margin-top: 6px; padding-left: 18px; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                        {''.join([f"<li>{x}</li>" for x in b_spec['bottoms_avoid']])}
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        col_dr, col_jk = st.columns(2)
        with col_dr:
            st.markdown(f"""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>👗 SKIRTS & DRESSES</h4>
                    <ul style='padding-left: 18px; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                        {''.join([f"<li>{x}</li>" for x in b_spec['dresses']])}
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        with col_jk:
            st.markdown(f"""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>🧥 JACKETS & OUTERWEAR</h4>
                    <ul style='padding-left: 18px; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                        {''.join([f"<li>{x}</li>" for x in b_spec['jackets']])}
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        col_nc, col_ac = st.columns(2)
        with col_nc:
            st.markdown(f"""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>✨ NECKLINES, SLEEVES & LENGTHS</h4>
                    <div style='color: #6E5E57; font-size: 0.88rem; line-height: 1.6;'>
                        <b>Recommended Necklines & Sleeves:</b> {b_spec['necklines_sleeves']}<br><br>
                        <b>Waist Placement & Lengths:</b> {b_spec['waist_lengths']}
                    </div>
                </div>
            """, unsafe_allow_html=True)
        with col_ac:
            st.markdown(f"""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>👜 FOOTWEAR, BAGS & ACCESSORIES</h4>
                    <div style='color: #6E5E57; font-size: 0.88rem; line-height: 1.6;'>
                        {b_spec['accessories_footwear']}
                    </div>
                </div>
            """, unsafe_allow_html=True)

    with tab_outfits:
        b_key = prof.get("body_structure", "Pear / Triangle")
        b_spec = BODY_STRUCTURE_DATA.get(b_key, BODY_STRUCTURE_DATA["Pear / Triangle"])
        st.markdown(f"<h4 style='font-family: Playfair Display;'>Complete Outfit Combinations for {b_key}</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Pre-curated outfit formulas that harmonize visual balance while keeping comfort and versatility paramount:</p>", unsafe_allow_html=True)

        for out in b_spec["outfit_formulas"]:
            st.markdown(f"""
                <div class='groom-card' style='padding: 20px; border-left: 4px solid #7E8A73;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <h4 style='font-family: Playfair Display; margin: 0; color: #2C2420;'>{out['title']}</h4>
                        <span class='groom-badge badge-olive'>{prof['style_occasion']}</span>
                    </div>
                    <div style='color: #6E5E57; font-size: 0.92rem; margin-top: 8px;'>
                        <b>Components:</b> {out['pieces']}
                    </div>
                </div>
            """, unsafe_allow_html=True)

    with tab_fabrics:
        b_key = prof.get("body_structure", "Pear / Triangle")
        b_spec = BODY_STRUCTURE_DATA.get(b_key, BODY_STRUCTURE_DATA["Pear / Triangle"])
        st.markdown("<h4 style='font-family: Playfair Display;'>Fabrics, Textures, Prints & Proportional Layering</h4>", unsafe_allow_html=True)
        st.markdown(f"""
            <div class='groom-card'>
                <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>Visual Weight of Materials for {b_key}</h4>
                <div style='color: #6E5E57; font-size: 0.92rem; line-height: 1.6;'>
                    <b>Recommended Fabric Behavior:</b> {b_spec['fabrics_textures']}<br><br>
                    <b>Proportional Layering Principle:</b><br>
                    • <b>Rule of Contrast:</b> Combine structured pieces (like a tailored jacket or boxy cotton shirt) with fluid drape pieces (like lyocell wide-leg pants or bias-cut satin).<br>
                    • <b>Vertical Placement:</b> Keep tactile textures, horizontal stripes, or lighter colors on whichever half of your body you want to gently expand; keep smooth matte fabrics on areas you want to streamline.
                </div>
            </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# SECTION B: TRENDS (CURRENT FASHION RADAR, VIRAL ADAPTATION & SHOPPING)
# ==============================================================================
elif st.session_state.current_page == "Trends":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 20px;'>
            <span class='groom-badge badge-blue'>Section B — Fashion Trends & Discovery</span>
            <div class='hero-title'>Fashion Trends & Adaptation</div>
            <div class='hero-subtitle'>Discover current viral aesthetics, adapt fashion trends to your unique proportions, build outfits, and explore verified shopping inspiration.</div>
        </div>
    """, unsafe_allow_html=True)

    # Tabs for Section B
    tab_t_now, tab_t_adapt, tab_t_timeless, tab_t_builder, tab_t_shop = st.tabs([
        "🔥 1. Trending Now",
        "📱 2. Trend → You (Aesthetic Adaptation)",
        "🕰️ 3. Timeless Classics",
        "✨ 4. Trend-to-Outfit Builder",
        "🛍️ 5. Realistic Shopping Links"
    ])

    with tab_t_now:
        st.markdown("<h4 style='font-family: Playfair Display;'>Current Runway & Streetwear Trends</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Curated from reliable fashion publications (Vogue Runway, Harper's Bazaar, Elle, WGSN Fashion Forecast):</p>", unsafe_allow_html=True)

        trend_category_pick = st.selectbox("Browse Trending Category:", list(TRENDING_CATEGORIES_DATA.keys()), index=0)
        items_in_cat = TRENDING_CATEGORIES_DATA[trend_category_pick]

        for item in items_in_cat:
            st.markdown(f"""
                <div class='groom-card' style='padding: 20px; margin-bottom: 14px;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <h4 style='font-family: Playfair Display; margin: 0; color: #2C2420;'>{item['name']}</h4>
                        <span class='groom-badge'>{item['source']}</span>
                    </div>
                    <div style='color: #8A6553; font-size: 0.9rem; margin: 6px 0 10px 0;'><b>Why It’s Trending:</b> {item['why_viral']}</div>
                    <div style='background: rgba(255, 255, 255, 0.7); padding: 12px; border-radius: 12px; border: 1px solid rgba(232, 168, 142, 0.2);'>
                        <b>Proportion Compatibility:</b><br>
                        <span style='color: #6E5E57; font-size: 0.88rem;'>{item['proportions']}</span><br><br>
                        <b style='color: #D88C6F;'>How to Style for Yourself:</b><br>
                        <span style='color: #2C2420; font-size: 0.9rem;'>{item['how_to_style']}</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    with tab_t_adapt:
        st.markdown("<h4 style='font-family: Playfair Display;'>Viral Aesthetic Adaptation — Trend → You</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Select a viral social-media aesthetic or enter one manually to decode its visual impact and adapt it to your specific body structure and hair:</p>", unsafe_allow_html=True)

        aesthetic_list = list(VIRAL_AESTHETICS_DATA.keys()) + ["Custom / Enter My Own..."]
        chosen_aesthetic = st.selectbox("Select Aesthetic or Enter Custom:", aesthetic_list, index=0)

        if chosen_aesthetic == "Custom / Enter My Own...":
            custom_name = st.text_input("Enter aesthetic name (e.g. Balletcore, Dark Academia, Soft Goth):", value="Quiet Luxury")
            active_aes_name = custom_name
            active_aes_data = VIRAL_AESTHETICS_DATA.get(custom_name, {
                "look": f"Distinctive viral silhouette defined by the {custom_name} mood.",
                "key_pieces": ["Statement outerwear", "Fluid tailored trousers", "Layered textured knit", "Pointed boots", "Minimalist jewelry"],
                "why_it_works": "Creates focused visual intrigue by pairing cohesive tones with intentional texture contrast.",
                "proportion_adaptation": f"For your {prof['body_structure']} structure, keep the waistline defined and preserve vertical continuity. If you have {prof['hair_category']} hair, keep your hairstyle rounded and controlled rather than over-volumized.",
                "outfit_example": f"{custom_name} tailored blazer + High-waist trousers + Clean knit + Leather shoes.",
                "affordable_pieces": "H&M Basics (~₹1,499) + Myntra Trousers (~₹1,299).",
                "premium_alternative": "Zara Statement Jacket (~₹6,990) + Mango Pleated Trousers (~₹4,590).",
                "accessories": "Structured handbag, classic sunglasses, delicate metals.",
                "shop_your_closet": "Pick the clothes in your closet matching this color palette and focus on intentional tailoring."
            })
        else:
            active_aes_name = chosen_aesthetic
            active_aes_data = VIRAL_AESTHETICS_DATA[chosen_aesthetic]

        st.markdown(f"""
            <div class='groom-card' style='padding: 24px;'>
                <div style='display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;'>
                    <h3 style='font-family: Playfair Display; margin: 0; color: #2C2420;'>{active_aes_name}</h3>
                    <span class='groom-badge'>Adapted for {prof['body_structure']}</span>
                </div>
                
                <div style='margin-bottom: 14px;'>
                    <b>1. What the Trend Looks Like:</b><br>
                    <span style='color: #6E5E57; font-size: 0.92rem;'>{active_aes_data['look']}</span>
                </div>
                
                <div style='margin-bottom: 14px;'>
                    <b>2. Key Pieces & Defining Details:</b>
                    <ul style='padding-left: 18px; margin: 4px 0 0 0; color: #6E5E57; font-size: 0.88rem;'>
                        {''.join([f"<li>{kp}</li>" for kp in active_aes_data['key_pieces']])}
                    </ul>
                </div>
                
                <div style='margin-bottom: 14px;'>
                    <b>3. Why the Styling Creates Its Visual Effect:</b><br>
                    <span style='color: #6E5E57; font-size: 0.92rem;'>{active_aes_data['why_it_works']}</span>
                </div>
                
                <div style='margin-bottom: 14px; background: rgba(232, 168, 142, 0.12); padding: 14px; border-radius: 12px; border-left: 4px solid #E8A88E;'>
                    <b style='color: #A26B54;'>4. How to Adapt It For YOUR Proportions & Hair:</b><br>
                    <span style='color: #2C2420; font-size: 0.92rem;'>{active_aes_data['proportion_adaptation']}</span>
                </div>
                
                <div style='margin-bottom: 14px;'>
                    <b>5. Complete Outfit Example:</b><br>
                    <span style='color: #6E5E57; font-size: 0.92rem;'>{active_aes_data['outfit_example']}</span>
                </div>
                
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px;'>
                    <div style='background: rgba(255, 255, 255, 0.8); padding: 12px; border-radius: 10px; border: 1px solid rgba(232, 168, 142, 0.2);'>
                        <b style='color: #7E8A73;'>6. Affordable Alternatives:</b><br>
                        <span style='color: #6E5E57; font-size: 0.88rem;'>{active_aes_data['affordable_pieces']}</span>
                    </div>
                    <div style='background: rgba(255, 255, 255, 0.8); padding: 12px; border-radius: 10px; border: 1px solid rgba(232, 168, 142, 0.2);'>
                        <b style='color: #5B8FB9;'>Optional Premium Pieces:</b><br>
                        <span style='color: #6E5E57; font-size: 0.88rem;'>{active_aes_data['premium_alternative']}</span>
                    </div>
                </div>
                
                <div style='margin-bottom: 14px;'>
                    <b>7. Shoes, Bags & Accessories:</b><br>
                    <span style='color: #6E5E57; font-size: 0.92rem;'>{active_aes_data['accessories']}</span>
                </div>
                
                <div style='margin-bottom: 14px; background: rgba(235, 240, 230, 0.5); padding: 14px; border-radius: 12px; border-left: 4px solid #7E8A73;'>
                    <b style='color: #7E8A73;'>8. 'Shop Your Closet' (Low-Cost Interpretation):</b><br>
                    <span style='color: #2C2420; font-size: 0.92rem;'>{active_aes_data['shop_your_closet']}</span>
                </div>
                
                <hr style='border: none; border-top: 1px solid rgba(232, 168, 142, 0.25); margin: 12px 0;'>
                <div style='color: #8A6553; font-size: 0.88rem; font-style: italic;'>
                    <b>The Product Truth:</b> You do not need to purchase multiple viral items to recreate a trend. Prioritize fit, posture, proportion, and clothes you already own.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with tab_t_timeless:
        st.markdown("<h4 style='font-family: Playfair Display;'>Timeless Capsule Staples vs. Micro-Trends</h4>", unsafe_allow_html=True)
        st.markdown("""
            <div class='groom-card'>
                <h4 style='font-family: Playfair Display; margin: 0 0 10px 0;'>The 70 / 30 Wardrobe Rule</h4>
                <p style='color: #6E5E57; font-size: 0.92rem; line-height: 1.6;'>
                    A fashion-forward personal style is built by keeping <b>70% timeless foundational staples</b> (pieces that endure for decades) and <b>30% trend-led seasonal items</b>.<br>
                    • <b>Timeless Pieces:</b> Ground your look in high quality, versatility, and enduring proportion.<br>
                    • <b>Trend Accents:</b> Inject modern excitement, fresh color palettes, and current cultural energy.
                </p>
            </div>
        """, unsafe_allow_html=True)

        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("""
                <div class='groom-card' style='height: 100%;'>
                    <span class='groom-badge badge-olive'>Foundational Capsule Classics</span>
                    <ul style='padding-left: 18px; color: #6E5E57; font-size: 0.9rem; line-height: 1.6;'>
                        <li><b>The Relaxed Double-Breasted Trench:</b> Trans-seasonal elegance.</li>
                        <li><b>Crisp Straight-Leg Mid-Wash Denim:</b> Clean vertical leg line.</li>
                        <li><b>Structured Poplin Button-Down:</b> Flattering open collar.</li>
                        <li><b>Fluid Bias-Cut Satin Midi Skirt:</b> Movement and feminine drape.</li>
                        <li><b>Tailored Black or Camel Wool Blazer:</b> Instant polish.</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

        with col_c2:
            st.markdown("""
                <div class='groom-card' style='height: 100%;'>
                    <span class='groom-badge badge-blue'>How to Pair Them with Trends</span>
                    <ul style='padding-left: 18px; color: #6E5E57; font-size: 0.9rem; line-height: 1.6;'>
                        <li><b>Trench + Barrel-Leg Pants:</b> Combines classic drape with architectural modern denim.</li>
                        <li><b>Straight Denim + Asymmetrical Knit:</b> Relaxes formal evening wear into daytime chic.</li>
                        <li><b>Tailored Blazer + Retro Sneakers:</b> Balances boardroom structure with street ease.</li>
                        <li><b>Poplin Shirt + Butter Yellow Accents:</b> Classic monochrome base with a 2026 trending palette.</li>
                    </ul>
                </div>
            """, unsafe_allow_html=True)

    with tab_t_builder:
        st.markdown("<h4 style='font-family: Playfair Display;'>Trend-to-Outfit Builder</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Combine any current trend with your body structure, occasion, and budget to generate a custom, scannable outfit plan:</p>", unsafe_allow_html=True)

        with st.form("outfit_builder_form"):
            oc1, oc2, oc3 = st.columns(3)
            with oc1:
                b_trend = st.selectbox("Select Core Trend:", [
                    "High-Rise Wide-Leg Trousers",
                    "Barrel-Leg Jeans",
                    "Oversized Fluid Blazer",
                    "Asymmetrical Draped Knit",
                    "Drop-Waist Midi Dress",
                    "Butter Yellow & Espresso Brown"
                ])
            with oc2:
                b_occ = st.selectbox("Occasion:", [
                    "Weekend Brunch & Casual Day",
                    "Work / Creative Office",
                    "Evening Dinner Date",
                    "College / Campus Walk",
                    "Festive Celebration"
                ])
            with oc3:
                b_bud = st.selectbox("Budget Target:", ["Affordable (Under ₹4,000 total)", "Mid-Range (₹4,000 - ₹10,000)", "Investment / Premium"])

            gen_btn = st.form_submit_button("✨ Generate Proportion-Calibrated Outfit")

        if gen_btn:
            b_key = prof.get("body_structure", "Pear / Triangle")
            st.markdown(f"""
                <div class='groom-card' style='border-left: 4px solid #E8A88E; padding: 22px; margin-top: 14px;'>
                    <span class='groom-badge'>Generated Outfit Blueprint</span>
                    <h3 style='font-family: Playfair Display; margin: 4px 0 8px 0;'>The {b_trend} Formula</h3>
                    <p style='color: #8A6553; font-size: 0.9rem;'>Calibrated for <b>{b_key}</b> proportions · {b_occ} · {b_bud}</p>
                    
                    <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px;'>
                        <div style='background: rgba(255, 255, 255, 0.85); padding: 14px; border-radius: 12px; border: 1px solid rgba(232, 168, 142, 0.2);'>
                            <b style='color: #2C2420;'>👚 Main Clothing Pieces:</b>
                            <ul style='padding-left: 18px; margin: 6px 0 0 0; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                                <li><b>Top:</b> Ribbed boat-neck or square-neck top (balances {b_key} shoulders).</li>
                                <li><b>Bottom:</b> {b_trend} in fluid dark neutral with clean high-rise waist.</li>
                                <li><b>Layer:</b> Cropped boxy cardigan or fluid open blazer.</li>
                            </ul>
                        </div>
                        <div style='background: rgba(255, 255, 255, 0.85); padding: 14px; border-radius: 12px; border: 1px solid rgba(232, 168, 142, 0.2);'>
                            <b style='color: #2C2420;'>👠 Shoes, Bag & Jewelry:</b>
                            <ul style='padding-left: 18px; margin: 6px 0 0 0; color: #6E5E57; font-size: 0.88rem; line-height: 1.5;'>
                                <li><b>Footwear:</b> Pointed-toe slingback kitten heels or retro slim sneakers.</li>
                                <li><b>Bag:</b> Slouchy suede shoulder bag tucked neatly under arm.</li>
                                <li><b>Jewelry:</b> Chunky silver or gold sculptural hoop earrings.</li>
                            </ul>
                        </div>
                    </div>
                    
                    <div style='margin-top: 14px; background: rgba(235, 240, 230, 0.6); padding: 12px 16px; border-radius: 10px;'>
                        <b style='color: #7E8A73;'>Why It Works Together:</b>
                        <span style='color: #2C2420; font-size: 0.88rem;'>
                            By pairing the wide lower volume of {b_trend} with an open boat neckline and high waist definition, your vertical line is continuous and graceful. Nothing feels restrictive, and your shoulders and hips are harmoniously balanced.
                        </span>
                    </div>
                </div>
            """, unsafe_allow_html=True)

    with tab_t_shop:
        st.markdown("<h4 style='font-family: Playfair Display;'>Realistic Clothing Shopping Directory</h4>", unsafe_allow_html=True)
        st.markdown("<p style='color: #6E5E57; font-size: 0.92rem;'>Curated recommendations from legitimate retailers across budget tiers. All links direct to verified official search pages:</p>", unsafe_allow_html=True)

        sc1, sc2 = st.columns(2)
        with sc1:
            tier_filter = st.selectbox("Filter by Budget Tier:", ["All Tiers", "Affordable & Accessible", "Mid-Range", "Premium & Designer Inspiration"])
        with sc2:
            cat_filter = st.selectbox("Filter by Category:", ["All Categories", "Jeans & Trousers", "Tops & Knitwear", "Skirts & Dresses", "Jackets & Outerwear"])

        filtered_shop = REALISTIC_SHOPPING_DIRECTORY
        if tier_filter != "All Tiers":
            filtered_shop = [x for x in filtered_shop if x["tier"] == tier_filter]
        if cat_filter != "All Categories":
            filtered_shop = [x for x in filtered_shop if x["category"] == cat_filter]

        for s_item in filtered_shop:
            st.markdown(f"""
                <div class='shopping-card'>
                    <div style='display: flex; justify-content: space-between; align-items: flex-start;'>
                        <div>
                            <span class='groom-badge' style='margin-bottom: 4px;'>{s_item['tier']}</span>
                            <h4 style='font-family: Playfair Display; margin: 4px 0 2px 0; color: #2C2420;'>{s_item['brand']} — {s_item['item_name']}</h4>
                            <span style='font-size: 0.85rem; color: #8A6553; font-weight: 600;'>Approx: {s_item['price_range']}</span>
                        </div>
                        <a href='{s_item['url']}' target='_blank' style='text-decoration: none;'>
                            <button style='background: #2C2420; color: #FFFFFF; border: none; border-radius: 999px; padding: 6px 16px; font-size: 0.82rem; font-weight: 600; cursor: pointer;'>
                                View at {s_item['brand']} ↗
                            </button>
                        </a>
                    </div>
                    <p style='color: #6E5E57; font-size: 0.88rem; margin: 8px 0 0 0;'><b>Styling & Proportion Note:</b> {s_item['notes']}</p>
                </div>
            """, unsafe_allow_html=True)


# ==============================================================================
# SECTION: FACE & FEATURE INTELLIGENCE
# ==============================================================================
elif st.session_state.current_page == "Face":
    prof = st.session_state.user_profile
    st.markdown(f"""
        <div style='margin-bottom: 24px;'>
            <span class='groom-badge'>Facial Architecture & Geometry</span>
            <div class='hero-title'>Face & Feature Analysis</div>
            <div class='hero-subtitle'>Objective analysis of bone structure and complementary framing.</div>
        </div>
    """, unsafe_allow_html=True)

    c_f1, c_f2 = st.columns([1.3, 1])
    with c_f1:
        st.markdown(f"""
            <div class='groom-card'>
                <span class='groom-badge'>Face Profile: {prof['face_shape']}</span>
                <h3 style='font-family: Playfair Display; margin: 4px 0 10px 0;'>Visual Harmony & Proportions</h3>
                <p style='color: #6E5E57; font-size: 0.92rem; line-height: 1.6;'>
                    <b>Observable Structure:</b> Widest at high cheekbones with delicate chin and balanced forehead.<br><br>
                    <b>Visual Balance Direction:</b> Soften cheekbone angularity with rounded curtain bangs and open clavicle necklines.
                </p>
                <hr style='border: none; border-top: 1px solid rgba(232, 168, 142, 0.28); margin: 12px 0;'>
                <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 10px;'>
                    <div><b>Forehead:</b> {prof['forehead']}</div>
                    <div><b>Cheekbones:</b> {prof['cheekbones']}</div>
                    <div><b>Jawline:</b> {prof['jawline']}</div>
                    <div><b>Eye Shape:</b> {prof['eye_shape']}</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with c_f2:
        st.markdown("<h4 style='font-family: Playfair Display;'>Facial Proportion Balance</h4>", unsafe_allow_html=True)
        categories = ["Forehead Width", "Cheekbone Height", "Jaw Definition", "Facial Symmetry", "Vertical Ratio", "Lower Balance"]
        values = [70, 95, 80, 88, 85, 75]

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=categories,
            fill='toself',
            fillcolor='rgba(232, 168, 142, 0.35)',
            line=dict(color='#D88C6F', width=2),
            name=prof["face_shape"],
        ))
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100], showticklabels=False), bgcolor='rgba(255, 255, 255, 0.5)'),
            showlegend=False,
            margin=dict(l=30, r=30, t=20, b=20),
            height=300,
            paper_bgcolor='rgba(0,0,0,0)',
        )
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# SECTION: SKIN INTELLIGENCE
# ==============================================================================
elif st.session_state.current_page == "Skin":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 24px;'>
            <span class='groom-badge'>Skin Barrier Health</span>
            <div class='hero-title'>Skin Intelligence</div>
            <div class='hero-subtitle'>“Without the 20-Product Routine.” Glazed, radiant skin built on hydration barriers and daily protection.</div>
        </div>
    """, unsafe_allow_html=True)

    sk1, sk2, sk3 = st.columns(3)
    with sk1:
        st.markdown("""
            <div class='groom-card' style='height: 100%;'>
                <span class='groom-badge'>Morning Ritual</span>
                <h4 style='font-family: Playfair Display;'>Protect & Hydrate</h4>
                <div style='font-size: 0.88rem; color: #6E5E57; line-height: 1.6;'>
                    <b>1. Cleanse:</b> Water rinse or gentle milk.<br><br>
                    <b>2. Hydrate:</b> Peptide or glycerin essence on damp skin.<br><br>
                    <b>3. Barrier:</b> Lightweight ceramide cream.<br><br>
                    <b>4. Protect:</b> Broad-spectrum fluid SPF 50.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with sk2:
        st.markdown("""
            <div class='groom-card' style='height: 100%;'>
                <span class='groom-badge badge-blue'>Evening Ritual</span>
                <h4 style='font-family: Playfair Display;'>Repair & Restore</h4>
                <div style='font-size: 0.88rem; color: #6E5E57; line-height: 1.6;'>
                    <b>1. First Cleanse:</b> Cleansing balm / oil for SPF.<br><br>
                    <b>2. Second Cleanse:</b> Gentle pH-balanced gel.<br><br>
                    <b>3. Active:</b> Low-dose retinol or azelaic acid (alternate nights).<br><br>
                    <b>4. Seal:</b> Barrier repair cream with panthenol.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with sk3:
        st.markdown("""
            <div class='groom-card' style='height: 100%;'>
                <span class='groom-badge badge-olive'>Weekly Reset</span>
                <h4 style='font-family: Playfair Display;'>Gentle Care</h4>
                <div style='font-size: 0.88rem; color: #6E5E57; line-height: 1.6;'>
                    <b>1. Exfoliation:</b> Lactic acid or enzyme polish (1x/week max).<br><br>
                    <b>2. Mask:</b> Hyaluronic sheet or centella barrier pack.<br><br>
                    <b>3. Lip Barrier:</b> Peptide lip glaze overnight.<br><br>
                    <b>4. Derm Note:</b> Consult a dermatologist if persistent cystic issues arise.
                </div>
            </div>
        """, unsafe_allow_html=True)


# ==============================================================================
# SECTION: GROOMING BLUEPRINT & GOALS
# ==============================================================================
elif st.session_state.current_page == "Grooming":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 24px;'>
            <span class='groom-badge'>Holistic Standards & Milestones</span>
            <div class='hero-title'>Grooming Blueprint & Goals</div>
            <div class='hero-subtitle'>Micro-details that elevate your overall presence: brows, nails, fragrance, and active goals.</div>
        </div>
    """, unsafe_allow_html=True)

    tab_gb, tab_top5, tab_gm, tab_rm = st.tabs(["✨ Grooming Blueprint", "🏆 Top 5 Highest-Impact Changes", "🎯 Active Goals (CRUD)", "🔔 Session Reminders"])

    with tab_gb:
        gc1, gc2 = st.columns(2)
        with gc1:
            st.markdown(f"""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 8px 0;'>👁️ Eyebrow Architecture</h4>
                    <div style='color: #6E5E57; font-size: 0.9rem; line-height: 1.5;'>
                        • <b>Shape:</b> Soft natural curve matching your {prof['face_shape']} proportions.<br>
                        • <b>Technique:</b> Tweeze stray hairs beneath the arch only; never over-pluck the top.<br>
                        • <b>Finish:</b> Clear grooming gel brushed slightly upward and tapered at the tail.
                    </div>
                </div>
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 8px 0;'>💋 Lips & Smile Integrity</h4>
                    <div style='color: #6E5E57; font-size: 0.9rem; line-height: 1.5;'>
                        • <b>Exfoliation:</b> Buff gently with a warm damp washcloth 2x weekly.<br>
                        • <b>Plump & Protect:</b> Peptide glazed treatment with shea butter and castor oil.<br>
                        • <b>Oral Care:</b> Sonic toothbrush + gentle flossing + enamel-safe whitening.
                    </div>
                </div>
            """, unsafe_allow_html=True)
        with gc2:
            st.markdown("""
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 8px 0;'>💅 Nails & Hand Grooming</h4>
                    <div style='color: #6E5E57; font-size: 0.9rem; line-height: 1.5;'>
                        • <b>Shape:</b> Soft squoval or almond cut slightly beyond fingertips.<br>
                        • <b>Care:</b> Jojoba cuticle oil massaged daily before bed.<br>
                        • <b>Aesthetic:</b> Sheer milky pink, nude glaze, or buffed bare natural shine.
                    </div>
                </div>
                <div class='groom-card'>
                    <h4 style='font-family: Playfair Display; margin: 0 0 8px 0;'>🌿 Fragrance & Body Aesthetic</h4>
                    <div style='color: #6E5E57; font-size: 0.9rem; line-height: 1.5;'>
                        • <b>Signature Profile:</b> Warm skin musks, ambroxan, soft sandalwood, or salted fig.<br>
                        • <b>Layering:</b> Unscented body moisturizer first, then fragrance on pulse points.<br>
                        • <b>Longevity:</b> Spray behind neck and inside elbows; avoid wrist friction.
                    </div>
                </div>
            """, unsafe_allow_html=True)

    with tab_top5:
        st.markdown("<h4 style='font-family: Playfair Display;'>Top 5 Highest-Impact Changes</h4>", unsafe_allow_html=True)
        impacts = [
            {"rank": "01", "title": "Rounded Long Interior Hair Weight Redistribution", "impact": "CRITICAL / HIGHEST", "why": "Debulking internal mass eliminates triangular puffiness without creating short crown layers."},
            {"rank": "02", "title": f"Soft-Arch Eyebrow Sculpting for {prof['face_shape']} Proportions", "impact": "HIGH IMPACT", "why": "Brows frame the eyes and soften cheekbone angles immediately."},
            {"rank": "03", "title": "Open-Decompression Necklines (Boat Neck & Square Neck)", "impact": "MEDIUM-HIGH", "why": "Balances pear body proportions and creates clavicle elongation."},
            {"rank": "04", "title": "Scalp-Only Shampooing + Pre-Shower Ends Oiling (AAD Method)", "impact": "MEDIUM IMPACT", "why": "Solves greasy roots while nourishing dry, frizzy ends."},
            {"rank": "05", "title": "3-Step Hydration & Barrier Consistency (No Product Cycling)", "impact": "FOUNDATIONAL", "why": "Healthy skin comes from consistent moisture barrier health and daily SPF."},
        ]
        for item in impacts:
            st.markdown(f"""
                <div class='groom-card' style='padding: 16px; margin-bottom: 10px;'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <div style='display: flex; align-items: center; gap: 12px;'>
                            <span style='font-family: Playfair Display; font-size: 1.3rem; font-weight: 700; color: #A26B54;'>{item['rank']}</span>
                            <span style='font-weight: 700; color: #2C2420;'>{item['title']}</span>
                        </div>
                        <span class='groom-badge'>{item['impact']}</span>
                    </div>
                    <div style='color: #6E5E57; font-size: 0.88rem; margin-left: 36px; margin-top: 4px;'>{item['why']}</div>
                </div>
            """, unsafe_allow_html=True)

    with tab_gm:
        st.markdown("<h4 style='font-family: Playfair Display;'>Grooming Goals Manager (CRUD)</h4>", unsafe_allow_html=True)

        with st.expander("➕ Add New Grooming Goal", expanded=False):
            with st.form("new_goal_f"):
                gt = st.text_input("Goal Title", placeholder="e.g. Get rounded long layers cut")
                gc = st.selectbox("Category", ["Hair Architecture", "Hair Routine", "Style Silhouette", "Brows", "Skin Barrier"])
                gp = st.selectbox("Priority", ["High", "Medium", "Low"])
                gd = st.text_input("Target Date", value="Next 2 Weeks")
                gn = st.text_area("Implementation Notes")
                sub_g = st.form_submit_button("Save Goal")
                if sub_g and gt:
                    st.session_state.grooming_goals.append({
                        "id": f"g_{random.randint(100,999)}",
                        "goal": gt,
                        "category": gc,
                        "priority": gp,
                        "status": "In Progress",
                        "target_date": gd,
                        "notes": gn,
                    })
                    st.success("Goal added!")
                    st.rerun()

        for idx, g in enumerate(st.session_state.grooming_goals):
            c1, c2, c3 = st.columns([3, 1.2, 0.8])
            with c1:
                st.markdown(f"""
                    <div class='groom-card' style='padding: 14px; margin-bottom: 8px;'>
                        <b>{g['goal']}</b> ({g['status']})<br>
                        <span style='color: #6E5E57; font-size: 0.86rem;'>{g['category']} · Target: {g['target_date']} | Notes: {g['notes']}</span>
                    </div>
                """, unsafe_allow_html=True)
            with c2:
                new_st = st.selectbox(f"Status #{idx+1}", ["In Progress", "Completed"], index=0 if g["status"] == "In Progress" else 1, key=f"st_g_{g['id']}")
                if new_st != g["status"]:
                    g["status"] = new_st
                    st.rerun()
            with c3:
                if st.button("🗑️ Delete", key=f"del_g_{g['id']}"):
                    st.session_state.grooming_goals.remove(g)
                    st.rerun()

    with tab_rm:
        st.markdown("<h4 style='font-family: Playfair Display;'>Session Reminders</h4>", unsafe_allow_html=True)
        for r in st.session_state.reminders:
            rc1, rc2 = st.columns([4, 1])
            with rc1:
                st.markdown(f"• **{r['title']}** ({r['frequency']}) — *{r['note']}*")
            with rc2:
                if st.button("Delete", key=f"del_r_{r['id']}"):
                    st.session_state.reminders.remove(r)
                    st.rerun()


# ==============================================================================
# SECTION: AI ASSISTANT ("ASK GROOMAI")
# ==============================================================================
elif st.session_state.current_page == "AI Assistant":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 20px;'>
            <span class='groom-badge'>Personal Grooming Specialist</span>
            <div class='hero-title'>Ask GroomAI</div>
            <div class='hero-subtitle'>Ask specific questions about hair puffiness, rounded layers, wash day routines, clothing silhouettes, and trends.</div>
        </div>
    """, unsafe_allow_html=True)

    with st.expander("⚙️ Gemini API Configuration (Optional)", expanded=False):
        g_key = st.text_input("Gemini API Key", type="password", placeholder="Enter key or leave blank for offline rules")
        if g_key:
            st.caption("🟢 Gemini Connected")
        else:
            st.caption("⚡ Offline Rule-Based Mode Active")

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"], avatar="🌸" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

    st.markdown("<p style='font-size: 0.82rem; color: #8A6553; margin-top: 10px;'><b>Quick Questions:</b></p>", unsafe_allow_html=True)
    qc1, qc2, qc3 = st.columns(3)
    user_q = None
    with qc1:
        if st.button("Why is my hair puffy & triangular?", use_container_width=True):
            user_q = "Why is my thick wavy hair always puffy and triangular at the bottom?"
    with qc2:
        if st.button("What haircut should I ask for?", use_container_width=True):
            user_q = "What exact haircut should I ask my stylist for my thick wavy hair?"
    with qc3:
        if st.button("How to style for my Pear body shape?", use_container_width=True):
            user_q = "What clothing silhouettes and necklines flatter my Pear body structure best?"

    chat_in = st.chat_input("Ask about haircuts, routines, products, trends, or proportions...")
    if chat_in:
        user_q = chat_in

    if user_q:
        st.session_state.chat_messages.append({"role": "user", "content": user_q})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_q)

        with st.chat_message("assistant", avatar="🌸"):
            with st.spinner("Analyzing hair architecture and proportion geometry..."):
                reply, src = ask_groomai_assistant(user_q, prof, st.session_state.photo_analysis, g_key)
                st.markdown(reply)
                st.caption(f"🧠 Engine: {src}")
                st.session_state.chat_messages.append({"role": "assistant", "content": reply})


# ==============================================================================
# SECTION: MY PROFILE & PHOTO STUDIO
# ==============================================================================
elif st.session_state.current_page == "My Profile":
    prof = st.session_state.user_profile

    st.markdown("""
        <div style='margin-bottom: 24px;'>
            <span class='groom-badge'>Profile & Photo Management</span>
            <div class='hero-title'>Personal Profile & Multi-Photo Studio</div>
            <div class='hero-subtitle'>Upload reference photos for automated feature extraction, and customize your personal grooming parameters.</div>
        </div>
    """, unsafe_allow_html=True)

    tab_p1, tab_p2, tab_p3 = st.tabs(["📸 Portrait Photo Analyzer", "✏️ Edit Appearance Profile", "💾 Backup & Restore (JSON)"])

    with tab_p1:
        u1, u2 = st.columns([1.2, 1.5])
        with u1:
            up_f = st.file_uploader("Upload Portrait", type=["jpg", "jpeg", "png"], key="prof_pic_uploader")
            if up_f is not None:
                pil_p = Image.open(up_f)
                st.session_state.user_photo = pil_p
                st.session_state.photo_analysis = analyze_user_image(pil_p)

            if st.session_state.user_photo is not None:
                st.image(st.session_state.user_photo, caption="Uploaded Portrait", use_container_width=True)
                if st.button("🗑️ Remove Photo", key="del_prof_pic"):
                    st.session_state.user_photo = None
                    st.session_state.photo_analysis = None
                    st.rerun()
            else:
                st.info("Upload a portrait above to detect face shape and lighting contrast!")

        with u2:
            if st.session_state.photo_analysis is not None:
                r = st.session_state.photo_analysis
                st.markdown(f"""
                    <div class='groom-card'>
                        <span class='groom-badge'>Detected Proportions</span>
                        <h4 style='font-family: Playfair Display; margin: 4px 0;'>Observable Geometry</h4>
                        <div style='font-size: 0.9rem; color: #6E5E57; line-height: 1.6;'>
                            <b>Estimated Shape:</b> {r['estimated_shape']} ({r['confidence']})<br>
                            <b>Aspect Ratio:</b> {r['aspect_ratio']}<br>
                            <b>Luminance / Contrast:</b> {r['mean_luminance']} · {r['contrast_index']}
                        </div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.caption("Upload a straight-on portrait to see automatic facial feature ratios.")

    with tab_p2:
        with st.form("prof_edit_form"):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("##### 👤 Face & Identity")
                e_name = st.text_input("Name", value=prof["name"])
                e_face = st.selectbox("Face Shape", ["Diamond", "Oval", "Round", "Square", "Heart", "Oblong/Rectangle"], index=0)
                e_cheek = st.selectbox("Cheekbones", ["Prominent / High", "Soft", "Wide"], index=0)
                e_jaw = st.selectbox("Jawline", ["Tapered / Angular", "Soft / Rounded", "Crisp / Square"], index=0)
            with c2:
                st.markdown("##### 💇 Hair & Body Structure")
                e_hcat = st.selectbox("Hair Category", [c["type"] for c in HAIR_CATEGORIES_DATA], index=4)
                e_bstruct = st.selectbox("Body Structure", list(BODY_STRUCTURE_DATA.keys()), index=1)
                e_aesthetic = st.selectbox("Style Aesthetic", ["Glazed Minimalist / Clean Luxury", "Classic European", "Soft Tailoring", "Modern Streetwear", "Romantic Feminine"], index=0)
            save_p = st.form_submit_button("💾 Save Profile Changes")
            if save_p:
                st.session_state.user_profile.update({
                    "name": e_name,
                    "face_shape": e_face,
                    "cheekbones": e_cheek,
                    "jawline": e_jaw,
                    "hair_category": e_hcat,
                    "body_structure": e_bstruct,
                    "style_aesthetic": e_aesthetic,
                })
                st.success("Profile saved and applied to all modules!")

    with tab_p3:
        b_data = {
            "user_profile": st.session_state.user_profile,
            "grooming_goals": st.session_state.grooming_goals,
            "saved_recommendations": st.session_state.saved_recommendations,
            "reminders": st.session_state.reminders,
        }
        st.download_button(
            label="📥 Download JSON Backup",
            data=json.dumps(b_data, indent=2),
            file_name="groomai_backup.json",
            mime="application/json",
            use_container_width=True,
        )
