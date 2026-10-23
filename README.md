# GroomAI — Personal Grooming & Style Intelligence Platform

> **“Understand your features. Understand your proportions. Build a grooming style that actually suits YOU.”**

---

## 🌸 Product Identity & Overview

**GroomAI** is an AI-powered personal grooming, hair architecture, and appearance intelligence platform built with a modern beauty-tech aesthetic:
- **Palette**: Soft peach, warm beige, cream, light olive, and sea blue.
- **Philosophy**:
  - Hair appearance is often a **shape and weight distribution problem**, not a product problem.
  - Clothing elegance is a **silhouette and proportion problem**, not a trend problem.
  - Facial harmony is an **observable balance problem**, never an arbitrary attractiveness score.

---

## 🧭 Application Structure (Streamlit Cloud Deployment Safe)

The entire application strictly follows the single-file deployment requirement:

```text
GroomAI/
├── app.py           # Complete deployment-safe Streamlit web application
├── requirements.txt # Minimal Python dependencies
└── README.md        # Comprehensive documentation
```

- **Main file path**: `app.py`
- **Zero external databases**: Powered completely by responsive in-session `st.session_state` with full CRUD and JSON backup/restore.
- **Persistent Horizontal Navigation**: Home | My Profile | Face | Hair | Skin | Style | Grooming | Trends | AI Assistant. Never locks or traps the user.

---

## 🌟 Key Features

1. **Persistent Horizontal Navigation & Global Search**:
   - Seamless session-state routing with real-time global search across recommendations, haircuts, routines, and goals.
2. **Photo Studio & Computer Vision Feature Extraction**:
   - Working uploader with Upload, Replace, and Remove actions.
   - Non-invasive feature extraction: aspect ratios, luminance, texture variance, and estimated geometric proportions with confidence metrics.
3. **Hair Shape Intelligence (Major Feature)**:
   - **Interactive Symptom Diagnostic**: Identifies whether hair issues stem from **Haircut, Haircare, Styling, Product, Environment, or Combination**.
   - **Haircut Architecture**: Explains volume behavior, weight distribution, and layer placement.
   - **Curated Haircut Library**: Rounded layers, butterfly-inspired layers, wolf-inspired layers, long layers, face framing, U-cuts, and blunt cuts with why they work, volume effect, maintenance, and drawbacks.
   - **Hairstylist Mode**: Generates a copyable, salon-tested instruction for your stylist.
4. **Facial Feature & Proportion Balance**:
   - Analysis of face shapes, cheekbones, jawlines, and forehead balance.
   - Interactive Plotly Radar Chart of facial feature balance.
5. **Skin Intelligence**:
   - Streamlined AM, PM, and Weekly routines focused on barrier health over 20-product overload.
6. **Style & Clothing Intelligence**:
   - Proportion-aware recommendations for necklines, silhouettes, clothing proportions, colors, patterns, and accessories.
7. **Trend → You Engine**:
   - Adapts TikTok, Instagram, and Pinterest trends to individual user features and proportions.
8. **Grooming Blueprint & Top 5 Highest-Impact Changes**:
   - Prioritizes the top 5 changes that make 80% of the visual difference.
9. **Grooming Goals & Reminders (CRUD)**:
   - Create, View, Update status, and Delete personal grooming goals.
   - Session-based reminders for haircuts, skincare, and haircare.
10. **Dual-Mode AI Grooming Specialist**:
    - Powered by Google Gemini (`gemini-2.5-flash`) when connected, with 100% offline rule-based NLP fallback when offline.

---

## 💻 Local Installation & Running

```bash
cd D:\GroomAI
pip install -r requirements.txt
streamlit run app.py
```

---

## ☁️ Streamlit Cloud Deployment

1. Repository: `Your-Username/GroomAI`
2. Branch: `main`
3. Main file path: `app.py`
4. *(Optional)* Add `GEMINI_API_KEY` to **App settings → Secrets**.
