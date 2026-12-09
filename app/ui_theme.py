"""
Modern AccessAI-inspired theme, CSS, and static HTML components for SignBridge.

Colour palette matching the reference design:
  - Sidebar Navy     : #1B1F3B (active pill #5B3DF5)
  - Canvas           : #F6F7FB
  - Card Surface     : #FFFFFF with 1px #E6E9F2 border & subtle elevation
  - Primary Purple   : #5B3DF5 -> #7C3AED
  - Sign Tint        : #F4F0FF (border #E5DBFF)
  - Voice Tint       : #EFF6FF (border #D6E6FF)
  - OCR / Arabic Mint: #ECFDF5 (border #C6F6D5)
"""

from __future__ import annotations

import gradio as gr


def create_theme() -> gr.themes.Soft:
    """Build the Gradio 6 theme matching the AccessAI light/purple palette."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "Segoe UI", "sans-serif"],
        radius_size=gr.themes.sizes.radius_lg,
    ).set(
        body_background_fill="#F6F7FB",
        body_background_fill_dark="#F6F7FB",
        body_text_color="#1E293B",
        body_text_color_dark="#1E293B",
        body_text_color_subdued="#475569",
        body_text_color_subdued_dark="#475569",
        background_fill_primary="#FFFFFF",
        background_fill_primary_dark="#FFFFFF",
        background_fill_secondary="#F8FAFC",
        background_fill_secondary_dark="#F8FAFC",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#FFFFFF",
        block_border_color="#E6E9F2",
        block_border_color_dark="#E6E9F2",
        block_label_text_color="#334155",
        block_label_text_color_dark="#334155",
        block_title_text_color="#0F172A",
        block_title_text_color_dark="#0F172A",
        block_info_text_color="#475569",
        block_info_text_color_dark="#475569",
        block_border_width="1px",
        block_radius="16px",
        block_shadow="0 4px 20px rgba(15, 23, 42, 0.04)",
        button_primary_background_fill="linear-gradient(135deg, #5B3DF5 0%, #7C3AED 100%)",
        button_primary_background_fill_hover="linear-gradient(135deg, #4F32E0 0%, #6D28D9 100%)",
        button_primary_text_color="#FFFFFF",
        button_secondary_background_fill="#F1F3F9",
        button_secondary_background_fill_dark="#F1F3F9",
        button_secondary_background_fill_hover="#E5E9F5",
        button_secondary_text_color="#1E293B",
        button_secondary_text_color_dark="#1E293B",
        input_background_fill="#F9FAFC",
        input_background_fill_dark="#F9FAFC",
        input_border_color="#E2E8F0",
        input_border_color_dark="#E2E8F0",
    )


CUSTOM_CSS = """
/* Force light-palette text inside main workspace even when browser OS uses Dark Mode */
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding: 12px 16px !important;
    background: #F6F7FB !important;
    color: #1E293B !important;
}
.sb-main .prose,
.sb-main .prose p,
.sb-main .prose li,
.sb-main .prose span,
.sb-main .prose em,
.sb-main .prose h1,
.sb-main .prose h2,
.sb-main .prose h3,
.sb-main .prose h4,
.sb-main label,
.sb-main .wrap,
.sb-main input,
.sb-main textarea {
    color: #1E293B !important;
}
.sb-main .prose code {
    background: #EDE9FE !important;
    color: #4C1D95 !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
}

/* Main shell row */
.sb-shell {
    gap: 20px !important;
    align-items: stretch !important;
}

/* Dark Navy Sidebar */
.sb-sidebar {
    background: linear-gradient(180deg, #1B1F3B 0%, #151933 100%) !important;
    border-radius: 20px !important;
    padding: 20px 14px !important;
    color: #E2E8F0 !important;
    border: 1px solid #262C52 !important;
    box-shadow: 0 14px 34px rgba(15, 23, 42, 0.14) !important;
    min-height: 760px !important;
}
.sb-sidebar > .form,
.sb-sidebar .block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* Sidebar Brand */
.sb-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 4px 8px 18px 8px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    margin-bottom: 12px;
}
.sb-brand-icon {
    width: 38px;
    height: 38px;
    border-radius: 11px;
    background: linear-gradient(135deg, #6344F5 0%, #8B5CF6 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    box-shadow: 0 6px 14px rgba(99, 68, 245, 0.45);
}
.sb-brand-title {
    font-size: 18px;
    font-weight: 700;
    color: #FFFFFF;
    line-height: 1.15;
}
.sb-brand-sub {
    font-size: 11px;
    color: #94A3B8;
    letter-spacing: 0.3px;
}

/* Sidebar Nav Buttons */
.sb-nav-btn,
.sb-nav-active {
    width: 100% !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 12px !important;
    padding: 11px 14px !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    margin-bottom: 4px !important;
    transition: all 0.16s ease !important;
    border: 1px solid transparent !important;
}
.sb-nav-btn {
    background: transparent !important;
    color: #CBD5E1 !important;
    box-shadow: none !important;
}
.sb-nav-btn:hover {
    background: rgba(255, 255, 255, 0.07) !important;
    color: #FFFFFF !important;
}
.sb-nav-active {
    background: linear-gradient(135deg, #5B3DF5 0%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 18px rgba(91, 61, 245, 0.38) !important;
}

.sb-sidebar-footer {
    margin-top: 28px;
    padding: 12px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 11.5px;
    color: #94A3B8;
    line-height: 1.5;
}
.sb-dot-online {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    margin-right: 6px;
}

/* Main Content Area */
.sb-main {
    background: transparent !important;
    gap: 16px !important;
}

/* Top Page Header Card */
.sb-topbar {
    background: #FFFFFF;
    border: 1px solid #E6E9F2;
    border-radius: 16px;
    padding: 16px 22px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.03);
}
.sb-page-title {
    font-size: 22px;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
}
.sb-page-sub {
    font-size: 13.5px;
    color: #64748B;
    margin: 2px 0 0 0;
}
.sb-user-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #F4F0FF;
    color: #5B21B6;
    border: 1px solid #E5DBFF;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 12.5px;
    font-weight: 600;
}

/* Hero Banner (Home / Dashboard) */
.sb-hero {
    background: linear-gradient(135deg, #FFFFFF 0%, #F5F2FF 60%, #EDE9FE 100%);
    border: 1px solid #E5DBFF;
    border-radius: 20px;
    padding: 28px 30px;
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 24px;
    align-items: center;
    box-shadow: 0 10px 30px rgba(91, 61, 245, 0.06);
}
@media (max-width: 900px) {
    .sb-hero { grid-template-columns: 1fr; }
}
.sb-pill {
    display: inline-block;
    background: #EDE9FE;
    color: #5B21B6;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 12px;
}
.sb-hero-h1 {
    font-size: 32px;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.18;
    margin: 0 0 12px 0;
}
.sb-hero-h1 span {
    color: #6D28D9;
}
.sb-hero-desc {
    font-size: 14.5px;
    color: #334155 !important;
    line-height: 1.6;
    margin: 0;
}
.sb-hero-desc strong {
    font-weight: 700 !important;
}
.sb-kw-sign  { color: #5B3DF5 !important; }
.sb-kw-voice { color: #2563EB !important; }
.sb-kw-ocr   { color: #059669 !important; }
.sb-main .prose strong,
.sb-panel strong {
    color: #0F172A !important;
}
.sb-sidebar strong {
    color: #FFFFFF !important;
}
.sb-hero-preview {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.08);
}
.sb-preview-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #FEF2F2;
    color: #DC2626;
    font-size: 11px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    margin-bottom: 10px;
}
.sb-preview-en {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 14px;
    font-weight: 600;
    color: #0F172A;
    margin-bottom: 8px;
}
.sb-preview-ar {
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 15px;
    font-weight: 600;
    color: #065F46;
    direction: rtl;
    text-align: right;
    margin-bottom: 10px;
}
.sb-wave-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    background: #F4F0FF;
    border-radius: 999px;
    padding: 7px 12px;
    color: #5B3DF5;
    font-size: 12px;
    font-weight: 600;
}

/* Dashboard Input Feature Cards */
.sb-card-sign, .sb-card-voice, .sb-card-ocr {
    border-radius: 18px !important;
    padding: 18px !important;
    transition: transform 0.16s ease, box-shadow 0.16s ease !important;
}
.sb-card-sign {
    background: linear-gradient(180deg, #F6F2FF 0%, #FFFFFF 100%) !important;
    border: 1px solid #E5DBFF !important;
}
.sb-card-voice {
    background: linear-gradient(180deg, #EFF6FF 0%, #FFFFFF 100%) !important;
    border: 1px solid #D6E6FF !important;
}
.sb-card-ocr {
    background: linear-gradient(180deg, #ECFDF5 0%, #FFFFFF 100%) !important;
    border: 1px solid #C6F6D5 !important;
}
.sb-card-sign:hover, .sb-card-voice:hover, .sb-card-ocr:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 26px rgba(15, 23, 42, 0.07) !important;
}

.sb-feature-head {
    text-align: center;
    padding: 8px 6px 4px 6px;
}
.sb-icon-circle {
    width: 54px;
    height: 54px;
    border-radius: 16px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 26px;
    margin-bottom: 10px;
}
.sb-ic-purple { background: #EDE9FE; color: #5B3DF5; }
.sb-ic-blue   { background: #DBEAFE; color: #2563EB; }
.sb-ic-green  { background: #D1FAE5; color: #059669; }
.sb-feature-title {
    font-size: 16px;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 6px 0;
}
.sb-feature-desc {
    font-size: 13px;
    color: #64748B;
    line-height: 1.5;
    margin: 0;
}

/* How It Works & Footer Banner */
.sb-steps-box {
    background: #FFFFFF;
    border: 1px solid #E6E9F2;
    border-radius: 18px;
    padding: 20px 24px;
}
.sb-steps-title {
    text-align: center;
    font-size: 20px;
    font-weight: 800;
    color: #0F172A;
    margin: 0 0 16px 0;
}
.sb-steps-title span { color: #6D28D9; }
.sb-steps-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 14px;
}
@media (max-width: 800px) {
    .sb-steps-grid { grid-template-columns: repeat(2, 1fr); }
}
.sb-step-item {
    text-align: center;
    padding: 12px 10px;
    border-radius: 14px;
    background: #F8FAFC;
    border: 1px solid #EEF2F6;
}
.sb-step-icon {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: #EDE9FE;
    color: #5B3DF5;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    margin-bottom: 8px;
}
.sb-step-name {
    font-size: 13.5px;
    font-weight: 700;
    color: #0F172A;
}
.sb-step-sub {
    font-size: 12px;
    color: #64748B;
    margin-top: 3px;
}

.sb-footer-cta {
    background: linear-gradient(135deg, #5B3DF5 0%, #7C3AED 100%);
    border-radius: 18px;
    padding: 22px 26px;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}
.sb-footer-cta h3 {
    margin: 0 0 4px 0;
    font-size: 18px;
    font-weight: 700;
    color: #FFFFFF;
}
.sb-footer-cta p {
    margin: 0;
    font-size: 13px;
    color: rgba(255, 255, 255, 0.86);
}

/* Mode Pills (Use Camera / Upload Video) */
.sb-mode-bar {
    background: #FFFFFF;
    border: 1px solid #E6E9F2;
    border-radius: 14px;
    padding: 10px 14px;
    align-items: center !important;
}
.sb-pill-active {
    background: linear-gradient(135deg, #5B3DF5 0%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    border-radius: 999px !important;
    font-weight: 600 !important;
}
.sb-pill-idle {
    background: #F1F5F9 !important;
    color: #334155 !important;
    border-radius: 999px !important;
}

/* Result Cards (Recognized / Arabic Mint) */
.sb-panel {
    background: #FFFFFF !important;
    border: 1px solid #E6E9F2 !important;
    border-radius: 18px !important;
    padding: 16px !important;
}
.sb-arabic-box textarea {
    background: #ECFDF5 !important;
    border-color: #A7F3D0 !important;
    color: #065F46 !important;
    direction: rtl !important;
    text-align: right !important;
    font-size: 16px !important;
    font-weight: 600 !important;
}
.sb-english-box textarea {
    background: #F8FAFC !important;
    border-color: #CBD5E1 !important;
    color: #0F172A !important;
    font-size: 15px !important;
    font-weight: 500 !important;
}
"""


SIDEBAR_BRAND_HTML = """
<div class="sb-brand">
  <div class="sb-brand-icon">🤟</div>
  <div>
    <div class="sb-brand-title">AccessAI</div>
    <div class="sb-brand-sub">SignBridge Platform</div>
  </div>
</div>
"""

SIDEBAR_FOOTER_HTML = """
<div class="sb-sidebar-footer">
  <div><span class="sb-dot-online"></span><strong>All Agents Ready</strong></div>
  <div style="margin-top:4px;">SHuBERT · gpt-oss-120b · Local Piper · Whisper STT</div>
</div>
"""

DASHBOARD_HERO_HTML = """
<div class="sb-hero">
  <div>
    <div class="sb-pill">✨ AI Accessibility Platform</div>
    <h1 class="sb-hero-h1">Make Communication Accessible for <span>Everyone</span></h1>
    <p class="sb-hero-desc">
      An AI-powered platform that bridges communication gaps by converting
      <strong class="sb-kw-sign">Sign Language</strong>,
      <strong class="sb-kw-voice">Speech</strong>, and
      <strong class="sb-kw-ocr">Images</strong>
      into clean English text, accurate Arabic translation, and natural offline audio.
    </p>
  </div>
  <div class="sb-hero-preview">
    <div class="sb-preview-chip">● Live Accessibility Pipeline</div>
    <div class="sb-preview-en">Recognized: "Hello, how are you?"</div>
    <div class="sb-preview-ar">أهلاً، كيف حالك؟</div>
    <div class="sb-wave-bar">🔊 ▁▃▆▄▇▅▃▂▅▇▄▃▁ &nbsp; EN & AR Local Piper Audio Ready</div>
  </div>
</div>
"""

CARD_SIGN_HTML = """
<div class="sb-feature-head">
  <div class="sb-icon-circle sb-ic-purple">🤟</div>
  <div class="sb-feature-title">Sign Language to Text</div>
  <p class="sb-feature-desc">Upload sign videos or stream your camera live to recognize signs, fix grammar, translate to Arabic, and hear natural audio.</p>
</div>
"""

CARD_VOICE_HTML = """
<div class="sb-feature-head">
  <div class="sb-icon-circle sb-ic-blue">🎙️</div>
  <div class="sb-feature-title">Voice to Text</div>
  <p class="sb-feature-desc">Record your voice or upload an audio file for Whisper speech-to-text, Arabic translation, and local Piper audio playback.</p>
</div>
"""

CARD_OCR_HTML = """
<div class="sb-feature-head">
  <div class="sb-icon-circle sb-ic-green">🖼️</div>
  <div class="sb-feature-title">Image to Text (OCR)</div>
  <p class="sb-feature-desc">Upload an image containing Arabic or English text to extract it, reconstruct layout, translate, and listen as audio.</p>
</div>
"""

HOW_IT_WORKS_HTML = """
<div class="sb-steps-box">
  <h2 class="sb-steps-title">How <span>It Works</span></h2>
  <div class="sb-steps-grid">
    <div class="sb-step-item">
      <div class="sb-step-icon">📤</div>
      <div class="sb-step-name">1. Choose Input</div>
      <div class="sb-step-sub">Sign Video, Camera, Voice, or Image</div>
    </div>
    <div class="sb-step-item">
      <div class="sb-step-icon">🧠</div>
      <div class="sb-step-name">2. AI Processing</div>
      <div class="sb-step-sub">SHuBERT, Whisper, OCR & LangGraph</div>
    </div>
    <div class="sb-step-item">
      <div class="sb-step-icon">📝</div>
      <div class="sb-step-name">3. Get Results</div>
      <div class="sb-step-sub">Context-Fixed Text & Arabic Translation</div>
    </div>
    <div class="sb-step-item">
      <div class="sb-step-icon">🔊</div>
      <div class="sb-step-name">4. Listen & Download</div>
      <div class="sb-step-sub">Offline English & Arabic Piper Audio</div>
    </div>
  </div>
</div>
"""

FOOTER_CTA_HTML = """
<div class="sb-footer-cta">
  <div>
    <h3>A More Inclusive World</h3>
    <p>Empowering people with hearing, visual, or communication challenges through multi-agent AI.</p>
  </div>
  <div style="font-size:13px;font-weight:600;background:rgba(255,255,255,0.16);padding:8px 16px;border-radius:999px;">
    AccessAI × SignBridge
  </div>
</div>
"""


def page_header_html(title: str, subtitle: str, badge: str = "SignBridge Workspace") -> str:
    """Render a clean top header bar matching the reference workspace screens."""
    return f"""
    <div class="sb-topbar">
      <div>
        <h2 class="sb-page-title">{title}</h2>
        <p class="sb-page-sub">{subtitle}</p>
      </div>
      <div class="sb-user-pill">✨ {badge}</div>
    </div>
    """
