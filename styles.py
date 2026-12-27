"""StockVision-inspired Midnight Navy design system with pure-CSS animations.

Visual reference: crisp dark obsidian-navy canvas, hairline card borders, thin
gradient top accents, tinted icon containers, monospace metric badges, organized
sidebar sections, and restrained GPU-friendly animations respecting
prefers-reduced-motion.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Refined midnight navy + blue / cyan / teal / purple accent system
PALETTE = {
    "primary": "#3B82F6",       # Electric Blue
    "primary_light": "#60A5FA", # Sky Blue
    "secondary": "#06B6D4",     # Cyan
    "teal": "#14B8A6",          # Teal
    "ontime": "#10B981",        # Emerald
    "late": "#F43F5E",          # Coral Rose
    "warning": "#F59E0B",       # Amber
    "purple": "#8B5CF6",        # Violet / Purple
    "slate": "#94A3B8",         # Muted Slate
    "text": "#E2E8F0",          # Crisp Light Slate
    "heading": "#F8FAFC",       # Near-White
    "card": "#0C1425",          # Elevated Midnight Card
    "bg": "#060B16",            # Deep Obsidian Canvas
    "sidebar": "#070E1C",       # Midnight Sidebar
    "border": "rgba(148, 163, 184, 0.14)",
    "grid": "rgba(148, 163, 184, 0.08)",
}

# Gradient top borders for KPI cards (StockVision aesthetic)
GRADIENTS = {
    "blue": "linear-gradient(90deg, #3B82F6 0%, #06B6D4 100%)",
    "cyan": "linear-gradient(90deg, #06B6D4 0%, #14B8A6 100%)",
    "emerald": "linear-gradient(90deg, #10B981 0%, #14B8A6 100%)",
    "purple": "linear-gradient(90deg, #6366F1 0%, #8B5CF6 100%)",
    "amber": "linear-gradient(90deg, #F59E0B 0%, #F97316 100%)",
    "rose": "linear-gradient(90deg, #F43F5E 0%, #FB7185 100%)",
}


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(59, 130, 246, {alpha})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --ease-smooth: cubic-bezier(0.22, 1, 0.36, 1);
    --ease-snappy: cubic-bezier(0.2, 0.8, 0.2, 1);
    --dur-fast: 180ms;
    --dur-med: 420ms;
    --glow-blue: rgba(59, 130, 246, 0.28);
    --glow-cyan: rgba(6, 182, 212, 0.24);
    --surface-card: linear-gradient(180deg, rgba(14, 24, 44, 0.94) 0%, rgba(10, 17, 32, 0.97) 100%);
    --border-hairline: rgba(148, 163, 184, 0.14);
}

/* ==================== KEYFRAMES (GPU-friendly: transform & opacity) ==================== */
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translate3d(0, 12px, 0); }
    to { opacity: 1; transform: translate3d(0, 0, 0); }
}

@keyframes fadeSlideRight {
    from { opacity: 0; transform: translate3d(-10px, 0, 0); }
    to { opacity: 1; transform: translate3d(0, 0, 0); }
}

@keyframes dividerGrow {
    from { transform: scaleX(0); opacity: 0.2; }
    to { transform: scaleX(1); opacity: 1; }
}

@keyframes chartReveal {
    from { opacity: 0; transform: translate3d(0, 9px, 0) scale(0.994); }
    to { opacity: 1; transform: translate3d(0, 0, 0) scale(1); }
}

@keyframes barGrowY {
    from { opacity: 0.4; transform: scaleY(0.08); }
    to { opacity: 1; transform: scaleY(1); }
}

@keyframes donutEntrance {
    from { opacity: 0; transform: scale(0.9) rotate(-6deg); }
    to { opacity: 1; transform: scale(1) rotate(0deg); }
}

@keyframes lineFadeIn {
    from { opacity: 0; transform: translate3d(0, 5px, 0); }
    to { opacity: 1; transform: translate3d(0, 0, 0); }
}

@keyframes ambientGradient {
    0%, 100% { background-position: 0% 40%; }
    50% { background-position: 100% 60%; }
}

@keyframes chipPop {
    from { opacity: 0; transform: scale(0.88); }
    to { opacity: 1; transform: scale(1); }
}

@keyframes liveDotPulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.5; transform: scale(0.85); }
}

@keyframes toastSlideIn {
    from { opacity: 0; transform: translate3d(18px, 6px, 0) scale(0.97); }
    to { opacity: 1; transform: translate3d(0, 0, 0) scale(1); }
}

/* ==================== BASE & MIDNIGHT CANVAS ==================== */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 16% 8%, rgba(59, 130, 246, 0.10) 0%, transparent 38%),
        radial-gradient(circle at 86% 12%, rgba(6, 182, 212, 0.08) 0%, transparent 36%),
        radial-gradient(circle at 50% 96%, rgba(139, 92, 246, 0.06) 0%, transparent 42%),
        linear-gradient(160deg, #060B16 0%, #081020 50%, #060B15 100%);
    background-size: 140% 140%;
    animation: ambientGradient 26s ease-in-out infinite;
    color: #E2E8F0;
}

.block-container {
    padding-top: 2.8rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}

header[data-testid="stHeader"] {
    background: rgba(6, 11, 22, 0.72);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(148, 163, 184, 0.06);
}

/* ==================== STOCKVISION SIDEBAR ==================== */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070E1C 0%, #091224 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

[data-testid="stSidebar"] .block-container,
[data-testid="stSidebarUserContent"] {
    padding-top: 1.1rem;
    padding-bottom: 1.2rem;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(148, 163, 184, 0.10);
    margin: 0.78rem 0;
}

[data-testid="stSidebar"] svg {
    color: #7DD3FC;
    fill: #7DD3FC;
}

/* Brand Logo Block */
.sv-brand {
    display: flex;
    align-items: center;
    gap: 0.72rem;
    padding: 0.15rem 0 0.55rem 0;
    animation: fadeSlideRight 400ms var(--ease-smooth) both;
}

.sv-logo {
    width: 40px;
    height: 40px;
    min-width: 40px;
    border-radius: 11px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.24) 0%, rgba(6, 182, 212, 0.18) 100%);
    border: 1px solid rgba(96, 165, 250, 0.42);
    box-shadow: 0 0 18px rgba(59, 130, 246, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.14);
}

.sv-brand-title {
    font-size: 1.12rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.15;
    letter-spacing: -0.02em;
}

.sv-brand-title span {
    background: linear-gradient(90deg, #60A5FA 0%, #22D3EE 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sv-brand-sub {
    font-size: 0.62rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #64748B;
    text-transform: uppercase;
    margin-top: 0.14rem;
}

/* Sidebar Section Headers */
.sv-nav-section {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #475569;
    margin: 0.65rem 0 0.35rem 0.15rem;
}

/* Sidebar Nav Buttons (StockVision glowing active pill) */
[data-testid="stSidebar"] div[data-testid="stButton"] > button {
    width: 100%;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 0.56rem 0.78rem !important;
    border-radius: 10px !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    color: #94A3B8 !important;
    background: transparent !important;
    border: 1px solid transparent !important;
    box-shadow: none !important;
    transition:
        transform var(--dur-fast) var(--ease-snappy),
        background var(--dur-fast) ease,
        border-color var(--dur-fast) ease,
        color var(--dur-fast) ease,
        box-shadow var(--dur-fast) ease !important;
}

[data-testid="stSidebar"] div[data-testid="stButton"] > button p {
    text-align: left !important;
    width: 100%;
    font-size: 0.85rem !important;
}

[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
    transform: translate3d(3px, 0, 0);
    background: rgba(59, 130, 246, 0.10) !important;
    border-color: rgba(96, 165, 250, 0.25) !important;
    color: #F1F5F9 !important;
}

/* Active navigation button (primary type) */
[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"] {
    position: relative;
    background: linear-gradient(95deg, rgba(37, 99, 235, 0.26) 0%, rgba(14, 165, 233, 0.16) 100%) !important;
    border: 1px solid rgba(59, 130, 246, 0.55) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow:
        0 0 20px rgba(59, 130, 246, 0.26),
        inset 3px 0 0 #38BDF8,
        inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
}

[data-testid="stSidebar"] div[data-testid="stButton"] > button[kind="primary"]:hover {
    transform: translate3d(2px, 0, 0);
    box-shadow:
        0 0 24px rgba(56, 189, 248, 0.34),
        inset 3px 0 0 #7DD3FC !important;
}

/* Sidebar Reset & Download buttons */
[data-testid="stSidebar"] .stDownloadButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, rgba(59, 130, 246, 0.16), rgba(6, 182, 212, 0.12));
    border: 1px solid rgba(96, 165, 250, 0.34);
    color: #E2E8F0;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.83rem;
    transition:
        transform var(--dur-fast) var(--ease-snappy),
        background var(--dur-fast) ease,
        border-color var(--dur-fast) ease,
        box-shadow var(--dur-fast) ease;
}

[data-testid="stSidebar"] .stDownloadButton > button {
    width: 100%;
}

[data-testid="stSidebar"] .stDownloadButton > button:hover,
.stDownloadButton > button:hover {
    transform: translate3d(0, -1px, 0);
    background: linear-gradient(90deg, #2563EB, #0891B2);
    border-color: #67E8F9;
    color: #FFFFFF;
    box-shadow: 0 6px 20px rgba(6, 182, 212, 0.28);
}

/* Compact reset button styled subtly */
[data-testid="stSidebar"] .sv-reset-wrap div[data-testid="stButton"] > button {
    justify-content: center !important;
    text-align: center !important;
    background: rgba(148, 163, 184, 0.08) !important;
    border: 1px solid rgba(148, 163, 184, 0.20) !important;
    color: #CBD5E1 !important;
}

/* Crisp dark dropdowns & inputs */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[role="listbox"] {
    background-color: #0E182B !important;
    border: 1px solid rgba(96, 165, 250, 0.30) !important;
    border-radius: 10px !important;
    box-shadow: 0 18px 40px rgba(0, 0, 0, 0.65) !important;
    animation: fadeSlideUp 180ms var(--ease-snappy);
}

ul[role="listbox"] li[role="option"],
ul[role="listbox"] li[role="option"] * {
    color: #E2E8F0 !important;
    background-color: transparent !important;
}

ul[role="listbox"] li[role="option"]:hover,
ul[role="listbox"] li[aria-selected="true"] {
    background-color: rgba(59, 130, 246, 0.24) !important;
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] .stMultiSelect [data-baseweb="select"] > div,
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
    background-color: #0B1324;
    border-color: rgba(148, 163, 184, 0.22);
    color: #F8FAFC;
    border-radius: 9px;
    transition: border-color var(--dur-fast) ease, box-shadow var(--dur-fast) ease;
}

[data-testid="stSidebar"] .stMultiSelect [data-baseweb="select"] > div:hover,
[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div:hover {
    border-color: rgba(56, 189, 248, 0.50);
    box-shadow: 0 0 0 2px rgba(6, 182, 212, 0.14);
}

[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {
    background: linear-gradient(90deg, #2563EB, #0891B2);
    color: #FFFFFF;
    border-radius: 6px;
    animation: chipPop 200ms var(--ease-snappy);
}

/* Sidebar bottom version / cohort card (StockVision footer box) */
.sv-sidebar-footer {
    background: linear-gradient(135deg, rgba(14, 24, 44, 0.90), rgba(10, 18, 34, 0.95));
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 0.72rem 0.82rem;
    margin-top: 0.55rem;
    font-size: 0.74rem;
    color: #94A3B8;
    line-height: 1.48;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
}

.sv-sidebar-footer strong {
    color: #F1F5F9;
    font-size: 0.78rem;
}

.live-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #3B82F6;
    margin-right: 6px;
    vertical-align: middle;
    box-shadow: 0 0 10px rgba(59, 130, 246, 0.9);
    animation: liveDotPulse 2.8s ease-in-out infinite;
}

.live-dot.green {
    background: #10B981;
    box-shadow: 0 0 8px rgba(16, 185, 129, 0.85);
}

.live-dot.cyan {
    background: #06B6D4;
    box-shadow: 0 0 8px rgba(6, 182, 212, 0.85);
}

.live-dot.amber {
    background: #F59E0B;
    box-shadow: 0 0 8px rgba(245, 158, 11, 0.85);
}

/* ==================== STOCKVISION TOP BAR HEADER ==================== */
.sv-topbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.85rem;
    padding: 0.25rem 0 1.05rem 0;
    margin-bottom: 1.05rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    animation: fadeSlideUp 420ms var(--ease-smooth) both;
}

.sv-topbar-left {
    min-width: 240px;
    flex: 1 1 320px;
}

.sv-topbar-kicker {
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 0.18rem;
}

.sv-topbar-title {
    font-size: 1.68rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.18;
    letter-spacing: -0.025em;
    margin: 0;
}

.sv-topbar-desc {
    font-size: 0.84rem;
    color: #94A3B8;
    margin-top: 0.24rem;
    line-height: 1.42;
}

.sv-topbar-pills {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
}

.sv-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.42rem 0.72rem;
    border-radius: 9px;
    background: rgba(14, 24, 44, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.18);
    color: #E2E8F0;
    white-space: nowrap;
}

.sv-pill.blue {
    border-color: rgba(59, 130, 246, 0.35);
    background: rgba(59, 130, 246, 0.10);
    color: #93C5FD;
}

.sv-pill.teal {
    border-color: rgba(20, 184, 166, 0.35);
    background: rgba(20, 184, 166, 0.10);
    color: #5EEAD4;
}

.sv-pill.rose {
    border-color: rgba(244, 63, 94, 0.35);
    background: rgba(244, 63, 94, 0.10);
    color: #FDA4AF;
}

.sv-pill.amber {
    border-color: rgba(245, 158, 11, 0.40);
    background: rgba(245, 158, 11, 0.10);
    color: #FCD34D;
}

/* ==================== STOCKVISION KPI CARDS ==================== */
.kpi-card {
    position: relative;
    overflow: hidden;
    background: var(--surface-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-hairline);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    height: 158px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    animation: fadeSlideUp 460ms var(--ease-smooth) var(--stagger-delay, 0ms) both;
    transition:
        transform 240ms var(--ease-snappy),
        border-color 240ms ease,
        box-shadow 260ms var(--ease-smooth);
}

.kpi-card.hero {
    height: 176px;
    padding: 1.35rem 1.5rem;
}

/* Crisp gradient top border line across card */
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2.5px;
    background: var(--kpi-gradient, linear-gradient(90deg, #3B82F6, #06B6D4));
    opacity: 0.92;
}

.kpi-card:hover {
    transform: translate3d(0, -4px, 0);
    border-color: var(--kpi-border-hover, rgba(59, 130, 246, 0.55));
    box-shadow:
        0 16px 34px rgba(0, 0, 0, 0.48),
        0 0 26px -6px var(--kpi-accent, #3B82F6),
        inset 0 1px 0 rgba(255, 255, 255, 0.09);
}

.kpi-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.6rem;
}

.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    line-height: 1.25;
}

.kpi-icon {
    width: 36px;
    height: 36px;
    min-width: 36px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.02rem;
    background: var(--kpi-icon-bg, rgba(59, 130, 246, 0.14));
    border: 1px solid var(--kpi-icon-border, rgba(96, 165, 250, 0.28));
    transition: transform 240ms var(--ease-snappy), box-shadow 220ms ease;
}

.kpi-card:hover .kpi-icon {
    transform: scale(1.08);
    box-shadow: 0 0 14px var(--kpi-icon-bg, rgba(59, 130, 246, 0.30));
}

.kpi-value {
    font-size: 1.56rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.1;
    letter-spacing: -0.028em;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}

.kpi-card.hero .kpi-value {
    font-size: 2.15rem;
}

.kpi-bottom {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
}

.kpi-sub {
    font-size: 0.75rem;
    color: #7D8DA6;
    line-height: 1.3;
    overflow: hidden;
    text-overflow: ellipsis;
}

.kpi-badge {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.67rem;
    font-weight: 600;
    padding: 0.22rem 0.52rem;
    border-radius: 6px;
    white-space: nowrap;
    color: var(--kpi-badge-fg, #93C5FD);
    background: var(--kpi-badge-bg, rgba(59, 130, 246, 0.15));
    border: 1px solid var(--kpi-badge-border, rgba(59, 130, 246, 0.28));
}

/* ==================== SECTION HEADERS & DIVIDERS ==================== */
.section-label {
    position: relative;
    font-size: 0.98rem;
    font-weight: 700;
    color: #F1F5F9;
    margin: 1.25rem 0 0.7rem 0;
    padding: 0 0 0.42rem 0.72rem;
    border-left: 3px solid #06B6D4;
    letter-spacing: -0.01em;
    animation: fadeSlideRight 400ms var(--ease-smooth) both;
}

.section-label::after {
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 1px;
    transform-origin: left;
    background: linear-gradient(90deg, rgba(6, 182, 212, 0.48) 0%, rgba(59, 130, 246, 0.22) 32%, rgba(148, 163, 184, 0.06) 100%);
    animation: dividerGrow 540ms var(--ease-smooth) 100ms both;
}

/* ==================== FINDING / INSIGHT / METHODOLOGY CARDS ==================== */
.finding-card {
    position: relative;
    overflow: hidden;
    background: var(--surface-card);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border-hairline);
    border-left: 3.5px solid var(--f-accent, #3B82F6);
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    min-height: 216px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    animation: fadeSlideUp 480ms var(--ease-smooth) var(--stagger-delay, 0ms) both;
    transition: transform 240ms var(--ease-snappy), border-color 240ms ease, box-shadow 260ms ease;
}

.finding-card:hover {
    transform: translate3d(0, -3px, 0);
    border-color: var(--f-accent, #3B82F6);
    box-shadow: 0 14px 28px rgba(0, 0, 0, 0.42), 0 0 22px -8px var(--f-accent, #3B82F6);
}

.finding-tag {
    font-family: 'JetBrains Mono', ui-monospace, monospace;
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #22D3EE;
    margin-bottom: 0.35rem;
}

.finding-title {
    font-size: 0.96rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.32rem;
    line-height: 1.28;
}

.finding-body {
    font-size: 0.82rem;
    color: #CBD5E1;
    line-height: 1.5;
}

.insight-box {
    background: rgba(59, 130, 246, 0.09);
    border: 1px solid rgba(59, 130, 246, 0.28);
    border-left: 3.5px solid #06B6D4;
    border-radius: 0 12px 12px 0;
    padding: 0.88rem 1.1rem;
    font-size: 0.85rem;
    color: #DBEAFE;
    line-height: 1.52;
    margin: 0.55rem 0 0.8rem 0;
    animation: fadeSlideUp 400ms var(--ease-smooth) both;
}

.note-box {
    background: rgba(245, 158, 11, 0.08);
    border: 1px solid rgba(245, 158, 11, 0.28);
    border-left: 3.5px solid #F59E0B;
    border-radius: 0 12px 12px 0;
    padding: 0.8rem 1.05rem;
    font-size: 0.82rem;
    color: #FDE68A;
    line-height: 1.48;
    margin: 0.55rem 0 0.8rem 0;
    animation: fadeSlideUp 400ms var(--ease-smooth) both;
}

.chart-caption {
    font-size: 0.75rem;
    color: #7D8DA6;
    margin: -0.35rem 0 0.7rem 0.2rem;
    line-height: 1.42;
}

.method-card {
    background: var(--surface-card);
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 8px 22px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    animation: fadeSlideUp 460ms var(--ease-smooth) both;
    transition: transform 220ms var(--ease-snappy), border-color 220ms ease;
}

.method-card:hover {
    transform: translate3d(0, -2px, 0);
    border-color: rgba(6, 182, 212, 0.36);
}

.method-card h4 {
    color: #F8FAFC;
    font-size: 0.98rem;
    font-weight: 700;
    margin: 0 0 0.45rem 0;
}

.method-card p, .method-card li {
    color: #CBD5E1;
    font-size: 0.85rem;
    line-height: 1.56;
}

/* ==================== CHARTS, TABLES, TABS, EXPANDERS ==================== */
[data-testid="stPlotlyChart"] {
    background: var(--surface-card);
    border: 1px solid var(--border-hairline);
    border-radius: 16px;
    padding: 0.55rem 0.6rem 0.25rem 0.6rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.04);
    animation: chartReveal 500ms var(--ease-smooth) both;
    transition: border-color 220ms ease, box-shadow 240ms ease;
}

[data-testid="stPlotlyChart"]:hover {
    border-color: rgba(56, 189, 248, 0.32);
    box-shadow: 0 12px 30px rgba(0, 0, 0, 0.42), 0 0 24px -10px var(--glow-cyan);
}

[data-testid="stPlotlyChart"] .modebar-container {
    opacity: 0;
    transition: opacity 200ms ease;
}

[data-testid="stPlotlyChart"]:hover .modebar-container {
    opacity: 0.92;
}

[data-testid="stPlotlyChart"] .barlayer .point path {
    transform-box: fill-box;
    transform-origin: center bottom;
    animation: barGrowY 520ms var(--ease-smooth) both;
}

[data-testid="stPlotlyChart"] .pielayer {
    transform-box: fill-box;
    transform-origin: center center;
    animation: donutEntrance 560ms var(--ease-smooth) both;
}

[data-testid="stPlotlyChart"] .scatterlayer .trace {
    animation: lineFadeIn 500ms var(--ease-smooth) 60ms both;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    background: #0A1221;
    border: 1px solid var(--border-hairline);
    padding: 0.28rem;
    border-radius: 10px;
    width: fit-content;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 0.42rem 0.92rem;
    font-weight: 600;
    font-size: 0.83rem;
    color: #94A3B8;
    transition: background var(--dur-fast) ease, color var(--dur-fast) ease;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #2563EB, #0891B2) !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 14px rgba(37, 99, 235, 0.32);
}

/* Expanders */
[data-testid="stExpander"] {
    background: var(--surface-card);
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    transition: border-color var(--dur-fast) ease;
    animation: fadeSlideUp 440ms var(--ease-smooth) both;
}

[data-testid="stExpander"]:hover {
    border-color: rgba(56, 189, 248, 0.30);
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    overflow: hidden;
    animation: fadeSlideUp 440ms var(--ease-smooth) both;
    transition: border-color 220ms ease, box-shadow 220ms ease;
}

[data-testid="stDataFrame"]:hover {
    border-color: rgba(56, 189, 248, 0.32);
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.34);
}

/* Loading spinner */
[data-testid="stSpinner"] > div {
    background: rgba(12, 20, 37, 0.94);
    border: 1px solid rgba(56, 189, 248, 0.34);
    border-radius: 12px;
    padding: 0.72rem 1.1rem;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.45);
}

/* Toast notifications */
[data-testid="stToast"] {
    background: rgba(12, 22, 42, 0.96) !important;
    border: 1px solid rgba(6, 182, 212, 0.45) !important;
    border-radius: 12px !important;
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.50) !important;
    animation: toastSlideIn 300ms var(--ease-snappy) both;
}

code {
    font-family: 'JetBrains Mono', ui-monospace, monospace !important;
    background: rgba(59, 130, 246, 0.14) !important;
    color: #7DD3FC !important;
    border-radius: 5px;
    padding: 0.08rem 0.32rem;
    font-size: 0.84em;
}

/* Responsive & Accessibility */
@media (max-width: 768px) {
    .stApp { animation: none; }
    .kpi-card:hover, .finding-card:hover, .method-card:hover { transform: none; }
    .kpi-card.hero .kpi-value { font-size: 1.7rem; }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
        scroll-behavior: auto !important;
    }
    .stApp { animation: none !important; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_header(
    kicker: str,
    title: str,
    description: str,
    pills: list[tuple[str, str, str]] | None = None,
) -> None:
    """Render sleek StockVision-style top bar with optional status pills.

    pills: list of (label, variant, dot_color_class) e.g. [("ON-TIME 88,630", "teal", "green")]
    """
    pills_html = ""
    if pills:
        items = []
        for label, variant, dot_cls in pills:
            dot = f'<span class="live-dot {dot_cls}"></span>' if dot_cls else ""
            items.append(f'<div class="sv-pill {variant}">{dot}{label}</div>')
        pills_html = f'<div class="sv-topbar-pills">{"".join(items)}</div>'

    st.markdown(
        f"""
        <div class="sv-topbar">
            <div class="sv-topbar-left">
                <div class="sv-topbar-kicker">{kicker}</div>
                <div class="sv-topbar-title">{title}</div>
                <div class="sv-topbar-desc">{description}</div>
            </div>
            {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = PALETTE["primary"],
    icon: str = "📊",
    delay_ms: int = 0,
    badge: str = "",
    hero: bool = False,
    gradient: str | None = None,
) -> None:
    """Render a StockVision-inspired KPI card with gradient top bar, tinted icon box, and pill badge."""
    grad = gradient or f"linear-gradient(90deg, {accent} 0%, {_hex_to_rgba(accent, 0.45)} 100%)"
    icon_bg = _hex_to_rgba(accent, 0.14)
    icon_bd = _hex_to_rgba(accent, 0.30)
    badge_bg = _hex_to_rgba(accent, 0.14)
    badge_bd = _hex_to_rgba(accent, 0.30)
    hover_bd = _hex_to_rgba(accent, 0.52)
    cls = "kpi-card hero" if hero else "kpi-card"
    badge_html = f'<span class="kpi-badge">{badge}</span>' if badge else ""

    st.markdown(
        f"""
        <div class="{cls}" style="--kpi-accent: {accent}; --kpi-gradient: {grad}; --kpi-icon-bg: {icon_bg}; --kpi-icon-border: {icon_bd}; --kpi-badge-fg: {accent}; --kpi-badge-bg: {badge_bg}; --kpi-badge-border: {badge_bd}; --kpi-border-hover: {hover_bd}; --stagger-delay: {delay_ms}ms;">
            <div class="kpi-top">
                <div class="kpi-label">{label}</div>
                <div class="kpi-icon">{icon}</div>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-bottom">
                <div class="kpi-sub">{subtitle}</div>
                {badge_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_finding_card(
    tag: str,
    title: str,
    body: str,
    accent: str = PALETTE["primary"],
    delay_ms: int = 0,
) -> None:
    st.markdown(
        f"""
        <div class="finding-card" style="--f-accent: {accent}; --stagger-delay: {delay_ms}ms;">
            <div class="finding-tag">{tag}</div>
            <div class="finding-title">{title}</div>
            <div class="finding-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight(text: str, kind: str = "info") -> None:
    cls = "insight-box" if kind == "info" else "note-box"
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def render_chart_caption(text: str) -> None:
    st.markdown(f'<div class="chart-caption">💡 {text}</div>', unsafe_allow_html=True)


def style_fig(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    x_title: str = "",
    y_title: str = "",
    show_legend: bool = True,
) -> go.Figure:
    top_margin = 52 if title else 22
    if show_legend:
        bottom_margin = 112 if x_title else 90
        legend_y = -0.30 if x_title else -0.22
        total_height = height + 44
    else:
        bottom_margin = 56
        legend_y = -0.18
        total_height = height

    fig.update_layout(
        template="plotly_dark",
        transition={"duration": 420, "easing": "cubic-in-out"},
        title={
            "text": title,
            "x": 0.02,
            "y": 0.97,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"size": 13.5, "color": PALETTE["heading"], "family": "Inter, sans-serif"},
        },
        font={"family": "Inter, sans-serif", "color": PALETTE["text"], "size": 12},
        height=total_height,
        margin={"l": 48, "r": 36, "t": top_margin, "b": bottom_margin},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": legend_y,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11, "color": "#CBD5E1"},
            "title": {"text": ""},
            "bgcolor": "rgba(0,0,0,0)",
        },
        hoverlabel={
            "bgcolor": "#070E1C",
            "bordercolor": "#06B6D4",
            "font_color": "#F8FAFC",
            "font_size": 12,
        },
    )
    fig.update_xaxes(
        title_text=x_title,
        title_font={"color": "#7D8DA6", "size": 11.5},
        showgrid=False,
        linecolor="rgba(148, 163, 184, 0.22)",
        tickfont={"color": "#CBD5E1", "size": 11},
        automargin=True,
    )
    fig.update_yaxes(
        title_text=y_title,
        title_font={"color": "#7D8DA6", "size": 11.5},
        gridcolor=PALETTE["grid"],
        zerolinecolor="rgba(148, 163, 184, 0.16)",
        tickfont={"color": "#CBD5E1", "size": 11},
        automargin=True,
    )
    return fig
