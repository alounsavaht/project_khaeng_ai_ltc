# -*- coding: utf-8 -*-
"""
Streamlit ChatGPT-Style Interface for LTC AI Copilot
ແບບ ChatGPT ທີ່ພຽງແຕ່ພິມຖາມໄດ້ເລີຍ ບໍ່ມີ Dropdown
"""

import streamlit as st
import requests
import json
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="LTC AI Copilot ",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS - Claude-like Dark Theme + Mobile Responsive
st.markdown("""
<style>
    /* Hide Streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Main background - light green theme */
    .main {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 50%, #bbf7d0 100%);
    }

    /* Root app padding fix so header + input look more app-like */
    [data-testid="stAppViewContainer"] {
        padding-top: 0 !important;
        padding-bottom: 0 !important;
    }

    /* Chat container (center column) */
    .chat-container {
        max-width: 900px;
        margin: 0 auto;
        padding: 1.5rem 1.2rem 7rem 1.2rem; /* bottom padding for fixed input */
        box-sizing: border-box;
    }

    /* Top nav header - white/green theme */
    .chat-header {
        position: sticky;
        top: 0;
        z-index: 15;
        max-width: 900px;
        margin: 0 auto;
        padding: 0.85rem 1.2rem;
        display: flex;
        align-items: center;
        gap: 0.75rem;
        backdrop-filter: blur(16px);
        background: linear-gradient(90deg, rgba(255,255,255,0.95), rgba(240,253,244,0.95));
        border-bottom: 2px solid #22c55e;
        box-shadow: 0 2px 10px rgba(34, 197, 94, 0.1);
    }

    .chat-header-icon {
        width: 32px;
        height: 32px;
        border-radius: 10px;
        background: linear-gradient(135deg, #22c55e, #16a34a);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 18px;
        color: #ffffff;
        flex-shrink: 0;
    }

    .chat-header-text {
        display: flex;
        flex-direction: column;
        gap: 2px;
    }

    .chat-header-text h1 {
        color: #1a1a1a;
        font-size: 1.05rem;
        margin: 0;
        font-weight: 600;
        letter-spacing: 0.02em;
    }

    .chat-header-text p {
        color: #4b5563;
        font-size: 0.82rem;
        margin: 0;
        font-weight: 400;
    }

    /* Message styling - chat bubbles */
    .message {
        padding: 1.3rem 1.4rem;
        margin: 0.9rem 0;
        border-radius: 16px;
        line-height: 1.7;
        animation: fadeIn 0.25s ease-out;
        border: 1px solid #d1d5db;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        max-width: 100%;
    }

    .user-message {
        background: linear-gradient(135deg, #ffffff, #f9fafb);
        color: #1a1a1a;
        margin-left: auto;
        margin-right: 0;
        border-radius: 18px 18px 4px 18px;
        border-left: 3px solid #22c55e;
    }

    .assistant-message {
        background: linear-gradient(135deg, #f0fdf4, #dcfce7);
        color: #1a1a1a;
        margin-right: auto;
        margin-left: 0;
        border-radius: 18px 18px 18px 4px;
        border-left: 3px solid #16a34a;
    }

    .message-role {
        font-weight: 600;
        font-size: 0.8rem;
        margin-bottom: 0.4rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #16a34a;
    }

    .message-content {
        font-size: 0.98rem;
        white-space: pre-wrap;
        font-weight: 400;
        color: #1a1a1a;
    }

    /* Info card (sentiment block) */
    .info-card {
        background: linear-gradient(135deg, #ffffff, #f0fdf4);
        padding: 1.2rem 1.3rem;
        border-radius: 14px;
        margin: 0.9rem 0;
        border: 2px solid #22c55e;
        color: #1a1a1a;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.15);
    }

    .info-card h4 {
        margin: 0 0 0.8rem 0;
        color: #16a34a;
        font-size: 0.9rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .info-card p {
        margin: 0.4rem 0;
        font-size: 0.92rem;
        color: #1a1a1a;
    }

    /* Input area - fixed bottom (Claude-like composer) */
    .input-wrapper {
        position: fixed;
        left: 0;
        right: 0;
        bottom: 0;
        padding: 0.75rem 0.8rem 0.9rem 0.8rem;
        background: linear-gradient(to bottom, rgba(255,255,255,0.95), rgba(240,253,244,0.98));
        border-top: 2px solid #22c55e;
        z-index: 20;
        backdrop-filter: blur(18px);
        box-shadow: 0 -2px 10px rgba(34, 197, 94, 0.1);
    }

    .input-inner {
        max-width: 900px;
        margin: 0 auto;
        background: #ffffff;
        border-radius: 18px;
        padding: 0.7rem 0.9rem 0.65rem 0.9rem;
        border: 2px solid #22c55e;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.2);
    }

    /* Override Streamlit textarea to look like Claude input */
    .stTextArea textarea {
        background: rgb(255, 255, 255) !important;
        color: #1a1a1a !important;
        border: none !important;
        border-radius: 0 !important;
        font-size: 0.97rem !important;
        padding: 0.1rem 0 !important;
        font-weight: 400 !important;
        box-shadow: none !important;
        resize: none !important;
    }

    .stTextArea textarea:focus {
        outline: none !important;
        box-shadow: none !important;
    }

    .stTextArea textarea::placeholder {
        color: #6b7280 !important;
    }

    /* Send button – pill on the right */
    .stButton > button {
        background: linear-gradient(135deg, #22c55e, #16a34a);
        color: #ffffff;
        border: none;
        padding: 0.55rem 0.4rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
        width: 100%;
        transition: all 0.18s ease-out;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.4);
        letter-spacing: 0.04em;
        text-transform: none;
    }

    .stButton > button:hover {
        transform: translateY(-1px) scale(1.02);
        box-shadow: 0 6px 16px rgba(34, 197, 94, 0.6);
        filter: brightness(1.1);
    }

    .stButton > button:active {
        transform: translateY(0) scale(0.99);
        box-shadow: 0 3px 8px rgba(34, 197, 94, 0.5);
    }

    /* Animations */
    @keyframes fadeIn {
        from { 
            opacity: 0; 
            transform: translateY(12px); 
        }
        to { 
            opacity: 1; 
            transform: translateY(0); 
        }
    }

    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #f0fdf4;
    }
    
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #22c55e, #16a34a);
        border-radius: 999px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(180deg, #16a34a, #15803d);
    }

    /* Sentiment indicators */
    .sentiment-positive {
        color: #4ade80;
        font-weight: bold;
    }
    
    .sentiment-negative {
        color: #f87171;
        font-weight: bold;
    }
    
    .sentiment-neutral {
        color: #e5e7eb;
        font-weight: bold;
    }
    
    /* Metrics */
    .metric-row {
        display: flex;
        gap: 1rem;
        margin: 1.1rem 0 0.4rem 0;
        flex-wrap: wrap;
    }
    
    .metric-box {
        flex: 1;
        min-width: 140px;
        background: #ffffff;
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
        border: 2px solid #22c55e;
        box-shadow: 0 4px 12px rgba(34, 197, 94, 0.15);
        transition: all 0.2s ease-out;
    }
    
    .metric-box:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(34, 197, 94, 0.25);
    }
    
    .metric-value {
        font-size: 1.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #22c55e 0%, #16a34a 50%, #15803d 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .metric-label {
        font-size: 0.8rem;
        color: #4b5563;
        margin-top: 0.3rem;
        font-weight: 500;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, #ffffff, #f0fdf4);
        border-right: 2px solid #22c55e;
    }

    [data-testid="stSidebar"] .stMarkdown {
        color: #1a1a1a;
    }

    .stAlert {
        background: linear-gradient(135deg, #ffffff, #f0fdf4);
        border-left: 3px solid #22c55e;
        color: #1a1a1a;
    }

    /* Footer text */
    .ltc-footer {
        text-align: center;
        color: #6b7280;
        padding: 0.7rem 0 1.1rem 0;
        font-size: 0.8rem;
    }

    /* Mobile responsive tweaks */
    @media (max-width: 768px) {
        .chat-container {
            padding: 1rem 0.75rem 7.5rem 0.75rem;
        }

        .chat-header {
            padding: 0.7rem 0.85rem;
        }

        .chat-header-icon {
            width: 28px;
            height: 28px;
            font-size: 16px;
        }

        .chat-header-text h1 {
            font-size: 0.95rem;
        }

        .chat-header-text p {
            font-size: 0.78rem;
        }

        .message {
            padding: 1.1rem 1.15rem;
            margin: 0.75rem 0;
        }

        .user-message,
        .assistant-message {
            margin-left: 0;
            margin-right: 0;
            border-radius: 16px;
        }

        .message-content {
            font-size: 0.95rem;
        }

        .input-wrapper {
            padding: 0.6rem 0.5rem 0.7rem 0.5rem;
        }

        .input-inner {
            padding: 0.55rem 0.75rem 0.5rem 0.75rem;
            border-radius: 16px;
        }

        .stTextArea textarea {
            font-size: 0.9rem !important;
        }

        .metric-row {
            gap: 0.7rem;
        }

        .metric-box {
            min-width: 120px;
            padding: 0.8rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# API Configuration
API_URL = "http://localhost:8000"

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'conversation_history' not in st.session_state:
    st.session_state.conversation_history = []

# Helper Functions
def get_sentiment_class(sentiment):
    """ດຶງ CSS class ຕາມອາລົມ"""
    sentiment_map = {
        "Positive": "sentiment-positive",
        "Negative": "sentiment-negative",
        "Neutral": "sentiment-neutral"
    }
    return sentiment_map.get(sentiment, "sentiment-neutral")

def get_sentiment_emoji(sentiment):
    """ດຶງ emoji ຕາມອາລົມ"""
    emoji_map = {
        "Positive": "😊",
        "Negative": "😠",
        "Neutral": "😐"
    }
    return emoji_map.get(sentiment, "😐")

def format_assistant_message(content, sentiment_data=None):
    """ຈັດຮູບແບບຂໍ້ຄວາມຈາກ AI - ສ້າງ dict ແທນ HTML string"""
    return {
        'content': content,
        'sentiment': sentiment_data
    }

# Header (Claude-like nav bar)
st.markdown("""
<div class="chat-header">
    <div class="chat-header-icon">🤖</div>
    <div class="chat-header-text">
        <h1>LTC AI Copilot</h1>
        <p>ພຽງແຕ່ພິມຖາມ AI ຈະຊ່ວຍຄິດ ແລະ ຕອບໃຫ້ທັນທີ</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Chat Container
st.markdown('<div class="chat-container">', unsafe_allow_html=True)

# Display chat messages
for msg in st.session_state.messages:
    if msg['role'] == 'user':
        st.markdown(f"""
        <div class="message user-message">
            <div class="message-role">👤 ລູກຄ້າ</div>
            <div class="message-content">{msg['content']}</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        # ສະແດງຂໍ້ຄວາມຈາກ AI
        msg_data = msg.get('content', {})
        
        # ຖ້າເປັນ dict (ຮູບແບບໃໝ່)
        if isinstance(msg_data, dict):
            ai_content = msg_data.get('content', '')
            sentiment_data = msg_data.get('sentiment')
            
            # ສະແດງຂໍ້ຄວາມຫຼັກ
            st.markdown(f"""
            <div class="message assistant-message">
                <div class="message-role">🤖 AI Assistant</div>
                <div class="message-content">{ai_content}</div>
            """, unsafe_allow_html=True)
            
            # ສະແດງ Sentiment Analysis (ຖ້າມີ)
            if sentiment_data:
                sentiment = sentiment_data.get('sentiment', 'Neutral')
                emoji = get_sentiment_emoji(sentiment)
                sentiment_class = get_sentiment_class(sentiment)
                
                # ສ້າງການສະຫຼຸບບັນຫາ/ຄວາມຕ້ອງການຂອງລູກຄ້າ
                customer_summary = sentiment_data.get('customer_summary', '')
                if not customer_summary:
                    query_type = sentiment_data.get('query_type', 'N/A')
                    urgency = sentiment_data.get('urgency', 'Medium')
                    satisfaction = sentiment_data.get('satisfaction_level', 5)
                    
                    if satisfaction <= 3:
                        mood_desc = "ລູກຄ້າມີຄວາມບໍ່ພໍໃຈ"
                    elif satisfaction <= 6:
                        mood_desc = "ລູກຄ້າມີຄວາມກັງວົນ"
                    else:
                        mood_desc = "ລູກຄ້າມີທ່າທີດີ"
                    
                    urgency_desc = "ຮີບດ່ວນຫຼາຍ" if urgency == "High" else ("ຮີບດ່ວນປານກາງ" if urgency == "Medium" else "ບໍ່ຮີບດ່ວນ")
                    customer_summary = f"{mood_desc} ກ່ຽວກັບ{query_type} ແລະ ມີລະດັບຄວາມ{urgency_desc}"
                
                # ປິດ message box ກ່ອນ
                st.markdown("</div>", unsafe_allow_html=True)
                
                # ສະແດງ Sentiment ແຍກຕ່າງຫາກ
                st.markdown("""
                <div style="margin-top: 0.9rem;">
                    <div class="info-card">
                        <h4>📊 ການວິເຄາະອາລົມ</h4>
                """, unsafe_allow_html=True)
                
                # Summary box
                st.markdown(f"""
                        <div style="background: #ffffff; padding: 0.9rem 1rem; border-radius: 12px; margin-bottom: 1rem; border: 2px solid #22c55e;">
                            <p style="margin: 0; color: #1a1a1a; font-size: 0.95rem; line-height: 1.6; font-weight: 500;">
                                <strong style="color: #16a34a;">💭 ສະຫຼຸບຄວາມຕ້ອງການ:</strong> <span style="color: #1a1a1a;">{customer_summary}</span>
                            </p>
                        </div>
                """, unsafe_allow_html=True)
                
                # Sentiment
                st.markdown(f'<p><span class="{sentiment_class}">{emoji} {sentiment}</span></p>', unsafe_allow_html=True)
                
                # Metrics
                st.markdown(f"""
                        <div class="metric-row">
                            <div class="metric-box">
                                <div class="metric-value">{sentiment_data.get('satisfaction_level', 5)}/10</div>
                                <div class="metric-label">ຄວາມພໍໃຈ</div>
                            </div>
                            <div class="metric-box">
                                <div class="metric-value">{sentiment_data.get('anger_level', 1)}/10</div>
                                <div class="metric-label">ຄວາມຫົວຮ້ອນ</div>
                            </div>
                            <div class="metric-box">
                                <div class="metric-value">{sentiment_data.get('urgency', 'Medium')}</div>
                                <div class="metric-label">ຄວາມຮີບດ່ວນ</div>
                            </div>
                        </div>
                """, unsafe_allow_html=True)
                
                # Type and suggestion
                st.markdown(f"""
                        <p style="margin-top: 0.7rem;"><strong>ປະເພດ:</strong> {sentiment_data.get('query_type', 'N/A')}</p>
                        <p><strong>ຄຳແນະນຳ:</strong> {sentiment_data.get('response_suggestion', 'N/A')}</p>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                # ປິດ div ຖ້າບໍ່ມີ sentiment
                st.markdown("</div>", unsafe_allow_html=True)
        else:
            # ຖ້າເປັນ string (ຮູບແບບເກົ່າ - backward compatibility)
            st.markdown(f"""
            <div class="message assistant-message">
                <div class="message-role">🤖 AI Assistant</div>
                {msg_data}
            </div>
            """, unsafe_allow_html=True)

# Welcome message if no chat history - REMOVED
# No welcome message shown

st.markdown('</div>', unsafe_allow_html=True)

# Input area (fixed at bottom - wrapped in custom divs)
st.markdown('<div class="input-wrapper"><div class="input-inner">', unsafe_allow_html=True)

# JavaScript to handle Shift+Enter
st.markdown("""
<script>
document.addEventListener('DOMContentLoaded', function() {
    const textArea = document.querySelector('textarea');
    if (textArea) {
        textArea.addEventListener('keydown', function(e) {
            if (e.key === 'Enter' && e.shiftKey) {
                e.preventDefault();
                const form = this.closest('form');
                if (form) {
                    const submitBtn = form.querySelector('button[type="submit"]');
                    if (submitBtn) submitBtn.click();
                }
            }
        });
    }
});
</script>
""", unsafe_allow_html=True)

with st.form(key='chat_form', clear_on_submit=True):
    col1, col2 = st.columns([6, 1])
    
    with col1:
        user_input = st.text_area(
            "ພິມຄຳຖາມຂອງທ່ານ... (Shift+Enter ເພື່ອສົ່ງ)",
            height=80,
            key="user_input",
            placeholder="ເຊັ່ນ: ກວດເບີ 2055401214, ຄົ້ນຫາ package ລາຄາ 10000 ກີບ, ເບີນີ້ເນັດຊ້າກວດໃຫ້...",
            label_visibility="collapsed"
        )
    
    with col2:
        submit_button = st.form_submit_button("📤 ສົ່ງ", use_container_width=True)

st.markdown('</div></div>', unsafe_allow_html=True)

# Clear chat button (sidebar)
with st.sidebar:
    st.markdown("### 🗑️ ຈັດການ")
    if st.button("ລຶບປະຫວັດການສົນທະນາ", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### ℹ️ ຂໍ້ມູນ")
    st.info("""
    **ລະບົບ:** Claude-style Chat Interface
    
    **ຄຸນສົມບັດ:**
    - ພິມຖາມຕອນໃດກໍໄດ້
    - AI ວິເຄາະອັດຕະໂນມັດ
    - ບໍ່ຕ້ອງເລືອກຟັງຊັນ
    - ຕອບທຸກຢ່າງໃນທີ່ດຽວ
    """)

# Process user input (logic ເກົ່າ – ບໍ່ແຕະ)
if submit_button and user_input and user_input.strip():
    # Add user message to chat
    st.session_state.messages.append({
        'role': 'user',
        'content': user_input
    })
    
    # Call AI API
    try:
        with st.spinner("AI ກຳລັງວິເຄາະຄຳຖາມ..."):
            response = requests.post(
                f"{API_URL}/api/chat",
                json={
                    "message": user_input,
                    "conversation_history": st.session_state.conversation_history
                },
                timeout=600  # ໃຫ້ເວລາ 10 ນາທີ
            )
            
            if response.status_code == 200:
                data = response.json()
                ai_response = data.get('response', '')
                sentiment = data.get('sentiment', {})
                
                # Format assistant message with sentiment data (ໃຊ້ຮູບແບບໃໝ່)
                formatted_response = format_assistant_message(ai_response, sentiment)
                
                # Add assistant message to chat
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': formatted_response
                })
                
                # Update conversation history
                st.session_state.conversation_history.append({
                    'customer': user_input,
                    'sentiment': sentiment
                })
                
                st.rerun()
            else:
                error_msg = f"ເກີດຂໍ້ຜິດພາດໃນການເຊື່ອມຕໍ່ API (Status: {response.status_code})"
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': f'<div class="message-content" style="color: #ef4444;">❌ {error_msg}</div>'
                })
                st.rerun()
                
    except requests.exceptions.Timeout:
        st.session_state.messages.append({
            'role': 'assistant',
            'content': '<div class="message-content" style="color: #ef4444;">⏱️ ເກີດຂໍ້ຜິດພາດ: API ໃຊ້ເວລານານເກີນໄປ (Timeout)</div>'
        })
        st.rerun()
        
    except requests.exceptions.ConnectionError:
        st.session_state.messages.append({
            'role': 'assistant',
            'content': '<div class="message-content" style="color: #ef4444;">🔌 ເກີດຂໍ້ຜິດພາດ: ບໍ່ສາມາດເຊື່ອມຕໍ່ກັບ API Server<br>ກະລຸນາກວດສອບວ່າ API Server ກຳລັງເປີດຢູ່ທີ່ http://localhost:8000</div>'
        })
        st.rerun()
        
    except Exception as e:
        st.session_state.messages.append({
            'role': 'assistant',
            'content': f'<div class="message-content" style="color: #ef4444;">❌ ເກີດຂໍ້ຜິດພາດ: {str(e)}</div>'
        })
        st.rerun()

# Footer
st.markdown("""
<div class="ltc-footer">
    <p style="margin: 0;">🤖 LTC AI Copilot v1.0 - Claude-style Chat Interface</p>
    <p style="margin: 0.2rem 0 0 0;">Powered by Gemma SEA-LION AI & FastAPI</p>
</div>
""", unsafe_allow_html=True)
