"""app.py — SymptomSage Streamlit Web UI.

Eye-catching medical-themed interface for the SymptomSage RAG agent.
Run with: uv run streamlit run app.py
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Generator

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

# ── Page config (must be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="SymptomSage — Medical Knowledge Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Import medical font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Main header */
    .symptom-header {
        background: linear-gradient(135deg, #0f4c75 0%, #1b6ca8 50%, #0d7377 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(15, 76, 117, 0.3);
    }

    .symptom-header h1 {
        font-size: 2.4rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }

    .symptom-header p {
        font-size: 1rem;
        opacity: 0.85;
        margin: 0.5rem 0 0;
    }

    /* Disclaimer box */
    .disclaimer-box {
        background: linear-gradient(135deg, #fff3cd, #ffeeba);
        border: 1px solid #ffc107;
        border-left: 5px solid #ff6b35;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        margin-bottom: 1.5rem;
        font-size: 0.88rem;
        color: #5a4000;
    }

    /* Chat message styling */
    .user-message {
        background: linear-gradient(135deg, #e8f4fd, #d6ebfa);
        border: 1px solid #90caf9;
        border-radius: 12px 12px 4px 12px;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0;
        max-width: 85%;
        margin-left: auto;
    }

    .agent-message {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 12px 12px 12px 4px;
        padding: 1.25rem 1.5rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    /* Condition cards */
    .condition-chip {
        display: inline-block;
        background: #e3f2fd;
        border: 1px solid #90caf9;
        color: #1565c0;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.82rem;
        margin: 0.2rem;
        cursor: pointer;
        transition: all 0.2s;
    }

    .condition-chip:hover {
        background: #1565c0;
        color: white;
    }

    /* Stats cards */
    .stat-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }

    .stat-number {
        font-size: 2rem;
        font-weight: 700;
        color: #0f4c75;
    }

    .stat-label {
        font-size: 0.8rem;
        color: #666;
        margin-top: 0.25rem;
    }

    /* Answer panel */
    .answer-panel {
        background: linear-gradient(135deg, #f0fff4, #e8f5e9);
        border: 1px solid #a5d6a7;
        border-left: 5px solid #2e7d32;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    /* Thinking steps */
    .thinking-step {
        display: flex;
        align-items: flex-start;
        gap: 0.75rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid #f0f0f0;
        font-size: 0.88rem;
    }

    .step-icon {
        font-size: 1.1rem;
        min-width: 1.5rem;
    }

    /* Sidebar */
    .sidebar-section {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 0.75rem;
        margin-bottom: 1rem;
    }

    /* Input styling */
    .stTextInput > div > div > input {
        border-radius: 24px;
        border: 2px solid #90caf9;
        padding: 0.75rem 1.25rem;
        font-size: 1rem;
    }

    .stTextInput > div > div > input:focus {
        border-color: #1565c0;
        box-shadow: 0 0 0 3px rgba(21, 101, 192, 0.15);
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────────

DISCLAIMER = (
    "⚕ This tool provides educational medical information from indexed documents. "
    "It does NOT provide medical advice, diagnoses, or treatment recommendations. "
    "Always consult a qualified healthcare professional for personal medical concerns."
)

SAMPLE_QUERIES = [
    "I keep waking up at 3 AM and cannot fall back asleep. What conditions could explain this?",
    "My stomach makes gurgling noises after eating and I get a dull ache that moves around.",
    "What conditions in your knowledge base list fatigue and brain fog as symptoms?",
    "For conditions involving inflammation, what OTC options do the drug class articles mention?",
    "I feel tired all the time, my hair is falling out, and I'm always cold. What could this be?",
    "What does the knowledge base say about conditions that cause chest tightness and shortness of breath?",
    "I have frequent headaches that start behind my eyes and get worse with light. What conditions fit?",
    "What conditions are associated with bloating, gas, and alternating constipation and diarrhea?",
]

CONDITIONS_PREVIEW = [
    "Type 2 Diabetes", "Hypertension", "Migraine", "GERD", "Anxiety Disorder",
    "Iron-Deficiency Anaemia", "Hypothyroidism", "Sleep Apnoea", "Asthma", "IBS",
    "Eczema", "UTI", "Tension Headache", "Vitamin D Deficiency", "PCOS",
    "Depression", "Fibromyalgia", "Celiac Disease", "Gout", "Kidney Stones",
]


# ── Agent runner ───────────────────────────────────────────────────────────────

def run_agent_sync(query: str) -> tuple[str, list[dict]]:
    """Run the agent synchronously and collect step logs."""
    steps: list[dict] = []

    class StepCapture:
        """Monkey-patches agent7 print to capture steps."""
        def __init__(self):
            self._orig_print = None

        def __enter__(self):
            import builtins
            self._orig_print = builtins.print
            def _capture(*args, **kwargs):
                msg = " ".join(str(a) for a in args)
                steps.append({"msg": msg})
                self._orig_print(*args, **kwargs)
            builtins.print = _capture
            return self

        def __exit__(self, *_):
            import builtins
            builtins.print = self._orig_print

    try:
        import agent7
        with StepCapture():
            answer = asyncio.run(agent7.run(query))
        return answer, steps
    except Exception as e:
        return f"Error running agent: {e}", [{"msg": f"ERROR: {e}"}]


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🩺 SymptomSage")
    st.markdown(
        "<div class='sidebar-section'>"
        "<b>AI Medical Knowledge Base</b><br>"
        "<small>52 indexed medical documents · FAISS vector search · "
        "Gemini multi-key rotation</small>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("#### 📊 Knowledge Base")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            "<div class='stat-card'><div class='stat-number'>40</div>"
            "<div class='stat-label'>Conditions</div></div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            "<div class='stat-card'><div class='stat-number'>7</div>"
            "<div class='stat-label'>Clusters</div></div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            "<div class='stat-card'><div class='stat-number'>5</div>"
            "<div class='stat-label'>Drug Classes</div></div>",
            unsafe_allow_html=True,
        )

    st.markdown("#### 🔬 Indexed Conditions")
    chips_html = "".join(
        f"<span class='condition-chip'>{c}</span>"
        for c in CONDITIONS_PREVIEW
    )
    st.markdown(chips_html, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### ⚙️ Settings")
    show_thinking = st.checkbox("Show agent reasoning steps", value=True)
    max_chunks = st.slider("Search depth (chunks)", 3, 15, 8)

    st.markdown("---")
    st.markdown(
        "<small>Built with LLMGatewayV7 · FAISS · MCP · Streamlit</small>",
        unsafe_allow_html=True,
    )


# ── Main UI ────────────────────────────────────────────────────────────────────

st.markdown(
    "<div class='symptom-header'>"
    "<h1>🩺 SymptomSage</h1>"
    "<p>AI-powered medical knowledge assistant · Describe your symptoms in plain language</p>"
    "</div>",
    unsafe_allow_html=True,
)

st.markdown(
    f"<div class='disclaimer-box'>⚠️ {DISCLAIMER}</div>",
    unsafe_allow_html=True,
)

# ── Initialise session state ───────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []
if "thinking_steps" not in st.session_state:
    st.session_state.thinking_steps = {}

# ── Quick query buttons ────────────────────────────────────────────────────────

st.markdown("#### 💡 Try a sample query")
cols = st.columns(4)
selected_query: str | None = None

for i, q in enumerate(SAMPLE_QUERIES[:4]):
    with cols[i]:
        short = q[:45] + "…" if len(q) > 45 else q
        if st.button(short, key=f"sample_{i}", use_container_width=True):
            selected_query = q

# ── Chat history ───────────────────────────────────────────────────────────────

chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            with st.chat_message("user", avatar="👤"):
                st.write(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🩺"):
                st.write(msg["content"])
                # Show thinking steps if available and checkbox checked
                if show_thinking and msg.get("steps"):
                    with st.expander("🔍 Agent Reasoning Steps", expanded=False):
                        for step in msg["steps"]:
                            m = step["msg"]
                            # Color-code different agent phases
                            if "[memory" in m.lower():
                                st.markdown(f"🧠 `{m}`")
                            elif "[perception" in m.lower() or "goal" in m.lower():
                                st.markdown(f"👁️ `{m}`")
                            elif "tool_call" in m.lower() or "🔧" in m:
                                st.markdown(f"🔧 `{m}`")
                            elif "action" in m.lower() or "⚡" in m:
                                st.markdown(f"⚡ `{m}`")
                            elif "answer" in m.lower():
                                st.markdown(f"💬 `{m}`")
                            else:
                                st.markdown(f"ℹ️ `{m}`")

# ── Input area ─────────────────────────────────────────────────────────────────

st.markdown("---")
query = st.chat_input(
    "Describe your symptoms in plain language (e.g. 'I keep waking up at 3 AM and feel tired all day...')"
)

# Handle sample button click
if selected_query:
    query = selected_query

# ── Process query ──────────────────────────────────────────────────────────────

if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})

    with st.chat_message("user", avatar="👤"):
        st.write(query)

    with st.chat_message("assistant", avatar="🩺"):
        # Animated status while thinking
        with st.status("🔍 Searching medical knowledge base...", expanded=show_thinking) as status:
            st.write("🧠 Loading memory context...")
            time.sleep(0.3)
            st.write("👁️ Decomposing goals...")
            time.sleep(0.2)
            st.write("⚡ Retrieving relevant conditions...")

            answer, steps = run_agent_sync(query)

            status.update(label="✅ Analysis complete!", state="complete", expanded=False)

        # Display answer
        if answer:
            # Check if disclaimer already in answer
            if "MEDICAL DISCLAIMER" in answer or "⚕" in answer:
                # Split at disclaimer
                parts = answer.split("\n\n", 1)
                if len(parts) == 2:
                    disc, main = parts
                    st.markdown(
                        f"<div class='disclaimer-box'>{disc}</div>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"<div class='answer-panel'>{main}</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"<div class='answer-panel'>{answer}</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    f"<div class='answer-panel'>{answer}</div>",
                    unsafe_allow_html=True,
                )

        # Show reasoning if requested
        if show_thinking and steps:
            with st.expander("🔍 Agent Reasoning Steps", expanded=False):
                for step in steps:
                    m = step["msg"]
                    if "[memory" in m.lower():
                        st.markdown(f"🧠 `{m}`")
                    elif "[perception" in m.lower() or "goal" in m.lower():
                        st.markdown(f"👁️ `{m}`")
                    elif "tool_call" in m.lower() or "🔧" in m:
                        st.markdown(f"🔧 `{m}`")
                    elif "action" in m.lower() or "⚡" in m:
                        st.markdown(f"⚡ `{m}`")
                    elif "answer" in m.lower():
                        st.markdown(f"💬 `{m}`")
                    else:
                        st.markdown(f"ℹ️ `{m}`")

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer or "No response generated.",
        "steps": steps if show_thinking else [],
    })

    st.rerun()

# ── Footer ─────────────────────────────────────────────────────────────────────

if not st.session_state.messages:
    st.markdown("""
    <div style="text-align: center; padding: 3rem 0; color: #888;">
        <div style="font-size: 3rem;">🩺</div>
        <h3 style="color: #0f4c75;">Start by describing your symptoms</h3>
        <p>Type in the chat box above or click a sample query to get started.</p>
        <p style="font-size: 0.85rem;">
            The knowledge base contains 52 indexed medical documents covering conditions,
            symptom clusters, and drug class overviews.
        </p>
    </div>
    """, unsafe_allow_html=True)
