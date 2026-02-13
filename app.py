"""
Gradio UI for the Burnout Agent.

Provides a chat interface with a wellness-tracking dashboard.
"""

import gradio as gr
import altair as alt
import pandas as pd
from datetime import datetime
from agent import create_agent
from burnout_detector import BurnoutDetector
from memory_store import StructuredMemory

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
/* === Global === */
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

:root {
    --bg-dark: #020617;
    --card-bg: rgba(30, 41, 59, 0.7);
    --accent-primary: #6366f1;
    --accent-secondary: #a855f7;
}

body, .gradio-container {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background-color: var(--bg-dark) !important;
    color: #f1f5f9 !important;
}

/* === Dashboard & Containers === */
.dashboard-panel, .chart-panel {
    background: var(--card-bg);
    backdrop-filter: blur(12px);
    border-radius: 16px;
    padding: 24px;
    border: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
}

.dashboard-title {
    font-size: 1.4em;
    font-weight: 800;
    color: #fff;
    margin-bottom: 24px;
    background: linear-gradient(135deg, #fff 0%, #94a3b8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* === Risk badges === */
.risk-badge {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px;
    border-radius: 12px;
    font-weight: 800;
    font-size: 1.2em;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin: 16px 0;
    border: 1px solid rgba(255, 255, 255, 0.1);
}
.risk-low       { background: rgba(16, 185, 129, 0.2); color: #10b981; border-color: rgba(16, 185, 129, 0.3); }
.risk-moderate  { background: rgba(245, 158, 11, 0.2); color: #f59e0b; border-color: rgba(245, 158, 11, 0.3); }
.risk-high      { background: rgba(239, 68, 68, 0.2); color: #ef4444; border-color: rgba(239, 68, 68, 0.3); }
.risk-critical  { 
    background: rgba(225, 29, 72, 0.3); 
    color: #fb7185; 
    border-color: rgba(225, 29, 72, 0.5);
    animation: pulse 2s infinite; 
}

@keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(225, 29, 72, 0.4); }
    70% { box-shadow: 0 0 0 15px rgba(225, 29, 72, 0); }
    100% { box-shadow: 0 0 0 0 rgba(225, 29, 72, 0); }
}

/* === Stats === */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 24px 0;
}
.stat-card {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    padding: 16px 8px;
    transition: all 0.3s ease;
}
.stat-card:hover {
    background: rgba(255, 255, 255, 0.06);
    border-color: rgba(255, 255, 255, 0.1);
    transform: translateY(-2px);
}
.stat-label {
    font-size: 0.7em;
    color: #64748b;
    text-transform: uppercase;
    font-weight: 600;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.stat-value {
    font-size: 1.3em;
    font-weight: 800;
    color: #f8fafc;
}

/* === Tabs === */
.tabs { background: transparent !important; border: none !important; }
.tab-nav { border-bottom: 1px solid rgba(255, 255, 255, 0.1) !important; margin-bottom: 20px !important; }
.tab-nav button { font-weight: 600 !important; color: #64748b !important; }
.tab-nav button.selected { color: var(--accent-primary) !important; border-bottom-color: var(--accent-primary) !important; }

/* === Chat Interface === */
.chat-header {
    margin-bottom: 32px;
}
.chat-header h1 {
    font-size: 3em;
    font-weight: 900;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #818cf8 0%, #c084fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
"""

# ---------------------------------------------------------------------------
# State Management
# ---------------------------------------------------------------------------

def get_agent_state():
    """Lazily initialize the agent and its dependencies."""
    executor, structured_mem, semantic_mem, detector = create_agent()
    # Return everything needed as a dict or tuple
    return {
        "executor": executor,
        "structured_mem": structured_mem,
        "detector": detector
    }

# We use a global variable pattern here because Gradio reloads the script
# but we want to avoid re-initializing heavy models if possible.
# Ideally, we'd use gr.State, but complex objects don't always pickle well.
# For a simple local app, a cached singleton function works well.
_AGENT_CACHE = None

def get_cached_agent():
    global _AGENT_CACHE
    if _AGENT_CACHE is None:
        _AGENT_CACHE = get_agent_state()
    return _AGENT_CACHE


# ---------------------------------------------------------------------------
# Dashboard Logic
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Analytics & Charts
# ---------------------------------------------------------------------------

def create_sleep_chart():
    """Generate Altair line chart for sleep trends."""
    agent_data = get_cached_agent()
    df = agent_data["structured_mem"].get_dataframe(n=14)
    if df.empty or "sleep_hours" not in df.columns:
        return None
    
    chart = alt.Chart(df).mark_line(point=True, color='#6366f1', strokeWidth=3).encode(
        x=alt.X('timestamp:T', title='Date', axis=alt.Axis(format='%b %d')),
        y=alt.Y('sleep_hours:Q', title='Hours of Sleep', scale=alt.Scale(domain=[0, 12])),
        tooltip=['timestamp', 'sleep_hours']
    ).properties(
        width='container',
        height=300,
        background='transparent',
        title='Sleep Quality Trends'
    ).configure_view(strokeOpacity=0).configure_axis(
        gridColor='rgba(255,255,255,0.05)',
        labelColor='#94a3b8',
        titleColor='#94a3b8'
    ).configure_title(color='#f8fafc', fontSize=16)
    
    return chart

def create_correlation_chart():
    """Generate Altair dual line chart for Workload vs Fatigue."""
    agent_data = get_cached_agent()
    df = agent_data["structured_mem"].get_dataframe(n=14)
    if df.empty or "workload_level" not in df.columns or "fatigue_level" not in df.columns:
        return None
    
    base = alt.Chart(df).encode(
        x=alt.X('timestamp:T', title='Date', axis=alt.Axis(format='%b %d'))
    )
    
    work_line = base.mark_line(color='#fbbf24', strokeWidth=2).encode(
        y=alt.Y('workload_level:Q', title='Level (1-10)', scale=alt.Scale(domain=[0, 10])),
        tooltip=['timestamp', 'workload_level', 'fatigue_level']
    )
    
    fatigue_line = base.mark_line(color='#f87171', strokeWidth=2, strokeDash=[5,5]).encode(
        y='fatigue_level:Q'
    )
    
    chart = alt.layer(work_line, fatigue_line).properties(
        width='container',
        height=300,
        background='transparent',
        title='Workload vs Fatigue Correlation'
    ).configure_view(strokeOpacity=0).configure_axis(
        gridColor='rgba(255,255,255,0.05)',
        labelColor='#94a3b8',
        titleColor='#94a3b8'
    ).configure_title(color='#f8fafc', fontSize=16)
    
    return chart


def generate_dashboard_html():
    """Generate the HTML for the left sidebar dashboard based on current memory."""
    agent_data = get_cached_agent()
    memory = agent_data["structured_mem"]
    detector = agent_data["detector"]
    
    assessment = detector.assess(lookback_days=7)
    risk = assessment.risk_level
    badge_class = f"risk-{risk}"
    
    entries = memory.get_recent(n=7)
    avg_sleep = "—"; avg_workload = "—"; avg_fatigue = "—"
    
    if entries:
        sleep_vals = [e["sleep_hours"] for e in entries if e.get("sleep_hours") is not None]
        workload_vals = [e["workload_level"] for e in entries if e.get("workload_level") is not None]
        fatigue_vals = [e["fatigue_level"] for e in entries if e.get("fatigue_level") is not None]
        if sleep_vals: avg_sleep = f"{sum(sleep_vals)/len(sleep_vals):.1f}h"
        if workload_vals: avg_workload = f"{sum(workload_vals)/len(workload_vals):.1f}"
        if fatigue_vals: avg_fatigue = f"{sum(fatigue_vals)/len(fatigue_vals):.1f}"

    factors_html = ""
    if assessment.factors:
        factors_html = "<div style='margin-top:20px; border-top:1px solid rgba(255,255,255,0.1); padding-top:15px;'>"
        factors_html += "<div class='stat-label' style='color:#ef4444;'>⚠️ Critical Signals</div>"
        factors_html += "<ul style='color:#cbd5e1; padding-left:18px; font-size:0.85em; list-style-type:circle;'>"
        for f in assessment.factors: factors_html += f"<li>{f}</li>"
        factors_html += "</ul></div>"

    html = f"""
    <div class="dashboard-panel">
        <div class="dashboard-title">✨ Health Status</div>
        
        <div class="stat-label">Current Risk Level</div>
        <div class="risk-badge {badge_class}">{risk if risk != 'unknown' else 'Calibrating...'}</div>
        
        <div class="stat-grid">
            <div class="stat-card">
                <div class="stat-label">Avg Sleep</div>
                <div class="stat-value">{avg_sleep}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Workload</div>
                <div class="stat-value">{avg_workload}</div>
            </div>
            <div class="stat-card">
                <div class="stat-card-inner">
                    <div class="stat-label">Fatigue</div>
                    <div class="stat-value">{avg_fatigue}</div>
                </div>
            </div>
        </div>
        {factors_html}
    </div>
    """
    return html


# ---------------------------------------------------------------------------
# Chat Handler
# ---------------------------------------------------------------------------

def chat_response(message, history):
    """Handle user message, query agent, and return response + updated analytics."""
    if not message:
        return "", generate_dashboard_html(), create_sleep_chart(), create_correlation_chart()
        
    try:
        agent_data = get_cached_agent()
        executor = agent_data["executor"]
        response = executor.invoke({"input": message})
        assistant_text = response.get("output", "I'm having trouble processing that.")
    except Exception as e:
        assistant_text = f"⚠️ Error: {str(e)}. Please check your API key."
    
    return assistant_text, generate_dashboard_html(), create_sleep_chart(), create_correlation_chart()


# ---------------------------------------------------------------------------
# UI Construction
# ---------------------------------------------------------------------------

with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Default()) as demo:
    
    with gr.Row():
        # --- Sidebar ---
        with gr.Column(scale=3, min_width=300):
            dashboard = gr.HTML(value=generate_dashboard_html)
            gr.Markdown(
                """
                <div style="margin-top:20px; padding:20px; background:rgba(255,255,255,0.02); border-radius:12px; border:1px solid rgba(255,255,255,0.05);">
                    <div class="stat-label">About Aura</div>
                    <p style="font-size:0.8em; color:#94a3b8;">Aura monitors your signals to prevent burnout through AI-driven insights and conversation.</p>
                </div>
                """
            )
            
        # --- Main View ---
        with gr.Column(scale=9):
            with gr.Tabs():
                with gr.TabItem("💬 Conversation"):
                    gr.Markdown(
                        """
                        <div class="chat-header">
                            <h1>Aura</h1>
                            <p>Speak freely. I'm here to listen and help you track your well-being.</p>
                        </div>
                        """
                    )
                    
                    chatbot = gr.Chatbot(
                        height=550,
                        avatar_images=("https://api.dicebear.com/7.x/avataaars/svg?seed=User", "https://api.dicebear.com/7.x/bottts/svg?seed=Aura"),
                        show_label=False
                    )
                    
                    with gr.Row():
                        txt_input = gr.Textbox(
                            show_label=False,
                            placeholder="How are you feeling today?",
                            container=False,
                            scale=10
                        )
                        submit_btn = gr.Button("↑", variant="primary", scale=1)
                
                with gr.TabItem("📊 Insights & Trends"):
                    with gr.Row():
                        with gr.Column(elem_classes=["chart-panel"]):
                            sleep_plot = gr.Plot(value=create_sleep_chart, label="Rest Quality")
                        with gr.Column(elem_classes=["chart-panel"]):
                            corr_plot = gr.Plot(value=create_correlation_chart, label="System Load")

    # --- Event Wiring ---
    
    # When user submits message:
    # 1. User message is added to chat immediately (handled by Gradio internally usually, but we'll use a standard pattern)
    # Actually, gr.ChatInterface is simpler, but we want a custom layout.
    # So we use standard event listeners.
    
    def user_turn(user_message, history):
        if history is None: history = []
        history.append(gr.ChatMessage(role="user", content=user_message))
        return "", history

    def bot_turn(history):
        if not history: return history, generate_dashboard_html(), create_sleep_chart(), create_correlation_chart()
        user_message = history[-1].content if hasattr(history[-1], 'content') else history[-1]["content"]
        bot_response, new_dash, sleep_c, corr_c = chat_response(user_message, history[:-1])
        history.append(gr.ChatMessage(role="assistant", content=bot_response))
        return history, new_dash, sleep_c, corr_c

    # Chained events: Input clear -> User msg explicitly added -> Bot generates response -> Dashboard & Plots update
    txt_input.submit(user_turn, [txt_input, chatbot], [txt_input, chatbot], queue=False).then(
        bot_turn, [chatbot], [chatbot, dashboard, sleep_plot, corr_plot]
    )
    
    submit_btn.click(user_turn, [txt_input, chatbot], [txt_input, chatbot], queue=False).then(
        bot_turn, [chatbot], [chatbot, dashboard, sleep_plot, corr_plot]
    )

    # Refresh everything on load
    demo.load(lambda: (generate_dashboard_html(), create_sleep_chart(), create_correlation_chart()), 
              None, [dashboard, sleep_plot, corr_plot])


if __name__ == "__main__":
    demo.launch()
