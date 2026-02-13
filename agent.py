"""
LangChain conversational agent for the Burnout Agent.

Wires together the LLM, tools, and memory layers into a single
agent that the Streamlit UI can call.
"""

import json
import os
from typing import Optional

from langchain_mistralai import ChatMistralAI
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool

from config import MISTRAL_API_KEY, MISTRAL_MODEL
from memory_store import StructuredMemory, SemanticMemory, create_conversation_memory
from signal_extractor import SignalExtractor
from burnout_detector import BurnoutDetector


# ---------------------------------------------------------------------------
# Prompt loading
# ---------------------------------------------------------------------------

def load_prompt(filename: str) -> str:
    path = os.path.join(os.path.dirname(__file__), "prompts", filename)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

SYSTEM_PROMPT = load_prompt("agent_system.txt")
USER_PROMPT_TEMPLATE = load_prompt("agent_user.txt")


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

def create_tools(
    structured_memory: StructuredMemory,
    semantic_memory: SemanticMemory,
    signal_extractor: SignalExtractor,
    burnout_detector: BurnoutDetector,
):
    """Build the set of LangChain tools the agent can use."""

    @tool
    def log_wellness_data(user_message: str) -> str:
        """Extract and log wellness signals (sleep, workload, fatigue, mood) from the user's message.
        Call this whenever the user mentions anything about how they slept, how busy they are,
        how tired they feel, or their general mood."""
        signals = signal_extractor.extract(user_message)

        has_signal = any(v is not None for v in signals.values())
        if not has_signal:
            return "No specific wellness signals detected in this message."

        entry = structured_memory.log_entry(
            sleep_hours=signals.get("sleep_hours"),
            workload_level=signals.get("workload_level"),
            fatigue_level=signals.get("fatigue_level"),
            mood=signals.get("mood"),
            raw_text=user_message,
        )

        # Also store in semantic memory for future recall
        semantic_memory.add_entry(user_message, metadata=signals)

        parts = []
        if signals.get("sleep_hours") is not None:
            parts.append(f"Sleep: {signals['sleep_hours']}h")
        if signals.get("workload_level") is not None:
            parts.append(f"Workload: {signals['workload_level']}/10")
        if signals.get("fatigue_level") is not None:
            parts.append(f"Fatigue: {signals['fatigue_level']}/10")
        if signals.get("mood"):
            parts.append(f"Mood: {signals['mood']}")

        return f"Logged: {', '.join(parts)} at {entry['timestamp']}"

    @tool
    def check_burnout_risk(lookback_days: int = 7) -> str:
        """Analyze recent wellness data to assess burnout risk level.
        Call this when the user asks about their burnout status, or after logging several entries."""
        assessment = burnout_detector.assess(lookback_days=lookback_days)
        return assessment.summary()

    @tool
    def recall_past_entries(query: str) -> str:
        """Search past wellness entries by semantic similarity.
        Use this when the user asks about past patterns, e.g., 'how have I been sleeping?'"""
        results = semantic_memory.search(query, k=5)
        if not results:
            return "No past entries found yet. Keep sharing how you're doing and I'll build up your history!"

        lines = ["Here are the most relevant past entries:\n"]
        for i, r in enumerate(results, 1):
            meta = r["metadata"]
            timestamp = meta.get("timestamp", "unknown time")
            lines.append(f"{i}. [{timestamp}] \"{r['content'][:120]}...\"")
            detail_parts = []
            if meta.get("sleep_hours") is not None:
                detail_parts.append(f"Sleep: {meta['sleep_hours']}h")
            if meta.get("workload_level") is not None:
                detail_parts.append(f"Workload: {meta['workload_level']}/10")
            if meta.get("fatigue_level") is not None:
                detail_parts.append(f"Fatigue: {meta['fatigue_level']}/10")
            if meta.get("mood"):
                detail_parts.append(f"Mood: {meta['mood']}")
            if detail_parts:
                lines.append(f"   → {', '.join(detail_parts)}")
        return "\n".join(lines)

    @tool
    def get_recent_trends(num_entries: int = 7) -> str:
        """Retrieve the most recent structured wellness entries.
        Use this to discuss concrete numbers and trends with the user."""
        entries = structured_memory.get_recent(n=num_entries)
        if not entries:
            return "No entries recorded yet."

        lines = [f"Last {len(entries)} wellness entries:\n"]
        for e in entries:
            parts = [f"📅 {e['timestamp'][:16]}"]
            if e.get("sleep_hours") is not None:
                parts.append(f"😴 Sleep: {e['sleep_hours']}h")
            if e.get("workload_level") is not None:
                parts.append(f"💼 Workload: {e['workload_level']}/10")
            if e.get("fatigue_level") is not None:
                parts.append(f"😮‍💨 Fatigue: {e['fatigue_level']}/10")
            if e.get("mood"):
                parts.append(f"🎭 Mood: {e['mood']}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)

    return [log_wellness_data, check_burnout_risk, recall_past_entries, get_recent_trends]


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def create_agent(
    structured_memory: Optional[StructuredMemory] = None,
    semantic_memory: Optional[SemanticMemory] = None,
):
    """Construct and return an AgentExecutor ready to handle user messages."""

    # Initialize components
    if structured_memory is None:
        structured_memory = StructuredMemory()
    if semantic_memory is None:
        semantic_memory = SemanticMemory()

    signal_extractor = SignalExtractor()
    burnout_detector = BurnoutDetector(structured_memory)
    conversation_memory = create_conversation_memory()

    # LLM
    llm = ChatMistralAI(
        model=MISTRAL_MODEL,
        api_key=MISTRAL_API_KEY,
        temperature=0.7,
    )

    # Tools
    tools = create_tools(structured_memory, semantic_memory, signal_extractor, burnout_detector)

    # Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", USER_PROMPT_TEMPLATE),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    # Agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        memory=conversation_memory,
        verbose=False,
        handle_parsing_errors=True,
        max_iterations=5,
    )

    return executor, structured_memory, semantic_memory, burnout_detector
