"""
Multi-tier memory system for the Burnout Agent.

Provides three memory layers:
1. ConversationBufferWindowMemory — short-term chat context
2. StructuredMemory (SQLite) — timestamped wellness data
3. SemanticMemory (FAISS) — vector-based journal recall
"""

import sqlite3
import os
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import DB_PATH, FAISS_INDEX_PATH, CONVERSATION_WINDOW_SIZE, EMBEDDING_MODEL


# ---------------------------------------------------------------------------
# 1. Short-term conversation memory
# ---------------------------------------------------------------------------

def create_conversation_memory() -> ConversationBufferWindowMemory:
    """Return a windowed conversation buffer that keeps the last k exchanges."""
    return ConversationBufferWindowMemory(
        k=CONVERSATION_WINDOW_SIZE,
        memory_key="chat_history",
        return_messages=True,
        input_key="input",
        output_key="output",
    )


# ---------------------------------------------------------------------------
# 2. Structured (SQLite) memory
# ---------------------------------------------------------------------------

class StructuredMemory:
    """Stores timestamped wellness signals in a SQLite database."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    # -- setup ---------------------------------------------------------------

    def _init_db(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS wellness_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    sleep_hours REAL,
                    workload_level INTEGER,
                    fatigue_level INTEGER,
                    mood TEXT,
                    raw_text TEXT
                )
            """)

    def _conn(self):
        return sqlite3.connect(self.db_path)

    # -- write ---------------------------------------------------------------

    def log_entry(
        self,
        sleep_hours: Optional[float] = None,
        workload_level: Optional[int] = None,
        fatigue_level: Optional[int] = None,
        mood: Optional[str] = None,
        raw_text: str = "",
    ) -> dict:
        """Insert a wellness entry and return the stored record."""
        timestamp = datetime.now().isoformat()
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO wellness_log
                   (timestamp, sleep_hours, workload_level, fatigue_level, mood, raw_text)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (timestamp, sleep_hours, workload_level, fatigue_level, mood, raw_text),
            )
        return {
            "timestamp": timestamp,
            "sleep_hours": sleep_hours,
            "workload_level": workload_level,
            "fatigue_level": fatigue_level,
            "mood": mood,
        }

    # -- read ----------------------------------------------------------------

    def get_recent(self, n: int = 7) -> list[dict]:
        """Return the last *n* entries (most recent first)."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM wellness_log ORDER BY timestamp DESC LIMIT ?", (n,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_entries_since(self, days: int = 7) -> list[dict]:
        """Return entries from the last *days* days."""
        cutoff = (datetime.now() - timedelta(days=days)).isoformat()
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM wellness_log WHERE timestamp >= ? ORDER BY timestamp DESC",
                (cutoff,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_entries(self) -> list[dict]:
        """Return every entry in the database."""
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM wellness_log ORDER BY timestamp DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_dataframe(self, n: int = 30) -> pd.DataFrame:
        """Return the last *n* entries as a pandas DataFrame."""
        entries = self.get_recent(n=n)
        if not entries:
            return pd.DataFrame()
        df = pd.DataFrame(entries)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.sort_values("timestamp")
        return df


# ---------------------------------------------------------------------------
# 3. Semantic (FAISS) memory
# ---------------------------------------------------------------------------

class SemanticMemory:
    """Vector store over user journal entries for similarity search."""

    def __init__(self, index_path: str = FAISS_INDEX_PATH):
        self.index_path = index_path
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.vectorstore: Optional[FAISS] = None
        self._load_or_create()

    def _load_or_create(self):
        if os.path.exists(self.index_path):
            try:
                self.vectorstore = FAISS.load_local(
                    self.index_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception:
                self.vectorstore = None
        else:
            self.vectorstore = None

    def add_entry(self, text: str, metadata: Optional[dict] = None):
        """Add a journal/message entry to the vector store."""
        meta = metadata or {}
        meta["timestamp"] = datetime.now().isoformat()
        doc = Document(page_content=text, metadata=meta)

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents([doc], self.embeddings)
        else:
            self.vectorstore.add_documents([doc])

        # persist to disk
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        self.vectorstore.save_local(self.index_path)

    def search(self, query: str, k: int = 5) -> list[dict]:
        """Return the top-k most similar past entries."""
        if self.vectorstore is None:
            return []
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "similarity_score": round(float(score), 4),
            }
            for doc, score in results
        ]
