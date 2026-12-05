"""Offline discussion analysis with explicit, evidence-linked results."""

from artifacts.schema import Conversation, Speaker, Utterance

from .ingestion import load_conversations
from .pipeline import analyze
from .reddit import adapt_reddit_thread
from .reports import InsightReport
from .retrieval import EvidenceIndex

__all__ = [
    "Conversation",
    "Speaker",
    "Utterance",
    "InsightReport",
    "EvidenceIndex",
    "analyze",
    "load_conversations",
    "adapt_reddit_thread",
]
