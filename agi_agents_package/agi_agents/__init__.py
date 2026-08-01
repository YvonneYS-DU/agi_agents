"""
AGI Agent - A streamlined interface for LangChain AI agent creation.

This package provides a simplified API for creating and managing AI agents
with multi-modal support (text, images, and voice) using LangChain framework.

Author: YvonneYS-Du
Version: 1.0.0
Date: Aug 2025
"""

from .agi_agent import Agents, Contexts, Document
from .audio import Audio

__version__ = "1.0.2"
__all__ = ["Agents", "Contexts", "Document", "Audio"]