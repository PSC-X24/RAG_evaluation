"""Augmentation area barrel: HyDE, proposition extraction, reference resolution.

Prefer explicit modules (e.g. ``src.components.augmentation.hyde.hyde``) when policy
requires the deepest import path."""

from .hyde import HyDE
from .propositions import PropositionExtractor
from .reference_resolver import ReferenceResolver

__all__ = ["HyDE", "PropositionExtractor", "ReferenceResolver"]
