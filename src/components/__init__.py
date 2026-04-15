"""Pluggable implementations (chunking, embedding, inference, retrieval, augmentation).

There is **no** public API at this package root: do not ``from src.components import …``.
Import from a subarea module, e.g. ``src.components.inference.llm_client``, or use the
subpackage ``__init__`` when that area intentionally re-exports symbols
(``from src.components.chunking import BaselineChunker``).

``core`` holds interfaces and domain models; ``components`` holds concrete implementations.
See CONTRIBUTING.md.
"""
