"""Structured logging utilities for RAG pipeline tracing."""

import json
import logging
from datetime import datetime
from typing import Any, Dict, Optional


class StructuredLogger:
    """Structured logging for pipeline tracing with JSON output.
    
    Provides context-aware logging that tracks pipeline stages and enables
    easy parsing of logs for monitoring and debugging.
    
    Example:
        logger = StructuredLogger("dense_rag", level=logging.INFO)
        logger.set_context({"dataset": "vidore_v3_hr", "k": 5})
        logger.log_event("retrieval_start", query="test")
        logger.log_event("retrieval_complete", chunks_found=10)
    """
    
    def __init__(self, name: str, level: int = logging.INFO):
        """Initialize structured logger.
        
        Args:
            name: Logger name (e.g., "dense_rag", "e2graph", "evaluation")
            level: Logging level (default: INFO)
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.context: Dict[str, Any] = {}
    
    def set_context(self, context: Dict[str, Any]) -> None:
        """Set logging context (e.g., dataset, model, parameters).
        
        Args:
            context: Dictionary of contextual values to include in all log entries
        """
        self.context.update(context)
    
    def clear_context(self) -> None:
        """Clear all context values."""
        self.context.clear()
    
    def log_event(self, event_type: str, level: int = logging.INFO, **kwargs) -> None:
        """Log a structured event.
        
        Args:
            event_type: Type of event (e.g., "retrieval_start", "evaluation_complete")
            level: Logging level for this event
            **kwargs: Event-specific fields
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event": event_type,
            "context": self.context,
            **kwargs,
        }
        self.logger.log(level, json.dumps(log_entry))
    
    def log_exception(
        self,
        exc: Exception,
        level: int = logging.ERROR,
        **kwargs
    ) -> None:
        """Log an exception with context.
        
        Args:
            exc: Exception to log
            level: Logging level (default: ERROR)
            **kwargs: Additional context fields
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event": "exception",
            "exception": str(exc),
            "exception_type": type(exc).__name__,
            "context": self.context,
            **kwargs,
        }
        self.logger.log(level, json.dumps(log_entry))
    
    def log_metric(
        self,
        metric_name: str,
        value: float,
        unit: str = "",
        **kwargs
    ) -> None:
        """Log a performance metric.
        
        Args:
            metric_name: Name of the metric (e.g., "retrieval_latency_ms")
            value: Metric value
            unit: Unit of measurement
            **kwargs: Additional context
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "event": "metric",
            "metric": metric_name,
            "value": value,
            "unit": unit,
            "context": self.context,
            **kwargs,
        }
        self.logger.log(logging.INFO, json.dumps(log_entry))


def setup_structured_logging(name: str, log_file: Optional[str] = None, level: int = logging.INFO) -> StructuredLogger:
    """Setup structured logging with file and console handlers.
    
    Args:
        name: Logger name
        log_file: Optional log file path (if None, console only)
        level: Logging level
    
    Returns:
        Configured StructuredLogger instance
    """
    logger_obj = logging.getLogger(name)
    logger_obj.setLevel(level)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    formatter = logging.Formatter('%(message)s')
    console_handler.setFormatter(formatter)
    logger_obj.addHandler(console_handler)
    
    # File handler (if log_file specified)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger_obj.addHandler(file_handler)
    
    return StructuredLogger(name, level)
