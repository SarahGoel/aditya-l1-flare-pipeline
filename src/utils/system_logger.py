import os
import logging
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path

_logger_lock = threading.Lock()
_global_logger = None

def setup_logger(log_file: str = "logs/app_metrics.log", level: int = logging.INFO) -> logging.Logger:
    """
    Initializes and returns a thread-safe, centralized logging instance.
    Implements file rotation to prevent disk space exhaustion from continuous telemetry parsing.
    """
    global _global_logger
    
    with _logger_lock:
        if _global_logger is not None:
            return _global_logger
        
        # Resolve absolute log path and generate parent directories
        log_path = Path(log_file).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger = logging.getLogger("BAH26_AdityaL1_Pipeline")
        logger.setLevel(level)
        logger.propagate = False  # Prevent dual streaming into root logs
        
        # Production standard log format containing precise temporal stamps
        log_format = logging.Formatter(
            fmt='[%(asctime)s] [%(levelname)s] [%(threadName)s] [%(filename)s:%(lineno)d]: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Thread-safe file rotating engine (10MB limit per log chunk, keeps 5 historical logs)
        file_handler = RotatingFileHandler(
            filename=log_path, 
            maxBytes=10 * 1024 * 1024, 
            backupCount=5, 
            encoding='utf-8'
        )
        file_handler.setFormatter(log_format)
        logger.addHandler(file_handler)
        
        # Concurrent stdout handler for tracking live execution state
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(log_format)
        logger.addHandler(console_handler)
        
        _global_logger = logger
        return _global_logger