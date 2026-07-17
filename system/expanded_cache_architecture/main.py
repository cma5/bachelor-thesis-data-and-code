import logging
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI

from . import config
from .chat import router as chat_router
from .intents import backfill_normalized_questions
from .mcp_routes import router as mcp_router


def configure_logging() -> Path:
    log_file = (
        Path(config.LOG_FILE)
        if config.LOG_FILE
        else config.LOG_DIR / f"app-{datetime.now():%Y%m%d-%H%M%S}.log"
    )
    log_file.parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(config.LOG_LEVEL)

    if not root_logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        root_logger.addHandler(stream_handler)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    return log_file


log_file = configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI()
app.include_router(chat_router)
app.include_router(mcp_router)


@app.on_event("startup")
def migrate_exact_match_keys() -> None:
    logger.info("writing logs to %s", log_file)
    backfill_normalized_questions()
