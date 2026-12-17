"""Small logging setup used by the API and command-line scripts."""

import logging


def configure_logging() -> None:
    """Configure readable application logs without exposing document contents."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
