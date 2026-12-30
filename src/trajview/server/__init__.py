"""Zero-dependency HTTP server and TVF1/TVB1 binary protocol for TrajView."""

from .app import TrajViewHTTPServer, TrajViewRequestHandler, create_server
from .protocol import (
    MAGIC_BATCH,
    MAGIC_FRAME,
    decode_batch,
    decode_frame,
    encode_batch,
    encode_frame,
)
from .state import TrajectoryState

__all__ = [
    "MAGIC_BATCH",
    "MAGIC_FRAME",
    "TrajViewHTTPServer",
    "TrajViewRequestHandler",
    "TrajectoryState",
    "create_server",
    "decode_batch",
    "decode_frame",
    "encode_batch",
    "encode_frame",
]
