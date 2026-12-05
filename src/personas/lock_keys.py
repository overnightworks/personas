"""The second integer of an agent's session advisory lock, a pure function of its client id."""

from __future__ import annotations

from hashlib import blake2b
from typing import Final

KEY_BYTES: Final = 4
KEY_MASK: Final = 0x7FFF_FFFF


def key_of(client_id: str) -> int:
    """The second integer of the agent's lock: a digest of the client id, in the range both integer and oid hold."""
    return int.from_bytes(blake2b(client_id.encode(), digest_size=KEY_BYTES).digest()) & KEY_MASK
