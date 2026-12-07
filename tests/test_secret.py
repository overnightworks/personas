"""What the secret type never shows."""

from __future__ import annotations

import secrets

from personas.decision import Token
from personas.secret import Secret


def test_a_secret_shows_nothing_of_itself():
    value = secrets.token_hex(8)
    secret = Secret(value)

    assert value not in repr(secret) + str(secret) + repr(Token(secret, 1.0))
