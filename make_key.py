#!/usr/bin/env python3
"""Issue this relay's own keys and store them locally (never printed).

- .relay_api_key : presented by the connect app to the relay
- .agent_api_key : presented only by the Muse session loop to the relay
Neither key grants access to Muse herself; they only authenticate
the two ends of this relay to each other.
"""
import secrets
from pathlib import Path

HERE = Path(__file__).resolve().parent
for name in ("relay", "agent"):
    key = f"{name}-" + secrets.token_urlsafe(32)
    (HERE / f".{name}_api_key").write_text(key + "\n")
print("relay and agent keys written locally (values not printed)")
