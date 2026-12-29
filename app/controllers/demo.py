import re
from hashlib import sha256
from hmac import compare_digest
from typing import Annotated

from fastapi import Depends, HTTPException, Request

from app.core.demo import demo_enabled, demo_key


def inspection_owner(request: Request) -> str | None:
    if not demo_enabled():
        return None
    key = request.headers.get("x-visionguard-demo-key", "")
    session = request.headers.get("x-visionguard-demo-session", "")
    if not key.isascii() or not compare_digest(key, demo_key()) or not re.fullmatch(r"[a-f0-9]{64}", session):
        raise HTTPException(status_code=401, detail="Demo session required.")
    return sha256(session.encode("ascii")).hexdigest()


InspectionOwner = Annotated[str | None, Depends(inspection_owner)]


def require_management():
    if demo_enabled():
        raise HTTPException(status_code=404, detail="Not available in the public demo.")
