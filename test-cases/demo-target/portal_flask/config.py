"""Configuration for the partner portal."""
import os

SECRET_KEY = "portal-dev-secret-0000-change-me"
UPLOAD_DIR = os.environ.get("PORTAL_UPLOAD_DIR", "/srv/portal/uploads")
AVATAR_CDN = "https://cdn.partner.example"
