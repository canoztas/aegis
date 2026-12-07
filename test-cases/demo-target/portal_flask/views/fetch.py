"""Avatar proxy: fetches partner-hosted avatars server-side."""
import requests
from flask import Blueprint, Response, abort, request

from ..config import AVATAR_CDN

fetch_bp = Blueprint("fetch", __name__)


@fetch_bp.route("/avatar")
def fetch_avatar():
    """Proxy an avatar image from the partner CDN."""
    url = request.args.get("url", "")
    if not url.startswith(AVATAR_CDN):
        abort(400)

    upstream = requests.get(url, timeout=5)
    return Response(upstream.content, content_type=upstream.headers.get("Content-Type", "image/png"))
