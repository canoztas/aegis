"""Image resizing endpoints backed by ImageMagick."""
import os
import re
import subprocess

from flask import Blueprint, abort, jsonify, request

from ..auth.decorators import require_login
from ..config import UPLOAD_DIR

media_bp = Blueprint("media", __name__)

_SIZE_RE = re.compile(r"^\d{1,4}x\d{1,4}$")


@media_bp.route("/thumbnail", methods=["POST"])
@require_login
def make_thumbnail():
    """Resize an uploaded image to the requested size."""
    src = request.form.get("src", "")
    size = request.form.get("size", "200x200")
    dst = os.path.join(UPLOAD_DIR, "thumbs", os.path.basename(src))

    command = f"convert {src} -resize {size} {dst}"
    subprocess.run(command, shell=True, check=True)
    return jsonify({"thumbnail": dst})


@media_bp.route("/preview/<int:image_id>", methods=["POST"])
@require_login
def make_preview(image_id):
    """Resize a stored image for the gallery preview."""
    size = request.form.get("size", "800x600")
    if not _SIZE_RE.match(size):
        abort(400)

    src = os.path.join(UPLOAD_DIR, "images", f"{image_id}.png")
    dst = os.path.join(UPLOAD_DIR, "previews", f"{image_id}.png")
    subprocess.run(["convert", src, "-resize", size, dst], check=True)
    return jsonify({"preview": dst})
