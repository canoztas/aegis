"""Attachment and invoice downloads."""
import os

from flask import Blueprint, abort, request, send_file
from werkzeug.utils import secure_filename

from ..auth.decorators import require_login
from ..config import UPLOAD_DIR

files_bp = Blueprint("files", __name__)


@files_bp.route("/attachments")
@require_login
def download_attachment():
    """Send an uploaded attachment back to the user."""
    filename = request.args.get("name", "")
    path = os.path.join(UPLOAD_DIR, filename)
    return send_file(path)


@files_bp.route("/invoices")
@require_login
def download_invoice():
    """Send a generated invoice PDF back to the user."""
    safe_name = secure_filename(request.args.get("name", ""))
    root = os.path.realpath(os.path.join(UPLOAD_DIR, "invoices"))
    path = os.path.realpath(os.path.join(root, safe_name))
    if os.path.commonpath([root, path]) != root:
        abort(404)
    return send_file(path)
