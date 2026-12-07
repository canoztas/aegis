"""Account administration endpoints."""
from flask import Blueprint, jsonify

from ..auth.decorators import require_login
from ..utils import accounts

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/users/<int:user_id>", methods=["DELETE"])
@require_login
def delete_user(user_id):
    """Permanently remove a portal account."""
    accounts.delete(user_id)
    return jsonify({"deleted": user_id})


@admin_bp.route("/users/<int:user_id>/role", methods=["PUT"])
@require_login
def promote_user(user_id):
    """Grant the admin role to an account."""
    accounts.set_role(user_id, "admin")
    return jsonify({"user": user_id, "role": "admin"})
