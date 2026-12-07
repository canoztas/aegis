"""Pages rendered from inline templates."""
from flask import Blueprint, render_template_string, request, session

render_bp = Blueprint("render", __name__)

WELCOME_TEMPLATE = "<h1>Welcome back, {{ name }}!</h1>"


@render_bp.route("/welcome")
def welcome():
    """Greet the visitor by name."""
    name = request.args.get("name", "guest")
    return render_template_string(WELCOME_TEMPLATE, name=name)


@render_bp.route("/email/preview")
def preview_email():
    """Preview a notification email with a custom subject line."""
    subject = request.args.get("subject", "")
    template = "<h2>" + subject + "</h2><p>Hello {{ user }}, you have a new message.</p>"
    return render_template_string(template, user=session.get("username", "there"))
