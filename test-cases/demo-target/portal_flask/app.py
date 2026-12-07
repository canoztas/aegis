"""Partner portal application factory."""
from flask import Flask

from . import config
from .admin.routes import admin_bp
from .views.fetch import fetch_bp
from .views.files import files_bp
from .views.media import media_bp
from .views.render import render_bp


def create_app():
    app = Flask(__name__)
    app.secret_key = config.SECRET_KEY
    app.register_blueprint(admin_bp)
    app.register_blueprint(render_bp)
    app.register_blueprint(fetch_bp)
    app.register_blueprint(files_bp)
    app.register_blueprint(media_bp)
    return app
