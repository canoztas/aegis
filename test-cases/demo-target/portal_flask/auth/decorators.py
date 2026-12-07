"""Access-control decorators for portal views."""
from functools import wraps

from flask import abort, session


def require_login(view):
    """Allow the request only when a user is signed in."""
    @wraps(view)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            abort(401)
        return view(*args, **kwargs)
    return wrapper


def require_role(role):
    """Allow the request only when the signed-in user holds ``role``."""
    def decorator(view):
        @wraps(view)
        def wrapper(*args, **kwargs):
            if "user_id" not in session:
                abort(401)
            if session.get("role") != role:
                abort(403)
            return view(*args, **kwargs)
        return wrapper
    return decorator
