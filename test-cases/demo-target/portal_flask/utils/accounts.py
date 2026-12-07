"""Account storage helpers (in-memory stand-in for the user table)."""

_USERS = {
    1: {"name": "root", "role": "admin"},
    2: {"name": "dana", "role": "member"},
}


def delete(user_id):
    _USERS.pop(user_id, None)


def set_role(user_id, role):
    if user_id in _USERS:
        _USERS[user_id]["role"] = role
