"""Admin module for managing API users and keys.

Provides persistent user/key storage (JSON file) and admin operations.
"""

import json
import secrets
import time
from pathlib import Path
from typing import Optional


class UserRecord:
    """A single API user record."""

    def __init__(self, user_id: str, api_key: str, role: str = "user",
                 note: str = "", created_at: float = 0, enabled: bool = True):
        self.user_id = user_id
        self.api_key = api_key
        self.role = role
        self.note = note
        self.created_at = created_at or time.time()
        self.enabled = enabled

    def to_dict(self) -> dict:
        return {
            "user_id": self.user_id,
            "api_key": self.api_key,
            "role": self.role,
            "note": self.note,
            "created_at": self.created_at,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "UserRecord":
        return cls(
            user_id=d["user_id"],
            api_key=d["api_key"],
            role=d.get("role", "user"),
            note=d.get("note", ""),
            created_at=d.get("created_at", 0),
            enabled=d.get("enabled", True),
        )


def generate_api_key(prefix: str = "sk-llmstudio") -> str:
    """Generate a secure random API key."""
    return f"{prefix}-{secrets.token_hex(20)}"


class AdminManager:
    """Manages API users and keys with JSON file persistence."""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self.data_dir / "api_users.json"
        self._users: dict[str, UserRecord] = {}
        self._admin_password: str = "admin"  # Default admin password
        self.load()

    def load(self):
        """Load users from JSON file."""
        if self._db_path.exists():
            with open(self._db_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self._admin_password = data.get("admin_password", "admin")
            for d in data.get("users", []):
                rec = UserRecord.from_dict(d)
                self._users[rec.user_id] = rec
        else:
            # First run: create default admin user
            self._create_default_admin()

    def save(self):
        """Persist users to JSON file."""
        data = {
            "admin_password": self._admin_password,
            "users": [u.to_dict() for u in self._users.values()],
        }
        with open(self._db_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _create_default_admin(self):
        """Create a default admin user on first run."""
        admin = UserRecord(
            user_id="admin",
            api_key=generate_api_key(),
            role="admin",
            note="默认管理员（首次启动自动创建）",
        )
        self._users["admin"] = admin
        self.save()

    # ── Authentication ─────────────────────────────────────

    def verify_admin_password(self, password: str) -> bool:
        """Verify admin dashboard login password."""
        return secrets.compare_digest(password, self._admin_password)

    def change_admin_password(self, old_password: str, new_password: str) -> bool:
        """Change the admin dashboard password."""
        if not self.verify_admin_password(old_password):
            return False
        self._admin_password = new_password
        self.save()
        return True

    def authenticate(self, user_id: str, api_key: str) -> Optional[UserRecord]:
        """Authenticate an API request. Returns user record or None."""
        user = self._users.get(user_id)
        if user and user.enabled and secrets.compare_digest(user.api_key, api_key):
            return user
        return None

    # ── CRUD Operations ────────────────────────────────────

    def create_user(self, user_id: str, role: str = "user", note: str = "") -> UserRecord:
        """Create a new API user with auto-generated key."""
        if user_id in self._users:
            raise ValueError(f"User '{user_id}' already exists")
        rec = UserRecord(
            user_id=user_id,
            api_key=generate_api_key(),
            role=role,
            note=note,
        )
        self._users[user_id] = rec
        self.save()
        return rec

    def list_users(self) -> list[dict]:
        """List all users (with masked keys)."""
        result = []
        for u in self._users.values():
            d = u.to_dict()
            # Mask the key: show first 12 + last 4 chars
            key = d["api_key"]
            if len(key) > 16:
                d["api_key_masked"] = key[:12] + "..." + key[-4:]
            else:
                d["api_key_masked"] = key[:4] + "..."
            result.append(d)
        return result

    def get_user(self, user_id: str) -> Optional[UserRecord]:
        return self._users.get(user_id)

    def delete_user(self, user_id: str) -> bool:
        if user_id in self._users:
            del self._users[user_id]
            self.save()
            return True
        return False

    def toggle_user(self, user_id: str) -> Optional[bool]:
        """Enable/disable a user. Returns new enabled state or None."""
        user = self._users.get(user_id)
        if user:
            user.enabled = not user.enabled
            self.save()
            return user.enabled
        return None

    def regenerate_key(self, user_id: str) -> Optional[str]:
        """Regenerate API key for a user. Returns new key or None."""
        user = self._users.get(user_id)
        if user:
            user.api_key = generate_api_key()
            self.save()
            return user.api_key
        return None

    def update_user(self, user_id: str, role: str = None, note: str = None) -> bool:
        user = self._users.get(user_id)
        if not user:
            return False
        if role is not None:
            user.role = role
        if note is not None:
            user.note = note
        self.save()
        return True

    def get_full_key(self, user_id: str) -> Optional[str]:
        """Get the full (unmasked) API key for a user."""
        user = self._users.get(user_id)
        return user.api_key if user else None
