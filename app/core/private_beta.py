"""Server-side admission shared by account endpoints and background reviews."""
from app.core.config import settings


def email_admitted(email: str) -> bool:
    return not settings.forgepath_private_beta_emails or email.lower() in settings.forgepath_private_beta_emails
