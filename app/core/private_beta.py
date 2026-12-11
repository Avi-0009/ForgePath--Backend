"""Server-side admission shared by account endpoints and background reviews."""
from app.core.config import settings


def email_admitted(email: str) -> bool:
    return (
        settings.forgepath_public_registration_enabled
        or not settings.forgepath_private_beta_emails
        or email.lower() in settings.forgepath_private_beta_emails
    )


def requires_verified_email() -> bool:
    return settings.forgepath_public_registration_enabled or bool(settings.forgepath_private_beta_emails)
