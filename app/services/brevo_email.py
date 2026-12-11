"""Deliver ForgePath transactional email through Brevo."""

import httpx

from app.core.config import settings
from app.services.email_templates import (
    RenderedEmail,
    render_email_verification,
    render_password_reset,
)

BREVO_EMAIL_API_URL = "https://api.brevo.com/v3/smtp/email"


class BrevoEmailError(Exception):
    """Raised when Brevo fails to send a transactional email."""


async def send_password_reset_otp(
    recipient_email: str,
    otp: str,
) -> None:
    """Send a password-reset OTP through Brevo."""
    await _send_email(
        recipient_email,
        render_password_reset(otp, settings.password_reset_otp_expire_minutes),
    )

async def send_email_verification_otp(
    recipient_email: str,
    otp: str,
) -> None:
    """Send an email-verification OTP through Brevo."""
    await _send_email(
        recipient_email,
        render_email_verification(otp, settings.password_reset_otp_expire_minutes),
    )


async def _send_email(recipient_email: str, email: RenderedEmail) -> None:
    payload = {
        "sender": {
            "name": settings.brevo_sender_name,
            "email": str(settings.brevo_sender_email),
        },
        "to": [{"email": recipient_email}],
        "subject": email.subject,
        "textContent": email.text,
        "htmlContent": email.html,
    }

    headers = {
        "api-key": settings.brevo_api_key.get_secret_value(),
        "accept": "application/json",
        "content-type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            response = await client.post(
                BREVO_EMAIL_API_URL,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()

    except httpx.HTTPStatusError as exc:
        raise BrevoEmailError(
            f"Brevo rejected the email request "
            f"(HTTP {exc.response.status_code})."
        ) from exc

    except httpx.RequestError as exc:
        raise BrevoEmailError(
            "Could not connect to Brevo to send the email."
        ) from exc
