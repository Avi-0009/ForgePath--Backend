import asyncio
import json
from functools import partial

import httpx
import pytest
from pydantic import SecretStr

from app.services import brevo_email, email_templates


@pytest.mark.parametrize(("render", "subject", "title", "code_label", "request_label"), [
    (email_templates.render_email_verification, "Verify your ForgePath email address",
     "Verify your ForgePath email address", "Email verification code", "email verification"),
    (email_templates.render_password_reset, "Your ForgePath password reset code",
     "Reset your ForgePath password", "Password reset code", "a password reset"),
])
@pytest.mark.parametrize(("minutes", "duration"), [(1, "1 minute"), (17, "17 minutes")])
def test_otp_template_contains_the_same_security_information_in_both_formats(
    render, subject, title, code_label, request_label, minutes, duration,
):
    email = render("012345", minutes)

    assert email.subject == subject
    assert title in email.html and title in email.text
    assert code_label in email.html and f"{code_label}: 012345" in email.text
    assert email.html.count(">012345</p>") == 1
    assert f">{duration}</strong>" in email.html
    assert f"This code expires in {duration}." in email.text
    for version in (email.html, email.text):
        assert "Never share this code." in version
        assert f"If you did not request {request_label}, you can ignore this message." in version
        assert "Automated account security message from ForgePath." in version
    assert 'role="presentation"' in email.html
    assert f'src="{email_templates.EMAIL_LOGO_URL}"' in email.html


def test_otp_is_escaped_in_html():
    email = email_templates.render_email_verification("<script>&", 10)

    assert "<script>" not in email.html
    assert "&lt;script&gt;&amp;" in email.html
    assert "Email verification code: <script>&" in email.text


@pytest.mark.parametrize(("send", "render"), [
    (brevo_email.send_email_verification_otp, email_templates.render_email_verification),
    (brevo_email.send_password_reset_otp, email_templates.render_password_reset),
])
def test_brevo_sends_both_formats_using_the_configured_expiry(monkeypatch, send, render):
    requests = []

    def receive(request):
        requests.append(request)
        return httpx.Response(201)

    monkeypatch.setattr(brevo_email.settings, "password_reset_otp_expire_minutes", 23)
    monkeypatch.setattr(brevo_email.settings, "brevo_api_key", SecretStr("test-key"))
    monkeypatch.setattr(brevo_email.settings, "brevo_sender_name", "Fixture Sender")
    monkeypatch.setattr(brevo_email.settings, "brevo_sender_email", "sender@example.com")
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(receive)))

    asyncio.run(send("recipient@example.com", "001204"))

    request, = requests
    assert request.method == "POST"
    assert str(request.url) == brevo_email.BREVO_EMAIL_API_URL
    assert request.headers["api-key"] == "test-key"
    assert request.extensions["timeout"]["read"] == 15.0
    email = render("001204", 23)
    assert json.loads(request.content) == {
        "sender": {"name": "Fixture Sender", "email": "sender@example.com"},
        "to": [{"email": "recipient@example.com"}],
        "subject": email.subject,
        "textContent": email.text,
        "htmlContent": email.html,
    }


@pytest.mark.parametrize(("rejected", "message"), [
    (True, r"Brevo rejected the email request \(HTTP 429\)\."),
    (False, r"Could not connect to Brevo to send the email\."),
])
def test_brevo_delivery_errors_remain_sanitized(monkeypatch, rejected, message):
    def receive(request):
        if rejected:
            return httpx.Response(429, text="private provider diagnostics")
        raise httpx.ConnectError("private provider diagnostics", request=request)

    monkeypatch.setattr(brevo_email.settings, "brevo_api_key", SecretStr("test-key"))
    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(receive)))

    with pytest.raises(brevo_email.BrevoEmailError, match=f"^{message}$"):
        asyncio.run(brevo_email.send_email_verification_otp("recipient@example.com", "123456"))
