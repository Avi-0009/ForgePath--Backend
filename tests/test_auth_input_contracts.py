"""Public authentication inputs match the client without external calls."""
import pytest
from pydantic import ValidationError

from app.schemas.auth import ForgotPasswordRequest, LoginRequest, ResetPasswordRequest, SignupRequest


def test_login_rejects_blank_identifier_after_normalization():
    with pytest.raises(ValidationError):
        LoginRequest(identifier="   ", password="password")
    request = LoginRequest(identifier="  USER_1  ", password="x" * 128)
    assert request.identifier == "user_1"
    assert request.password == "x" * 128


def test_signup_accepts_128_character_password_and_normalizes_identity():
    request = SignupRequest(full_name=" Example User ", username=" USER_1 ",
                            email=" User@Example.com ", password="x" * 128)
    assert (request.full_name, request.username, str(request.email)) == (
        "Example User", "user_1", "user@example.com",
    )
    with pytest.raises(ValidationError):
        SignupRequest(full_name="Example User", username="user_1",
                      email="user@example.com", password="x" * 7)


def test_password_reset_requires_six_digits_and_eight_to_128_characters():
    request = ForgotPasswordRequest(email=" User@Example.com ")
    assert str(request.email) == "user@example.com"
    valid = dict(email="user@example.com", otp="123456", new_password="x" * 8)
    assert ResetPasswordRequest(**valid).otp == "123456"
    for change in ({"otp": "1234"}, {"new_password": "x" * 7}, {"new_password": "x" * 129}):
        with pytest.raises(ValidationError):
            ResetPasswordRequest(**(valid | change))
