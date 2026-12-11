"""Render branded transactional email without accessing credentials or sending mail."""

from dataclasses import dataclass
from html import escape


EMAIL_LOGO_URL = "https://forgepath-frontend.vercel.app/forgepath-email-logo.png"


@dataclass(frozen=True, slots=True)
class RenderedEmail:
    subject: str
    text: str
    html: str


def render_email_verification(otp: str, expires_in: int) -> RenderedEmail:
    title = "Verify your ForgePath email address"
    return _render_otp_email(
        subject=title,
        title=title,
        instruction="Enter this code in ForgePath to verify your email address.",
        code_label="Email verification code",
        unexpected_request="If you did not request email verification, you can ignore this message.",
        otp=otp,
        expires_in=expires_in,
    )


def render_password_reset(otp: str, expires_in: int) -> RenderedEmail:
    return _render_otp_email(
        subject="Your ForgePath password reset code",
        title="Reset your ForgePath password",
        instruction="Enter this code in ForgePath to reset your password.",
        code_label="Password reset code",
        unexpected_request="If you did not request a password reset, you can ignore this message.",
        otp=otp,
        expires_in=expires_in,
    )


def _render_otp_email(
    *,
    subject: str,
    title: str,
    instruction: str,
    code_label: str,
    unexpected_request: str,
    otp: str,
    expires_in: int,
) -> RenderedEmail:
    duration = f"{expires_in} {'minute' if expires_in == 1 else 'minutes'}"
    warning = "Never share this code. ForgePath support will never ask for it."
    footer = "Automated account security message from ForgePath."
    text = (
        f"{title}\n\n{instruction}\n\n"
        f"{code_label}: {otp}\n"
        f"This code expires in {duration}.\n\n"
        f"{warning}\n{unexpected_request}\n\n{footer}\n"
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <meta name="supported-color-schemes" content="light dark">
  <title>{escape(title)}</title>
  <style>
    @media screen and (max-width: 480px) {{
      .outer-pad {{ padding: 16px 12px !important; }}
      .section-pad {{ padding-left: 22px !important; padding-right: 22px !important; }}
      .email-title {{ font-size: 24px !important; line-height: 30px !important; }}
    }}
    @media (prefers-color-scheme: dark) {{
      .email-bg {{ background-color: #111315 !important; }}
      .email-card {{ background-color: #191c1f !important; border-color: #38413b !important; }}
      .email-title, .expiry-inline {{ color: #f3f6ef !important; }}
      .email-text {{ color: #d4dcd3 !important; }}
      .code-panel {{ background-color: #262f1c !important; border-color: #64704f !important; }}
      .email-code, .code-label {{ color: #c1f06b !important; }}
      .email-footer {{ background-color: #202428 !important; border-color: #38413b !important; color: #bbc5ba !important; }}
    }}
  </style>
</head>
<body class="email-bg" style="margin:0; padding:0; background-color:#f3f5f1; font-family:Arial,Helvetica,sans-serif; -webkit-text-size-adjust:100%; -ms-text-size-adjust:100%;">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#f3f5f1" class="email-bg" style="width:100%; background-color:#f3f5f1; font-family:Arial,Helvetica,sans-serif;">
    <tr><td align="center" class="outer-pad" style="padding:40px 20px;">
      <!--[if mso]><table role="presentation" width="520" align="center" cellpadding="0" cellspacing="0" border="0"><tr><td><![endif]-->
      <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#ffffff" class="email-card" style="width:100%; max-width:520px; background-color:#ffffff; border:1px solid #dce2d8; border-radius:12px; border-collapse:separate;">
        <tr><td bgcolor="#191c1f" class="section-pad" style="padding:18px 32px; background-color:#191c1f; border-top:4px solid #c1f06b; border-radius:11px 11px 0 0;">
          <table role="presentation" cellpadding="0" cellspacing="0" border="0">
            <tr>
              <td width="36" valign="middle" style="width:36px;">
                <img src="{EMAIL_LOGO_URL}" width="36" height="36" alt="" style="display:block; width:36px; height:36px; border:0; border-radius:8px;">
              </td>
              <td valign="middle" style="padding-left:12px; font-size:22px; line-height:28px; font-weight:bold; color:#f3f6ef;">ForgePath</td>
            </tr>
          </table>
        </td></tr>
        <tr><td class="section-pad" style="padding:30px 32px 28px;">
          <h1 class="email-title" style="margin:0 0 12px; font-size:28px; line-height:35px; font-weight:bold; color:#1a2410;">{escape(title)}</h1>
          <p class="email-text" style="margin:0 0 24px; font-size:16px; line-height:25px; color:#414a44;">{escape(instruction)}</p>
          <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#eef6db" class="code-panel" style="width:100%; background-color:#eef6db; border:1px solid #d0dfad; border-radius:8px;">
            <tr><td align="center" style="padding:18px 12px;">
              <p class="code-label" style="margin:0 0 6px; font-size:13px; line-height:19px; font-weight:bold; color:#344721;">{escape(code_label)}</p>
              <p class="email-code" dir="ltr" style="margin:0; font-family:'Courier New',Courier,monospace; font-size:36px; line-height:46px; font-weight:bold; letter-spacing:5px; color:#1a2410;">{escape(otp)}</p>
            </td></tr>
          </table>
          <p class="email-text" style="margin:18px 0 20px; font-size:14px; line-height:22px; color:#414a44;">This code expires in <strong class="expiry-inline" style="color:#1a2410;">{escape(duration)}</strong>.</p>
          <p class="email-text" style="margin:0 0 6px; font-size:14px; line-height:22px; color:#414a44;">{escape(warning)}</p>
          <p class="email-text" style="margin:0; font-size:14px; line-height:22px; color:#414a44;">{escape(unexpected_request)}</p>
        </td></tr>
        <tr><td bgcolor="#f7f8f5" class="email-footer section-pad" style="padding:16px 32px; background-color:#f7f8f5; border-top:1px solid #dce2d8; border-radius:0 0 11px 11px; font-size:13px; line-height:20px; color:#505c51;">{escape(footer)}</td></tr>
      </table>
      <!--[if mso]></td></tr></table><![endif]-->
    </td></tr>
  </table>
</body>
</html>"""
    return RenderedEmail(subject=subject, text=text, html=html)
