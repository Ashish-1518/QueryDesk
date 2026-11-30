"""
Email router — POST /api/email-document

Sends a beautifully formatted HTML email containing a generated document
draft to a user-specified recipient, using Python's built-in smtplib.

Configuration (via .env):
    SMTP_EMAIL     — sender Gmail address
    SMTP_PASSWORD  — Gmail App Password (NOT the account login password)
    SMTP_HOST      — default smtp.gmail.com
    SMTP_PORT      — default 587 (STARTTLS)
"""

import smtplib
from email.message import EmailMessage

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr

from ..config import settings
from ..dependencies import get_current_user

router = APIRouter(tags=["email"])


# ---------------------------------------------------------------------------
# Pydantic schema
# ---------------------------------------------------------------------------

class EmailDocumentRequest(BaseModel):
    email: EmailStr
    document_title: str
    document_content: str  # plain-text representation of the document


# ---------------------------------------------------------------------------
# HTML email template
# ---------------------------------------------------------------------------

def _build_html(title: str, content: str) -> str:
    """Return a styled HTML email body."""
    # Convert newlines → <br> for simple formatting
    html_content = content.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>{title}</title>
</head>
<body style="margin:0;padding:0;background:#F9F7F4;font-family:'Georgia',serif;">

  <!-- Wrapper -->
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0">
    <tr>
      <td align="center" style="padding:40px 16px;">

        <!-- Card -->
        <table role="presentation" width="600" cellspacing="0" cellpadding="0"
               style="background:#ffffff;border:1px solid #DDD9D2;border-radius:12px;
                      box-shadow:0 4px 24px rgba(0,0,0,0.07);overflow:hidden;">

          <!-- Header -->
          <tr>
            <td style="background:#1A6B5A;padding:28px 36px;">
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0">
                <tr>
                  <td>
                    <p style="margin:0;font-family:'Inter',sans-serif;font-size:11px;
                               font-weight:600;letter-spacing:0.08em;text-transform:uppercase;
                               color:rgba(255,255,255,0.65);">QueryDesk — Legal Document</p>
                    <h1 style="margin:6px 0 0;font-size:22px;font-weight:700;color:#ffffff;
                                letter-spacing:-0.3px;">{title}</h1>
                  </td>
                </tr>
              </table>
            </td>
          </tr>

          <!-- Notice banner -->
          <tr>
            <td style="background:#EAF4F1;padding:12px 36px;border-bottom:1px solid #DDD9D2;">
              <p style="margin:0;font-family:'Inter',sans-serif;font-size:12px;color:#1A6B5A;font-weight:500;">
                ⚠️ This is an AI-generated draft. Please review carefully with a qualified legal professional before use.
              </p>
            </td>
          </tr>

          <!-- Document body -->
          <tr>
            <td style="padding:36px;background:#FDFAF5;">
              <div style="font-size:14px;line-height:1.9;color:#2a2a2a;text-align:justify;">
                {html_content}
              </div>
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="padding:20px 36px;border-top:1px solid #DDD9D2;background:#ffffff;">
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0">
                <tr>
                  <td>
                    <p style="margin:0;font-family:'Inter',sans-serif;font-size:12px;color:#8A8580;">
                      Sent via <strong style="color:#1A6B5A;">QueryDesk</strong> &mdash; Legal Document Intelligence Platform.<br>
                      This email was generated automatically. Do not reply to this address.
                    </p>
                  </td>
                </tr>
              </table>
            </td>
          </tr>

        </table>
        <!-- /Card -->

      </td>
    </tr>
  </table>

</body>
</html>"""


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------

@router.post("/email-document", status_code=status.HTTP_200_OK)
async def email_document(
    body: EmailDocumentRequest,
    current_user: dict = Depends(get_current_user),
):
    """Send a generated document draft to the specified email address."""
    if not settings.smtp_email or not settings.smtp_password:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Email service is not configured. Please add SMTP_EMAIL and SMTP_PASSWORD to your .env file.",
        )

    msg = EmailMessage()
    msg["Subject"] = f"[QueryDesk] Your document draft: {body.document_title}"
    msg["From"] = f"QueryDesk <{settings.smtp_email}>"
    msg["To"] = body.email

    # Plain-text fallback
    msg.set_content(
        f"QueryDesk — Legal Document Draft\n"
        f"{'=' * 50}\n"
        f"{body.document_title}\n\n"
        f"{body.document_content}\n\n"
        f"---\n"
        f"This is an AI-generated draft. Please review carefully before use.\n"
        f"Sent via QueryDesk."
    )

    # Rich HTML alternative
    msg.add_alternative(
        _build_html(body.document_title, body.document_content),
        subtype="html",
    )

    try:
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.ehlo()
            smtp.login(settings.smtp_email, settings.smtp_password)
            smtp.send_message(msg)
    except smtplib.SMTPAuthenticationError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="SMTP authentication failed. Verify your SMTP_EMAIL and SMTP_PASSWORD in .env.",
        )
    except smtplib.SMTPException as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to send email: {exc}",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {exc}",
        )

    return {"message": f"Email sent successfully to {body.email}"}
