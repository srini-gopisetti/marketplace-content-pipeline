"""Send an email, by SMTP relay if one is configured, else through Outlook
on this Mac.

A hosted instance sets `SMTP_HOST` (and the other `SMTP_*` vars below) and
mail goes out through that relay -- no Mac, no Outlook, no laptop-only
path. When `SMTP_HOST` is unset, we fall back to the local Outlook app via
AppleScript: Office 365's SMTP port is blocked from the Northwind network and
no relay is set up there, so on a laptop the mail goes out from the user's
own signed-in Outlook. Either way `send()` has the same signature.

SMTP settings (environment):
    SMTP_HOST        turns the relay path on (e.g. an internal mail relay)
    SMTP_PORT        default 587
    SMTP_USER        optional; if set, we log in
    SMTP_PASSWORD    optional; the login password
    SMTP_FROM        the From address (default SMTP_USER)
    SMTP_STARTTLS    "0" to disable STARTTLS (default on)

    python mailer.py you\@northwind.example "Subject" "Body" [file ...]
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

# Load .env when run outside the app, so the SMTP_* vars are seen (same
# best-effort pattern as sqp_snowflake); harmless when env is already set.
try:
    from pipeline.images import batch_runner as _br
    _br._load_env()
except Exception:
    pass


def _recipients(to: str) -> list[str]:
    return [x.strip() for x in to.replace(";", ",").split(",") if x.strip()]


def _send_smtp(to: str, subject: str, body: str, files: list) -> tuple[bool, str]:
    """Send through the configured SMTP relay. Used only when SMTP_HOST is set."""
    import mimetypes
    import smtplib
    from email.message import EmailMessage

    host = os.environ["SMTP_HOST"]
    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ.get("SMTP_USER", "")
    pwd = os.environ.get("SMTP_PASSWORD", "")
    sender = os.environ.get("SMTP_FROM") or user
    if not sender:
        return False, "email not sent: set SMTP_FROM or SMTP_USER"
    rcpts = _recipients(to)
    if not rcpts:
        return False, "email not sent: no recipients"

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = ", ".join(rcpts)
    msg["Subject"] = subject
    msg.set_content(body)
    for f in files:
        ctype, _ = mimetypes.guess_type(f)
        maintype, _, subtype = (ctype or "application/octet-stream").partition("/")
        msg.add_attachment(Path(f).read_bytes(), maintype=maintype, subtype=subtype,
                           filename=Path(f).name)
    try:
        with smtplib.SMTP(host, port, timeout=120) as s:
            if os.environ.get("SMTP_STARTTLS", "1") != "0":
                s.starttls()
            if user:
                s.login(user, pwd)
            s.send_message(msg, from_addr=sender, to_addrs=rcpts)
        return True, f"sent to {', '.join(rcpts)} via {host}" + (
            f" with {len(files)} attachment(s)" if files else "")
    except Exception as e:  # noqa: BLE001 -- the caller just needs ok/why
        return False, f"email not sent via {host}: {e.__class__.__name__}: {e}"

_SCRIPT = r'''
on run argv
  set toList to item 1 of argv
  set subj to item 2 of argv
  set bodyText to item 3 of argv
  tell application "Microsoft Outlook"
    set m to make new outgoing message with properties {subject:subj, plain text content:bodyText}
    set AppleScript's text item delimiters to ","
    repeat with addr in text items of toList
      make new to recipient at m with properties {email address:{address:(addr as text)}}
    end repeat
    set AppleScript's text item delimiters to ""
    repeat with i from 4 to count of argv
      make new attachment at m with properties {file:(POSIX file (item i of argv))}
    end repeat
    send m
  end tell
  return "sent"
end run
'''


def send(to: str, subject: str, body: str, attachments: list | tuple = (), tries: int = 2) -> tuple[bool, str]:
    """(ok, message). Uses the SMTP relay when SMTP_HOST is set (the hosted path);
    otherwise sends through the local Outlook app and retries once, since a cold-started
    New Outlook can miss the first command."""
    files = [str(Path(a).resolve()) for a in attachments if a and Path(a).exists()]
    if os.environ.get("SMTP_HOST"):
        return _send_smtp(to, subject, body, files)
    to = ",".join(_recipients(to))  # several addresses OK
    err = ""
    for i in range(tries):
        p = subprocess.run(["osascript", "-", to, subject, body, *files], input=_SCRIPT,
                           capture_output=True, text=True, timeout=180)
        if p.returncode == 0 and "sent" in p.stdout:
            return True, f"sent to {to}" + (f" with {len(files)} attachment(s)" if files else "")
        err = (p.stderr or p.stdout).strip()
        time.sleep(20)
    return False, f"email not sent: {err}"


if __name__ == "__main__":
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    ok, msg = send(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
    print(msg)
    raise SystemExit(0 if ok else 1)
