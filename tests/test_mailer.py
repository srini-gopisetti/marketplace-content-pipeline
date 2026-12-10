"""mailer.send() routing: SMTP relay when SMTP_HOST is set, else Outlook.

Covers the hosted email path added for deployment. No real mail is sent --
smtplib.SMTP is replaced with a fake that records what it was handed.
"""
from pipeline.shared import mailer


class _FakeSMTP:
    last = {}

    def __init__(self, host, port, timeout=0):
        _FakeSMTP.last = {"host": host, "port": port, "tls": False, "login": None}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self):
        _FakeSMTP.last["tls"] = True

    def login(self, user, pwd):
        _FakeSMTP.last["login"] = user

    def send_message(self, msg, from_addr=None, to_addrs=None):
        _FakeSMTP.last.update(from_addr=from_addr, to_addrs=to_addrs,
                              subject=msg["Subject"],
                              attachments=[p.get_filename() for p in msg.iter_attachments()])


def test_smtp_path_used_when_host_set(monkeypatch, tmp_path):
    import smtplib
    monkeypatch.setattr(smtplib, "SMTP", _FakeSMTP)
    monkeypatch.setenv("SMTP_HOST", "relay.internal")
    monkeypatch.setenv("SMTP_FROM", "pipeline\@northwind.example")
    monkeypatch.delenv("SMTP_USER", raising=False)
    att = tmp_path / "r.txt"
    att.write_text("x")

    ok, msg = mailer.send("a@x.com; b@y.com", "Subj", "Body", attachments=[str(att)])

    assert ok, msg
    sent = _FakeSMTP.last
    assert sent["host"] == "relay.internal"
    assert sent["tls"] is True
    assert sent["to_addrs"] == ["a@x.com", "b@y.com"]
    assert sent["from_addr"] == "pipeline\@northwind.example"
    assert sent["attachments"] == ["r.txt"]


def test_smtp_reports_failure_cleanly(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "relay.internal")
    monkeypatch.setenv("SMTP_FROM", "pipeline\@northwind.example")

    def boom(*a, **k):
        raise OSError("connection refused")

    import smtplib
    monkeypatch.setattr(smtplib, "SMTP", boom)
    ok, msg = mailer.send("a@x.com", "s", "b")
    assert ok is False
    assert "not sent" in msg


def test_outlook_path_not_taken_when_host_set(monkeypatch):
    # Guards against a regression where SMTP_HOST is set but we still shell
    # out to osascript (which only exists on the Mac).
    import smtplib
    monkeypatch.setattr(smtplib, "SMTP", _FakeSMTP)
    monkeypatch.setenv("SMTP_HOST", "relay.internal")
    monkeypatch.setenv("SMTP_FROM", "x\@northwind.example")
    called = {"osascript": False}
    import subprocess
    real = subprocess.run

    def watch(cmd, *a, **k):
        if cmd and cmd[0] == "osascript":
            called["osascript"] = True
        return real(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "run", watch)
    mailer.send("a@x.com", "s", "b")
    assert called["osascript"] is False
