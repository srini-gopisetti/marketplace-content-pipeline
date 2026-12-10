"""sqp_snowflake.connect() picks the right authenticator from the env.

Covers the service-account paths added for deployment. No real connection
is made -- snowflake.connector.connect is replaced with a recorder.
"""
import sys
import types

from pipeline.providers import sqp_snowflake as sf


def _fake_connector(monkeypatch):
    cap = {}
    fake = types.SimpleNamespace(connect=lambda **kw: cap.update(kw) or "CONN")
    monkeypatch.setitem(sys.modules, "snowflake", types.SimpleNamespace(connector=fake))
    monkeypatch.setitem(sys.modules, "snowflake.connector", fake)
    monkeypatch.setenv("SNOWFLAKE_USER", "svc_acct")
    monkeypatch.setattr(sf, "USER", "svc_acct")  # module reads USER at import
    # These tests cover the REAL auth selector, so opt out of the demo
    # fixture connection the suite defaults to.
    monkeypatch.delenv("DEMO_MODE", raising=False)
    for v in ("SNOWFLAKE_PRIVATE_KEY_FILE", "SNOWFLAKE_PRIVATE_KEY_PWD",
              "SNOWFLAKE_PASSWORD", "SNOWFLAKE_AUTH"):
        monkeypatch.delenv(v, raising=False)
    return cap


def test_browser_is_default(monkeypatch):
    cap = _fake_connector(monkeypatch)
    sf.connect()
    assert cap["authenticator"] == "externalbrowser"
    assert cap["client_store_temporary_credential"] is True


def test_keypair_service_account(monkeypatch):
    cap = _fake_connector(monkeypatch)
    monkeypatch.setenv("SNOWFLAKE_PRIVATE_KEY_FILE", "/keys/rsa.p8")
    monkeypatch.setenv("SNOWFLAKE_PRIVATE_KEY_PWD", "pw")
    sf.connect()
    assert cap["authenticator"] == "snowflake_jwt"
    assert cap["private_key_file"] == "/keys/rsa.p8"
    assert cap["private_key_file_pwd"] == "pw"
    assert "client_store_temporary_credential" not in cap


def test_password_service_account(monkeypatch):
    cap = _fake_connector(monkeypatch)
    monkeypatch.setenv("SNOWFLAKE_PASSWORD", "secret")
    sf.connect()
    assert cap["authenticator"] == "snowflake"
    assert cap["password"] == "secret"


def test_explicit_auth_overrides(monkeypatch):
    cap = _fake_connector(monkeypatch)
    monkeypatch.setenv("SNOWFLAKE_PRIVATE_KEY_FILE", "/keys/rsa.p8")
    monkeypatch.setenv("SNOWFLAKE_AUTH", "snowflake_jwt_file")
    sf.connect()
    assert cap["authenticator"] == "snowflake_jwt_file"


def test_user_required(monkeypatch):
    _fake_connector(monkeypatch)
    monkeypatch.setattr(sf, "USER", "")
    import pytest
    with pytest.raises(RuntimeError):
        sf.connect()
