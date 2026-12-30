import base64
import json
import os

from google.auth import load_credentials_from_dict
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

PROJECT = "risaleai-research"


def decode(name):
    return json.loads(base64.b64decode(os.environ[name]))


def colab():
    raw = decode("ALKUMRU_GOOGLE_CREDENTIALS_B64")["colab"]
    if "value" in raw:
        s = raw["value"].lstrip("\ufeff \r\n\t")
        raw = json.loads(s if s.startswith("{") else base64.b64decode(s))
    if raw["type"] != "authorized_user":
        raise ValueError("ADC")
    cred, _ = load_credentials_from_dict(raw, quota_project_id=PROJECT)
    cred.refresh(Request())
    h = {}
    cred.apply(h)
    return h


def drive():
    info = decode("RISALEAI_DRIVE_OAUTH_B64")
    cred = Credentials.from_authorized_user_info(info)
    cred.refresh(Request())
    h = {}
    cred.apply(h)
    return h
