"""List the models an API key can use (a free call): python list_models.py openai | deepseek | openrouter"""
import os
import sys

import requests

from common import PROVIDERS, load_env

load_env()
provider = sys.argv[1] if len(sys.argv) > 1 else "openai"
p = PROVIDERS[provider]
key = os.environ.get(p["key_env"])
if not key:
    sys.exit(f"{p['key_env']} is not set: add it to litbench/.env")
r = requests.get(f"{p['base_url']}/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
if r.status_code >= 400:
    sys.exit(f"HTTP {r.status_code}: {r.text[:300]}")
for m in sorted(x["id"] for x in r.json()["data"]):
    print(m)
