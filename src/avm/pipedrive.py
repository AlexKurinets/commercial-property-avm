"""Pipedrive adapter.

Uses the v2 endpoints for persons, organizations and deals, v1 for notes, deal fields and
webhook subscriptions, and the x-api-token header. Custom fields are addressed by their
40-character keys, looked up once by field name. 429 and 5xx responses are retried with
backoff that honours Retry-After.

In this repo the client runs against mockpipedrive/, a small service that implements the same
endpoints; a live account only needs AVM_PIPEDRIVE_BASE_URL and AVM_PIPEDRIVE_API_TOKEN.
"""
from __future__ import annotations

import time

import httpx

FIELD_NAMES = {
    "avm_value": "AVM value",
    "avm_low": "AVM range low",
    "avm_high": "AVM range high",
    "avm_published": "AVM shown to owner",
    "avm_model": "AVM model",
    "parcel_id": "Parcel ID",
    "sale_price": "Sale price",
    "request_id": "Website request ID",
}


class PipedriveError(RuntimeError):
    pass


class PipedriveClient:
    def __init__(self, base_url: str, api_token: str, http: httpx.Client | None = None, max_attempts: int = 4):
        self.http = http or httpx.Client(base_url=base_url, timeout=15.0)
        self.token = api_token
        self.max_attempts = max_attempts
        self._fields: dict[str, str] | None = None

    def _req(self, method: str, path: str, **kw) -> dict:
        headers = {"x-api-token": self.token, "accept": "application/json"}
        for attempt in range(1, self.max_attempts + 1):
            r = self.http.request(method, path, headers=headers, **kw)
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == self.max_attempts:
                    break
                wait = float(r.headers.get("retry-after", 0.2 * 2 ** attempt))
                time.sleep(min(wait, 5.0))
                continue
            if r.status_code >= 400:
                raise PipedriveError(f"{method} {path} -> {r.status_code}: {r.text[:200]}")
            body = r.json()
            if not body.get("success", False):
                raise PipedriveError(f"{method} {path} -> success=false")
            return body
        raise PipedriveError(f"{method} {path} failed after {self.max_attempts} attempts ({r.status_code})")

    # custom fields ---------------------------------------------------------------------------
    def field_keys(self) -> dict[str, str]:
        if self._fields is None:
            data = self._req("GET", "/v1/dealFields")["data"]
            by_name = {f["name"]: f["key"] for f in data}
            missing = [n for n in FIELD_NAMES.values() if n not in by_name]
            if missing:
                raise PipedriveError(f"deal fields missing in Pipedrive: {missing}")
            self._fields = {k: by_name[n] for k, n in FIELD_NAMES.items()}
        return self._fields

    # entities --------------------------------------------------------------------------------
    def find_person_by_email(self, email: str) -> int | None:
        data = self._req("GET", "/api/v2/persons/search",
                         params={"term": email, "fields": "email", "exact_match": "true"})["data"]
        items = data.get("items") or []
        return int(items[0]["item"]["id"]) if items else None

    def create_person(self, name: str, email: str, phone: str, org_id: int | None) -> int:
        body = {"name": name, "emails": [{"value": email, "primary": True, "label": "work"}]}
        if phone:
            body["phones"] = [{"value": phone, "primary": True, "label": "work"}]
        if org_id:
            body["org_id"] = org_id
        return int(self._req("POST", "/api/v2/persons", json=body)["data"]["id"])

    def find_org(self, name: str) -> int | None:
        data = self._req("GET", "/api/v2/organizations/search",
                         params={"term": name, "fields": "name", "exact_match": "true"})["data"]
        items = data.get("items") or []
        return int(items[0]["item"]["id"]) if items else None

    def create_org(self, name: str) -> int:
        return int(self._req("POST", "/api/v2/organizations", json={"name": name})["data"]["id"])

    def find_deal_by_request(self, request_id: str) -> int | None:
        data = self._req("GET", "/api/v2/deals/search",
                         params={"term": request_id, "fields": "custom_fields", "exact_match": "true"})["data"]
        items = data.get("items") or []
        return int(items[0]["item"]["id"]) if items else None

    def create_deal(self, title: str, person_id: int, org_id: int | None, value: float | None,
                    custom: dict[str, object]) -> int:
        keys = self.field_keys()
        body = {"title": title, "person_id": person_id, "currency": "USD",
                "custom_fields": {keys[k]: v for k, v in custom.items()}}
        if org_id:
            body["org_id"] = org_id
        if value is not None:
            body["value"] = round(value)
        return int(self._req("POST", "/api/v2/deals", json=body)["data"]["id"])

    def add_note(self, deal_id: int, content: str) -> int:
        return int(self._req("POST", "/v1/notes", json={"deal_id": deal_id, "content": content})["data"]["id"])

    def get_deal(self, deal_id: int) -> dict:
        return self._req("GET", f"/api/v2/deals/{deal_id}")["data"]

    def mark_won(self, deal_id: int, sale_price: float, won_time: str) -> dict:
        keys = self.field_keys()
        return self._req("PATCH", f"/api/v2/deals/{deal_id}", json={
            "status": "won", "won_time": won_time,
            "custom_fields": {keys["sale_price"]: {"value": round(sale_price), "currency": "USD"}}})["data"]

    def subscribe_webhook(self, url: str, user: str, password: str) -> int:
        return int(self._req("POST", "/v1/webhooks", json={
            "subscription_url": url, "event_action": "change", "event_object": "deal", "version": "2.0",
            "http_auth_user": user, "http_auth_password": password, "name": "AVM won deals"})["data"]["id"])
