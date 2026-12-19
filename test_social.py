"""Tests for Social AI (Instagram DMs, Messenger, comment-to-DM). Everything external is faked:
Postgres (an in-memory stand-in for the database functions), the Graph API and Gemini (a fake graph).

Run:  pytest -q test_social.py
"""

import base64
import datetime as dt
import hashlib
import hmac
import json
import os
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

os.environ.setdefault("ENCRYPTION_KEY", Fernet.generate_key().decode())

import database  # noqa: E402
import main  # noqa: E402
import social_meta  # noqa: E402

APP_ID = "1111"
APP_SECRET = "meta-app-secret"
VERIFY = "verify-me"
SHOP = "shop-a.myshopify.com"
SHOP_B = "shop-b.myshopify.com"
PAGE = "500"
IG = "1784"
PAGE_B = "600"
IG_B = "1785"
TOKEN_A = "dash-token-a"


def tenant(shop: str, **over: Any) -> dict[str, Any]:
    base = {"shop_domain": shop, "brand_name": "Brand " + shop[:6], "brand_tone": "friendly", "is_active": True,
            "is_demo": False, "monthly_message_quota": 100, "dashboard_token": TOKEN_A if shop == SHOP else "dash-b",
            "social_ai_enabled": True, "comment_dm_enabled": True, "comment_dm_keywords": None,
            "comment_dm_message": None, "faq_markdown": "", "escalation_email": None, "webhook_url": None}
    base.update(over)
    return base


class FakeDB:
    """In-memory stand-in for the database functions the social code calls."""

    def __init__(self) -> None:
        self.tenants = {SHOP: tenant(SHOP), SHOP_B: tenant(SHOP_B)}
        self.accounts = {
            PAGE: {"page_id": PAGE, "shop_domain": SHOP, "page_name": "Brand A", "ig_user_id": IG,
                   "ig_username": "brand_a", "page_token": "PAGE-TOKEN-A", "status": "active", "last_error": None},
            PAGE_B: {"page_id": PAGE_B, "shop_domain": SHOP_B, "page_name": "Brand B", "ig_user_id": IG_B,
                     "ig_username": "brand_b", "page_token": "PAGE-TOKEN-B", "status": "active", "last_error": None},
        }
        self.events: set[str] = set()
        self.conversations: dict[tuple[str, str], dict[str, Any]] = {}
        self.takeover: set[tuple[str, str]] = set()
        self.messages: list[dict[str, Any]] = []
        self.disclosed: list[tuple[str, str, bool]] = []
        self.reserved: list[str] = []
        self.errors: list[tuple[Any, ...]] = []
        self.upserts: list[dict[str, Any]] = []
        self.deleted_by: list[str] = []
        self.audits: list[str] = []
        self.ticket: dict[str, Any] | None = None
        self.social_conversation: dict[str, Any] | None = None

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        db = self

        async def get_tenant(_p: Any, shop: str) -> dict[str, Any] | None:
            return db.tenants.get(shop)

        async def get_social_account(_p: Any, *, page_id: str | None = None, ig_user_id: str | None = None):
            for acc in db.accounts.values():
                if acc["status"] == "active" and ((page_id and acc["page_id"] == page_id) or
                                                  (ig_user_id and acc["ig_user_id"] == ig_user_id)):
                    return dict(acc)
            return None

        async def get_social_account_for_shop(_p: Any, shop: str, page_id: str):
            acc = db.accounts.get(page_id)
            return dict(acc) if acc and acc["shop_domain"] == shop else None

        async def list_social_accounts(_p: Any, shop: str):
            return [{k: v for k, v in a.items() if k != "page_token"} for a in db.accounts.values() if a["shop_domain"] == shop]

        async def claim(_p: Any, key: str) -> bool:
            if key in db.events:
                return False
            db.events.add(key)
            return True

        async def seen(_p: Any, key: str) -> bool:
            return key in db.events

        async def get_or_create(_p: Any, shop: str, channel: str, page_id: str, user: str) -> dict[str, Any]:
            key = (shop, f"{channel}:{page_id}:{user}")
            if key in db.conversations:
                return {**db.conversations[key], "created": False}
            row = {"conversation_id": f"conv-{len(db.conversations) + 1}", "last_inbound_at": None, "ai_disclosed_at": None}
            db.conversations[key] = row
            return {**row, "created": True}

        async def find(_p: Any, shop: str, channel: str, page_id: str, user: str) -> str | None:
            row = db.conversations.get((shop, f"{channel}:{page_id}:{user}"))
            return row["conversation_id"] if row else None

        async def noop(*_a: Any, **_k: Any) -> None:
            return None

        async def is_takeover(_p: Any, shop: str, cid: str) -> bool:
            return (shop, cid) in db.takeover

        async def set_takeover(_p: Any, shop: str, cid: str, active: bool) -> bool:
            (db.takeover.add if active else db.takeover.discard)((shop, cid))
            return True

        async def add_msg(_p: Any, shop: str, cid: str, sender: str, body: str) -> dict[str, Any]:
            row = {"id": len(db.messages) + 1, "shop": shop, "cid": cid, "sender": sender, "body": body,
                   "created_at": dt.datetime(2026, 12, 19, tzinfo=dt.timezone.utc), "mid": None}
            db.messages.append(row)
            return row

        async def set_mid(_p: Any, message_id: int, mid: str) -> None:
            db.messages[message_id - 1]["mid"] = mid

        async def delete_by_mid(_p: Any, shop: str, mid: str) -> int:
            before = len(db.messages)
            db.messages = [m for m in db.messages if not (m["shop"] == shop and m["mid"] == mid)]
            return before - len(db.messages)

        async def set_disclosed(_p: Any, shop: str, cid: str, value: bool) -> None:
            db.disclosed.append((shop, cid, value))
            for (s, _), row in db.conversations.items():
                if s == shop and row["conversation_id"] == cid:
                    row["ai_disclosed_at"] = dt.datetime.now(dt.timezone.utc) if value else None

        async def reserve(_p: Any, shop: str, quota: Any) -> bool:
            db.reserved.append(shop)
            return True

        async def record_error(_p: Any, shop: Any, source: str, cls: str, msg: str) -> None:
            db.errors.append((shop, source, cls, msg))

        async def get_ticket(_p: Any, shop: str, ticket_id: int):
            return dict(db.ticket) if db.ticket and shop == SHOP and ticket_id == db.ticket["ticket_id"] else None

        async def get_social_conversation(_p: Any, shop: str, cid: str):
            return dict(db.social_conversation) if db.social_conversation and shop == SHOP else None

        async def upsert(_p: Any, shop: str, **fields: Any) -> dict[str, Any]:
            db.upserts.append({"shop": shop, **fields})
            return {"page_id": fields["page_id"]}

        async def delete_connected_by(_p: Any, who: str) -> int:
            db.deleted_by.append(who)
            return 1

        async def audit(_p: Any, actor: str, action: str, *_a: Any, **_k: Any) -> None:
            db.audits.append(action)

        async def disconnect(_p: Any, shop: str, page_id: str) -> bool:
            db.accounts[page_id]["status"] = "disconnected"
            return True

        fakes = {
            "get_tenant": get_tenant, "get_social_account": get_social_account,
            "get_social_account_for_shop": get_social_account_for_shop, "list_social_accounts": list_social_accounts,
            "claim_meta_event": claim, "meta_event_seen": seen, "get_or_create_social_conversation": get_or_create,
            "find_social_conversation": find, "touch_social_inbound": noop, "is_human_takeover": is_takeover,
            "set_human_takeover": set_takeover, "add_chat_message": add_msg, "set_chat_message_mid": set_mid,
            "delete_chat_messages_by_mid": delete_by_mid, "set_ai_disclosed": set_disclosed,
            "reserve_message": reserve, "bump_usage": noop, "add_tokens": noop, "record_error": record_error,
            "get_ticket": get_ticket, "get_social_conversation": get_social_conversation,
            "upsert_social_account": upsert, "set_social_account_note": noop, "mark_social_account_error": noop,
            "delete_social_accounts_connected_by": delete_connected_by, "audit_log": audit,
            "disconnect_social_account": disconnect,
        }
        for name, fn in fakes.items():
            monkeypatch.setattr(database, name, fn)


class FakeMeta:
    """Records every Graph API call made through social_meta.graph_request."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.fail_with: social_meta.MetaAPIError | None = None
        self.pages = [{"id": PAGE, "name": "Brand A", "access_token": "NEW-PAGE-TOKEN",
                       "instagram_business_account": {"id": IG, "username": "brand_a"}}]

    async def __call__(self, method: str, path: str, *, token: str | None = None,
                       params: dict[str, Any] | None = None, data: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        call = {"method": method, "path": path, "token": token, "params": params or {}, "data": data or {}}
        self.calls.append(call)
        if path == "oauth/access_token":
            return {"access_token": "USER-TOKEN"}
        if path == "me":
            return {"id": "fb-user-9"}
        if path == "me/accounts":
            return {"data": self.pages}
        if self.fail_with and path.endswith("/messages") and "sender_action" not in (data or {}):
            raise self.fail_with
        return {"message_id": f"out-{len(self.calls)}", "success": True}

    @property
    def sends(self) -> list[dict[str, Any]]:
        out = []
        for c in self.calls:
            if c["path"].endswith("/messages") and "message" in c["data"]:
                out.append({**c, "recipient": json.loads(c["data"]["recipient"]),
                            "message": json.loads(c["data"]["message"])})
        return out


class FakeGraph:
    """Stands in for the compiled LangGraph agent."""

    def __init__(self, reply: Any = "Hello from the AI!", pending: list[Any] | None = None) -> None:
        self.reply = reply
        self.pending = pending or []
        self.invocations: list[tuple[Any, dict[str, Any]]] = []
        self.updates: list[Any] = []

    async def aget_state(self, config: dict[str, Any]) -> Any:
        tasks = [SimpleNamespace(interrupts=self.pending)] if self.pending else []
        return SimpleNamespace(tasks=tasks, next=(), values={"messages": [HumanMessage(content="x", id="meta:m-del")]})

    async def aupdate_state(self, config: dict[str, Any], values: Any, as_node: str | None = None) -> None:
        self.updates.append((config["configurable"]["thread_id"], values))

    async def ainvoke(self, payload: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
        self.invocations.append((payload, config or {}))
        if callable(self.reply):
            return self.reply(payload)
        if isinstance(self.reply, dict):
            return self.reply
        human = payload["messages"][0] if isinstance(payload, dict) else HumanMessage(content="resume")
        return {"messages": [human, AIMessage(content=self.reply)]}


@pytest.fixture
def social(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    for name, value in (("META_APP_ID", APP_ID), ("META_APP_SECRET", APP_SECRET), ("META_VERIFY_TOKEN", VERIFY),
                        ("META_CONFIG_ID", "cfg-77"), ("APP_URL", "https://api.example.com"),
                        ("SHOPIFY_CLIENT_SECRET", "shopify-secret")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(social_meta, "ECHO_GRACE_SECONDS", 0)
    monkeypatch.setattr(social_meta, "RETRY_BASE_DELAY", 0)
    main.social_limiter.reset()
    main.dashboard_limiter.reset()
    main.reply_limiter.reset()
    db, meta, graph = FakeDB(), FakeMeta(), FakeGraph()
    db.install(monkeypatch)
    monkeypatch.setattr(social_meta, "graph_request", meta)
    main.app.state.db_pool = object()
    main.app.state.graph = graph
    client = TestClient(main.app, base_url="https://testserver")
    return SimpleNamespace(db=db, meta=meta, graph=graph, client=client)


def sign(body: bytes, secret: str = APP_SECRET) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def post_webhook(client: TestClient, payload: dict[str, Any], secret: str = APP_SECRET) -> httpx.Response:
    body = json.dumps(payload).encode()
    return client.post("/webhooks/meta", content=body,
                       headers={"X-Hub-Signature-256": sign(body, secret), "Content-Type": "application/json"})


def ig_dm(text: str = "hi", mid: str = "m-1", sender: str = "IGSID1", account: str = IG, **message: Any) -> dict[str, Any]:
    msg = {"mid": mid, "text": text, **message}
    return {"object": "instagram", "entry": [{"id": account, "time": 1, "messaging": [
        {"sender": {"id": sender}, "recipient": {"id": account}, "timestamp": 1, "message": msg}]}]}


def fb_dm(text: str = "hi", mid: str = "f-1", sender: str = "PSID1", page: str = PAGE, **message: Any) -> dict[str, Any]:
    msg = {"mid": mid, "text": text, **message}
    return {"object": "page", "entry": [{"id": page, "time": 1, "messaging": [
        {"sender": {"id": sender}, "recipient": {"id": page}, "timestamp": 1, "message": msg}]}]}


# --------------------------------------------------------------------------
# Gating
# --------------------------------------------------------------------------
def test_everything_is_hidden_when_meta_is_not_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("META_APP_ID", "META_APP_SECRET", "META_VERIFY_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("META_APP_ID", APP_ID)  # one or two set is still "off"
    assert social_meta.meta_enabled() is False
    client = TestClient(main.app, base_url="https://testserver")
    assert client.get("/webhooks/meta?hub.mode=subscribe&hub.verify_token=x&hub.challenge=1").status_code == 404
    assert client.post("/webhooks/meta", content=b"{}").status_code == 404
    assert client.get("/meta/callback?state=x&code=y").status_code == 404
    assert client.post("/meta/data-deletion", content=b"signed_request=x").status_code == 404

    db = FakeDB()
    db.install(monkeypatch)

    async def counts(*_a: Any) -> dict[str, int]:
        return {"open_tickets": 0, "resolved_tickets": 0, "conversations": 0}

    async def tickets(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def must_not_run(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("social accounts must not be read when Meta is off")

    monkeypatch.setattr(database, "ticket_counts", counts)
    monkeypatch.setattr(database, "list_tickets", tickets)
    monkeypatch.setattr(database, "list_social_accounts", must_not_run)
    main.app.state.db_pool = object()
    main.dashboard_limiter.reset()
    monkeypatch.setenv("ADMIN_SECRET", "s")
    page = client.get(f"/merchant/{SHOP}", headers={"X-Admin-Secret": "s"})
    assert page.status_code == 200
    assert "Instagram &amp; Facebook" not in page.text and "__SOCIAL" not in page.text
    assert "comment_dm_enabled" not in page.text and "social_ai_enabled" not in page.text
    assert client.get(f"/merchant/{SHOP}/social/connect", headers={"X-Admin-Secret": "s"},
                      follow_redirects=False).status_code == 404


# --------------------------------------------------------------------------
# Webhook verification and signatures
# --------------------------------------------------------------------------
def test_webhook_verification_handshake(social: SimpleNamespace) -> None:
    ok = social.client.get(f"/webhooks/meta?hub.mode=subscribe&hub.verify_token={VERIFY}&hub.challenge=1158201444")
    assert ok.status_code == 200 and ok.text == "1158201444"
    assert social.client.get("/webhooks/meta?hub.mode=subscribe&hub.verify_token=wrong&hub.challenge=1").status_code == 403
    assert social.client.get(f"/webhooks/meta?hub.mode=unsubscribe&hub.verify_token={VERIFY}&hub.challenge=1").status_code == 403
    assert social.client.get(f"/webhooks/meta?hub.mode=subscribe&hub.verify_token={VERIFY}&hub.challenge=<b>").status_code == 403


def test_bad_or_missing_signature_is_rejected_and_nothing_runs(social: SimpleNamespace) -> None:
    body = json.dumps(ig_dm()).encode()
    assert social.client.post("/webhooks/meta", content=body).status_code == 403
    assert social.client.post("/webhooks/meta", content=body, headers={"X-Hub-Signature-256": sign(body, "other")}).status_code == 403
    assert social.client.post("/webhooks/meta", content=body + b" ", headers={"X-Hub-Signature-256": sign(body)}).status_code == 403
    assert social.client.post("/webhooks/meta", content=body, headers={"X-Hub-Signature-256": "sha1=abc"}).status_code == 403
    assert social.graph.invocations == [] and social.meta.calls == []


def test_signature_helper_matches_metas_scheme() -> None:
    body = b'{"object":"page","entry":[]}'
    good = "sha256=" + hmac.new(b"s3", body, hashlib.sha256).hexdigest()
    assert social_meta.verify_signature(body, good, "s3") is True
    assert social_meta.verify_signature(body, good.upper().replace("SHA256=", "sha256="), "s3") is True
    assert social_meta.verify_signature(body, good, "") is False
    assert social_meta.verify_signature(body, None, "s3") is False


# --------------------------------------------------------------------------
# DMs -> agent -> reply
# --------------------------------------------------------------------------
def test_instagram_dm_runs_the_same_agent_and_replies_with_disclosure(social: SimpleNamespace) -> None:
    response = post_webhook(social.client, ig_dm("Do you ship to Lahore?"))
    assert response.status_code == 200 and response.text == "EVENT_RECEIVED"

    payload, config = social.graph.invocations[0]
    assert config["configurable"]["thread_id"] == f"{SHOP}:conv-1"
    assert payload["shop_domain"] == SHOP and payload["logged_in_customer_id"] is None
    assert payload["messages"][0].content == "Do you ship to Lahore?" and payload["messages"][0].id == "meta:m-1"
    assert social.db.reserved == [SHOP]

    typing = [c for c in social.meta.calls if c["data"].get("sender_action") == "typing_on"]
    assert len(typing) == 1 and typing[0]["path"] == f"{PAGE}/messages" and typing[0]["token"] == "PAGE-TOKEN-A"
    (send,) = social.meta.sends
    assert send["path"] == f"{PAGE}/messages" and send["token"] == "PAGE-TOKEN-A"
    assert send["recipient"] == {"id": "IGSID1"} and send["data"]["messaging_type"] == "RESPONSE"
    text = send["message"]["text"]
    assert text.startswith("Hi! I'm Brand shop-a's AI assistant.") and text.endswith("Hello from the AI!")
    assert social.db.disclosed == [(SHOP, "conv-1", True)]
    assert "out:out-2" in social.db.events  # our own message id is remembered so its echo is ignored


def test_second_message_is_not_disclosed_again_and_messenger_works(social: SimpleNamespace) -> None:
    post_webhook(social.client, fb_dm("hello", mid="f-1"))
    post_webhook(social.client, fb_dm("and returns?", mid="f-2"))
    first, second = social.meta.sends
    assert "AI assistant" in first["message"]["text"]
    assert second["message"]["text"] == "Hello from the AI!" and second["recipient"] == {"id": "PSID1"}
    assert len(social.graph.invocations) == 2


def test_meta_retries_are_deduplicated_by_mid(social: SimpleNamespace) -> None:
    post_webhook(social.client, ig_dm("hi", mid="dup-1"))
    post_webhook(social.client, ig_dm("hi", mid="dup-1"))
    assert len(social.graph.invocations) == 1 and len(social.meta.sends) == 1


def test_own_echoes_are_ignored_and_inbox_replies_pause_the_ai(social: SimpleNamespace) -> None:
    post_webhook(social.client, fb_dm("hi", mid="f-1"))
    sends_before = len(social.meta.sends)
    ours = {"object": "page", "entry": [{"id": PAGE, "messaging": [{"sender": {"id": PAGE}, "recipient": {"id": "PSID1"},
            "message": {"mid": "e-1", "is_echo": True, "app_id": int(APP_ID), "text": "Hello from the AI!"}}]}]}
    post_webhook(social.client, ours)
    assert social.db.takeover == set()

    remembered = {"object": "instagram", "entry": [{"id": IG, "messaging": [{"sender": {"id": IG}, "recipient": {"id": "IGSID1"},
                  "message": {"mid": "out-2", "is_echo": True, "text": "ours"}}]}]}
    social.db.events.add("out-2")
    post_webhook(social.client, remembered)
    assert social.db.takeover == set()

    inbox = {"object": "page", "entry": [{"id": PAGE, "messaging": [{"sender": {"id": PAGE}, "recipient": {"id": "PSID1"},
             "message": {"mid": "e-2", "is_echo": True, "app_id": 263902037430900, "text": "Hi, Sara from the team here"}}]}]}
    post_webhook(social.client, inbox)
    assert (SHOP, "conv-1") in social.db.takeover
    assert social.db.messages[-1]["sender"] == "merchant" and "Sara" in social.db.messages[-1]["body"]
    assert len(social.meta.sends) == sends_before  # nothing was sent in reply to an echo

    post_webhook(social.client, fb_dm("thanks Sara", mid="f-3"))
    assert len(social.graph.invocations) == 1  # AI stays silent during the takeover
    assert social.db.messages[-1]["sender"] == "shopper" and social.db.messages[-1]["mid"] == "f-3"


def test_human_takeover_suppresses_the_ai_and_keeps_the_message_for_the_merchant(social: SimpleNamespace) -> None:
    post_webhook(social.client, ig_dm("hi", mid="m-1"))
    social.db.takeover.add((SHOP, "conv-1"))
    post_webhook(social.client, ig_dm("are you there?", mid="m-2"))
    assert len(social.graph.invocations) == 1 and len(social.meta.sends) == 1
    assert social.db.messages[-1]["body"] == "are you there?" and social.db.messages[-1]["mid"] == "m-2"
    assert social.graph.updates and social.graph.updates[-1][1]["messages"][0].id == "meta:m-2"


def test_product_cards_become_a_generic_template(social: SimpleNamespace) -> None:
    cards = [
        {"title": "Lawn Suit Pink", "image": "https://cdn.shopify.com/a.jpg",
         "variants": [{"id": "11", "title": "Small", "price": "Rs 4,500", "url": "https://shop/cart/11:1",
                       "add_url": "https://shop/cart/add?id=11&quantity=1"},
                      {"id": "12", "title": "Medium", "price": "Rs 4,500", "url": "https://shop/cart/12:1",
                       "add_url": "https://shop/cart/add?id=12&quantity=1"}]},
        {"title": "Kurta", "image": "http://insecure/img.jpg",
         "variants": [{"id": "21", "title": "Standard", "price": "Rs 2,000", "url": "https://shop/cart/21:1",
                       "add_url": "https://shop/cart/add?id=21&quantity=1"}]},
    ]
    social.graph.reply = lambda p: {"messages": [p["messages"][0], AIMessage(
        content="Here are two picks: **Lawn Suit Pink** and Kurta.", additional_kwargs={"products": cards})]}
    post_webhook(social.client, ig_dm("show me suits"))
    text_msg, template_msg = social.meta.sends
    assert "**" not in text_msg["message"]["text"]
    payload = template_msg["message"]["attachment"]["payload"]
    assert payload["template_type"] == "generic" and len(payload["elements"]) == 2
    first, second = payload["elements"]
    assert first["image_url"] == "https://cdn.shopify.com/a.jpg" and first["title"] == "Lawn Suit Pink"
    assert [b["title"] for b in first["buttons"]] == ["Buy Small", "Buy Medium"]
    assert all(b["type"] == "web_url" and len(b["title"]) <= 20 for b in first["buttons"])
    assert "image_url" not in second  # only https images
    assert [b["title"] for b in second["buttons"]] == ["Buy now", "Add to cart"]
    assert all(len(e["title"]) <= 80 and len(e["subtitle"]) <= 80 for e in payload["elements"])


def test_long_replies_are_split_for_each_channel(social: SimpleNamespace) -> None:
    long_reply = ("Our return policy is simple. " * 90).strip()  # ~2600 characters
    social.graph.reply = long_reply
    post_webhook(social.client, fb_dm("returns?"))
    parts = [s["message"]["text"] for s in social.meta.sends]
    assert len(parts) == 2 and all(len(p) <= 2000 for p in parts)

    urdu = "ہماری واپسی کی پالیسی آسان ہے۔ " * 60
    pieces = social_meta.split_text(urdu, "instagram")
    assert len(pieces) > 1 and all(len(p.encode("utf-8")) <= 1000 for p in pieces)
    assert "".join(pieces).replace(" ", "") == urdu.strip().replace(" ", "")
    assert social_meta.split_text("x" * 50_000, "messenger")[-1].endswith("…")
    assert len(social_meta.split_text("x" * 50_000, "messenger")) == social_meta.MAX_TEXT_PARTS


def test_confirmations_use_quick_replies_and_a_tap_resumes_the_interrupt(social: SimpleNamespace) -> None:
    prompt = SimpleNamespace(id="i-1", value={"message": "Cancel order #1001?", "yes_label": "Yes, cancel my order",
                                               "no_label": "No, keep my order"})
    social.graph.reply = {"__interrupt__": [prompt]}
    post_webhook(social.client, ig_dm("cancel #1001 buyer@example.com", mid="m-1"))
    (send,) = social.meta.sends
    quick = send["message"]["quick_replies"]
    assert [q["payload"] for q in quick] == [social_meta.YES_PAYLOAD, social_meta.NO_PAYLOAD]
    assert all(len(q["title"]) <= 20 for q in quick) and send["message"]["text"].endswith("Cancel order #1001?")

    social.graph.pending = [prompt]
    social.graph.reply = "Your order #1001 is cancelled."
    post_webhook(social.client, ig_dm("Yes, cancel my ord", mid="m-2", quick_reply={"payload": social_meta.YES_PAYLOAD}))
    resume, _ = social.graph.invocations[-1]
    assert isinstance(resume, Command) and resume.resume is True
    assert social.meta.sends[-1]["message"]["text"] == "Your order #1001 is cancelled."


def test_attachment_only_messages_get_a_text_prompt_without_using_the_ai(social: SimpleNamespace) -> None:
    post_webhook(social.client, ig_dm("", mid="m-1", attachments=[{"type": "image", "payload": {"url": "https://x"}}]))
    assert social.graph.invocations == [] and social.db.reserved == []
    assert "only read text" in social.meta.sends[0]["message"]["text"]


def test_agent_failure_sends_a_short_fallback(social: SimpleNamespace) -> None:
    def boom(_p: Any) -> Any:
        raise RuntimeError("gemini down")

    social.graph.reply = boom
    post_webhook(social.client, ig_dm("hi"))
    assert social.meta.sends[0]["message"]["text"] == social_meta.SOCIAL_FALLBACK_REPLY
    assert (SHOP, "social", "RuntimeError", "gemini down") in social.db.errors


def test_unsent_messages_are_deleted(social: SimpleNamespace) -> None:
    post_webhook(social.client, ig_dm("hi", mid="m-1"))
    social.db.takeover.add((SHOP, "conv-1"))
    post_webhook(social.client, ig_dm("my phone is 0300", mid="m-del"))
    assert any(m["mid"] == "m-del" for m in social.db.messages)
    post_webhook(social.client, ig_dm("", mid="m-del", is_deleted=True))
    assert not any(m["mid"] == "m-del" for m in social.db.messages)
    removed = social.graph.updates[-1][1]["messages"][0]
    assert type(removed).__name__ == "RemoveMessage" and removed.id == "meta:m-del"


def test_unreachable_user_is_not_recorded_as_an_error(social: SimpleNamespace) -> None:
    social.meta.fail_with = social_meta.MetaAPIError(551, None, 400)
    post_webhook(social.client, ig_dm("hi"))
    assert [e for e in social.db.errors if e[1] == "social_send"] == []
    social.meta.fail_with = social_meta.MetaAPIError(100, None, 400)
    post_webhook(social.client, ig_dm("hi", mid="m-2", sender="IGSID2"))
    assert [e[1] for e in social.db.errors] == ["social_send"]


# --------------------------------------------------------------------------
# Tenant isolation
# --------------------------------------------------------------------------
def test_each_account_maps_to_its_own_store_and_unknown_accounts_are_ignored(social: SimpleNamespace) -> None:
    post_webhook(social.client, ig_dm("hi", mid="a-1", account=IG))
    post_webhook(social.client, ig_dm("hi", mid="b-1", account=IG_B))
    post_webhook(social.client, ig_dm("hi", mid="x-1", account="999999"))
    threads = [cfg["configurable"]["thread_id"] for _, cfg in social.graph.invocations]
    assert threads == [f"{SHOP}:conv-1", f"{SHOP_B}:conv-2"]
    tokens = [s["token"] for s in social.meta.sends]
    assert tokens == ["PAGE-TOKEN-A", "PAGE-TOKEN-B"]

    social.db.tenants[SHOP_B]["is_active"] = False
    post_webhook(social.client, ig_dm("hi", mid="b-2", account=IG_B))
    social.db.tenants[SHOP]["social_ai_enabled"] = False
    post_webhook(social.client, ig_dm("hi", mid="a-2", account=IG))
    assert len(social.graph.invocations) == 2


def test_a_merchant_cannot_disconnect_another_stores_page(social: SimpleNamespace) -> None:
    url = f"/merchant/{SHOP}/social/{PAGE_B}/disconnect?token={TOKEN_A}"
    assert social.client.post(url).status_code == 404
    assert social.db.accounts[PAGE_B]["status"] == "active"
    ok = social.client.post(f"/merchant/{SHOP}/social/{PAGE}/disconnect?token={TOKEN_A}")
    assert ok.status_code == 200 and social.db.accounts[PAGE]["status"] == "disconnected"
    assert any(c["method"] == "DELETE" and c["path"] == f"{PAGE}/subscribed_apps" for c in social.meta.calls)
    post_webhook(social.client, fb_dm("hi"))
    assert social.graph.invocations == []  # a disconnected Page gets no AI


# --------------------------------------------------------------------------
# Comment-to-DM
# --------------------------------------------------------------------------
def ig_comment(text: str, comment_id: str = "c-1", author: str = "u-77") -> dict[str, Any]:
    return {"object": "instagram", "entry": [{"id": IG, "time": 1, "changes": [{"field": "comments", "value": {
        "id": comment_id, "text": text, "from": {"id": author, "username": "ayesha"}, "media": {"id": "media-1"}}}]}]}


def test_comment_with_buying_intent_gets_exactly_one_private_reply(social: SimpleNamespace) -> None:
    post_webhook(social.client, ig_comment("What's the price of this one?"))
    post_webhook(social.client, ig_comment("What's the price of this one?"))  # Meta retry
    (send,) = social.meta.sends
    assert send["recipient"] == {"comment_id": "c-1"} and "messaging_type" not in send["data"]
    assert "AI assistant" in send["message"]["text"] and send["message"]["text"].startswith("Hi ayesha!")
    assert social.graph.invocations == [] and social.db.reserved == []

    post_webhook(social.client, ig_comment("Love this colour 😍", comment_id="c-2"))
    post_webhook(social.client, ig_comment("price?", comment_id="c-3", author=IG))  # the brand's own comment
    assert len(social.meta.sends) == 1

    social.db.tenants[SHOP]["comment_dm_enabled"] = False
    post_webhook(social.client, ig_comment("link please", comment_id="c-4"))
    assert len(social.meta.sends) == 1


def test_facebook_comments_and_custom_keywords_and_message(social: SimpleNamespace) -> None:
    social.db.tenants[SHOP].update(comment_dm_keywords="kitni, size", comment_dm_message="Check your DMs! - Brand A")
    payload = {"object": "page", "entry": [{"id": PAGE, "changes": [{"field": "feed", "value": {
        "item": "comment", "verb": "add", "comment_id": "fbc-1", "post_id": "p-1",
        "from": {"id": "fb-u-1", "name": "Ali Khan"}, "message": "Ye kitni ki hai?"}}]}]}
    post_webhook(social.client, payload)
    payload["entry"][0]["changes"][0]["value"].update(verb="edited", comment_id="fbc-2")
    post_webhook(social.client, payload)
    (send,) = social.meta.sends
    assert send["recipient"] == {"comment_id": "fbc-1"} and send["message"]["text"] == "Check your DMs! - Brand A"


def test_comment_keyword_matching() -> None:
    assert social_meta.comment_matches("PRICE pls", None)
    assert social_meta.comment_matches("how much for 2?", None)
    assert not social_meta.comment_matches("priceless vibes", None)
    assert not social_meta.comment_matches("so pretty", None)
    assert social_meta.comment_matches("so pretty?", "?")


# --------------------------------------------------------------------------
# Merchant replies from the dashboard into social threads
# --------------------------------------------------------------------------
def _setup_reply(social: SimpleNamespace, hours_ago: float) -> None:
    social.db.ticket = {"ticket_id": 3, "conversation_id": "conv-s", "customer_email": "a@b.com",
                        "issue": "Refund", "channel": "instagram"}
    social.db.social_conversation = {
        "channel": "instagram", "social_page_id": PAGE, "external_user": "IGSID9",
        "last_inbound_at": dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours_ago)}


def test_merchant_reply_inside_24h_is_a_normal_response(social: SimpleNamespace) -> None:
    _setup_reply(social, 2)
    response = social.client.post(f"/merchant/{SHOP}/tickets/3/reply?token={TOKEN_A}", json={"reply_text": "Refund sent!"})
    assert response.status_code == 200
    data = response.json()
    assert data["delivery"] == "sent" and data["channel"] == "instagram" and data["email"] == "skipped"
    (send,) = social.meta.sends
    assert send["recipient"] == {"id": "IGSID9"} and send["data"]["messaging_type"] == "RESPONSE"
    assert "tag" not in send["data"] and (SHOP, "conv-s") in social.db.takeover


def test_merchant_reply_after_24h_uses_the_human_agent_tag(social: SimpleNamespace) -> None:
    _setup_reply(social, 72)
    response = social.client.post(f"/merchant/{SHOP}/tickets/3/reply?token={TOKEN_A}", json={"reply_text": "Sorry for the wait"})
    assert response.status_code == 200 and response.json()["delivery"] == "sent_human_agent"
    send = social.meta.sends[0]
    assert send["data"]["messaging_type"] == "MESSAGE_TAG" and send["data"]["tag"] == "HUMAN_AGENT"


def test_merchant_reply_after_7_days_is_refused_and_nothing_changes(social: SimpleNamespace) -> None:
    _setup_reply(social, 24 * 8)
    response = social.client.post(f"/merchant/{SHOP}/tickets/3/reply?token={TOKEN_A}", json={"reply_text": "Hello?"})
    assert response.status_code == 409 and "7 days" in response.json()["detail"]
    assert social.meta.sends == [] and social.db.messages == [] and social.db.takeover == set()


def test_merchant_reply_that_meta_rejects_is_not_stored(social: SimpleNamespace) -> None:
    _setup_reply(social, 1)
    social.meta.fail_with = social_meta.MetaAPIError(10, None, 400)
    response = social.client.post(f"/merchant/{SHOP}/tickets/3/reply?token={TOKEN_A}", json={"reply_text": "Hi"})
    assert response.status_code == 502 and social.db.messages == [] and social.db.takeover == set()


def test_window_boundaries() -> None:
    now = dt.datetime(2026, 12, 19, 12, tzinfo=dt.timezone.utc)
    assert social_meta.reply_window(now - dt.timedelta(hours=23, minutes=59), now) == "standard"
    assert social_meta.reply_window(now - dt.timedelta(hours=24), now) == "human_agent"
    assert social_meta.reply_window(now - dt.timedelta(days=6, hours=23), now) == "human_agent"
    assert social_meta.reply_window(now - dt.timedelta(days=7), now) == "closed"
    assert social_meta.reply_window(None, now) == "closed"
    assert social_meta.reply_window(dt.datetime(2026, 12, 19, 11), now) == "standard"  # naive = UTC


# --------------------------------------------------------------------------
# Connect flow, data deletion, Graph client
# --------------------------------------------------------------------------
def test_connect_redirects_to_facebook_login_for_business_and_callback_stores_pages(social: SimpleNamespace) -> None:
    start = social.client.get(f"/merchant/{SHOP}/social/connect?token={TOKEN_A}", follow_redirects=False)
    assert start.status_code == 303
    location = start.headers["location"]
    assert location.startswith("https://www.facebook.com/v27.0/dialog/oauth?")
    assert "config_id=cfg-77" in location and "response_type=code" in location
    assert "redirect_uri=https%3A%2F%2Fapi.example.com%2Fmeta%2Fcallback" in location
    nonce = start.cookies.get(main.META_STATE_COOKIE)
    state = social_meta.sign_state(SHOP, nonce)
    assert "state=" + state in location  # "~" is an unreserved URL character

    def callback(state_value: str, cookie: str | None) -> httpx.Response:
        fresh = TestClient(main.app, base_url="https://testserver")
        headers = {"Cookie": f"{main.META_STATE_COOKIE}={cookie}"} if cookie else {}
        return fresh.get(f"/meta/callback?code=abc&state={state_value}", headers=headers)

    assert callback(state, None).status_code == 400
    assert callback(state, "someone-else").status_code == 400
    forged = social_meta.sign_state(SHOP_B, nonce).replace(SHOP_B, SHOP)
    assert callback(forged, nonce).status_code == 400
    assert social.db.upserts == []

    done = callback(state, nonce)
    assert done.status_code == 200 and "Connected: Brand A + Instagram @brand_a" in done.text
    (stored,) = social.db.upserts
    assert stored["shop"] == SHOP and stored["page_id"] == PAGE and stored["page_token"] == "NEW-PAGE-TOKEN"
    assert stored["ig_user_id"] == IG and stored["connected_by"] == database.keyed_hash("fb-user-9", "meta-user")
    sub = [c for c in social.meta.calls if c["path"] == f"{PAGE}/subscribed_apps"][0]
    assert sub["method"] == "POST" and sub["token"] == "NEW-PAGE-TOKEN"
    assert sub["data"]["subscribed_fields"] == "messages,messaging_postbacks,message_echoes,feed"
    assert "NEW-PAGE-TOKEN" not in done.text and "USER-TOKEN" not in done.text


def test_dashboard_shows_the_social_section_and_settings_when_configured(social: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    async def counts(*_a: Any) -> dict[str, int]:
        return {"open_tickets": 1, "resolved_tickets": 0, "conversations": 3}

    async def tickets(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        return [{"ticket_id": 9, "conversation_id": "conv-1", "customer_email": None, "issue": "Where is it",
                 "status": "open", "channel": "instagram",
                 "created_at": dt.datetime(2026, 12, 19, tzinfo=dt.timezone.utc)}]

    monkeypatch.setattr(database, "ticket_counts", counts)
    monkeypatch.setattr(database, "list_tickets", tickets)
    monkeypatch.setenv("ADMIN_SECRET", "s")
    page = social.client.get(f"/merchant/{SHOP}", headers={"X-Admin-Secret": "s"})
    assert page.status_code == 200
    assert "Instagram &amp; Facebook" in page.text and "Instagram @brand_a" in page.text
    assert "Instagram DM" in page.text and "comment_dm_enabled" in page.text
    assert "PAGE-TOKEN" not in page.text and "Brand B" not in page.text


def _signed_request(payload: dict[str, Any], secret: str = APP_SECRET) -> str:
    raw = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(hmac.new(secret.encode(), raw.encode(), hashlib.sha256).digest()).decode().rstrip("=")
    return f"{sig}.{raw}"


def test_data_deletion_callback(social: SimpleNamespace) -> None:
    good = _signed_request({"algorithm": "HMAC-SHA256", "user_id": "218471", "issued_at": 1})
    response = social.client.post("/meta/data-deletion", content=f"signed_request={good}",
                                  headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert response.status_code == 200
    data = response.json()
    assert data["url"].startswith("https://api.example.com/meta/data-deletion/status?code=")
    assert data["confirmation_code"].isalnum() and social.db.deleted_by == [database.keyed_hash("218471", "meta-user")]
    bad = _signed_request({"algorithm": "HMAC-SHA256", "user_id": "1"}, secret="wrong")
    assert social.client.post("/meta/data-deletion", content=f"signed_request={bad}").status_code == 400
    status = social.client.get(f"/meta/data-deletion/status?code={data['confirmation_code']}")
    assert status.status_code == 200 and data["confirmation_code"] in status.text


@pytest.mark.asyncio
async def test_graph_client_retries_keeps_tokens_out_of_urls_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("META_APP_SECRET", APP_SECRET)
    monkeypatch.setattr(social_meta, "RETRY_BASE_DELAY", 0)
    seen: list[httpx.Request] = []
    responses = [httpx.Response(500, json={"error": {"code": 2, "message": "Service temporarily unavailable"}}),
                 httpx.Response(200, json={"recipient_id": "1", "message_id": "mid-9"})]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return responses.pop(0)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(social_meta.httpx, "AsyncClient",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    mid = await social_meta.send_message(PAGE, "SECRET-PAGE-TOKEN", {"id": "PSID"}, {"text": "hi"})
    assert mid == "mid-9" and len(seen) == 2
    assert "SECRET-PAGE-TOKEN" not in str(seen[0].url) and b"access_token=SECRET-PAGE-TOKEN" in seen[0].content
    assert social_meta.appsecret_proof("SECRET-PAGE-TOKEN").encode() in seen[0].content

    responses[:] = [httpx.Response(400, json={"error": {"code": 190, "message": "token SECRET-PAGE-TOKEN invalid"}})]
    with pytest.raises(social_meta.MetaAPIError) as caught:
        await social_meta.send_message(PAGE, "SECRET-PAGE-TOKEN", {"id": "PSID"}, {"text": "hi"})
    assert caught.value.token_invalid and "SECRET-PAGE-TOKEN" not in str(caught.value)


def test_markdown_is_flattened_for_social() -> None:
    text = "Track it [here](https://track.example/1) or **call** us.\n\n\n\n## Hours\nhttps://x.y"
    assert social_meta.flatten_markdown(text) == "Track it here: https://track.example/1 or call us.\n\nHours\nhttps://x.y"


def test_web_chat_response_shape_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """The widget path still returns exactly the old JSON after the run_agent_turn refactor."""
    monkeypatch.setenv("SHOPIFY_CLIENT_SECRET", "shopify-secret")
    db = FakeDB()
    db.install(monkeypatch)

    async def verify(*_a: Any) -> tuple[str, str]:
        return "conv-w", "secret-w"

    monkeypatch.setattr(database, "verify_or_create_conversation", verify)
    main.rate_limiter.reset()
    main.app.state.db_pool = object()
    main.app.state.graph = FakeGraph("Hi web!")
    params = {"shop": SHOP, "path_prefix": "/apps/ai-support", "logged_in_customer_id": "",
              "timestamp": str(int(__import__("time").time()))}
    message = "".join(sorted(f"{k}={v}" for k, v in params.items()))
    params["signature"] = hmac.new(b"shopify-secret", message.encode(), hashlib.sha256).hexdigest()
    from urllib.parse import urlencode

    response = TestClient(main.app).post(f"/apps/ai-support?{urlencode(params)}", json={"message": "hi"})
    assert response.json() == {"conversation_id": "conv-w", "session_secret": "secret-w", "reply": "Hi web!",
                               "products": [], "requires_confirmation": False}
