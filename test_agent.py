"""Test suite for the Shopify LangGraph support backend.

Run:  pip install pytest pytest-asyncio httpx cryptography && pytest -q test_agent.py
Requires Python >= 3.11 (async context propagation for LangGraph interrupt()).
No Postgres, Shopify or Gemini access is needed: everything external is faked.
"""

import hashlib
import hmac
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

import os

from cryptography.fernet import Fernet

os.environ.setdefault("ENCRYPTION_KEY", Fernet.generate_key().decode())

import agent_graph
import database
import main
import shopify_tools
from shopify_tools import (
    OrderVerificationError,
    ShopifyAPIError,
    _verify_and_fetch_order,
    cancel_order,
    fetch_order,
    save_support_ticket,
    search_products,
    update_address,
    change_item,
)

SHOP = "test-shop.myshopify.com"
SECRET = "test-client-secret"
TOKEN = "shpat_test_token"
NOT_FOUND = "Order not found or the contact details do not match."


# --------------------------------------------------------------------------
# Helpers / fakes
# --------------------------------------------------------------------------
def sign_proxy(params: dict[str, str], secret: str = SECRET) -> str:
    message = "".join(sorted(f"{k}={v}" for k, v in params.items()))
    return hmac.new(secret.encode(), message.encode(), hashlib.sha256).hexdigest()


def signed_items(extra: dict[str, str] | None = None, timestamp: float | None = None) -> list[tuple[str, str]]:
    params = {"shop": SHOP, "path_prefix": "/apps/ai-support", "logged_in_customer_id": "",
              "timestamp": str(int(timestamp if timestamp is not None else time.time()))}
    params.update(extra or {})
    return [*params.items(), ("signature", sign_proxy(params))]


def make_state(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "messages": [], "shop_domain": SHOP, "conversation_id": "c1",
        "logged_in_customer_id": None, "brand_name": "Test", "brand_tone": "polite",
    }
    base.update(overrides)
    return base


def make_config(conv: str = "c1") -> dict[str, Any]:
    return {"configurable": {"thread_id": f"{SHOP}:{conv}", "db_pool": object(), "client_key": "ip-hash"}}


def make_order(**overrides: Any) -> dict[str, Any]:
    order = {
        "id": "gid://shopify/Order/9001", "name": "#1001", "email": "Buyer@Example.com",
        "cancelledAt": None, "displayFinancialStatus": "PAID",
        "displayFulfillmentStatus": "UNFULFILLED",
        "totalOutstandingSet": {"shopMoney": {"amount": "0.0", "currencyCode": "USD"}},
        "customer": {"id": "gid://shopify/Customer/7"},
        "createdAt": None, "tags": [], "phone": None, "billingAddress": None,
        "shippingAddress": {"firstName": "A", "lastName": "B", "company": None, "phone": None,
                            "address1": "1 Main St", "city": "Karachi", "provinceCode": "SD",
                            "zip": "74000", "countryCode": "PK"},
        "lineItems": {"edges": [{"node": {"title": "Shoes", "quantity": 1}}]},
        "fulfillments": [],
    }
    order.update(overrides)
    return order


class FakeShopify:
    """Stands in for shopify_tools.shopify_graphql and records every call."""

    def __init__(self, order: dict[str, Any] | None = None, products: dict[str, Any] | None = None) -> None:
        self.order = order if order is not None else make_order()
        self.products = products or {}
        self.customer_error = False
        self.cancel_stays = False  # simulate a cancellation job that completes without cancelling
        self.cancel_queries: list[str] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, shop_domain: str, access_token: str, query: str,
                       variables: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        self.calls.append((query, variables or {}))
        assert shop_domain == SHOP and access_token == TOKEN
        if "SwapOrder" in query or "orderEdit" in query:
            return self.order_edit(query, variables or {})
        if "orderCancel" in query:
            self.cancel_queries.append(query)
            if not self.cancel_stays:
                self.order["cancelledAt"] = "2026-11-24T10:00:00Z"
            return {"orderCancel": {"jobResult": {"id": "gid://shopify/Job/1", "done": False},
                                    "orderCancelUserErrors": [], "userErrors": []}}
        if "CancelJob" in query:
            return {"job": {"id": "gid://shopify/Job/1", "done": True}}
        if "OrderState" in query:
            return {"order": {"id": self.order["id"], "cancelledAt": self.order.get("cancelledAt"),
                              "displayFinancialStatus": self.order.get("displayFinancialStatus")}}
        if "orderUpdate" in query:
            return {"orderUpdate": {"order": {"id": self.order["id"], "name": self.order["name"],
                                              "totalOutstandingSet": self.order["totalOutstandingSet"]},
                                    "userErrors": []}}
        if "customer(" in query:
            if self.customer_error:
                raise ShopifyAPIError("GraphQL error: Access denied for customer field")
            return {"customer": {"email": "acct@example.com"}}
        if "CustomerOrderEmail" in query:
            return {"orders": {"edges": [{"node": {"email": "order@example.com"}}]}}
        if "orders(" in query:
            return {"orders": {"edges": [{"node": self.order}]}}
        if "products(" in query:
            return self.products
        raise AssertionError(f"Unexpected query: {query[:60]}")

    # Order editing (item swaps): a SwapOrder read plus begin / add / set quantity / commit.
    swap_order: dict[str, Any] | None = None
    calc_outstanding: str | None = None  # outstanding balance the staged edit reports (None = unchanged)
    edit_errors: dict[str, str] = {}

    def order_edit(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        order = self.swap_order
        assert order is not None, "set shopify.swap_order first"
        errors = lambda name: [{"field": None, "message": self.edit_errors[name]}] if name in self.edit_errors else []
        if "SwapOrder" in query:
            assert variables == {"id": order["id"]}
            return {"order": order}
        if "orderEditBegin" in query:
            nodes = [{"id": ln["id"].replace("LineItem", "CalculatedLineItem"), "quantity": ln["currentQuantity"],
                      "variant": {"id": ln["variant"]["id"]}} for ln in order["lineItems"]["nodes"]]
            return {"orderEditBegin": {"calculatedOrder": {"id": "gid://shopify/CalculatedOrder/77",
                                                           "lineItems": {"nodes": nodes}},
                                       "userErrors": errors("begin")}}
        if "orderEditAddVariant" in query:
            return {"orderEditAddVariant": {"calculatedLineItem": {"id": "gid://shopify/CalculatedLineItem/new", "quantity": 1},
                                            "userErrors": errors("add")}}
        if "orderEditSetQuantity" in query:
            amount = self.calc_outstanding if self.calc_outstanding is not None else order["totalOutstandingSet"]["shopMoney"]["amount"]
            return {"orderEditSetQuantity": {"calculatedOrder": {
                "id": "gid://shopify/CalculatedOrder/77",
                "totalOutstandingSet": {"shopMoney": {"amount": amount, "currencyCode": "USD"}}},
                "userErrors": errors("remove")}}
        if "orderEditCommit" in query:
            return {"orderEditCommit": {"order": {"id": order["id"], "name": order["name"]}, "userErrors": errors("commit")}}
        raise AssertionError(f"Unexpected order edit query: {query[:60]}")

    def edit_calls(self) -> list[str]:
        names = ("orderEditBegin", "orderEditAddVariant", "orderEditSetQuantity", "orderEditCommit")
        return [next(n for n in names if n in q) for q, _ in self.calls if any(n in q for n in names)]

    @property
    def mutations(self) -> int:
        return sum(1 for q, _ in self.calls if "mutation" in q)


@pytest.fixture
def shopify(monkeypatch: pytest.MonkeyPatch) -> FakeShopify:
    fake = FakeShopify()
    monkeypatch.setattr(shopify_tools, "shopify_graphql", fake)
    fake.tenant = {"access_token": TOKEN, "brand_name": "Test", "brand_tone": "polite",
                   "faq_markdown": "Returns: 30 days.", "escalation_email": None, "allow_auto_cancel": True,
                   "is_active": True, "is_demo": False, "cancellation_window_hours": 24,
                   "non_cancellable_tags": "", "retention_offer_enabled": False}
    fake.published = {}          # handle -> True/False (None = unknown)
    fake.lookup_blocked = False
    fake.failures = []           # subjects recorded for failed lookups
    fake.bumps = []              # usage counters bumped by the tools
    fake.alert_marks = []        # (ticket_id, sent, error)
    fake.events = []             # (kind, order_number) self-service events recorded by the tools

    async def get_tenant(_pool: Any, shop: str) -> dict[str, Any]:
        return {**fake.tenant, "shop_domain": shop}

    async def storefront_published(host: str, handle: str) -> bool | None:
        return fake.published.get(handle)

    async def lookup_blocked(_pool: Any, shop: str, subjects: list[str]) -> bool:
        return fake.lookup_blocked

    async def record_failure(_pool: Any, shop: str, subjects: list[str]) -> None:
        fake.failures.append(subjects)

    async def bump_usage(_pool: Any, shop: str, **counters: int) -> None:
        fake.bumps.append(counters)

    async def set_hash(_pool: Any, shop: str, conv: str, email: str | None) -> None:
        return None

    async def mark_alert(_pool: Any, ticket_id: int, sent: bool, error: str | None) -> None:
        fake.alert_marks.append((ticket_id, sent, error))

    async def record_event(_pool: Any, shop: str, kind: str, order_number: str | None = None) -> None:
        assert kind in database.SELF_SERVICE_KINDS
        fake.events.append((kind, order_number))

    for name, fn in (("get_tenant", get_tenant), ("lookup_blocked", lookup_blocked),
                     ("record_lookup_failure", record_failure), ("bump_usage", bump_usage),
                     ("set_conversation_email_hash", set_hash), ("mark_ticket_alert", mark_alert),
                     ("record_self_service_event", record_event)):
        monkeypatch.setattr(shopify_tools.database, name, fn)
    monkeypatch.setattr(shopify_tools, "_storefront_published", storefront_published)
    return fake


def patch_metering(monkeypatch: pytest.MonkeyPatch, reserve: bool = True) -> SimpleNamespace:
    """Fake the usage-metering database calls used by the chat endpoint."""
    calls = SimpleNamespace(reserved=[], bumps=[], tokens=[], errors=[])

    async def reserve_message(_pool: Any, shop: str, quota: int | None) -> bool:
        calls.reserved.append((shop, quota))
        return reserve

    async def bump_usage(_pool: Any, shop: str, **counters: int) -> None:
        calls.bumps.append((shop, counters))

    async def add_tokens(_pool: Any, shop: str, tokens_in: int, tokens_out: int) -> None:
        calls.tokens.append((shop, tokens_in, tokens_out))

    async def record_error(_pool: Any, shop: str | None, source: str, error_class: str, message: str) -> None:
        calls.errors.append((shop, source, error_class))

    for name, fn in (("reserve_message", reserve_message), ("bump_usage", bump_usage),
                     ("add_tokens", add_tokens), ("record_error", record_error)):
        monkeypatch.setattr(main.database, name, fn)
    return calls


@pytest.fixture(autouse=True)
def _env_and_limiter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPIFY_CLIENT_SECRET", SECRET)
    monkeypatch.setenv("SHOPIFY_CLIENT_ID", "client-id")
    monkeypatch.setenv("APP_URL", "https://app.example.com")
    monkeypatch.setenv("ENCRYPTION_KEY", os.environ["ENCRYPTION_KEY"])
    database._fernet.cache_clear()
    main.rate_limiter.reset()
    main.login_limiter.reset()
    main.dashboard_limiter.reset()
    shopify_tools._CUSTOMER_SCOPE_MISSING.clear()


# --------------------------------------------------------------------------
# 1. App Proxy HMAC verification
# --------------------------------------------------------------------------
def test_proxy_signature_valid() -> None:
    assert main.verify_proxy_signature(signed_items(), SECRET) is True


def test_proxy_signature_rejects_tampered_param() -> None:
    items = [("shop", "evil-shop.myshopify.com") if k == "shop" else (k, v) for k, v in signed_items()]
    assert main.verify_proxy_signature(items, SECRET) is False


def test_proxy_signature_rejects_added_param_and_wrong_secret() -> None:
    assert main.verify_proxy_signature([*signed_items(), ("logged_in_customer_id", "99")], SECRET) is False
    assert main.verify_proxy_signature(signed_items(), "another-secret") is False


def test_proxy_signature_rejects_expired_and_future_timestamps() -> None:
    assert main.verify_proxy_signature(signed_items(timestamp=time.time() - 200), SECRET) is False
    assert main.verify_proxy_signature(signed_items(timestamp=time.time() + 200), SECRET) is False


def test_proxy_signature_requires_signature_and_timestamp() -> None:
    assert main.verify_proxy_signature([(k, v) for k, v in signed_items() if k != "signature"], SECRET) is False
    assert main.verify_proxy_signature([("shop", SHOP), ("signature", "abc")], SECRET) is False


def test_endpoint_returns_401_for_tampered_request() -> None:
    items = [("shop", "evil.myshopify.com") if k == "shop" else (k, v) for k, v in signed_items()]
    client = TestClient(main.app)
    response = client.post(f"/apps/ai-support?{urlencode(items)}", json={"message": "hi"})
    assert response.status_code == 401


def test_endpoint_happy_path_and_thread_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeGraph:
        async def aget_state(self, config: dict[str, Any]) -> Any:
            return SimpleNamespace(tasks=[])

        async def ainvoke(self, payload: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
            captured["payload"], captured["config"] = payload, config
            return {"messages": [payload["messages"][0], AIMessage(content="Hello there!")]}

    async def get_tenant(_pool: Any, shop: str) -> dict[str, Any]:
        return {"shop_domain": shop, "brand_name": "Test", "brand_tone": "polite", "is_active": True}

    async def verify(_pool: Any, shop: str, cid: str | None, secret: str | None, cust: str | None) -> tuple[str, str]:
        return "conv-1", "secret-1"

    monkeypatch.setattr(main.database, "get_tenant", get_tenant)
    monkeypatch.setattr(main.database, "verify_or_create_conversation", verify)
    main.app.state.db_pool = object()
    main.app.state.graph = FakeGraph()
    patch_metering(monkeypatch)

    client = TestClient(main.app)
    response = client.post(f"/apps/ai-support?{urlencode(signed_items({'logged_in_customer_id': '7'}))}",
                           json={"message": "hi"})
    assert response.status_code == 200
    assert response.json() == {"conversation_id": "conv-1", "session_secret": "secret-1",
                               "reply": "Hello there!", "products": [], "requires_confirmation": False}
    assert captured["config"]["configurable"]["thread_id"] == f"{SHOP}:conv-1"
    assert captured["payload"]["logged_in_customer_id"] == "7"


def test_webhook_hmac() -> None:
    import base64
    body = b'{"shop_domain":"x"}'
    good = base64.b64encode(hmac.new(SECRET.encode(), body, hashlib.sha256).digest()).decode()
    assert main.verify_webhook_hmac(body, good, SECRET) is True
    assert main.verify_webhook_hmac(body + b" ", good, SECRET) is False
    assert main.verify_webhook_hmac(body, None, SECRET) is False


# --------------------------------------------------------------------------
# 2. session_secret hijacking protection
# --------------------------------------------------------------------------
class FakeCursor:
    def __init__(self, row: dict[str, Any] | None = None) -> None:
        self._row = row

    async def fetchone(self) -> dict[str, Any] | None:
        return dict(self._row) if self._row else None


class FakeConn:
    def __init__(self, rows: dict[str, dict[str, Any]]) -> None:
        self.rows = rows

    async def execute(self, query: str, params: tuple[Any, ...] = ()) -> FakeCursor:
        q = " ".join(query.split())
        if q.startswith("INSERT INTO conversations"):
            cid, shop, secret, customer = params
            self.rows[cid] = {"shop_domain": shop, "session_secret": secret, "logged_in_customer_id": customer}
            return FakeCursor()
        if q.startswith("SELECT") and "FROM conversations" in q:
            return FakeCursor(self.rows.get(params[0]))
        if q.startswith("UPDATE conversations") and "last_active_at" in q:
            return FakeCursor()
        if q.startswith("UPDATE conversations"):
            customer, cid = params
            self.rows[cid]["logged_in_customer_id"] = customer
            return FakeCursor()
        raise AssertionError(f"Unexpected SQL: {q}")


class FakePool:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    @asynccontextmanager
    async def connection(self):  # type: ignore[no-untyped-def]
        yield FakeConn(self.rows)


@pytest.mark.asyncio
async def test_new_conversation_issues_unique_strong_secret() -> None:
    pool = FakePool()
    id_a, secret_a = await database.verify_or_create_conversation(pool, SHOP, None, None, None)  # type: ignore[arg-type]
    id_b, secret_b = await database.verify_or_create_conversation(pool, SHOP, None, None, None)  # type: ignore[arg-type]
    assert id_a != id_b and secret_a != secret_b
    assert len(secret_a) >= 43
    assert pool.rows[id_a]["session_secret"] == database.sha256_hex(secret_a)
    assert secret_a not in str(pool.rows)  # plaintext secret is never stored


@pytest.mark.asyncio
async def test_session_secret_hijack_attempts_are_rejected() -> None:
    pool = FakePool()
    conv_id, secret = await database.verify_or_create_conversation(pool, SHOP, None, None, "7")  # type: ignore[arg-type]

    ok = await database.verify_or_create_conversation(pool, SHOP, conv_id, secret, "7")  # type: ignore[arg-type]
    assert ok == (conv_id, secret)

    attempts = [
        (SHOP, conv_id, "wrong-secret", "7"),                 # guessed secret
        (SHOP, conv_id, None, "7"),                           # no secret
        (SHOP, conv_id, "", "7"),                             # empty secret
        ("other-shop.myshopify.com", conv_id, secret, "7"),   # cross-tenant reuse
        (SHOP, "00000000-unknown", secret, "7"),              # guessed UUID
        (SHOP, conv_id, secret, "8"),                         # different logged-in customer
    ]
    for shop, cid, sec, customer in attempts:
        with pytest.raises(PermissionError, match="Invalid conversation session"):
            await database.verify_or_create_conversation(pool, shop, cid, sec, customer)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_guest_conversation_binds_customer_after_login() -> None:
    pool = FakePool()
    conv_id, secret = await database.verify_or_create_conversation(pool, SHOP, None, None, None)  # type: ignore[arg-type]
    await database.verify_or_create_conversation(pool, SHOP, conv_id, secret, "7")  # type: ignore[arg-type]
    assert pool.rows[conv_id]["logged_in_customer_id"] == "7"


# --------------------------------------------------------------------------
# 3. Double-factor order verification
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_wildcard_order_numbers_never_reach_shopify(shopify: FakeShopify) -> None:
    for bad in ("*", "#*", "abc", "", "   "):
        with pytest.raises(OrderVerificationError, match=NOT_FOUND):
            await _verify_and_fetch_order(SHOP, TOKEN, bad, "buyer@example.com")
    assert shopify.calls == []


@pytest.mark.asyncio
async def test_wildcard_characters_are_stripped_from_query(shopify: FakeShopify) -> None:
    shopify.order = make_order(name="#101")
    order = await _verify_and_fetch_order(SHOP, TOKEN, "10*1", "buyer@example.com")
    assert order["name"] == "#101"
    query_variable = shopify.calls[0][1]["query"]
    assert query_variable == "name:#101" and "*" not in query_variable


@pytest.mark.asyncio
async def test_email_mismatch_and_partial_name_are_rejected(shopify: FakeShopify) -> None:
    with pytest.raises(OrderVerificationError, match=NOT_FOUND):
        await _verify_and_fetch_order(SHOP, TOKEN, "1001", "attacker@example.com")
    with pytest.raises(OrderVerificationError, match=NOT_FOUND):
        await _verify_and_fetch_order(SHOP, TOKEN, "100", "buyer@example.com")  # prefix of 1001
    with pytest.raises(OrderVerificationError, match=NOT_FOUND):
        await _verify_and_fetch_order(SHOP, TOKEN, "1001", "")  # no proof at all


@pytest.mark.asyncio
async def test_email_match_is_case_insensitive_and_logged_in_customer_works(shopify: FakeShopify) -> None:
    assert (await _verify_and_fetch_order(SHOP, TOKEN, "#1001", "  BUYER@example.COM "))["name"] == "#1001"
    assert (await _verify_and_fetch_order(SHOP, TOKEN, "1001", "", logged_in_customer_id="7"))["name"] == "#1001"
    with pytest.raises(OrderVerificationError, match=NOT_FOUND):
        await _verify_and_fetch_order(SHOP, TOKEN, "1001", "", logged_in_customer_id="8")


@pytest.mark.asyncio
async def test_fetch_order_tool_blocks_wrong_email_and_returns_tracking(shopify: FakeShopify) -> None:
    denied = await fetch_order.ainvoke(
        {"order_number": "1001", "email": "attacker@example.com", "phone": "", "state": make_state()}, config=make_config())
    assert denied == NOT_FOUND

    shopify.order = make_order(fulfillments=[{"status": "SUCCESS", "trackingInfo": [
        {"company": "TCS", "number": "TRK123", "url": "https://track.example/TRK123"}]}])
    allowed = await fetch_order.ainvoke(
        {"order_number": "1001", "email": "buyer@example.com", "phone": "", "state": make_state()}, config=make_config())
    assert "TRK123" in allowed and "https://track.example/TRK123" in allowed and "1 x Shoes" in allowed


# --------------------------------------------------------------------------
# 4. interrupt() -> Command(resume=...) cancellation flow
# --------------------------------------------------------------------------
def build_cancel_graph() -> Any:
    tool_call = {"name": "cancel_order", "id": "call_1", "type": "tool_call",
                 "args": {"order_number": "#1001", "email": "buyer@example.com", "phone": ""}}

    async def agent(_state: agent_graph.AgentState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="", tool_calls=[tool_call])]}

    builder = StateGraph(agent_graph.AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([cancel_order]))
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "tools")
    builder.add_edge("tools", END)
    return builder.compile(checkpointer=MemorySaver())


def pending_interrupts(snapshot: Any) -> list[Any]:
    return [i for task in snapshot.tasks for i in task.interrupts]


@pytest.mark.asyncio
async def test_cancel_requires_confirmation_then_executes_on_yes(shopify: FakeShopify) -> None:
    graph, config = build_cancel_graph(), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="cancel #1001")]}, config)

    pending = pending_interrupts(await graph.aget_state(config))
    assert len(pending) == 1
    assert pending[0].value["type"] == "confirm_cancel"
    assert "#1001" in pending[0].value["message"]
    assert shopify.mutations == 0, "orderCancel must not run before confirmation"

    final = await graph.ainvoke(Command(resume=True), config)
    assert shopify.mutations == 1
    mutation_query, variables = next((q, v) for q, v in shopify.calls if "orderCancel" in q)
    assert variables == {"orderId": "gid://shopify/Order/9001"}
    assert "reason: CUSTOMER" in mutation_query and "restock: true" in mutation_query
    assert "cancelled" in final["messages"][-1].content.lower()


@pytest.mark.asyncio
async def test_cancel_not_called_when_user_says_no(shopify: FakeShopify) -> None:
    graph, config = build_cancel_graph(), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="cancel #1001")]}, config)
    assert len(pending_interrupts(await graph.aget_state(config))) == 1

    final = await graph.ainvoke(Command(resume=False), config)
    assert final["messages"][-1].content == "Cancellation aborted by customer."
    assert shopify.mutations == 0


@pytest.mark.asyncio
async def test_cancel_rechecks_status_after_confirmation(shopify: FakeShopify) -> None:
    graph, config = build_cancel_graph(), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="cancel #1001")]}, config)

    shopify.order = make_order(displayFulfillmentStatus="FULFILLED")  # merchant ships it meanwhile
    final = await graph.ainvoke(Command(resume=True), config)
    assert shopify.mutations == 0
    # On resume the tool re-runs from the top, so the first status check usually catches it;
    # the post-confirmation re-check is the second line of defence. Either way nothing is cancelled.
    assert "no longer be cancelled" in final["messages"][-1].content


@pytest.mark.asyncio
async def test_cancel_refused_without_interrupt_for_wrong_email_or_fulfilled(shopify: FakeShopify) -> None:
    wrong = await cancel_order.ainvoke(
        {"order_number": "1001", "email": "attacker@example.com", "phone": "", "state": make_state()}, config=make_config())
    assert wrong == NOT_FOUND

    shopify.order = make_order(displayFulfillmentStatus="FULFILLED")
    fulfilled = await cancel_order.ainvoke(
        {"order_number": "1001", "email": "buyer@example.com", "phone": "", "state": make_state()}, config=make_config())
    assert "can no longer be cancelled" in fulfilled
    assert shopify.mutations == 0


# --------------------------------------------------------------------------
# 5. search_products checkout permalinks
# --------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_search_products_builds_buy_permalinks_for_in_stock_variants(shopify: FakeShopify) -> None:
    shopify.products = {
        "shop": {"currencyCode": "USD"},
        "products": {"edges": [{"node": {
            "title": "Runner Shoe", "handle": "runner-shoe",
            "onlineStoreUrl": "https://test-shop.myshopify.com/products/runner-shoe",
            "featuredImage": {"url": "https://cdn.example/shoe.jpg"},
            "variants": {"edges": [
                {"node": {"id": "gid://shopify/ProductVariant/111", "title": "Size 9", "price": "59.00",
                          "inventoryQuantity": 5, "availableForSale": True, "image": None}},
                {"node": {"id": "gid://shopify/ProductVariant/222", "title": "Size 10", "price": "59.00",
                          "inventoryQuantity": 0, "availableForSale": False, "image": None}},
                {"node": {"id": "gid://shopify/ProductVariant/333", "title": "Size 11", "price": "59.00",
                          "inventoryQuantity": None, "availableForSale": True, "image": None}},
            ]},
        }}]},
    }
    result = await search_products.ainvoke({"query": 'shoes" OR status:DRAFT \\', "state": make_state()},
                                           config=make_config())

    assert f"https://{SHOP}/cart/111:1" in result
    assert "/cart/222:1" not in result and "/cart/333:1" in result  # untracked + availableForSale is sellable
    assert "Size 9" in result and "$59.00" in result and "https://cdn.example/shoe.jpg" in result

    query_variable = shopify.calls[0][1]["query"]
    assert query_variable.startswith("status:ACTIVE ")
    assert '"' not in query_variable and "\\" not in query_variable and ":" not in query_variable[len("status:ACTIVE"):]


@pytest.mark.asyncio
async def test_search_products_reports_no_in_stock_matches(shopify: FakeShopify) -> None:
    shopify.products = {"shop": {"currencyCode": "USD"}, "products": {"edges": []}}
    result = await search_products.ainvoke({"query": "unicorn saddle", "state": make_state()}, config=make_config())
    assert result.startswith("No in-stock products matched")
    assert "/cart/" not in result


# --------------------------------------------------------------------------
# 6. Graph tool-binding guardrails
# --------------------------------------------------------------------------
def test_specialists_bind_only_allowed_tools() -> None:
    names = {route: {t.name for t in tools} for route, tools in agent_graph.SPECIALIST_TOOLS.items()}
    assert names == {
        "order": {"fetch_order", "cancel_order", "update_address", "change_item", "read_faq", "save_support_ticket"},
        "sales": {"search_products", "read_faq"},
        "policy": {"read_faq", "save_support_ticket"},
        "escalation": {"save_support_ticket", "read_faq"},
    }
    every_tool = set().union(*names.values())
    assert not any(word in name for name in every_tool for word in ("revenue", "refund", "admin", "dashboard"))


def test_confirmation_phrase_parsing() -> None:
    for yes in ("yes", "Y", "Confirm", "yes please", "Cancel it", "update it", "proceed", "Yes, confirm"):
        assert main._is_approval(yes) is True
    for no in ("no", "No, cancel", "maybe", "do not cancel it", ""):
        assert main._is_approval(no) is False


def _board(title: str, url: str | None, variant_id: str) -> dict[str, Any]:
    return {"node": {
        "title": title, "handle": title.lower().replace(" ", "-"), "onlineStoreUrl": url,
        "productType": "snowboard", "vendor": "V", "tags": [], "featuredImage": None,
        "variants": {"edges": [{"node": {"id": f"gid://shopify/ProductVariant/{variant_id}",
                                         "title": "Default Title", "price": "10.00",
                                         "inventoryQuantity": 3, "availableForSale": True, "image": None}}]}}}


@pytest.mark.asyncio
async def test_search_skips_products_the_storefront_reports_as_unpublished(shopify: FakeShopify) -> None:
    shopify.published = {"hidden-board": False}  # the storefront returns 404 for this product page
    shopify.products = {"shop": {"currencyCode": "USD"}, "products": {"edges": [
        _board("Live Board", "https://test-shop.myshopify.com/products/live-board", "555"),
        _board("Hidden Board", None, "556")]}}
    result = await search_products.ainvoke({"query": "board", "state": make_state()}, config=make_config())
    assert "/cart/555:1" in result and "/cart/556:1" not in result


@pytest.mark.asyncio
async def test_search_keeps_products_when_publication_is_unknown(shopify: FakeShopify) -> None:
    shopify.products = {"shop": {"currencyCode": "USD"}, "products": {"edges": [
        _board("First Board", None, "601"), _board("Second Board", None, "602")]}}
    result = await search_products.ainvoke({"query": "board", "state": make_state()}, config=make_config())
    assert "/cart/601:1" in result and "/cart/602:1" in result


@pytest.mark.asyncio
async def test_search_products_returns_structured_cards_as_artifact(shopify: FakeShopify) -> None:
    variants = {"edges": [{"node": {"id": "gid://shopify/ProductVariant/777", "title": "Default Title",
                                    "price": "20.00", "inventoryQuantity": 9, "availableForSale": True, "image": None}}]}
    shopify.products = {"shop": {"currencyCode": "USD"}, "products": {"edges": [{"node": {
        "title": "Wax", "handle": "wax", "onlineStoreUrl": "https://test-shop.myshopify.com/products/wax",
        "featuredImage": {"url": "https://cdn.example/wax.jpg"}, "variants": variants}}]}}
    message = await search_products.ainvoke(
        {"type": "tool_call", "id": "t1", "name": "search_products",
         "args": {"query": "wax", "state": make_state()}}, config=make_config())
    card = message.artifact[0]
    assert card["image"] == "https://cdn.example/wax.jpg"
    assert card["variants"][0] == {"id": "777", "title": "Standard", "price": "$20.00",
                                   "url": f"https://{SHOP}/cart/777:1",
                                   "add_url": f"https://{SHOP}/cart/add?id=777&quantity=1"}


def test_checkout_links_are_rewritten_or_stripped() -> None:
    allowed = {"111": f"https://{SHOP}/buy/111:1"}
    text = ("A [Buy](https://x.myshopify.com/cart/111:1) B [Buy Now](https://x.myshopify.com/cart/999:1) "
            "bare https://x.myshopify.com/cart/111:1")
    out = agent_graph._sanitize_checkout_links(text, allowed)
    assert f"[Buy Now \u2192](https://{SHOP}/buy/111:1)" in out
    assert "999" not in out and "/cart/" not in out


def _catalog(title: str, product_type: str, variant_id: str) -> dict[str, Any]:
    return {"shop": {"currencyCode": "USD"}, "products": {"edges": [{"node": {
        "title": title, "handle": "h", "onlineStoreUrl": "https://test-shop.myshopify.com/products/h",
        "productType": product_type, "vendor": "V", "tags": [], "featuredImage": None,
        "variants": {"edges": [{"node": {"id": f"gid://shopify/ProductVariant/{variant_id}", "title": "Default Title",
                                         "price": "5.00", "inventoryQuantity": 4, "availableForSale": True,
                                         "image": None}}]}}}]}}


@pytest.mark.asyncio
async def test_search_falls_back_to_catalog_for_partial_words_and_vague_requests(
    shopify: FakeShopify, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = _catalog("The Complete Snowboard", "snowboard", "888")

    async def fake(shop_domain: str, access_token: str, query: str,
                   variables: dict[str, Any] | None = None, **_: Any) -> dict[str, Any]:
        if "BEST_SELLING" not in query:
            return {"shop": {"currencyCode": "USD"}, "products": {"edges": []}}  # Shopify text search misses
        return catalog

    monkeypatch.setattr(shopify_tools, "shopify_graphql", fake)
    boards = await search_products.ainvoke({"query": "boards", "state": make_state()}, config=make_config())
    assert f"https://{SHOP}/cart/888:1" in boards

    vague = await search_products.ainvoke({"query": "recommend products", "state": make_state()}, config=make_config())
    assert f"https://{SHOP}/cart/888:1" in vague

    unrelated = await search_products.ainvoke({"query": "bicycle", "state": make_state()}, config=make_config())
    assert unrelated.startswith("No in-stock products matched")


def test_confirmation_decision_treats_other_text_as_a_new_request() -> None:
    assert main._confirmation_decision("Yes, confirm") is True
    assert main._confirmation_decision("No, cancel") is False
    assert main._confirmation_decision("not whole order. i want to remove something") is None
    assert main._confirmation_decision("what is your return policy?") is None


def test_internal_product_note_is_stripped_from_replies() -> None:
    text = "Here are two options.\n[Product cards shown to the shopper: A, B]"
    assert agent_graph._INTERNAL_NOTE.sub("", text).strip() == "Here are two options."



# --------------------------------------------------------------------------
# 7. Tickets: automatic email lookup
# --------------------------------------------------------------------------
@pytest.fixture
def created_tickets(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    created: list[dict[str, Any]] = []

    async def fake_create(_pool: Any, shop: str, conv: str, email: str | None, issue: str) -> int:
        created.append({"shop": shop, "conv": conv, "email": email, "issue": issue})
        return 41

    monkeypatch.setattr(shopify_tools.database, "create_ticket", fake_create)
    return created


@pytest.mark.asyncio
async def test_logged_in_shopper_email_is_looked_up_automatically(
    shopify: FakeShopify, created_tickets: list[dict[str, Any]]
) -> None:
    result = await save_support_ticket.ainvoke(
        {"issue": "Need a human", "customer_email": "", "state": make_state(logged_in_customer_id="7")},
        config=make_config())
    assert created_tickets[0]["email"] == "acct@example.com"
    assert "ticket #41" in result and "a***@example.com" in result and "acct@" not in result
    assert any("customer(" in q for q, _ in shopify.calls)


@pytest.mark.asyncio
async def test_email_lookup_falls_back_to_orders_when_customer_scope_is_missing(
    shopify: FakeShopify, created_tickets: list[dict[str, Any]]
) -> None:
    shopify.customer_error = True
    state = make_state(logged_in_customer_id="7")
    for _ in range(2):
        await save_support_ticket.ainvoke({"issue": "Help", "customer_email": "", "state": state}, config=make_config())
    assert [t["email"] for t in created_tickets] == ["order@example.com", "order@example.com"]
    assert SHOP in shopify_tools._CUSTOMER_SCOPE_MISSING
    assert sum(1 for q, _ in shopify.calls if "customer(" in q) == 1  # denied once, then skipped


@pytest.mark.asyncio
async def test_ticket_requires_email_for_guests_and_prefers_the_given_one(
    shopify: FakeShopify, created_tickets: list[dict[str, Any]]
) -> None:
    guest = await save_support_ticket.ainvoke(
        {"issue": "Help", "customer_email": "", "state": make_state()}, config=make_config())
    assert "valid contact email" in guest and created_tickets == [] and shopify.calls == []

    given = await save_support_ticket.ainvoke(
        {"issue": "Help", "customer_email": "me@example.com", "state": make_state(logged_in_customer_id="7")},
        config=make_config())
    assert created_tickets[0]["email"] == "me@example.com" and "me@example.com" in given
    assert shopify.calls == []  # no lookup needed


# --------------------------------------------------------------------------
# 8. Per-store alert channels
# --------------------------------------------------------------------------
def test_webhook_payload_is_slack_compatible_and_escapes_mentions() -> None:
    slack = shopify_tools.build_webhook_payload(
        "https://hooks.slack.com/services/T/B/x", 7, SHOP, "<!channel> refund <http://evil|click>", "a@b.com",
        "https://app.example.com/merchant/s?token=t")
    assert set(slack) == {"text"}
    assert "<!channel>" not in slack["text"] and "&lt;!channel&gt;" in slack["text"]
    assert "<https://app.example.com/merchant/s?token=t|Open Ticket Dashboard>" in slack["text"]

    generic = shopify_tools.build_webhook_payload(
        "https://example.com/hook", 7, SHOP, "Where is it?", None, None, "+923001234567")
    assert generic["ticket_id"] == 7 and generic["whatsapp_number"] == "+923001234567"
    assert generic["text"] == generic["content"] and generic["customer_email"] is None


@pytest.mark.asyncio
async def test_alert_retries_twice_then_gives_up_without_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []

    async def fast_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    monkeypatch.setattr(shopify_tools.asyncio, "sleep", fast_sleep)
    attempts = {"n": 0}

    async def flaky() -> None:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("boom")

    await shopify_tools._retry("t", flaky)
    assert attempts["n"] == 3 and sleeps == [1, 2]

    async def always_fails() -> None:
        attempts["n"] += 1
        raise RuntimeError("boom")

    attempts["n"] = 0
    await shopify_tools._retry("t", always_fails)  # must not raise
    assert attempts["n"] == 3


@pytest.mark.asyncio
async def test_alerts_go_to_email_and_webhook_with_magic_link(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    async def fake_email(message: Any) -> None:
        sent["email"] = message

    async def fake_webhook(url: str, payload: dict[str, Any], *, validate: bool = True) -> None:
        sent["webhook"] = (url, payload)

    monkeypatch.setattr(shopify_tools, "_send_email_alert", fake_email)
    monkeypatch.setattr(shopify_tools, "_post_webhook", fake_webhook)
    monkeypatch.setenv("APP_URL", "https://app.example.com")
    tenant = {"shop_domain": SHOP, "escalation_email": "owner@example.com",
              "webhook_url": "https://hooks.slack.com/services/T/B/x", "dashboard_token": "tok_123"}

    await shopify_tools._deliver_alerts(tenant, 9, "Refund please", "buyer@example.com")

    link = f"https://app.example.com/merchant/{SHOP}?token=tok_123"
    body = sent["email"].get_body(preferencelist=("plain",)).get_content()
    assert sent["email"]["To"] == "owner@example.com" and link in body
    assert sent["webhook"][0].startswith("https://hooks.slack.com") and link in sent["webhook"][1]["text"]


@pytest.mark.asyncio
async def test_alert_with_no_channels_does_not_crash() -> None:
    await shopify_tools._deliver_alerts({"shop_domain": SHOP, "dashboard_token": "t"}, 1, "x", None)


def test_webhook_url_validation_blocks_ssrf() -> None:
    for bad in ("http://example.com/hook", "https://127.0.0.1/x", "https://localhost/x",
                "https://169.254.169.254/latest/meta-data", "https://10.0.0.5/x",
                "https://user:pw@example.com/x", "ftp://example.com/x", ""):
        with pytest.raises(ValueError):
            database.validate_webhook_url(bad)


# --------------------------------------------------------------------------
# 9. Merchant dashboard
# --------------------------------------------------------------------------
TOKEN_A = "token-for-shop-a"
TENANT_A = {"shop_domain": SHOP, "brand_name": "Shop A", "brand_tone": "polite", "faq_markdown": "FAQ",
            "escalation_email": "owner@example.com", "webhook_url": None, "whatsapp_number": None,
            "allow_auto_cancel": True, "is_active": True, "dashboard_token": TOKEN_A}
OTHER_SHOP = "other-shop.myshopify.com"
TENANT_B = {**TENANT_A, "shop_domain": OTHER_SHOP, "dashboard_token": "token-for-shop-b"}
XSS_ISSUE = "<script>alert(1)</script> refund"


@pytest.fixture
def dash(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    import datetime as dt

    resolved: list[tuple[str, int]] = []
    saved: dict[str, Any] = {}

    async def get_tenant(_pool: Any, shop: str) -> dict[str, Any] | None:
        return {SHOP: TENANT_A, OTHER_SHOP: TENANT_B}.get(shop)

    async def counts(_pool: Any, shop: str) -> dict[str, int]:
        return {"open_tickets": 2, "resolved_tickets": 5, "conversations": 11}

    async def list_tickets(_pool: Any, shop: str, status: str = "open", limit: int = 200) -> list[dict[str, Any]]:
        return [{"ticket_id": 3, "conversation_id": "c9", "customer_email": "buyer@example.com",
                 "issue": XSS_ISSUE, "status": "open",
                 "created_at": dt.datetime(2026, 11, 21, 12, 0, tzinfo=dt.timezone.utc), "resolved_at": None}]

    async def get_ticket(_pool: Any, shop: str, ticket_id: int) -> dict[str, Any] | None:
        if shop == SHOP and ticket_id == 3:
            return {"ticket_id": 3, "conversation_id": "c9", "customer_email": "buyer@example.com", "issue": "Refund"}
        return None

    async def resolve_ticket(_pool: Any, shop: str, ticket_id: int) -> bool:
        resolved.append((shop, ticket_id))
        return ticket_id == 3

    async def update_settings(_pool: Any, shop: str, **fields: Any) -> dict[str, Any]:
        saved.update(fields)
        return {**TENANT_A, **fields}

    for name, fn in (("get_tenant", get_tenant), ("ticket_counts", counts), ("list_tickets", list_tickets),
                     ("get_ticket", get_ticket), ("resolve_ticket", resolve_ticket),
                     ("update_tenant_settings", update_settings),
                     ("validate_webhook_url", lambda url: url.strip())):
        monkeypatch.setattr(main.database, name, fn)

    class FakeGraph:
        async def aget_state(self, config: dict[str, Any]) -> Any:
            assert config["configurable"]["thread_id"] == f"{SHOP}:c9"
            return SimpleNamespace(values={"messages": [
                HumanMessage(content="Where is my refund?"),
                AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1", "type": "tool_call"}]),
                AIMessage(content="I logged a ticket.")]})

    main.app.state.db_pool = object()
    main.app.state.graph = FakeGraph()
    client = TestClient(main.app, base_url="https://testserver")
    client.resolved, client.saved = resolved, saved  # type: ignore[attr-defined]
    return client


def test_dashboard_rejects_bad_and_cross_tenant_tokens(dash: TestClient) -> None:
    assert dash.get(f"/merchant/{SHOP}", follow_redirects=False).status_code == 401
    assert dash.get(f"/merchant/{SHOP}?token=wrong", follow_redirects=False).status_code == 401
    assert dash.get(f"/merchant/{SHOP}?token=token-for-shop-b", follow_redirects=False).status_code == 401
    assert dash.get(f"/merchant/{OTHER_SHOP}?token={TOKEN_A}", follow_redirects=False).status_code == 401
    assert dash.get(f"/merchant/unknown-shop.myshopify.com?token={TOKEN_A}", follow_redirects=False).status_code == 401
    assert dash.get("/merchant/not-a-shop?token=x", follow_redirects=False).status_code == 401
    assert dash.get(f"/merchant/{SHOP}?token=' OR 1=1 --", follow_redirects=False).status_code == 401


def test_magic_link_sets_cookie_hides_token_and_renders_escaped_dashboard(dash: TestClient) -> None:
    first = dash.get(f"/merchant/{SHOP}?token={TOKEN_A}", follow_redirects=False)
    assert first.status_code == 303 and "token=" not in first.headers["location"]
    assert "httponly" in first.headers["set-cookie"].lower()

    page = dash.get(first.headers["location"])
    assert page.status_code == 200
    assert "<script>alert(1)</script>" not in page.text and "&lt;script&gt;alert(1)&lt;/script&gt;" in page.text
    assert "mailto:buyer@example.com" in page.text and "Mark resolved" in page.text and "View chat" in page.text
    assert "Open tickets" in page.text and ">11<" in page.text
    assert page.headers["cache-control"] == "no-store"


def test_admin_secret_can_open_any_dashboard(dash: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_SECRET", "s3cret")
    assert dash.get(f"/merchant/{SHOP}", headers={"X-Admin-Secret": "s3cret"}).status_code == 200
    assert dash.get(f"/merchant/{SHOP}", headers={"X-Admin-Secret": "nope"}, follow_redirects=False).status_code == 401


def test_resolve_needs_csrf_header_for_cookie_sessions(dash: TestClient) -> None:
    dash.get(f"/merchant/{SHOP}?token={TOKEN_A}", follow_redirects=False)  # establishes the cookie
    url = f"/merchant/{SHOP}/tickets/3/resolve"
    assert dash.post(url).status_code == 403 and dash.resolved == []  # type: ignore[attr-defined]
    ok = dash.post(url, headers={"X-Requested-With": "dashboard"})
    assert ok.status_code == 200 and dash.resolved == [(SHOP, 3)]  # type: ignore[attr-defined]
    assert dash.post(f"/merchant/{SHOP}/tickets/99/resolve", headers={"X-Requested-With": "dashboard"}).status_code == 404


def test_resolve_with_query_token_works_without_header(dash: TestClient) -> None:
    fresh = TestClient(main.app, base_url="https://testserver")
    assert fresh.post(f"/merchant/{SHOP}/tickets/3/resolve?token={TOKEN_A}").status_code == 200
    assert fresh.post(f"/merchant/{SHOP}/tickets/3/resolve?token=bad").status_code == 401


def test_transcript_returns_only_human_and_final_ai_messages(dash: TestClient) -> None:
    response = dash.get(f"/merchant/{SHOP}/tickets/3/transcript?token={TOKEN_A}")
    assert response.status_code == 200
    assert response.json()["messages"] == [
        {"role": "customer", "text": "Where is my refund?"},
        {"role": "assistant", "text": "I logged a ticket."}]
    assert dash.get(f"/merchant/{SHOP}/tickets/404/transcript?token={TOKEN_A}").status_code == 404


def test_transcript_is_empty_when_checkpoint_is_gone(dash: TestClient) -> None:
    class Gone:
        async def aget_state(self, config: dict[str, Any]) -> Any:
            return SimpleNamespace(values={})

    main.app.state.graph = Gone()
    assert dash.get(f"/merchant/{SHOP}/tickets/3/transcript?token={TOKEN_A}").json()["messages"] == []


def test_settings_validation_and_save(dash: TestClient) -> None:
    url = f"/merchant/{SHOP}/settings?token={TOKEN_A}"
    assert dash.post(url, json={"whatsapp_number": "12345"}).status_code == 422
    assert dash.post(url, json={"escalation_email": "not-an-email"}).status_code == 422
    assert dash.post(url, json={"brand_name": "   "}).status_code == 422
    assert dash.post(url, json={"is_active": False}).status_code == 422  # merchants cannot deactivate themselves
    assert dash.post(url, json={}).status_code == 400

    ok = dash.post(url, json={"brand_name": " New Name ", "escalation_email": "", "webhook_url": "https://hooks.slack.com/services/T/B/x",
                              "whatsapp_number": "+92 300 1234567", "allow_auto_cancel": False})
    assert ok.status_code == 200
    assert dash.saved == {"brand_name": "New Name", "escalation_email": None,  # type: ignore[attr-defined]
                          "webhook_url": "https://hooks.slack.com/services/T/B/x",
                          "whatsapp_number": "+923001234567", "allow_auto_cancel": False}


@pytest.mark.asyncio
async def test_clean_tenant_fields_rejects_non_https_webhooks(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(main.HTTPException) as err:
        await main._clean_tenant_fields({"webhook_url": "http://example.com/hook"})
    assert err.value.status_code == 422
    assert await main._clean_tenant_fields({"webhook_url": "", "escalation_email": ""}) == {
        "webhook_url": None, "escalation_email": None}



# ==========================================================================
# 10. Encryption, hashing, phone matching, lookup throttle
# ==========================================================================
def test_tokens_are_encrypted_and_hashes_are_keyed(monkeypatch: pytest.MonkeyPatch) -> None:
    stored = database.encrypt_secret("shpat_secret")
    assert stored.startswith("enc1:") and "shpat_secret" not in stored
    assert database.decrypt_secret(stored) == "shpat_secret"
    assert database.decrypt_secret("shpat_legacy") == "shpat_legacy"  # pre-migration plaintext row

    assert database.keyed_hash("a@b.com", "email") == database.keyed_hash("a@b.com", "email")
    assert database.keyed_hash("a@b.com", "email") != database.keyed_hash("a@b.com", "lookup-ip")

    monkeypatch.setenv("ENCRYPTION_KEY", Fernet.generate_key().decode())  # a different key
    database._fernet.cache_clear()
    with pytest.raises(RuntimeError):
        database.decrypt_secret(stored)
    monkeypatch.delenv("ENCRYPTION_KEY")
    database._fernet.cache_clear()
    with pytest.raises(RuntimeError):
        database.encrypt_secret("x")


def test_phone_normalisation_and_matching() -> None:
    assert shopify_tools.normalize_phone("+92 (300) 123-4567") == "923001234567"
    assert shopify_tools.normalize_phone("00923001234567") == "923001234567"
    assert shopify_tools.phones_match("0300-1234567", ["+92 300 1234567"]) is True
    assert shopify_tools.phones_match("+1 (416) 555-0135", [None, "4165550135"]) is True
    assert shopify_tools.phones_match("1234567", ["+92 300 1234567"]) is False  # too short to prove anything
    assert shopify_tools.phones_match("0300-7654321", ["+92 300 1234567"]) is False
    assert shopify_tools.phones_match("", ["+92 300 1234567"]) is False


@pytest.mark.asyncio
async def test_order_lookup_by_phone_for_phone_only_checkouts(shopify: FakeShopify) -> None:
    shopify.order = make_order(email=None, phone="+92 300 1234567")
    order = await _verify_and_fetch_order(SHOP, TOKEN, "#1001", "", phone="0300-1234567")
    assert order["name"] == "#1001"
    with pytest.raises(OrderVerificationError, match=NOT_FOUND):
        await _verify_and_fetch_order(SHOP, TOKEN, "1001", "", phone="0300-7654321")
    with pytest.raises(OrderVerificationError, match=NOT_FOUND):
        await _verify_and_fetch_order(SHOP, TOKEN, "1001", "buyer@example.com", phone="")  # no email on file

    shopify.order = make_order(shippingAddress={**make_order()["shippingAddress"], "phone": "+14165550135"})
    assert (await _verify_and_fetch_order(SHOP, TOKEN, "1001", "", phone="416 555 0135"))["name"] == "#1001"


@pytest.mark.asyncio
async def test_failed_lookups_are_recorded_and_throttled(shopify: FakeShopify) -> None:
    wrong = {"order_number": "1001", "email": "attacker@example.com", "phone": "", "state": make_state()}
    assert await fetch_order.ainvoke(wrong, config=make_config()) == NOT_FOUND
    assert len(shopify.failures) == 1 and shopify.failures[0][1] == "ip-hash"  # per-order and per-IP subjects

    calls_before = len(shopify.calls)
    shopify.lookup_blocked = True
    assert await fetch_order.ainvoke(wrong, config=make_config()) == shopify_tools.THROTTLED_REPLY
    assert len(shopify.calls) == calls_before  # Shopify is not queried while throttled


# ==========================================================================
# 11. Cancellation rules, COD, retention offer, job result
# ==========================================================================
def test_cancellation_policy_window_and_tags() -> None:
    from datetime import datetime, timezone
    now = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
    block = shopify_tools.cancellation_block_reason
    tenant = {"cancellation_window_hours": 24, "non_cancellable_tags": "final-sale,custom-made"}
    assert block({"createdAt": "2026-11-24T10:00:00Z"}, tenant, now) is None
    assert "within 24 hours" in block({"createdAt": "2026-11-20T10:00:00Z"}, tenant, now)
    assert block({"createdAt": "2020-01-01T00:00:00Z"}, {**tenant, "cancellation_window_hours": 0}, now) is None
    assert block({"tags": ["Final-Sale"]}, tenant, now) is not None
    line = {"lineItems": {"edges": [{"node": {"title": "Cap", "quantity": 1, "product": {"tags": ["custom-made"]}}}]}}
    assert block(line, tenant, now) is not None
    assert block({"tags": ["vip"]}, tenant, now) is None


@pytest.mark.asyncio
async def test_cancel_is_refused_by_store_rules_before_any_confirmation(shopify: FakeShopify) -> None:
    args = {"order_number": "1001", "email": "buyer@example.com", "phone": "", "state": make_state()}
    shopify.order = make_order(createdAt="2020-01-01T00:00:00Z")
    result = await cancel_order.ainvoke(args, config=make_config())
    assert "within 24 hours" in result and shopify.mutations == 0

    shopify.order = make_order(tags=["final-sale"])
    shopify.tenant["non_cancellable_tags"] = "final-sale,custom-made"
    result = await cancel_order.ainvoke(args, config=make_config())
    assert "can't be cancelled" in result and shopify.mutations == 0


def build_tool_graph(tool: Any, args: dict[str, Any]) -> Any:
    tool_call = {"name": tool.name, "id": "call_1", "type": "tool_call", "args": args}

    async def agent(_state: agent_graph.AgentState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="", tool_calls=[tool_call])]}

    builder = StateGraph(agent_graph.AgentState)
    builder.add_node("agent", agent)
    builder.add_node("tools", ToolNode([tool]))
    builder.add_edge(START, "agent")
    builder.add_edge("agent", "tools")
    builder.add_edge("tools", END)
    return builder.compile(checkpointer=MemorySaver())


CANCEL_ARGS = {"order_number": "#1001", "email": "buyer@example.com", "phone": ""}


async def run_to_end(graph: Any, config: dict[str, Any], resume: bool) -> Any:
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="go")]}, config)
    return await graph.ainvoke(Command(resume=resume), config)


@pytest.mark.asyncio
async def test_paid_order_cancel_requests_a_refund_to_the_original_payment(shopify: FakeShopify) -> None:
    final = await run_to_end(build_tool_graph(cancel_order, CANCEL_ARGS), make_config(), True)
    assert "refundMethod" in shopify.cancel_queries[0] and "originalPaymentMethodsRefund" in shopify.cancel_queries[0]
    assert "refund" in final["messages"][-1].content.lower()


@pytest.mark.asyncio
async def test_cod_cancel_omits_refund_method_and_flags_manual_restock(
    shopify: FakeShopify, created_tickets: list[dict[str, Any]]
) -> None:
    shopify.order = make_order(displayFinancialStatus="PENDING")
    final = await run_to_end(build_tool_graph(cancel_order, CANCEL_ARGS), make_config(), True)
    assert "refundMethod" not in shopify.cancel_queries[0]
    assert "nothing to refund" in final["messages"][-1].content
    assert len(created_tickets) == 1 and "restock" in created_tickets[0]["issue"].lower()


@pytest.mark.asyncio
async def test_cancel_reports_failure_when_the_job_does_not_cancel_the_order(shopify: FakeShopify) -> None:
    shopify.cancel_stays = True
    final = await run_to_end(build_tool_graph(cancel_order, CANCEL_ARGS), make_config(), True)
    assert "could not complete" in final["messages"][-1].content
    assert "has been cancelled" not in final["messages"][-1].content


@pytest.mark.asyncio
async def test_retention_offer_is_shown_before_cancelling_and_saves_are_counted(shopify: FakeShopify) -> None:
    shopify.tenant.update(retention_offer_enabled=True, retention_offer_message="Take 10% off if you stay.",
                          retention_offer_code="KEEP10")
    graph, config = build_tool_graph(cancel_order, CANCEL_ARGS), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="cancel")]}, config)
    prompt = pending_interrupts(await graph.aget_state(config))[0].value
    assert "Take 10% off" in prompt["message"] and "KEEP10" in prompt["message"]
    assert prompt["retention_offer"] is True and prompt["no_label"] == "No, keep my order"

    final = await graph.ainvoke(Command(resume=False), config)
    assert "unchanged" in final["messages"][-1].content and shopify.mutations == 0
    assert {"retention_offers_shown": 1, "retention_saves": 1} in shopify.bumps


@pytest.mark.asyncio
async def test_retention_offer_confirmed_cancel_is_not_counted_as_a_save(shopify: FakeShopify) -> None:
    shopify.tenant.update(retention_offer_enabled=True, retention_offer_message="Stay with us.")
    await run_to_end(build_tool_graph(cancel_order, CANCEL_ARGS), make_config(), True)
    assert {"retention_offers_shown": 1, "retention_saves": 0} in shopify.bumps and shopify.mutations == 1


# ==========================================================================
# 12. Address changes
# ==========================================================================
ADDRESS_ARGS = {"order_number": "#1001", "email": "buyer@example.com", "phone": "", "address1": "9 New Rd",
                "city": "Karachi", "province_code": "SD", "zip_code": "75500", "country_code": "PK"}


@pytest.mark.asyncio
async def test_cross_border_or_state_changes_are_escalated_not_applied(
    shopify: FakeShopify, created_tickets: list[dict[str, Any]]
) -> None:
    us = {**ADDRESS_ARGS, "city": "Austin", "province_code": "TX", "zip_code": "73301", "country_code": "US"}
    result = await update_address.ainvoke({**us, "state": make_state()}, config=make_config())
    assert "ticket #41" in result and "Nothing has been changed" in result and shopify.mutations == 0
    assert "Austin" in created_tickets[0]["issue"]

    other_state = {**ADDRESS_ARGS, "province_code": "PB"}
    result = await update_address.ainvoke({**other_state, "state": make_state()}, config=make_config())
    assert "team" in result and shopify.mutations == 0 and len(created_tickets) == 2


@pytest.mark.asyncio
async def test_same_region_address_change_asks_confirmation_and_keeps_the_name(shopify: FakeShopify) -> None:
    shopify.order = make_order(
        shippingAddress={"firstName": "A", "lastName": None, "company": None, "phone": None, "address1": "1 Main St",
                         "city": "Karachi", "provinceCode": "SD", "zip": "74000", "countryCode": "PK"},
        billingAddress={"firstName": "A", "lastName": "Khan", "phone": None})
    graph, config = build_tool_graph(update_address, ADDRESS_ARGS), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="change")]}, config)
    assert pending_interrupts(await graph.aget_state(config))[0].value["type"] == "confirm_address"
    assert shopify.mutations == 0

    final = await graph.ainvoke(Command(resume=True), config)
    sent = next(v for q, v in shopify.calls if "orderUpdate" in q)["input"]["shippingAddress"]
    assert sent["address1"] == "9 New Rd" and sent["lastName"] == "Khan"  # last name falls back to billing
    assert "now" in final["messages"][-1].content


# ==========================================================================
# 13. Demo tenants
# ==========================================================================
DEMO_BOARD = {
    "title": "Demo Board", "handle": "demo-board", "description": "Fast board", "productType": "snowboard",
    "vendor": "V", "tags": [], "onlineStoreUrl": "https://demo-store.com/products/demo-board",
    "requiresSellingPlan": False, "featuredImage": None,
    "variants": {"edges": [{"node": {"id": "gid://shopify/ProductVariant/12", "title": "Default Title", "price": "99.00",
                                     "availableForSale": True, "inventoryQuantity": None, "selectedOptions": [], "image": None}}]}}


@pytest.mark.asyncio
async def test_demo_tenant_simulates_orders_and_searches_the_scraped_catalog(
    shopify: FakeShopify, created_tickets: list[dict[str, Any]]
) -> None:
    shopify.tenant.update(is_demo=True, demo_catalog={"currency": "USD", "host": "demo-store.com", "products": [DEMO_BOARD]})
    order = await fetch_order.ainvoke(
        {"order_number": "1001", "email": "a@b.com", "phone": "", "state": make_state()}, config=make_config())
    assert "Order #1001" in order and "PAID" in order and "SC1001PK" in order and "Sandbox sample order" in order
    unknown = await fetch_order.ainvoke(
        {"order_number": "9999", "email": "", "phone": "", "state": make_state()}, config=make_config())
    assert unknown == shopify_tools.DEMO_ORDERS_HINT
    found = await search_products.ainvoke({"query": "board", "state": make_state()}, config=make_config())
    assert "https://demo-store.com/cart/12:1" in found and "$99.00" in found
    ticket = await save_support_ticket.ainvoke(
        {"issue": "Help", "customer_email": "a@b.com", "state": make_state()}, config=make_config())
    assert "demo store" in ticket and created_tickets == []
    assert shopify.calls == []  # a demo never touches the Shopify API


@pytest.mark.asyncio
async def test_demo_sample_orders_cancel_only_the_unshipped_cod_order_after_confirmation(
    shopify: FakeShopify, monkeypatch: pytest.MonkeyPatch
) -> None:
    shopify.tenant.update(is_demo=True, demo_catalog={"currency": "USD", "host": "d.com", "products": [DEMO_BOARD]})
    asked: list[Any] = []

    def fake_interrupt(payload: Any) -> bool:
        asked.append(payload)
        return len(asked) == 1  # approve the first prompt, decline the second

    monkeypatch.setattr(shopify_tools, "interrupt", fake_interrupt)

    async def cancel(number: str) -> str:
        return await cancel_order.ainvoke(
            {"order_number": number, "email": "", "phone": "", "state": make_state()}, config=make_config())

    shipped = await cancel("#1003")
    assert "FULFILLED" in shipped and "can no longer be cancelled" in shipped and asked == []
    done = await cancel("#1002")
    assert "has been cancelled in this sandbox" in done and "refunded to the original payment method" in done
    assert asked[0]["yes_label"] == "Confirm Cancellation" and asked[0]["no_label"] == "Keep Order"
    assert "unchanged" in await cancel("1002")
    assert await cancel("555") == shopify_tools.DEMO_ORDERS_HINT
    assert shopify.calls == []

    # Cash-on-delivery markets: #1002 is an unpaid COD order, so there is nothing to refund.
    shopify.tenant["demo_catalog"] = {"currency": "PKR", "host": "d.pk", "products": [DEMO_BOARD]}
    asked.clear()
    assert shopify_tools.demo_uses_cod(shopify.tenant) and not shopify_tools.demo_uses_cod({"demo_catalog": {"currency": "EUR"}})
    cod_done = await cancel("#1002")
    assert "No payment had been taken" in cod_done and "refunded" not in cod_done
    order = await fetch_order.ainvoke({"order_number": "1002", "email": "", "phone": "", "state": make_state()}, config=make_config())
    assert "PENDING" in order.upper() or "unpaid" in order.lower() or "not paid" in order.lower()


# ==========================================================================
# 14. Search: selling plans, options, primary domain, buttons
# ==========================================================================
def _shirt_variant(vid: str, color: str, size: str) -> dict[str, Any]:
    return {"node": {"id": f"gid://shopify/ProductVariant/{vid}", "title": f"{color} / {size}", "price": "40.00",
                     "inventoryQuantity": 5, "availableForSale": True, "image": None,
                     "selectedOptions": [{"name": "Color", "value": color}, {"name": "Size", "value": size}]}}


@pytest.mark.asyncio
async def test_search_matches_requested_size_and_colour_and_uses_the_primary_domain(shopify: FakeShopify) -> None:
    shopify.products = {"shop": {"currencyCode": "USD", "primaryDomain": {"host": "shop.example.com"}},
                        "products": {"edges": [{"node": {
                            "title": "Bomber", "handle": "bomber", "onlineStoreUrl": "https://shop.example.com/products/bomber",
                            "featuredImage": None, "variants": {"edges": [
                                _shirt_variant("701", "Navy", "M"), _shirt_variant("702", "Navy", "L"),
                                _shirt_variant("703", "Red", "M")]}}}]}}
    message = await search_products.ainvoke(
        {"type": "tool_call", "id": "t2", "name": "search_products",
         "args": {"query": "navy bomber size M", "state": make_state()}}, config=make_config())
    variants = message.artifact[0]["variants"]
    assert [v["id"] for v in variants] == ["701"]
    assert variants[0]["url"] == "https://shop.example.com/cart/701:1"
    assert variants[0]["add_url"] == "https://shop.example.com/cart/add?id=701&quantity=1"
    assert "/cart/702:1" not in message.content and f"https://{SHOP}" not in message.content


@pytest.mark.asyncio
async def test_search_without_an_option_in_the_query_lists_all_in_stock_variants(shopify: FakeShopify) -> None:
    shopify.products = {"shop": {"currencyCode": "USD"}, "products": {"edges": [{"node": {
        "title": "Bomber", "handle": "bomber", "onlineStoreUrl": "https://x/products/bomber", "featuredImage": None,
        "variants": {"edges": [_shirt_variant("701", "Navy", "M"), _shirt_variant("703", "Red", "M")]}}}]}}
    result = await search_products.ainvoke({"query": "bomber", "state": make_state()}, config=make_config())
    assert "/cart/701:1" in result and "/cart/703:1" in result


@pytest.mark.asyncio
async def test_search_excludes_selling_plan_only_products(shopify: FakeShopify) -> None:
    sub = {"title": "Wax Club", "handle": "wax-club", "onlineStoreUrl": "https://x/products/wax-club",
           "requiresSellingPlan": True, "featuredImage": None,
           "variants": {"edges": [_shirt_variant("801", "One", "One")]}}
    plain = {**sub, "title": "Plain Wax", "handle": "plain-wax", "requiresSellingPlan": False,
             "variants": {"edges": [_shirt_variant("802", "One", "One")]}}
    shopify.products = {"shop": {"currencyCode": "USD"}, "products": {"edges": [{"node": sub}, {"node": plain}]}}
    result = await search_products.ainvoke({"query": "wax", "state": make_state()}, config=make_config())
    assert "/cart/802:1" in result and "/cart/801:1" not in result


def test_sanitizer_handles_add_to_cart_links() -> None:
    allowed = {"111": "https://shop.example.com/cart/111:1"}
    allowed_add = {"111": "https://shop.example.com/cart/add?id=111&quantity=1"}
    text = ("[Add](https://evil.example/cart/add?id=111&quantity=9) and [Add](https://x.example/cart/add?id=999&quantity=1) "
            "bare https://x.example/cart/add?id=111&quantity=1")
    out = agent_graph._sanitize_checkout_links(text, allowed, allowed_add)
    assert "[Add to Cart](https://shop.example.com/cart/add?id=111&quantity=1)" in out
    assert "999" not in out and "evil.example" not in out and "x.example" not in out


# ==========================================================================
# 15. Alert delivery status is persisted
# ==========================================================================
@pytest.mark.asyncio
async def test_alert_status_is_saved_on_the_ticket(shopify: FakeShopify, monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(shopify_tools.asyncio, "sleep", no_sleep)
    state = {"email_fails": False, "webhook_fails": False}

    async def email(_message: Any) -> None:
        if state["email_fails"]:
            raise RuntimeError("smtp down")

    async def webhook(_url: str, _payload: dict[str, Any], *, validate: bool = True) -> None:
        if state["webhook_fails"]:
            raise RuntimeError("webhook down")

    monkeypatch.setattr(shopify_tools, "_send_email_alert", email)
    monkeypatch.setattr(shopify_tools, "_post_webhook", webhook)
    tenant = {"shop_domain": SHOP, "escalation_email": "o@example.com", "webhook_url": "https://hooks.slack.com/services/T/B/x"}

    await shopify_tools._deliver_alerts(tenant, 1, "x", None, db_pool=object())
    state["email_fails"] = True
    await shopify_tools._deliver_alerts(tenant, 2, "x", None, db_pool=object())
    state["webhook_fails"] = True
    await shopify_tools._deliver_alerts(tenant, 3, "x", None, db_pool=object())
    await shopify_tools._deliver_alerts({"shop_domain": SHOP}, 4, "x", None, db_pool=object())

    assert shopify.alert_marks[0] == (1, True, None)
    assert shopify.alert_marks[1][:2] == (2, True) and "email" in shopify.alert_marks[1][2]  # one channel delivered
    assert shopify.alert_marks[2][:2] == (3, False) and "webhook" in shopify.alert_marks[2][2]
    assert shopify.alert_marks[3] == (4, False, "no alert channel configured")


# ==========================================================================
# 16. Chat endpoint: quota, tokens, errors, demo/blocked tenants, click tracking
# ==========================================================================
def chat_client(monkeypatch: pytest.MonkeyPatch, tenant: dict[str, Any], graph: Any = None,
                session_ok: bool = True) -> TestClient:
    async def get_tenant(_pool: Any, shop: str) -> dict[str, Any]:
        return tenant

    async def verify(_pool: Any, shop: str, cid: str | None, secret: str | None, cust: str | None) -> tuple[str, str]:
        if not session_ok:
            raise PermissionError("Invalid conversation session")
        return cid or "conv-1", secret or "secret-1"

    monkeypatch.setattr(main.database, "get_tenant", get_tenant)
    monkeypatch.setattr(main.database, "verify_or_create_conversation", verify)
    main.app.state.db_pool = object()
    main.app.state.graph = graph
    return TestClient(main.app, base_url="https://testserver")


TENANT = {"shop_domain": SHOP, "brand_name": "Shop", "brand_tone": "polite", "is_active": True, "is_demo": False,
          "monthly_message_quota": 5}


def proxy_url(path: str = "/apps/ai-support") -> str:
    return f"{path}?{urlencode(signed_items())}"


def test_exhausted_quota_answers_without_calling_gemini(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch_metering(monkeypatch, reserve=False)

    class NoGraph:
        async def aget_state(self, config: Any) -> Any:
            raise AssertionError("the graph must not run when the quota is exhausted")

    client = chat_client(monkeypatch, TENANT, NoGraph())
    response = client.post(proxy_url(), json={"message": "hi"})
    assert response.status_code == 200
    assert response.json()["quota_exceeded"] is True and response.json()["reply"] == main.QUOTA_REPLY
    assert calls.reserved == [(SHOP, 5)]


def test_new_conversations_and_token_usage_are_metered(monkeypatch: pytest.MonkeyPatch) -> None:
    if main.UsageMetadataCallbackHandler is None:
        pytest.skip("langchain-core without UsageMetadataCallbackHandler")
    calls = patch_metering(monkeypatch)

    class Graph:
        async def aget_state(self, config: Any) -> Any:
            return SimpleNamespace(tasks=[])

        async def ainvoke(self, payload: Any, config: Any = None) -> dict[str, Any]:
            config["callbacks"][0].usage_metadata = {"gemini": {"input_tokens": 100, "output_tokens": 20}}
            return {"messages": [payload["messages"][0], AIMessage(content="Hi!")]}

    client = chat_client(monkeypatch, TENANT, Graph())
    assert client.post(proxy_url(), json={"message": "hi"}).status_code == 200
    assert calls.tokens == [(SHOP, 100, 20)]
    assert (SHOP, {"conversations": 1}) in calls.bumps


def test_confirmation_labels_and_errors_are_passed_through(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch_metering(monkeypatch)
    prompt = SimpleNamespace(value={"message": "Still cancel?", "yes_label": "Yes, cancel my order",
                                    "no_label": "No, keep my order"})

    class AsksFirst:
        async def aget_state(self, config: Any) -> Any:
            return SimpleNamespace(tasks=[])

        async def ainvoke(self, payload: Any, config: Any = None) -> dict[str, Any]:
            return {"__interrupt__": [prompt]}

    client = chat_client(monkeypatch, TENANT, AsksFirst())
    data = client.post(proxy_url(), json={"message": "cancel #1001"}).json()
    assert data["requires_confirmation"] is True and data["reply"] == "Still cancel?"
    assert data["confirm_labels"] == {"yes": "Yes, cancel my order", "no": "No, keep my order"}

    class Broken:
        async def aget_state(self, config: Any) -> Any:
            return SimpleNamespace(tasks=[])

        async def ainvoke(self, payload: Any, config: Any = None) -> dict[str, Any]:
            raise RuntimeError("gemini timeout")

    client = chat_client(monkeypatch, TENANT, Broken())
    assert client.post(proxy_url(), json={"message": "hi"}).status_code == 500
    assert (SHOP, "chat", "RuntimeError") in calls.errors


def test_suspended_and_demo_tenants_are_not_served_through_the_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_metering(monkeypatch)
    for tenant in ({**TENANT, "is_active": False}, {**TENANT, "is_demo": True}):
        client = chat_client(monkeypatch, tenant, SimpleNamespace())
        assert client.post(proxy_url(), json={"message": "hi"}).status_code == 403


def test_checkout_clicks_are_counted_only_for_valid_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = patch_metering(monkeypatch)
    body = {"conversation_id": "conv-1", "session_secret": "secret-1", "kind": "buy"}
    client = chat_client(monkeypatch, TENANT, SimpleNamespace())
    assert client.post(proxy_url("/apps/ai-support/click"), json=body).status_code == 204
    assert (SHOP, {"checkout_clicks": 1}) in calls.bumps

    bad_client = chat_client(monkeypatch, TENANT, SimpleNamespace(), session_ok=False)
    assert bad_client.post(proxy_url("/apps/ai-support/click"), json=body).status_code == 403
    assert TestClient(main.app).post("/apps/ai-support/click?shop=x", json=body).status_code == 401  # unsigned


# ==========================================================================
# 17. Super-admin
# ==========================================================================
def sa_row(**over: Any) -> dict[str, Any]:
    base = {"shop_domain": SHOP, "brand_name": "Shop A", "plan_tier": "starter", "monthly_message_quota": 2000,
            "is_active": True, "suspended_at": None, "suspended_reason": None, "is_demo": False,
            "demo_expires_at": None, "demo_token": None, "created_at": None, "last_seen_at": None,
            "escalation_email": "o@example.com", "messages": 1500, "conversations": 20, "input_tokens": 1000,
            "output_tokens": 200, "checkout_clicks": 7, "tickets": 2, "errors": 1, "open_tickets": 2,
            "retention_offers_shown": 0, "retention_saves": 0}
    base.update(over)
    return base


@pytest.fixture
def admin(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    import datetime as dt
    secret = "s" * 40
    monkeypatch.setenv("ADMIN_SECRET", secret)
    log: dict[str, list[Any]] = {"audit": [], "suspended": [], "activated": [], "quota": [], "demos": [], "deleted": []}

    async def audit_log(_pool: Any, actor: str, action: str, shop_domain: str | None = None,
                        details: Any = None, ip: str | None = None) -> None:
        log["audit"].append((actor, action, shop_domain))

    async def list_tenants(_pool: Any) -> list[dict[str, Any]]:
        return [sa_row(), sa_row(shop_domain="<img src=x>.myshopify.com", brand_name="<b>Evil</b>", is_active=False,
                                 suspended_at=dt.datetime(2026, 11, 1, tzinfo=dt.timezone.utc)),
                sa_row(shop_domain="demo-ab12.demo", brand_name="Demo Co", is_demo=True, demo_token="demotoken123456",
                       demo_expires_at=dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc))]

    async def empty(_pool: Any, limit: int = 20) -> list[dict[str, Any]]:
        return []

    async def suspend(_pool: Any, shop: str, reason: str, by: str = "x") -> bool:
        log["suspended"].append((shop, reason, by))
        return True

    async def activate(_pool: Any, shop: str) -> bool:
        log["activated"].append(shop)
        return True

    async def set_quota(_pool: Any, shop: str, plan: str, quota: int) -> bool:
        log["quota"].append((shop, plan, quota))
        return True

    async def get_tenant(_pool: Any, shop: str) -> dict[str, Any] | None:
        return {**TENANT_A, "shop_domain": shop} if shop.endswith(".myshopify.com") else None

    async def get_ticket(_pool: Any, shop: str, ticket_id: int) -> dict[str, Any]:
        return {"ticket_id": ticket_id, "conversation_id": "c9", "customer_email": "b@example.com", "issue": "Refund"}

    async def create_demo(_pool: Any, brand: str, source: str, catalog: Any, faq: str, **kw: Any) -> dict[str, Any]:
        log["demos"].append(brand)
        return {"shop_domain": "demo-ab12.demo", "demo_token": "demotoken123456", "demo_slug": "demo-co"}

    async def delete_demo(_pool: Any, token: str) -> bool:
        log["deleted"].append(token)
        return True

    async def scrape(url: str) -> dict[str, Any]:
        if "bad" in url:
            raise ValueError("That store doesn't expose /products.json (is it a Shopify store?)")
        return {"brand": "Demo Co", "origin": "https://demo.example", "faq": "FAQ",
                "catalog": {"currency": "USD", "host": "demo.example", "products": [DEMO_BOARD]}}

    for name, fn in (("audit_log", audit_log), ("list_tenants_with_usage", list_tenants), ("recent_errors", empty),
                     ("recent_audit", empty), ("suspend_tenant", suspend), ("activate_tenant", activate),
                     ("set_plan_and_quota", set_quota), ("get_tenant", get_tenant), ("get_ticket", get_ticket),
                     ("create_demo_tenant", create_demo), ("delete_demo", delete_demo)):
        monkeypatch.setattr(main.database, name, fn)
    monkeypatch.setattr(main, "_scrape_store", scrape)

    class Graph:
        async def aget_state(self, config: Any) -> Any:
            return SimpleNamespace(values={"messages": [HumanMessage(content="hi")]})

    main.app.state.db_pool = object()
    main.app.state.graph = Graph()
    client = TestClient(main.app, base_url="https://testserver")
    client.log, client.secret = log, secret  # type: ignore[attr-defined]
    return client


def sign_in(client: TestClient) -> None:
    response = client.post("/super-admin/login", json={"password": client.secret})  # type: ignore[attr-defined]
    assert response.status_code == 200 and "httponly" in response.headers["set-cookie"].lower()


SA_HEADERS = {"X-Requested-With": "superadmin"}


def test_super_admin_requires_a_login_and_rate_limits_guessing(admin: TestClient) -> None:
    page = admin.get("/super-admin")
    assert "Sign in" in page.text and "Shop A" not in page.text
    assert admin.post("/super-admin/login", json={"password": "wrong"}).status_code == 401
    assert ("unknown", "login_failed", None) in admin.log["audit"]  # type: ignore[attr-defined]
    codes = [admin.post("/super-admin/login", json={"password": "wrong"}).status_code for _ in range(9)]
    assert codes[-1] == 429
    assert admin.post("/super-admin/tenants/x.myshopify.com/suspend", json={}).status_code == 401


def test_super_admin_page_shows_usage_escapes_content_and_marks_suspended(admin: TestClient) -> None:
    sign_in(admin)
    page = admin.get("/super-admin")
    assert page.status_code == 200 and "Shop A" in page.text and "1,500 / 2,000" in page.text
    assert "&lt;b&gt;Evil&lt;/b&gt;" in page.text and "<b>Evil</b>" not in page.text and "<img src=x>" not in page.text
    assert "suspended" in page.text and "Demo Co" in page.text and "/super-admin/open/" in page.text
    assert page.headers["cache-control"] == "no-store"


def test_super_admin_actions_need_csrf_header_and_are_audited(admin: TestClient) -> None:
    sign_in(admin)
    url = f"/super-admin/tenants/{SHOP}/suspend"
    assert admin.post(url, json={"reason": "abuse"}).status_code == 403  # cookie session needs the header
    assert admin.post(url, json={"reason": "abuse"}, headers=SA_HEADERS).status_code == 200
    assert admin.log["suspended"] == [(SHOP, "abuse", "admin-session")]  # type: ignore[attr-defined]
    assert admin.post(f"/super-admin/tenants/{SHOP}/activate", headers=SA_HEADERS).status_code == 200
    assert admin.log["activated"] == [SHOP]  # type: ignore[attr-defined]
    assert ("admin-session", "suspend", SHOP) in admin.log["audit"]  # type: ignore[attr-defined]
    assert admin.post("/super-admin/tenants/not-a-shop/suspend", json={}, headers=SA_HEADERS).status_code == 404

    quota = f"/super-admin/tenants/{SHOP}/quota"
    assert admin.post(quota, json={"plan_tier": "gold", "monthly_message_quota": 10}, headers=SA_HEADERS).status_code == 422
    assert admin.post(quota, json={"plan_tier": "pro", "monthly_message_quota": -1}, headers=SA_HEADERS).status_code == 422
    assert admin.post(quota, json={"plan_tier": "pro", "monthly_message_quota": 9000}, headers=SA_HEADERS).status_code == 200
    assert admin.log["quota"] == [(SHOP, "pro", 9000)]  # type: ignore[attr-defined]


def test_super_admin_header_secret_works_for_api_calls(admin: TestClient) -> None:
    ok = admin.post(f"/super-admin/tenants/{SHOP}/suspend", json={"reason": "x"}, headers={"X-Admin-Secret": admin.secret})  # type: ignore[attr-defined]
    assert ok.status_code == 200
    bad = admin.post(f"/super-admin/tenants/{SHOP}/suspend", json={"reason": "x"}, headers={"X-Admin-Secret": "nope"})
    assert bad.status_code == 401


def test_opening_a_merchant_dashboard_is_audited_and_marks_later_transcript_views(admin: TestClient) -> None:
    sign_in(admin)
    response = admin.get(f"/super-admin/open/{SHOP}", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == f"/merchant/{SHOP}"
    cookies = " ".join(response.headers.get_list("set-cookie"))
    assert "sa_imp=1" in cookies and "mt_" in cookies
    assert ("admin-session", "open_merchant_dashboard", SHOP) in admin.log["audit"]  # type: ignore[attr-defined]

    view = admin.get(f"/merchant/{SHOP}/tickets/3/transcript")  # reuses the cookies set above
    assert view.status_code == 200
    assert ("super-admin", "view_transcript", SHOP) in admin.log["audit"]  # type: ignore[attr-defined]


def test_demo_generator_creates_a_link_and_reports_scrape_errors(admin: TestClient) -> None:
    sign_in(admin)
    ok = admin.post("/super-admin/demos", json={"url": "https://demo.example"}, headers=SA_HEADERS)
    assert ok.status_code == 200 and ok.json()["link"] == "https://app.example.com/demo/demo-co"
    assert admin.log["demos"] == ["Demo Co"]  # type: ignore[attr-defined]
    bad = admin.post("/super-admin/demos", json={"url": "https://bad.example"}, headers=SA_HEADERS)
    assert bad.status_code == 422 and "products.json" in bad.json()["detail"]
    assert admin.post("/super-admin/demos/demotoken123456/delete", headers=SA_HEADERS).status_code == 200
    assert admin.post("/super-admin/demos/bad token/delete", headers=SA_HEADERS).status_code == 404


# ==========================================================================
# 18. Public demo pages
# ==========================================================================
def demo_tenant() -> dict[str, Any]:
    return {"shop_domain": "demo-ab12.demo", "brand_name": "<script>alert(1)</script> Shop", "brand_tone": "polite",
            "demo_token": "tok_demo_12345", "demo_slug": "demo-shop",
            "is_active": True, "is_demo": True, "monthly_message_quota": 60,
            "demo_catalog": {"currency": "USD", "host": "demo.example", "products": [DEMO_BOARD]}}


def test_demo_page_escapes_content_embeds_the_widget_and_rejects_bad_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    async def by_token(_pool: Any, token: str) -> dict[str, Any] | None:
        return demo_tenant() if token in ("tok_demo_12345", "demo-shop") else None

    monkeypatch.setattr(main.database, "get_demo_by_slug_or_token", by_token)
    main.app.state.db_pool = object()
    client = TestClient(main.app, base_url="https://testserver")
    page = client.get("/demo/tok_demo_12345")
    assert page.status_code == 200
    assert "<script>alert(1)</script>" not in page.text and "&lt;script&gt;alert(1)&lt;/script&gt;" in page.text
    assert 'data-endpoint="/demo/tok_demo_12345/chat"' in page.text
    assert 'data-demo="true"' in page.text and 'data-mount="#chat"' in page.text and 'data-proactive' not in page.text
    assert 'data-headerless="true"' in page.text and "Find a product" in page.text
    assert client.get("/demo/unknown_token_123").status_code == 404
    assert client.get("/demo/short").status_code == 404


def test_demo_chat_runs_against_the_demo_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_metering(monkeypatch)
    seen: dict[str, Any] = {}

    async def by_token(_pool: Any, token: str) -> dict[str, Any]:
        return demo_tenant()

    class Graph:
        async def aget_state(self, config: Any) -> Any:
            return SimpleNamespace(tasks=[])

        async def ainvoke(self, payload: Any, config: Any = None) -> dict[str, Any]:
            seen["thread"] = config["configurable"]["thread_id"]
            return {"messages": [payload["messages"][0], AIMessage(content="Try the Demo Board!")]}

    client = chat_client(monkeypatch, TENANT, Graph())
    monkeypatch.setattr(main.database, "get_demo_by_slug_or_token", by_token)
    response = client.post("/demo/tok_demo_12345/chat", json={"message": "what do you recommend?"})
    assert response.status_code == 200 and response.json()["reply"] == "Try the Demo Board!"
    assert seen["thread"] == "demo-ab12.demo:conv-1"


def test_demo_page_is_a_single_chat_stage_with_scenario_tabs_and_the_store_brand(monkeypatch: pytest.MonkeyPatch) -> None:
    tenant = demo_tenant()
    tenant["brand_name"] = "Snow Co"
    tenant["demo_catalog"] = {"currency": "USD", "host": "demo.example", "theme_color": "#1d4ed8", "products": [DEMO_BOARD]}

    async def lookup(_pool: Any, key: str) -> dict[str, Any]:
        return tenant

    monkeypatch.setattr(main.database, "get_demo_by_slug_or_token", lookup)
    main.app.state.db_pool = object()
    client = TestClient(main.app, base_url="https://testserver")
    page = client.get("/demo/tok_demo_12345").text
    assert "--brand:#1d4ed8" in page and 'data-color="#1d4ed8"' in page and "#f6f4ef" in page
    for tab, sentence in (("Find a product", "something popular"), ("Track an order", "#1001"),
                          ("Cancel an order", "#1002? I changed my mind"), ("Already delivered", "#1003")):
        assert tab in page and sentence in page
    assert "COD" not in page and "Cash on Delivery" not in page, "a USD store gets no cash-on-delivery wording"
    tenant["demo_catalog"] = {**tenant["demo_catalog"], "currency": "PKR"}
    cod_page = client.get("/demo/tok_demo_12345").text
    assert "Cancel a COD order" in cod_page and "#1002? I ordered Cash on Delivery" in cod_page
    tenant["demo_catalog"] = {**tenant["demo_catalog"], "currency": "USD"}
    for developer_label in ("products indexed", "Test simulated orders", "Ask AI", "Cancel #1002 (COD)", "Track #1001 (Paid)"):
        assert developer_label not in page
    assert "class='card'" not in page, "no scraped product grid beside the chat"
    assert "data-starters" not in page and 'data-headerless="true"' in page
    assert "Order actions are simulated" in page and "public catalog" in page
    assert "Book a 15-min call" in page and "Powered by" in page and "agentsier.com/book-demo" in page
    monkeypatch.setenv("DEMO_CTA_URL", "https://agentsier.example/start")
    cta_page = client.get("/demo/tok_demo_12345").text
    assert "https://agentsier.example/start" in cta_page and "Get this for your store" in cta_page
    tenant["demo_catalog"] = {**tenant["demo_catalog"], "theme_color": "red"}
    assert "--brand:#111827" in client.get("/demo/tok_demo_12345").text, "an invalid colour falls back to the default"


def test_brand_colour_is_only_used_when_white_text_stays_readable() -> None:
    assert main._accessible_accent("#1d4ed8") == "#1d4ed8"
    assert main._accessible_accent("#abc") != "#abc"                        # light-ish: darkened or default, never unreadable
    assert main._accessible_accent("#ffffff") == "#111827"                   # near white: default, not an invented grey
    assert main._accessible_accent("javascript:alert(1)") == "#111827" and main._accessible_accent(None) == "#111827"
    assert main._accessible_accent("", "") == ""
    darkened = main._accessible_accent("#4ade80")                            # light green is darkened until AA contrast
    assert darkened != "#4ade80" and darkened.startswith("#") and len(darkened) == 7


def test_store_homepage_meta_tags_are_read_in_any_attribute_order() -> None:
    raw = ('<head><meta content="#0f766e" name="theme-color"><meta property="og:image" content="//cdn.example/a.jpg?x=1&amp;y=2">'
           "<meta name='other' content='z'></head>")
    assert main._meta_content(raw, "theme-color") == "#0f766e"
    assert main._meta_content(raw, "og:image") == "//cdn.example/a.jpg?x=1&y=2"
    assert main._https_image("//cdn.example/a.jpg") == "https://cdn.example/a.jpg"
    assert main._https_image("http://cdn.example/a.jpg") is None and main._https_image("") is None
    assert main._meta_content(raw, "missing") == ""


@pytest.mark.asyncio
async def test_demo_scrape_collects_branding_and_survives_a_missing_homepage(monkeypatch: pytest.MonkeyPatch) -> None:
    def response(status: int, *, data: Any = None, text: str = "") -> Any:
        return SimpleNamespace(status_code=status, text=text, url=SimpleNamespace(host="shop.example"),
                               json=lambda: data, headers={})

    pages: dict[str, Any] = {
        "/products.json?limit=60": response(200, data={"products": [{"title": "Jacket", "handle": "jacket", "variants": [{"id": 1, "price": "5"}]}]}),
        "/meta.json": response(200, data={"name": "Shop Co", "currency": "EUR"}),
        "/": response(200, text='<meta name="theme-color" content="#0f766e"><meta property="og:image" content="//cdn.example/h.jpg">'),
    }

    async def fake_fetch(_client: Any, url: str, hops: int = 2) -> Any:
        key = url.split("shop.example", 1)[1]
        if key not in pages:
            raise ValueError("nope")
        return pages[key]

    monkeypatch.setattr(main, "_fetch_public", fake_fetch)
    scraped = await main._scrape_store("https://shop.example")
    assert scraped["brand"] == "Shop Co" and scraped["catalog"]["currency"] == "EUR"
    assert scraped["catalog"]["theme_color"] == "#0f766e" and scraped["catalog"]["hero_image"] == "https://cdn.example/h.jpg"

    del pages["/"]  # no homepage: the demo still builds, just without branding
    plain = await main._scrape_store("https://shop.example")
    assert plain["catalog"]["theme_color"] == "" and plain["catalog"]["hero_image"] is None


def test_scraped_products_are_converted_for_the_search_tool() -> None:
    node = main._product_node(
        {"title": "Jacket", "handle": "jacket", "body_html": "<p>Warm <b>jacket</b></p>", "vendor": "V",
         "product_type": "coat", "tags": "winter, warm", "options": [{"name": "Color"}, {"name": "Size"}],
         "variants": [{"id": 11, "title": "Navy / M", "price": "89.00", "available": True, "option1": "Navy", "option2": "M"},
                      {"id": "bad"}],
         "images": [{"src": "https://cdn.example/x.jpg"}]}, "shop.example")
    assert node["description"] == "Warm jacket" and node["tags"] == ["winter", "warm"]
    assert node["onlineStoreUrl"] == "https://shop.example/products/jacket"
    assert node["featuredImage"] == {"url": "https://cdn.example/x.jpg"}
    variants = node["variants"]["edges"]
    assert len(variants) == 1 and variants[0]["node"]["id"] == "gid://shopify/ProductVariant/11"
    assert variants[0]["node"]["selectedOptions"] == [{"name": "Color", "value": "Navy"}, {"name": "Size", "value": "M"}]
    assert main._product_node({"title": "", "handle": "x"}, "h") is None


# ==========================================================================
# 19. Settings validation (merchant + admin)
# ==========================================================================
@pytest.mark.asyncio
async def test_cancellation_and_offer_settings_are_validated() -> None:
    clean = main._clean_tenant_fields
    assert await clean({"cancellation_window_hours": "48", "non_cancellable_tags": " Final-Sale, ,CUSTOM-made ",
                        "retention_offer_enabled": True, "retention_offer_code": "KEEP_10",
                        "retention_offer_message": "  Stay   with us  ", "plan_tier": "pro"}) == {
        "cancellation_window_hours": 48, "non_cancellable_tags": "final-sale,custom-made",
        "retention_offer_enabled": True, "retention_offer_code": "KEEP_10",
        "retention_offer_message": "Stay with us", "plan_tier": "pro"}
    for bad in ({"cancellation_window_hours": -1}, {"cancellation_window_hours": "abc"},
                {"retention_offer_code": "bad code!"}, {"plan_tier": "gold"}, {"retention_offer_enabled": "yes"},
                {"non_cancellable_tags": ",".join(f"t{i}" for i in range(31))}):
        with pytest.raises(main.HTTPException) as err:
            await clean(bad)
        assert err.value.status_code == 422



# ==========================================================================
# 20. Theme app extension (one-click install of the widget)
# ==========================================================================
EXTENSION = __import__("pathlib").Path(__file__).resolve().parent / "extensions" / "agentsier-chat"


def test_theme_editor_link_preselects_the_app_embed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHOPIFY_CLIENT_ID", "client-id")
    assert main._theme_editor_link(SHOP) == (
        f"https://{SHOP}/admin/themes/current/editor?context=apps&activateAppId=client-id/agentsier-chat")
    assert main._theme_editor_link("demo-ab12.demo") is None and main._theme_editor_link("evil.com/x") is None
    monkeypatch.delenv("SHOPIFY_CLIENT_ID")
    assert main._theme_editor_link(SHOP) is None and main._embed_button(SHOP) == ""


def test_extension_files_match_the_backend() -> None:
    import json
    import re
    block = EXTENSION / "blocks" / f"{main.THEME_EMBED_HANDLE}.liquid"
    source = block.read_text()  # the handle in the deep link is this file's name
    schema = json.loads(re.search(r"\{% schema %\}(.*?)\{% endschema %\}", source, re.S).group(1))
    assert schema["target"] == "body" and {s.get("id") for s in schema["settings"]} >= {"brand_name", "accent_color", "proactive"}
    for attribute in ('data-shop="{{ shop.permanent_domain | escape }}"', "data-brand=", "data-color=", "data-proactive=", "asset_url"):
        assert attribute in source
    assert 'type = "theme"' in (EXTENSION / "shopify.extension.toml").read_text()


def test_extension_ships_the_current_widget() -> None:
    """Fails when widget.js changed but the extension copy was not refreshed (then run `shopify app deploy`)."""
    root = EXTENSION.parent.parent
    assert (EXTENSION / "assets" / "agentsier-widget.js").read_bytes() == (root / "widget.js").read_bytes()


# ==========================================================================
# 21. Demo page: slugs, prices, brand identity, share cards, mobile layout
# ==========================================================================
def test_prices_are_formatted_the_way_the_store_would_show_them() -> None:
    fmt = main._format_price
    assert fmt("8500.00", "PKR") == "Rs. 8,500" and fmt("1234567.00", "PKR") == "Rs. 1,234,567"
    assert fmt("24.95", "EUR") == "\u20ac24.95" and fmt("1299", "USD") == "$1,299.00" and fmt("10", "CAD") == "CA$10.00"
    assert fmt("12.5", "XYZ") == "XYZ 12.50" and fmt("12.5", "") == "12.50"
    assert fmt("", "USD") == "" and fmt("free", "USD") == "free"


def test_brand_colour_comes_from_the_homepage_and_skips_neutrals() -> None:
    pick = main._brand_colour_from_html
    assert pick('<meta name="theme-color" content="#0f766e">') == "#0f766e"
    assert pick('<meta name="theme-color" content="#ffffff"><style>:root{--color-primary:#b91c1c}</style>') == "#b91c1c"
    assert pick("<style>:root{--color-base-accent-1: 180, 30, 60;}</style>") == "#b41e3c"      # Dawn-style "R, G, B"
    busy = "<style>" + "a{color:#111111}" * 20 + "b{color:#ffffff}" * 20 + "c{background:#7c3aed}" * 3 + "</style>"
    assert pick(busy) == "#7c3aed", "black, white and greys are skipped; the most frequent real colour wins"
    assert pick("<style>a{color:#222222;background:#eeeeee}</style>") == ""
    assert pick("") == ""


def test_store_icon_is_read_from_link_tags() -> None:
    raw = ('<link href="/favicon.ico" rel="icon"><link rel="apple-touch-icon" href="//cdn.shop.example/touch.png?v=1&amp;w=180">'
           '<link rel="stylesheet" href="/a.css">')
    assert main._icon_from_html(raw, "shop.example") == "https://cdn.shop.example/touch.png?v=1&w=180"
    assert main._icon_from_html('<link rel="shortcut icon" href="/f.ico">', "shop.example") == "https://shop.example/f.ico"
    assert main._icon_from_html('<link rel="icon" href="http://x.example/f.ico">', "shop.example") is None
    assert main._icon_from_html("<p>none</p>", "shop.example") is None


def test_demo_slugs_are_readable_and_url_safe() -> None:
    base = database.demo_slug_base
    assert base("Amir Adnan") == "amir-adnan" and base("OC Beauty Co.") == "oc-beauty-co"
    assert base("Caf\u00e9 \u00dcber!!") == "cafe-uber" and base("###") == "demo" and base("A") == "demo"
    assert len(base("x" * 200)) <= 40


def test_demo_page_works_by_slug_and_by_old_token_with_a_real_first_exchange_share_card_and_logo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import html as html_lib
    import json as json_lib
    import re as re_lib

    def product(title: str, price: str, image: str, variant_id: int, in_stock: bool = True) -> dict[str, Any]:
        return {"title": title, "handle": title.lower().replace(" ", "-"),
                "featuredImage": {"url": image} if image else None,
                "variants": {"edges": [{"node": {
                    "price": price, "id": f"gid://shopify/ProductVariant/{variant_id}",
                    "availableForSale": in_stock, "inventoryPolicy": "DENY", "quantityAvailable": 5 if in_stock else 0}}]}}

    tenant = demo_tenant()
    tenant["brand_name"] = "Amir Adnan"
    tenant["demo_catalog"] = {
        "currency": "PKR", "host": "amiradnan.example", "theme_color": "#7c3aed",
        "logo_url": "https://cdn.example/logo.png",
        "products": [
            product("No Photo Kurta", "100.00", "", 1),
            product("Sold Out Kurta", "200.00", "https://cdn.example/s.jpg", 2, in_stock=False),
            product("Black Kurta", "8500.00", "https://cdn.example/1.jpg", 3),
        ],
    }

    async def lookup(_pool: Any, key: str) -> dict[str, Any] | None:
        return tenant if key in (tenant["demo_token"], tenant["demo_slug"]) else None

    monkeypatch.setattr(main.database, "get_demo_by_slug_or_token", lookup)
    main.app.state.db_pool = object()
    client = TestClient(main.app, base_url="https://testserver")
    by_slug = client.get("/demo/demo-shop")
    by_token = client.get("/demo/tok_demo_12345")
    assert by_slug.status_code == 200 and by_token.status_code == 200 and by_slug.text == by_token.text
    page = by_slug.text
    assert 'data-endpoint="/demo/tok_demo_12345/chat"' in page, "chat calls use the secret token, not the link slug"
    assert client.get("/demo/nope-nope").status_code == 404 and client.get("/demo/a").status_code == 404

    seed = json_lib.loads(html_lib.unescape(re_lib.search(r'data-seed="([^"]*)"', page).group(1)))
    assert [m["role"] for m in seed] == ["user", "bot"]
    card = seed[1]["products"][0]
    assert card["title"] == "Black Kurta", "skips products without a photo or stock"
    assert card["variants"][0]["price"] == "Rs. 8,500" and "Rs. 8,500" in seed[1]["text"]
    assert card["variants"][0]["url"] == "https://amiradnan.example/cart/3:1" and card["image"] == "https://cdn.example/1.jpg"
    assert "8500.00" not in page
    assert "<img src='https://cdn.example/logo.png'" in page and "onerror='this.remove()'" in page
    assert "<meta property='og:title' content='Amir Adnan" in page
    assert "<meta property='og:image' content='https://cdn.example/1.jpg'>" in page and "og:description" in page
    assert "@media (max-width:767px)" in page and "overflow-x:auto" in page and "max-width:760px" in page

    tenant["demo_catalog"]["logo_url"] = None
    tenant["demo_catalog"]["products"] = [product("No Photo Kurta", "100.00", "", 1)]
    bare = client.get("/demo/demo-shop").text
    assert "onerror" not in bare and 'data-seed="[]"' in bare, "no logo and nothing to feature: initial and greeting only"


@pytest.mark.asyncio
async def test_demo_scrape_puts_best_sellers_first_and_reads_the_logo(monkeypatch: pytest.MonkeyPatch) -> None:
    def response(status: int, *, data: Any = None, text: str = "") -> Any:
        return SimpleNamespace(status_code=status, text=text, url=SimpleNamespace(host="shop.example"),
                               json=lambda: data, headers={})

    def item(handle: str) -> dict[str, Any]:
        return {"title": handle.title(), "handle": handle, "variants": [{"id": 1, "price": "5"}]}

    pages: dict[str, Any] = {
        "/products.json?limit=60": response(200, data={"products": [item("old"), item("hit"), item("other")]}),
        "/collections/best-sellers/products.json?limit=12": response(200, data={"products": [item("hit"), item("star")]}),
        "/meta.json": response(200, data={"name": "Shop Co", "currency": "PKR"}),
        "/": response(200, text='<link rel="apple-touch-icon" href="/touch.png"><style>:root{--color-primary:#0f766e}</style>'),
    }

    async def fake_fetch(_client: Any, url: str, hops: int = 2) -> Any:
        key = url.split("shop.example", 1)[1]
        if key not in pages:
            raise ValueError("nope")
        return pages[key]

    monkeypatch.setattr(main, "_fetch_public", fake_fetch)
    scraped = await main._scrape_store("https://shop.example")
    assert [p["handle"] for p in scraped["catalog"]["products"]] == ["hit", "star", "old", "other"]
    assert scraped["catalog"]["logo_url"] == "https://shop.example/touch.png"
    assert scraped["catalog"]["theme_color"] == "#0f766e"

    del pages["/collections/best-sellers/products.json?limit=12"]  # no such collection: normal order
    plain = await main._scrape_store("https://shop.example")
    assert [p["handle"] for p in plain["catalog"]["products"]] == ["old", "hit", "other"]

# ==========================================================================
# 21. Item swaps (change_item), merchant order rules, "Saved for you" counter
# ==========================================================================
def _hoodie_variant(vid: str, size: str, price: str = "40.00", available: bool = True) -> dict[str, Any]:
    return {"id": f"gid://shopify/ProductVariant/{vid}", "title": f"Black / {size}", "price": price,
            "availableForSale": available,
            "selectedOptions": [{"name": "Color", "value": "Black"}, {"name": "Size", "value": size}]}


def make_swap_order(**overrides: Any) -> dict[str, Any]:
    variants = [_hoodie_variant("1", "M"), _hoodie_variant("2", "L"), _hoodie_variant("3", "XL", available=False),
                _hoodie_variant("4", "XXL", price="45.00")]
    hoodie = {
        "id": "gid://shopify/LineItem/501", "title": "Hoodie", "quantity": 1, "currentQuantity": 1,
        "unfulfilledQuantity": 1, "variantTitle": "Black / M",
        "originalUnitPriceSet": {"shopMoney": {"amount": "40.0", "currencyCode": "USD"}},
        "variant": {**variants[0], "product": {"id": "gid://shopify/Product/9", "title": "Hoodie",
                                                "hasOnlyDefaultVariant": False, "variants": {"nodes": variants}}},
    }
    order = {"id": "gid://shopify/Order/9001", "name": "#1001", "cancelledAt": None, "createdAt": None,
             "displayFulfillmentStatus": "UNFULFILLED",
             "totalOutstandingSet": {"shopMoney": {"amount": "0.0", "currencyCode": "USD"}},
             "lineItems": {"nodes": [hoodie]}}
    order.update(overrides)
    return order


SWAP_ARGS = {"order_number": "#1001", "email": "buyer@example.com", "phone": "", "item": "hoodie",
             "new_options": "Size L"}


async def swap_once(shopify: FakeShopify, **args: Any) -> str:
    """Call change_item outside a graph: any interrupt() would raise, so this is for refusals only."""
    return await change_item.ainvoke({**SWAP_ARGS, **args, "state": make_state()}, config=make_config())


@pytest.mark.asyncio
async def test_swap_asks_for_confirmation_then_edits_the_order(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order()
    graph, config = build_tool_graph(change_item, SWAP_ARGS), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="size L please")]}, config)
    prompt = pending_interrupts(await graph.aget_state(config))[0].value
    assert prompt["type"] == "confirm_swap" and prompt["yes_label"] == "Yes, swap it"
    assert "Hoodie (Color Black, Size M) -> Hoodie (Color Black, Size L)" in prompt["message"]
    assert shopify.mutations == 0 and shopify.edit_calls() == []

    final = await graph.ainvoke(Command(resume=True), config)
    assert shopify.edit_calls() == ["orderEditBegin", "orderEditAddVariant", "orderEditSetQuantity", "orderEditCommit"]
    added = next(v for q, v in shopify.calls if "orderEditAddVariant" in q)
    assert added == {"id": "gid://shopify/CalculatedOrder/77", "variantId": "gid://shopify/ProductVariant/2", "quantity": 1}
    removed = next(v for q, v in shopify.calls if "orderEditSetQuantity" in q)
    assert removed["lineItemId"] == "gid://shopify/CalculatedLineItem/501"
    commit_query = next(q for q, _ in shopify.calls if "orderEditCommit" in q)
    assert "notifyCustomer: true" in commit_query
    assert "swapped" in final["messages"][-1].content and ("item_swapped", "#1001") in shopify.events


@pytest.mark.asyncio
async def test_swap_refuses_out_of_stock_and_unknown_options_without_asking(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order()
    sold_out = await swap_once(shopify, new_options="XL")
    assert "out of stock" in sold_out and "unchanged" in sold_out
    unknown = await swap_once(shopify, new_options="Size 3XL in purple")
    assert "couldn't match" in unknown and "Size: L, M, XL, XXL" in unknown
    same = await swap_once(shopify, new_options="M")
    assert "already has" in same
    assert shopify.mutations == 0 and shopify.events == []


@pytest.mark.asyncio
async def test_swap_with_a_different_price_is_blocked_unless_the_store_allows_it(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order()
    blocked = await swap_once(shopify, new_options="XXL")
    assert "different price" in blocked and "45.00 USD instead of 40.00 USD" in blocked and shopify.mutations == 0

    shopify.tenant["allow_price_change_swaps"] = True
    graph, config = build_tool_graph(change_item, {**SWAP_ARGS, "new_options": "XXL"}), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="xxl")]}, config)
    assert "45.00 USD instead of 40.00 USD" in pending_interrupts(await graph.aget_state(config))[0].value["message"]
    shopify.calc_outstanding = "5.0"  # Shopify will invoice the difference
    final = await graph.ainvoke(Command(resume=True), config)
    assert "orderEditCommit" in shopify.edit_calls() and "invoice" in final["messages"][-1].content


@pytest.mark.asyncio
async def test_swap_is_not_committed_when_the_edit_changes_the_balance(shopify: FakeShopify) -> None:
    # Same list price, but the order total still moves (e.g. a line discount is lost): do not commit.
    shopify.swap_order = make_swap_order()
    shopify.calc_outstanding = "6.0"
    final = await run_to_end(build_tool_graph(change_item, SWAP_ARGS), make_config(), True)
    assert "orderEditCommit" not in shopify.edit_calls() and "6.00 USD" in final["messages"][-1].content
    assert "unchanged" in final["messages"][-1].content and shopify.events == []


@pytest.mark.asyncio
async def test_swap_is_refused_for_fulfilled_orders_and_shipped_lines(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order(displayFulfillmentStatus="FULFILLED")
    assert "no longer be changed" in await swap_once(shopify)
    shopify.swap_order = make_swap_order(displayFulfillmentStatus="PARTIALLY_FULFILLED")
    assert "no longer be changed" in await swap_once(shopify)
    order = make_swap_order()
    order["lineItems"]["nodes"][0]["unfulfilledQuantity"] = 0
    shopify.swap_order = order
    assert "already been (partly) shipped" in await swap_once(shopify)
    order = make_swap_order()
    order["lineItems"]["nodes"][0]["merchantEditable"] = False
    shopify.swap_order = order
    assert "can't be edited" in await swap_once(shopify)
    shopify.swap_order = make_swap_order(cancelledAt="2026-12-01T00:00:00Z")
    assert "cancelled" in await swap_once(shopify)
    assert shopify.mutations == 0


@pytest.mark.asyncio
async def test_switched_off_rules_block_swaps_cancels_and_address_changes(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order()
    shopify.tenant.update(allow_item_swap=False, allow_auto_cancel=False, allow_address_change=False)
    swap = await swap_once(shopify)
    cancel = await cancel_order.ainvoke({**CANCEL_ARGS, "state": make_state()}, config=make_config())
    address = await update_address.ainvoke({**ADDRESS_ARGS, "state": make_state()}, config=make_config())
    assert "doesn't allow size or colour changes" in swap and "support ticket" in swap
    assert "doesn't allow automatic cancellations" in cancel
    assert "doesn't allow address changes" in address and "support ticket" in address
    assert shopify.calls == []  # refused before the order is even looked up


@pytest.mark.asyncio
async def test_edit_window_blocks_changes_on_older_orders(shopify: FakeShopify) -> None:
    shopify.tenant.update(edit_window_hours=2, cancellation_window_hours=0)
    old = "2026-01-01T00:00:00Z"
    shopify.swap_order = make_swap_order(createdAt=old)
    shopify.order = make_order(createdAt=old)
    for result in (
        await swap_once(shopify),
        await cancel_order.ainvoke({**CANCEL_ARGS, "state": make_state()}, config=make_config()),
        await update_address.ainvoke({**ADDRESS_ARGS, "state": make_state()}, config=make_config()),
    ):
        assert "within 2 hours of being placed" in result and "support ticket" in result
    assert shopify.mutations == 0

    now = shopify_tools.datetime.now(shopify_tools.timezone.utc)
    recent = {"createdAt": (now - shopify_tools.timedelta(minutes=30)).isoformat()}
    assert shopify_tools.order_change_block_reason("swap", recent, shopify.tenant) is None
    assert shopify_tools.order_change_block_reason("swap", {"createdAt": old}, {"edit_window_hours": 0}) is None


@pytest.mark.asyncio
async def test_declined_swap_changes_nothing(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order()
    final = await run_to_end(build_tool_graph(change_item, SWAP_ARGS), make_config(), False)
    assert "aborted" in final["messages"][-1].content and shopify.edit_calls() == [] and shopify.events == []


@pytest.mark.asyncio
async def test_swap_rechecks_after_confirmation(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order()
    graph, config = build_tool_graph(change_item, SWAP_ARGS), make_config()
    await graph.ainvoke({**make_state(), "messages": [HumanMessage(content="L")]}, config)
    shopify.swap_order = make_swap_order(displayFulfillmentStatus="FULFILLED")  # shipped meanwhile
    final = await graph.ainvoke(Command(resume=True), config)
    assert shopify.edit_calls() == [] and "no longer be changed" in final["messages"][-1].content


@pytest.mark.asyncio
async def test_swap_asks_which_item_when_the_order_has_several(shopify: FakeShopify) -> None:
    order = make_swap_order()
    tee = {**order["lineItems"]["nodes"][0], "id": "gid://shopify/LineItem/502", "title": "Tee"}
    order["lineItems"]["nodes"].append(tee)
    shopify.swap_order = order
    question = await swap_once(shopify, item="")
    assert "Which item" in question and "Hoodie" in question and "Tee" in question
    line, _ = shopify_tools.pick_line_item(order["lineItems"]["nodes"], "the tee please")
    assert line is not None and line["title"] == "Tee"


@pytest.mark.asyncio
async def test_swap_reports_shopify_edit_errors_and_missing_scope(shopify: FakeShopify) -> None:
    shopify.swap_order = make_swap_order()
    shopify.edit_errors = {"add": "This variant is not stocked at this location."}
    final = await run_to_end(build_tool_graph(change_item, SWAP_ARGS), make_config(), True)
    assert "not stocked" in final["messages"][-1].content and "orderEditCommit" not in shopify.edit_calls()

    shopify.edit_errors = {}
    original = shopify.order_edit

    def no_scope(query: str, variables: dict[str, Any]) -> dict[str, Any]:
        if "SwapOrder" in query:
            return original(query, variables)
        raise ShopifyAPIError("GraphQL error: Access denied for orderEditBegin field. Required access: write_order_edits")

    shopify.order_edit = no_scope  # type: ignore[method-assign]
    final = await run_to_end(build_tool_graph(change_item, SWAP_ARGS), make_config(), True)
    assert "can't change items on this store's orders automatically yet" in final["messages"][-1].content


@pytest.mark.asyncio
async def test_demo_swap_is_simulated_after_confirmation(shopify: FakeShopify, monkeypatch: pytest.MonkeyPatch) -> None:
    shopify.tenant.update(is_demo=True, demo_catalog={"currency": "USD", "host": "d.com", "products": [DEMO_BOARD]})
    asked: list[Any] = []
    monkeypatch.setattr(shopify_tools, "interrupt", lambda payload: asked.append(payload) or True)
    shipped = await swap_once(shopify, order_number="#1001", email="", item="")
    assert "FULFILLED" in shipped and asked == []
    done = await swap_once(shopify, order_number="#1002", email="", item="", new_options="Size 158")
    assert asked[0]["type"] == "confirm_swap" and "Sandbox" in asked[0]["message"]
    assert "in this sandbox" in done and "Size 158" in done
    assert await swap_once(shopify, order_number="42", email="") == shopify_tools.DEMO_ORDERS_HINT
    assert shopify.calls == [] and shopify.events == []  # demos never touch Shopify or the counter


@pytest.mark.asyncio
async def test_self_service_wins_are_counted(shopify: FakeShopify) -> None:
    await fetch_order.ainvoke({"order_number": "1001", "email": "buyer@example.com", "phone": "", "state": make_state()},
                              config=make_config())
    await run_to_end(build_tool_graph(cancel_order, CANCEL_ARGS), make_config(), True)
    shopify.order = make_order()
    await run_to_end(build_tool_graph(update_address, ADDRESS_ARGS), make_config("c1"), True)
    kinds = [kind for kind, _ in shopify.events]
    assert kinds == ["order_lookup", "order_cancelled", "address_changed"]
    assert all(number == "#1001" for _, number in shopify.events)


class EventConn:
    def __init__(self, log: list[tuple[str, Any]], rows: list[dict[str, Any]]) -> None:
        self.log, self.rows = log, rows

    async def execute(self, query: str, params: Any = ()) -> Any:
        self.log.append((" ".join(query.split()), params))
        rows = self.rows

        class Cursor:
            async def fetchall(self) -> list[dict[str, Any]]:
                return rows

            async def fetchone(self) -> dict[str, Any]:
                return {"ticket_id": 12}

        return Cursor()


class EventPool:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self.log: list[tuple[str, Any]] = []
        self.rows = rows or []

    @asynccontextmanager
    async def connection(self):  # type: ignore[no-untyped-def]
        yield EventConn(self.log, self.rows)


@pytest.mark.asyncio
async def test_event_rows_hold_only_a_hashed_order_ref_and_lookups_are_deduplicated() -> None:
    pool = EventPool()
    await database.record_self_service_event(pool, SHOP, "item_swapped", "#1001")  # type: ignore[arg-type]
    await database.record_self_service_event(pool, SHOP, "order_lookup", "1001")  # type: ignore[arg-type]
    swap_sql, swap_params = pool.log[0]
    assert swap_sql.startswith("INSERT INTO self_service_events") and "#1001" not in str(swap_params)
    assert swap_params[2] == database.order_ref_hash(SHOP, "1001") and len(swap_params[2]) == 64
    lookup_sql, lookup_params = pool.log[1]
    assert "NOT EXISTS" in lookup_sql and "24 hours" in lookup_sql and lookup_params["r"] == swap_params[2]
    with pytest.raises(ValueError):
        await database.record_self_service_event(pool, SHOP, "made_up", None)  # type: ignore[arg-type]

    class Broken:
        def connection(self) -> Any:
            raise RuntimeError("db down")

    await database.record_self_service_event(Broken(), SHOP, "ticket_created")  # type: ignore[arg-type]  # never raises

    counts = await database.self_service_counts(  # type: ignore[arg-type]
        EventPool([{"kind": "item_swapped", "n": 3}, {"kind": "ticket_created", "n": 2}]), SHOP)
    assert counts["item_swapped"] == 3 and counts["ticket_created"] == 2 and counts["order_cancelled"] == 0


@pytest.mark.asyncio
async def test_creating_a_ticket_counts_it(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[str] = []

    async def bump(*_: Any, **__: Any) -> None:
        return None

    async def record(_pool: Any, shop: str, kind: str, order_number: str | None = None) -> None:
        recorded.append(kind)

    monkeypatch.setattr(database, "bump_usage", bump)
    monkeypatch.setattr(database, "record_self_service_event", record)
    assert await database.create_ticket(EventPool(), SHOP, "c1", None, "Help") == 12  # type: ignore[arg-type]
    assert recorded == ["ticket_created"]


def test_saved_for_you_view_estimates_time_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    view = main.saved_for_you_view({"order_lookup": 10, "order_cancelled": 2, "address_changed": 1,
                                    "item_swapped": 3, "ticket_created": 4})
    assert view["solved_without_ticket"] == 16 and view["tickets_created"] == 4
    assert view["minutes_saved"] == 64 and view["time_saved_label"] == "1 h 4 min"
    assert {r["key"]: r["value"] for r in view["rows"]}["item_swapped"] == 3
    monkeypatch.setenv("SAVED_MINUTES_PER_ACTION", "10")
    assert main.saved_for_you_view({"item_swapped": 1})["time_saved_label"] == "10 min"


def test_dashboard_shows_saved_for_you_and_order_rules(dash: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    async def counts(_pool: Any, shop: str) -> dict[str, int]:
        assert shop == SHOP
        return {"order_lookup": 5, "item_swapped": 1, "ticket_created": 2}

    monkeypatch.setattr(main.database, "self_service_counts", counts)
    page = dash.get(f"/merchant/{SHOP}?token={TOKEN_A}")
    assert "Saved for you this month" in page.text and "Order changes in chat" in page.text
    assert '"allow_item_swap": true' in page.text and '"allow_price_change_swaps": false' in page.text
    saved = dash.get(f"/merchant/{SHOP}/saved")
    assert saved.status_code == 200 and saved.json()["solved_without_ticket"] == 6
    assert saved.json()["minutes_saved"] == 24
    assert TestClient(main.app, base_url="https://testserver").get(f"/merchant/{SHOP}/saved").status_code == 401

    async def broken(_pool: Any, shop: str) -> dict[str, int]:
        raise RuntimeError("db down")

    monkeypatch.setattr(main.database, "self_service_counts", broken)
    assert dash.get(f"/merchant/{SHOP}/saved").json()["minutes_saved"] == 0


def test_order_rule_settings_are_validated_saved_and_loaded(dash: TestClient) -> None:
    url = f"/merchant/{SHOP}/settings?token={TOKEN_A}"
    assert dash.post(url, json={"edit_window_hours": -1}).status_code == 422
    assert dash.post(url, json={"allow_item_swap": "maybe"}).status_code == 422
    ok = dash.post(url, json={"allow_address_change": False, "allow_item_swap": True,
                              "allow_price_change_swaps": True, "edit_window_hours": 12})
    assert ok.status_code == 200
    assert dash.saved == {"allow_address_change": False, "allow_item_swap": True,  # type: ignore[attr-defined]
                          "allow_price_change_swaps": True, "edit_window_hours": 12}
    settings = ok.json()["settings"]
    assert settings["allow_address_change"] is False and settings["edit_window_hours"] == 12
    # Stores that never saved these settings get the safe defaults.
    defaults = main._settings_view({})
    assert defaults["allow_address_change"] and defaults["allow_item_swap"]
    assert not defaults["allow_price_change_swaps"] and defaults["edit_window_hours"] == 0
    assert database.ORDER_RULE_FIELDS <= database.UPDATABLE_TENANT_FIELDS


def test_order_editing_scope_is_requested_everywhere() -> None:
    root = __import__("pathlib").Path(__file__).resolve().parent
    assert "write_order_edits" in main.OAUTH_SCOPES.split(",")
    for toml in ("shopify-app/shopify.app.toml", "shopify-app/agentsier-support-ai/shopify.app.toml",
                 "shopify.app.toml.example"):
        assert "write_order_edits" in (root / toml).read_text(), toml


def test_router_and_order_prompt_know_about_item_swaps() -> None:
    assert "size/colour" in agent_graph._ROUTER_PROMPT and "ALREADY ORDERED" in agent_graph._ROUTER_PROMPT
    prompt = agent_graph._system_prompt("order", make_state())
    assert "change_item" in prompt and "same price" in prompt
