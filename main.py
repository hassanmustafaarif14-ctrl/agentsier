"""FastAPI backend: Shopify OAuth, App Proxy chat, webhooks, tenant admin."""

import asyncio
import base64
import colorsys
import hashlib
import hmac
import html
import json
import logging
import os
import re
import secrets
import time
import weakref
from collections import Counter, deque
from collections.abc import AsyncIterator, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from email.message import EmailMessage
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlencode, urljoin, urlparse

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse, Response
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage

try:  # token metering (langchain-core >= 0.3.49)
    from langchain_core.callbacks import UsageMetadataCallbackHandler
except ImportError:  # pragma: no cover
    UsageMetadataCallbackHandler = None  # type: ignore[assignment,misc]
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field

import database
import social_meta
from agent_graph import build_agent_graph
from shopify_tools import (
    _BACKGROUND_TASKS,
    CHECKOUT_PATH,
    ShopifyAPIError,
    _format_price,
    demo_uses_cod,
    _smtp_send,
    _variant_in_stock,
    dashboard_link,
    shopify_graphql,
)

logger = logging.getLogger("main")

# write_order_edits: item swaps (change_item) use Shopify order editing. Keep in sync with shopify.app.toml.
OAUTH_SCOPES = "read_orders,write_orders,write_order_edits,read_products,write_app_proxy"
SHOP_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9\-]*\.myshopify\.com$")
STATE_COOKIE = "shopify_oauth_state"
PROXY_MAX_AGE_SECONDS = 90
RATE_LIMIT_MAX = 20
RATE_LIMIT_WINDOW = 60.0
APPROVAL_PHRASES = frozenset(
    {"yes", "y", "confirm", "yes please", "cancel it", "update it", "proceed", "yes confirm",
     "yes cancel my order", "confirm cancellation"}
)
FALLBACK_REPLY = "I'm sorry, I couldn't complete that. Please try again."


def _env(name: str) -> str:
    return os.environ[name]


# --------------------------------------------------------------------------
# Signature helpers
# --------------------------------------------------------------------------
def verify_proxy_signature(
    query_items: Iterable[tuple[str, str]],
    secret: str,
    now: float | None = None,
) -> bool:
    """Verify a Shopify App Proxy request (hex HMAC-SHA256 `signature`)."""
    grouped: dict[str, list[str]] = {}
    signature = ""
    for key, value in query_items:
        if key == "signature":
            signature = value
            continue
        grouped.setdefault(key, []).append(value)
    if not signature or "timestamp" not in grouped:
        return False

    message = "".join(sorted(f"{key}={','.join(values)}" for key, values in grouped.items()))
    expected = hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature.lower()):
        return False

    try:
        timestamp = int(grouped["timestamp"][0])
    except ValueError:
        return False
    current = time.time() if now is None else now
    return abs(current - timestamp) < PROXY_MAX_AGE_SECONDS


def verify_oauth_hmac(params: Mapping[str, str], secret: str) -> bool:
    provided = params.get("hmac", "")
    message = "&".join(f"{k}={v}" for k, v in sorted(params.items()) if k != "hmac")
    expected = hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()
    return bool(provided) and hmac.compare_digest(expected, provided.lower())


def verify_webhook_hmac(body: bytes, header_value: str | None, secret: str) -> bool:
    if not header_value:
        return False
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).digest()
    expected = base64.b64encode(digest).decode("utf-8")
    return hmac.compare_digest(expected, header_value.strip())


def _sign_state(shop: str, nonce: str) -> str:
    return hmac.new(
        _env("SHOPIFY_CLIENT_SECRET").encode("utf-8"),
        f"{shop}:{nonce}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


# --------------------------------------------------------------------------
# Rate limiting (in-process sliding window; use Redis if you run many workers)
# --------------------------------------------------------------------------
class SlidingWindowRateLimiter:
    def __init__(self, limit: int = RATE_LIMIT_MAX, window: float = RATE_LIMIT_WINDOW) -> None:
        self.limit = limit
        self.window = window
        self._hits: dict[str, deque[float]] = {}

    def retry_after(self, key: str, now: float | None = None) -> int | None:
        """Record a hit. Returns seconds to wait if the key is over the limit."""
        current = time.monotonic() if now is None else now
        if len(self._hits) > 10_000:
            self._prune(current)
        hits = self._hits.setdefault(key, deque())
        while hits and current - hits[0] >= self.window:
            hits.popleft()
        if len(hits) >= self.limit:
            return max(1, int(self.window - (current - hits[0])) + 1)
        hits.append(current)
        return None

    def _prune(self, current: float) -> None:
        for key in [k for k, h in self._hits.items() if not h or current - h[-1] >= self.window]:
            del self._hits[key]

    def reset(self) -> None:
        self._hits.clear()


rate_limiter = SlidingWindowRateLimiter()
_conversation_locks: "weakref.WeakValueDictionary[str, Any]" = weakref.WeakValueDictionary()


def _lock_for(thread_id: str) -> Any:
    import asyncio

    lock = _conversation_locks.get(thread_id)
    if lock is None:
        lock = asyncio.Lock()
        _conversation_locks[thread_id] = lock
    return lock


# --------------------------------------------------------------------------
# App lifecycle
# --------------------------------------------------------------------------
async def _retention_loop(pool: Any) -> None:
    """Daily 90-day retention purge (also runs once shortly after startup)."""
    await asyncio.sleep(60)
    while True:
        try:
            stats = await database.run_retention_cleanup(pool)
            logger.info("Retention cleanup: %s", stats)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("Retention cleanup failed")
        await asyncio.sleep(24 * 3600)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    db_pool = database.create_pool()
    await db_pool.open(wait=True)
    try:
        await database.init_db(db_pool)
        checkpointer = AsyncPostgresSaver(db_pool)  # type: ignore[arg-type]
        graph = build_agent_graph(checkpointer)
        app.state.db_pool = db_pool
        app.state.checkpointer = checkpointer
        app.state.graph = graph
        retention_task = asyncio.create_task(_retention_loop(db_pool))
        try:
            yield
        finally:
            retention_task.cancel()
    finally:
        await db_pool.close()


# redirect_slashes=False: Shopify passes backend redirects straight to the browser,
# which turns them into blocked cross-origin requests. The proxy route is registered
# with and without a trailing slash instead.
app = FastAPI(
    title="Shopify AI Support",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    redirect_slashes=False,
)


# Every request to the chat endpoint is HMAC-signed by Shopify, so wide-open CORS does not
# grant access by itself. Narrow this to your merchants' domains once you have them.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

WIDGET_PATH = Path(__file__).resolve().with_name("widget.js")


@app.get("/widget.js")
async def widget_js() -> Response:
    """Serve the storefront widget. The file must be deployed next to main.py."""
    try:
        body = WIDGET_PATH.read_bytes()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="widget.js not deployed") from None
    return Response(
        content=body,
        media_type="application/javascript; charset=utf-8",
        headers={"Cache-Control": "public, max-age=300", "X-Content-Type-Options": "nosniff"},
    )


@app.get("/")
async def app_home(request: Request) -> Response:
    """Shopify admin opens the app here (application_url). Verify Shopify's HMAC, then
    send the merchant into their dashboard, or into install if the store is not connected."""
    params = dict(request.query_params)
    shop = params.get("shop", "")
    if not params.get("hmac") or not _valid_shop(shop):
        return RedirectResponse("https://agentsier.com", status_code=302)
    if not verify_oauth_hmac(params, _env("SHOPIFY_CLIENT_SECRET")):
        raise HTTPException(status_code=401, detail="Invalid HMAC")
    try:
        if abs(time.time() - int(params.get("timestamp", "0"))) > 600:
            raise HTTPException(status_code=401, detail="Link expired, open the app again from Shopify")
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid timestamp") from None
    tenant = await database.get_tenant(request.app.state.db_pool, shop)
    if not tenant or not tenant.get("dashboard_token") or tenant.get("is_demo"):
        return RedirectResponse(f"/shopify/install?shop={quote(shop, safe='')}", status_code=302)
    response = RedirectResponse(f"/merchant/{shop}", status_code=303, headers=NO_STORE_HEADERS)
    _set_merchant_cookie(response, shop, str(tenant["dashboard_token"]))
    return response


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


# --------------------------------------------------------------------------
# OAuth
# --------------------------------------------------------------------------
def _valid_shop(shop: str | None) -> bool:
    return bool(shop) and SHOP_PATTERN.match(shop or "") is not None


@app.get("/shopify/install")
async def shopify_install(shop: str = "") -> RedirectResponse:
    if not _valid_shop(shop):
        raise HTTPException(status_code=400, detail="Invalid shop domain")
    nonce = secrets.token_urlsafe(24)
    state = f"{nonce}.{_sign_state(shop, nonce)}"
    query = urlencode(
        {
            "client_id": _env("SHOPIFY_CLIENT_ID"),
            "scope": OAUTH_SCOPES,
            "redirect_uri": f"{_env('APP_URL').rstrip('/')}/shopify/callback",
            "state": state,
        },
        safe=",",
    )
    response = RedirectResponse(f"https://{shop}/admin/oauth/authorize?{query}", status_code=302)
    response.set_cookie(
        STATE_COOKIE, state, max_age=600, httponly=True, secure=True, samesite="lax"
    )
    return response


THEME_EMBED_HANDLE = "agentsier-chat"  # file name of extensions/agentsier-chat/blocks/agentsier-chat.liquid


def _theme_editor_link(shop: str) -> str | None:
    """Theme-editor deep link with the Agentsier app embed pre-selected (the merchant presses Save)."""
    client_id = os.environ.get("SHOPIFY_CLIENT_ID", "").strip()
    if not client_id or not SHOP_PATTERN.match(shop or ""):
        return None
    return (
        f"https://{shop}/admin/themes/current/editor"
        f"?context=apps&activateAppId={quote(client_id, safe='')}/{THEME_EMBED_HANDLE}"
    )


async def _register_uninstall_webhook(shop: str, access_token: str) -> None:
    mutation = """
    mutation Register($uri: URL!) {
      webhookSubscriptionCreate(
        topic: APP_UNINSTALLED
        webhookSubscription: { uri: $uri, format: JSON }
      ) { userErrors { field message } }
    }
    """
    try:
        await shopify_graphql(
            shop,
            access_token,
            mutation,
            {"uri": f"{_env('APP_URL').rstrip('/')}/webhooks/app-uninstalled"},
        )
    except ShopifyAPIError:
        logger.warning("Could not register app/uninstalled webhook for %s", shop)


@app.get("/shopify/callback", response_class=HTMLResponse)
async def shopify_callback(request: Request) -> HTMLResponse:
    params = dict(request.query_params)
    shop = params.get("shop", "")
    code = params.get("code", "")
    state = params.get("state", "")

    if not _valid_shop(shop) or not code:
        raise HTTPException(status_code=400, detail="Invalid callback parameters")
    if not verify_oauth_hmac(params, _env("SHOPIFY_CLIENT_SECRET")):
        raise HTTPException(status_code=401, detail="Invalid HMAC")

    cookie_state = request.cookies.get(STATE_COOKIE, "")
    nonce = state.split(".", 1)[0]
    if (
        not cookie_state
        or not hmac.compare_digest(cookie_state, state)
        or not hmac.compare_digest(state, f"{nonce}.{_sign_state(shop, nonce)}")
    ):
        raise HTTPException(status_code=401, detail="Invalid state")

    if await database.is_blocked(app.state.db_pool, shop):
        return HTMLResponse(
            "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Not available</title></head>"
            "<body style='font-family:system-ui;max-width:32rem;margin:4rem auto;padding:0 1rem'>"
            "<h1>This store can't be connected</h1><p>Please contact Agentsier support.</p></body></html>",
            status_code=403,
        )

    async with httpx.AsyncClient(timeout=20) as client:
        token_response = await client.post(
            f"https://{shop}/admin/oauth/access_token",
            json={
                "client_id": _env("SHOPIFY_CLIENT_ID"),
                "client_secret": _env("SHOPIFY_CLIENT_SECRET"),
                "code": code,
            },
        )
    if token_response.status_code != 200:
        raise HTTPException(status_code=502, detail="Token exchange failed")
    access_token = token_response.json().get("access_token")
    if not access_token:
        raise HTTPException(status_code=502, detail="No access token returned")

    existing = await database.get_tenant(app.state.db_pool, shop)
    profile = await _fetch_shop_profile(shop, access_token)
    tenant = await database.upsert_tenant(
        app.state.db_pool,
        shop,
        access_token,
        # Pre-fill from Shopify, but never overwrite what the merchant already customised.
        brand_name=(profile.get("name") or None) if existing is None else None,
        escalation_email=(
            (profile.get("email") or None)
            if not (existing and existing.get("escalation_email"))
            else None
        ),
    )
    await _register_uninstall_webhook(shop, access_token)
    link = dashboard_link(tenant)
    dashboard_html = (
        f"<p style='margin:1.5rem 0'><a href='{html.escape(link, quote=True)}' "
        "style='background:#4f46e5;color:#fff;padding:12px 20px;border-radius:8px;"
        "text-decoration:none;font-weight:600'>Open your Support Dashboard</a></p>"
        "<p style='font-size:.85rem;color:#6d7175'>Bookmark this link. It is private to your store.</p>"
        if link
        else ""
    )
    embed_link = _theme_editor_link(shop)
    if embed_link:
        dashboard_html = (
            f"<p style='margin:1.5rem 0 .4rem'><a href='{html.escape(embed_link, quote=True)}' "
            "style='background:#111827;color:#fff;padding:12px 20px;border-radius:8px;"
            "text-decoration:none;font-weight:600'>Turn on the chat widget</a></p>"
            "<p style='font-size:.85rem;color:#6d7175'>This opens your theme editor with the widget "
            "selected. Press <strong>Save</strong> there to publish it.</p>"
        ) + dashboard_html
    if not tenant.get("escalation_email"):
        dashboard_html += (
            "<p style='font-size:.85rem;color:#b45309'>We couldn't read your store email. "
            "Add an alert email in Store settings so support tickets reach you.</p>"
        )

    page = HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Installation complete</title>"
        "<style>body{font-family:system-ui,sans-serif;display:grid;place-items:center;"
        "min-height:100vh;margin:0;background:#f6f6f7;color:#202223}"
        ".card{background:#fff;padding:2.5rem;border-radius:12px;max-width:440px;"
        "box-shadow:0 1px 3px rgba(0,0,0,.15);text-align:center}</style></head><body>"
        f"<div class='card'><h1>You're all set</h1><p>AI Support is now connected to "
        f"<strong>{html.escape(shop)}</strong>.</p>"
        f"{dashboard_html}"
        "<p>You can close this tab and return to your Shopify admin.</p></div></body></html>"
    )
    page.delete_cookie(STATE_COOKIE)
    return page


# --------------------------------------------------------------------------
# App Proxy chat
# --------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=64)
    session_secret: str | None = Field(default=None, max_length=256)


@dataclass(frozen=True)
class ProxyContext:
    shop: str
    logged_in_customer_id: str | None
    client_ip: str


async def verified_proxy(request: Request) -> ProxyContext:
    items = list(request.query_params.multi_items())
    if not verify_proxy_signature(items, _env("SHOPIFY_CLIENT_SECRET")):
        raise HTTPException(status_code=401, detail="Invalid signature")
    shop = request.query_params.get("shop", "")
    if not _valid_shop(shop):
        raise HTTPException(status_code=401, detail="Invalid shop")
    customer = request.query_params.get("logged_in_customer_id", "")
    forwarded = request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded.split(",")[0].strip()
        if forwarded
        else (request.client.host if request.client else "unknown")
    )
    return ProxyContext(
        shop=shop,
        logged_in_customer_id=customer if customer.isdigit() else None,
        client_ip=client_ip,
    )


DECLINE_PHRASES = frozenset(
    {"no", "n", "nope", "nah", "no cancel", "dont", "do not", "stop", "never mind",
     "nevermind", "no thanks", "no thank you", "no keep my order", "keep order", "keep my order"}
)


def _normalize_reply(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()


def _confirmation_decision(text: str) -> bool | None:
    """True = approve, False = decline, None = neither (the shopper said something else)."""
    normalized = _normalize_reply(text)
    if normalized in APPROVAL_PHRASES:
        return True
    if normalized in DECLINE_PHRASES:
        return False
    return None


def _is_approval(text: str) -> bool:
    normalized = re.sub(r"[^\w\s]", "", text.lower()).strip()
    return re.sub(r"\s+", " ", normalized) in APPROVAL_PHRASES


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            b if isinstance(b, str) else str(b.get("text", ""))
            for b in content
            if isinstance(b, str) or (isinstance(b, dict) and b.get("type") == "text")
        ).strip()
    return ""


def _extract_reply(messages: list[Any]) -> str:
    chunks: list[str] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage) and not message.tool_calls:
            text = _text_of(message.content)
            if text:
                chunks.append(text)
    return "\n\n".join(reversed(chunks)) or FALLBACK_REPLY


def _extract_products(messages: list[Any]) -> list[dict[str, Any]]:
    products: list[dict[str, Any]] = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if isinstance(message, AIMessage):
            products = list(message.additional_kwargs.get("products") or []) + products
    return products


# --------------------------------------------------------------------------
# Two-way human handoff helpers
# --------------------------------------------------------------------------
SUPPORT_PREFIX = "[Support Team]: "  # marks merchant replies inside the LangGraph history
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u2028\u2029]")
poll_limiter = SlidingWindowRateLimiter(limit=40, window=60.0)
reply_limiter = SlidingWindowRateLimiter(limit=30, window=60.0)
POLL_PAGE = 50
TAKEOVER_STATUS = "waiting_for_agent"


def _clean_chat_text(text: str, limit: int) -> str:
    """Strip control characters (keeps newlines/tabs), normalise line breaks, trim, cap length."""
    cleaned = _CONTROL_RE.sub("", text or "").replace("\r\n", "\n").replace("\r", "\n")
    return cleaned.strip()[:limit]


def _chat_message_view(row: dict[str, Any]) -> dict[str, Any]:
    created = row.get("created_at")
    return {
        "id": int(row["id"]),
        "sender": row["sender"],
        "body": row["body"],
        "created_at": created.isoformat() if hasattr(created, "isoformat") else created,
    }


async def _sync_checkpoint(graph: Any, shop: str, conversation_id: str, message: Any) -> bool:
    """Append a message to the LangGraph history so the AI and the transcript stay in sync.

    Skipped (returns False) while a turn or a confirmation prompt is pending, so a human message
    can never disturb an in-flight cancellation. The message is still stored in chat_messages.
    """
    thread_id = f"{shop}:{conversation_id}"
    config = {"configurable": {"thread_id": thread_id}}
    try:
        async with _lock_for(thread_id):
            snapshot = await graph.aget_state(config)
            if snapshot.next or any(getattr(task, "interrupts", ()) for task in snapshot.tasks):
                return False
            await graph.aupdate_state(config, {"messages": [message]}, as_node="router")
        return True
    except Exception:  # noqa: BLE001 - never lose the human message because of a sync problem
        logger.exception("Could not sync a handoff message into the checkpoint for %s", thread_id)
        return False


QUOTA_REPLY = (
    "This store's assistant has reached its monthly message limit. "
    "Please contact the store directly for help."
)


def _demo_base() -> str:
    """Base for prospect demo links: DEMO_BASE_URL (e.g. https://agentsier.com) or APP_URL."""
    return (os.environ.get("DEMO_BASE_URL") or os.environ.get("APP_URL", "")).rstrip("/")


def _client_ip(request: Request, *, first: bool = False) -> str:
    """first=True trusts the first X-Forwarded-For entry (Shopify-signed proxy traffic only)."""
    forwarded = request.headers.get("x-forwarded-for", "")
    parts = [part.strip() for part in forwarded.split(",") if part.strip()]
    if parts:
        return parts[0] if first else parts[-1]
    return request.client.host if request.client else "unknown"


def _sum_usage(handler: Any) -> tuple[int, int]:
    total_in = total_out = 0
    for usage in (getattr(handler, "usage_metadata", None) or {}).values():
        total_in += int(usage.get("input_tokens", 0) or 0)
        total_out += int(usage.get("output_tokens", 0) or 0)
    return total_in, total_out


@dataclass
class TurnResult:
    """Outcome of one agent turn, independent of the channel (widget, Instagram, Messenger)."""

    reply: str = ""
    products: list[dict[str, Any]] = field(default_factory=list)
    requires_confirmation: bool = False
    confirm_labels: dict[str, str] | None = None
    human_takeover: bool = False
    quota_exceeded: bool = False


class AgentTurnError(Exception):
    """The graph failed; the error is already logged and recorded in error_events."""


async def run_agent_turn(
    pool: Any,
    graph: Any,
    *,
    tenant: dict[str, Any],
    conversation_id: str,
    message: str,
    logged_in_customer_id: str | None,
    client_key: str,
    existing_conversation: bool,
    new_conversation: bool,
    message_id: str | None = None,
    error_source: str = "chat",
) -> TurnResult:
    """One agent turn for an already verified conversation. Shared by the widget and social channels.

    Order of checks: human takeover (existing conversations only), monthly quota, then the graph
    (resuming a pending confirmation when there is one).
    """
    shop = tenant["shop_domain"]

    # Human takeover: a merchant replied, so the AI stays silent. The shopper's message is stored for
    # the merchant (and added to the history); no Gemini call and no AI quota is used.
    if existing_conversation and await database.is_human_takeover(pool, shop, conversation_id):
        text = _clean_chat_text(message, 2000)
        if text:
            try:
                await database.add_chat_message(pool, shop, conversation_id, "shopper", text)
            except LookupError:
                pass
            await _sync_checkpoint(graph, shop, conversation_id, HumanMessage(content=text))
        return TurnResult(human_takeover=True)

    # Quota gate: one atomic counter per tenant per month (no Gemini call when exhausted).
    if not await database.reserve_message(pool, shop, tenant.get("monthly_message_quota")):
        return TurnResult(reply=QUOTA_REPLY, quota_exceeded=True)
    if new_conversation:
        await database.bump_usage(pool, shop, conversations=1)

    thread_id = f"{shop}:{conversation_id}"
    usage = UsageMetadataCallbackHandler() if UsageMetadataCallbackHandler else None
    config = {
        "configurable": {
            "thread_id": thread_id,
            "db_pool": pool,
            "client_key": client_key,
        },
        "callbacks": [usage] if usage is not None else [],
    }
    human = HumanMessage(content=message, id=message_id) if message_id else HumanMessage(content=message)

    try:
        async with _lock_for(thread_id):
            snapshot = await graph.aget_state(config)
            pending = [i for task in snapshot.tasks for i in getattr(task, "interrupts", ())]
            new_input = {
                "messages": [human],
                "shop_domain": shop,
                "conversation_id": conversation_id,
                "logged_in_customer_id": logged_in_customer_id,
                "brand_name": tenant["brand_name"],
                "brand_tone": tenant["brand_tone"],
            }
            if pending:
                decision = _confirmation_decision(message)
                approved = decision is True
                resume: Any = (
                    approved
                    if len(pending) == 1
                    else {intr.id: approved for intr in pending}
                )
                result = await graph.ainvoke(Command(resume=resume), config=config)
                if decision is None and not result.get("__interrupt__"):
                    # Neither yes nor no: the pending action was safely declined, and the
                    # shopper's message is a new request that must still be answered.
                    result = await graph.ainvoke(new_input, config=config)
            else:
                result = await graph.ainvoke(new_input, config=config)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Graph execution failed for %s", thread_id)
        await database.record_error(pool, shop, error_source, type(exc).__name__, str(exc))
        raise AgentTurnError(type(exc).__name__) from None
    finally:
        if usage is not None:
            tokens_in, tokens_out = _sum_usage(usage)
            await database.add_tokens(pool, shop, tokens_in, tokens_out)

    interrupts = result.get("__interrupt__")
    if interrupts:
        prompts: list[str] = []
        labels: dict[str, str] | None = None
        for intr in interrupts:
            value = getattr(intr, "value", intr)
            if isinstance(value, dict):
                prompts.append(str(value.get("message", "")))
                if labels is None and value.get("yes_label"):
                    labels = {"yes": str(value["yes_label"]), "no": str(value.get("no_label") or "No")}
            else:
                prompts.append(str(value))
        return TurnResult(
            reply="\n\n".join(p for p in prompts if p) or "Please confirm (yes/no).",
            requires_confirmation=True,
            confirm_labels=labels,
        )

    return TurnResult(
        reply=_extract_reply(result.get("messages", [])),
        products=_extract_products(result.get("messages", [])),
    )


async def _chat_core(
    request: Request,
    *,
    tenant: dict[str, Any],
    body: ChatRequest,
    logged_in_customer_id: str | None,
    client_ip: str,
) -> JSONResponse:
    """One chat turn for a verified tenant (a real Shopify store or a prospect demo)."""
    pool = request.app.state.db_pool
    graph = request.app.state.graph
    shop = tenant["shop_domain"]

    retry_after = rate_limiter.retry_after(f"{shop}:{client_ip}")
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many messages. Please slow down.",
            headers={"Retry-After": str(retry_after)},
        )

    try:
        conversation_id, session_secret = await database.verify_or_create_conversation(
            pool, shop, body.conversation_id, body.session_secret, logged_in_customer_id
        )
    except PermissionError:
        raise HTTPException(status_code=403, detail="Invalid conversation session") from None

    try:
        turn = await run_agent_turn(
            pool,
            graph,
            tenant=tenant,
            conversation_id=conversation_id,
            message=body.message,
            logged_in_customer_id=logged_in_customer_id,
            client_key=database.keyed_hash(client_ip, "lookup-ip"),
            existing_conversation=body.conversation_id is not None,
            new_conversation=body.conversation_id is None,
        )
    except AgentTurnError:
        raise HTTPException(status_code=500, detail="Internal error") from None

    if turn.human_takeover:
        return JSONResponse(
            {
                "conversation_id": conversation_id,
                "session_secret": session_secret,
                "reply": "",
                "products": [],
                "requires_confirmation": False,
                "human_takeover": True,
                "status": TAKEOVER_STATUS,
            }
        )
    if turn.quota_exceeded:
        return JSONResponse(
            {
                "conversation_id": conversation_id,
                "session_secret": session_secret,
                "reply": QUOTA_REPLY,
                "products": [],
                "requires_confirmation": False,
                "quota_exceeded": True,
            }
        )
    if turn.requires_confirmation:
        return JSONResponse(
            {
                "conversation_id": conversation_id,
                "session_secret": session_secret,
                "reply": turn.reply,
                "requires_confirmation": True,
                "confirm_labels": turn.confirm_labels,
            }
        )
    return JSONResponse(
        {
            "conversation_id": conversation_id,
            "session_secret": session_secret,
            "reply": turn.reply,
            "products": turn.products,
            "requires_confirmation": False,
        }
    )


@app.post("/apps/ai-support")
@app.post("/apps/ai-support/")
async def chat(body: ChatRequest, request: Request, proxy: ProxyContext = Depends(verified_proxy)) -> JSONResponse:
    tenant = await database.get_tenant(request.app.state.db_pool, proxy.shop)
    if not tenant or not tenant.get("is_active") or tenant.get("is_demo"):
        raise HTTPException(status_code=403, detail="Store not available")
    return await _chat_core(
        request,
        tenant=tenant,
        body=body,
        logged_in_customer_id=proxy.logged_in_customer_id,
        client_ip=proxy.client_ip,
    )


class ClickRequest(BaseModel):
    conversation_id: str = Field(max_length=64)
    session_secret: str = Field(max_length=256)
    kind: str = Field(default="buy", max_length=12)


async def _record_click(request: Request, tenant: dict[str, Any], body: ClickRequest, ip: str) -> Response:
    """Count a Buy Now / Add to Cart click (session-checked, rate limited, never blocks the shopper)."""
    shop = tenant["shop_domain"]
    if dashboard_limiter.retry_after(f"click:{shop}:{ip}") is not None:
        return Response(status_code=204)
    pool = request.app.state.db_pool
    try:
        await database.verify_or_create_conversation(
            pool, shop, body.conversation_id, body.session_secret, None
        )
    except PermissionError:
        raise HTTPException(status_code=403, detail="Invalid conversation session") from None
    await database.bump_usage(pool, shop, checkout_clicks=1)
    return Response(status_code=204)


@app.post("/apps/ai-support/click")
async def click(body: ClickRequest, request: Request, proxy: ProxyContext = Depends(verified_proxy)) -> Response:
    tenant = await database.get_tenant(request.app.state.db_pool, proxy.shop)
    if not tenant or not tenant.get("is_active"):
        raise HTTPException(status_code=403, detail="Store not available")
    return await _record_click(request, tenant, body, proxy.client_ip)


class PollBody(BaseModel):
    conversation_id: str = Field(max_length=64)
    session_secret: str = Field(max_length=256)
    after_id: int = Field(default=0, ge=0)


async def _poll_messages(
    request: Request, shop: str, conversation_id: str, session_secret: str, after_id: int, ip: str
) -> JSONResponse:
    """New merchant / system messages for the widget (shoppers' own messages are already on screen)."""
    retry_after = poll_limiter.retry_after(f"poll:{shop}:{ip}")
    if retry_after is not None:
        raise HTTPException(
            status_code=429, detail="Polling too fast", headers={"Retry-After": str(retry_after)}
        )
    pool = request.app.state.db_pool
    state = await database.get_conversation_poll_state(pool, shop, conversation_id)
    expected = state["session_secret"] if state else database.sha256_hex(secrets.token_urlsafe(16))
    secret_ok = secrets.compare_digest(
        expected.encode("utf-8"), database.sha256_hex(session_secret).encode("utf-8")
    )
    if state is None or not secret_ok or not state["is_active"]:
        raise HTTPException(status_code=403, detail="Invalid conversation session")
    rows = await database.get_chat_messages_since(pool, shop, conversation_id, after_id, limit=POLL_PAGE)
    return JSONResponse(
        {
            "messages": [_chat_message_view(r) for r in rows if r["sender"] in ("merchant", "system")],
            "last_id": rows[-1]["id"] if rows else after_id,
            "human_takeover": state["human_takeover"],
        },
        headers={"Cache-Control": "no-store"},
    )


@app.get("/apps/ai-support/messages")
async def poll_messages_get(
    request: Request,
    conversation_id: str = Query(max_length=64),
    session_secret: str = Query(max_length=256),
    after_id: int = Query(default=0, ge=0),
    proxy: ProxyContext = Depends(verified_proxy),
) -> JSONResponse:
    # Note: the secret is in the query string here, so keep uvicorn access logs off in production.
    return await _poll_messages(request, proxy.shop, conversation_id, session_secret, after_id, proxy.client_ip)


@app.post("/apps/ai-support/messages")
async def poll_messages_post(
    body: PollBody, request: Request, proxy: ProxyContext = Depends(verified_proxy)
) -> JSONResponse:
    """Same as the GET route, with the session secret in the body instead of the URL."""
    return await _poll_messages(
        request, proxy.shop, body.conversation_id, body.session_secret, body.after_id, proxy.client_ip
    )


# --------------------------------------------------------------------------
# Webhooks
# --------------------------------------------------------------------------
async def _verified_webhook(
    request: Request, hmac_header: str | None, shop_header: str | None
) -> tuple[str, dict[str, Any]]:
    body = await request.body()
    if not verify_webhook_hmac(body, hmac_header, _env("SHOPIFY_CLIENT_SECRET")):
        raise HTTPException(status_code=401, detail="Invalid HMAC")
    if not _valid_shop(shop_header):
        raise HTTPException(status_code=400, detail="Invalid shop")
    try:
        payload = json.loads(body or b"{}")
    except ValueError:
        payload = {}
    return str(shop_header), payload if isinstance(payload, dict) else {}


@app.post("/webhooks/app-uninstalled")
async def webhook_app_uninstalled(
    request: Request,
    x_shopify_hmac_sha256: str | None = Header(default=None),
    x_shopify_shop_domain: str | None = Header(default=None),
) -> Response:
    shop, _ = await _verified_webhook(request, x_shopify_hmac_sha256, x_shopify_shop_domain)
    await database.delete_tenant_data(request.app.state.db_pool, shop)
    return Response(status_code=200)


@app.post("/webhooks/customers-data-request")
async def webhook_customers_data_request(
    request: Request,
    x_shopify_hmac_sha256: str | None = Header(default=None),
    x_shopify_shop_domain: str | None = Header(default=None),
) -> Response:
    shop, payload = await _verified_webhook(request, x_shopify_hmac_sha256, x_shopify_shop_domain)
    logger.info("Customer data request received for %s (request %s)", shop, payload.get("data_request", {}).get("id"))
    return Response(status_code=200)


@app.post("/webhooks/customers-redact")
async def webhook_customers_redact(
    request: Request,
    x_shopify_hmac_sha256: str | None = Header(default=None),
    x_shopify_shop_domain: str | None = Header(default=None),
) -> Response:
    shop, payload = await _verified_webhook(request, x_shopify_hmac_sha256, x_shopify_shop_domain)
    customer = payload.get("customer") or {}
    customer_id = customer.get("id")
    await database.redact_customer_data(
        request.app.state.db_pool,
        shop,
        str(customer_id) if customer_id else None,
        customer.get("email"),
    )
    return Response(status_code=200)


@app.post("/webhooks/shop-redact")
async def webhook_shop_redact(
    request: Request,
    x_shopify_hmac_sha256: str | None = Header(default=None),
    x_shopify_shop_domain: str | None = Header(default=None),
) -> Response:
    shop, _ = await _verified_webhook(request, x_shopify_hmac_sha256, x_shopify_shop_domain)
    await database.delete_tenant_data(request.app.state.db_pool, shop)
    return Response(status_code=200)



# --------------------------------------------------------------------------
# Tenant admin
# --------------------------------------------------------------------------
class TenantUpdate(BaseModel):
    shop_domain: str
    brand_name: str | None = Field(default=None, min_length=1, max_length=120)
    brand_tone: str | None = Field(default=None, max_length=300)
    faq_markdown: str | None = Field(default=None, max_length=50_000)
    escalation_email: str | None = Field(default=None, max_length=254)
    allow_auto_cancel: bool | None = None
    allow_address_change: bool | None = None
    allow_item_swap: bool | None = None
    allow_price_change_swaps: bool | None = None
    edit_window_hours: int | None = Field(default=None, ge=0, le=8760)
    webhook_url: str | None = Field(default=None, max_length=500)
    whatsapp_number: str | None = Field(default=None, max_length=30)
    cancellation_window_hours: int | None = Field(default=None, ge=0, le=8760)
    non_cancellable_tags: str | None = Field(default=None, max_length=500)
    retention_offer_enabled: bool | None = None
    retention_offer_message: str | None = Field(default=None, max_length=300)
    retention_offer_code: str | None = Field(default=None, max_length=40)
    plan_tier: str | None = Field(default=None, max_length=20)
    monthly_message_quota: int | None = Field(default=None, ge=0, le=10_000_000)
    is_active: bool | None = None


async def require_admin(x_admin_secret: str | None = Header(default=None)) -> None:
    expected = os.environ["ADMIN_SECRET"]
    if not x_admin_secret or not hmac.compare_digest(
        x_admin_secret.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.post("/admin/tenants", dependencies=[Depends(require_admin)])
async def update_tenant(update: TenantUpdate, request: Request) -> dict[str, Any]:
    if not _valid_shop(update.shop_domain):
        raise HTTPException(status_code=400, detail="Invalid shop domain")
    fields = update.model_dump(exclude_unset=True, exclude={"shop_domain"})
    if not fields:
        raise HTTPException(status_code=400, detail="No fields to update")
    fields = await _clean_tenant_fields(fields)
    pool = request.app.state.db_pool
    tenant = await database.update_tenant_settings(pool, update.shop_domain, **fields)
    if tenant is None:
        raise HTTPException(status_code=404, detail="Tenant not found")
    tenant = await _sync_profile_if_missing(pool, tenant)  # zero silent tickets
    url = dashboard_link(tenant)
    for secret_field in ("access_token", "dashboard_token"):
        tenant.pop(secret_field, None)
    return {"tenant": json.loads(json.dumps(tenant, default=str)), "dashboard_url": url}



@app.post("/admin/cleanup", dependencies=[Depends(require_admin)])
async def admin_cleanup(request: Request) -> dict[str, Any]:
    """Run the 90-day retention purge on demand."""
    return {"purged": await database.run_retention_cleanup(request.app.state.db_pool)}


# --------------------------------------------------------------------------
# Tenant field validation + Shopify profile sync
# --------------------------------------------------------------------------
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
WHATSAPP_RE = re.compile(r"^\+[1-9]\d{6,14}$")
dashboard_limiter = SlidingWindowRateLimiter(limit=60)


def _invalid(detail: str) -> HTTPException:
    return HTTPException(status_code=422, detail=detail)


PLAN_TIERS = ("trial", "starter", "growth", "pro", "custom", "demo")
OFFER_CODE_RE = re.compile(r"^[A-Za-z0-9_\-]{0,40}$")


def _clean_order_rule(key: str, value: Any) -> Any:
    """Self-service order rules: on/off switches and the edit window in hours (0 = until fulfilled)."""
    if key == "edit_window_hours":
        if isinstance(value, bool):
            raise _invalid("edit_window_hours must be a whole number")
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise _invalid("edit_window_hours must be a whole number") from None
        if not 0 <= number <= 8760:
            raise _invalid("edit_window_hours must be between 0 and 8760")
        return number
    if not isinstance(value, bool):
        raise _invalid(f"{key} must be true or false")
    return value


async def _clean_tenant_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalise tenant settings. Shared by the admin API and the dashboard."""
    cleaned: dict[str, Any] = {}
    for key, value in fields.items():
        if key in ("allow_auto_cancel", "is_active", "retention_offer_enabled", "social_ai_enabled",
                   "comment_dm_enabled"):
            if not isinstance(value, bool):
                raise _invalid(f"{key} must be true or false")
            cleaned[key] = value
            continue
        if key in ("cancellation_window_hours", "monthly_message_quota"):
            try:
                number = int(value)
            except (TypeError, ValueError):
                raise _invalid(f"{key} must be a whole number") from None
            upper = 8760 if key == "cancellation_window_hours" else 10_000_000
            if not 0 <= number <= upper:
                raise _invalid(f"{key} must be between 0 and {upper}")
            cleaned[key] = number
            continue
        if key in database.ORDER_RULE_FIELDS:
            cleaned[key] = _clean_order_rule(key, value)
            continue
        if value is not None and not isinstance(value, str):
            raise _invalid(f"{key} must be text")
        text = (value or "").strip()
        if key == "brand_name":
            if not text or len(text) > 120:
                raise _invalid("Brand name is required (max 120 characters)")
            cleaned[key] = text
        elif key == "brand_tone":
            cleaned[key] = text[:300] or database.DEFAULT_BRAND_TONE
        elif key == "faq_markdown":
            if len(text) > 50_000:
                raise _invalid("FAQ is too long (max 50,000 characters)")
            cleaned[key] = text
        elif key == "escalation_email":
            if text and (len(text) > 254 or not EMAIL_RE.match(text)):
                raise _invalid("Alert email is not a valid email address")
            cleaned[key] = text or None
        elif key == "webhook_url":
            if text:
                try:
                    text = await asyncio.to_thread(database.validate_webhook_url, text)
                except ValueError as exc:
                    raise _invalid(str(exc)) from None
            cleaned[key] = text or None
        elif key == "whatsapp_number":
            compact = re.sub(r"[\s\-()]", "", text)
            if compact and not WHATSAPP_RE.match(compact):
                raise _invalid("WhatsApp number must look like +923001234567")
            cleaned[key] = compact or None
        elif key == "non_cancellable_tags":
            tags = [t.strip().lower() for t in text.split(",") if t.strip()]
            if any(len(t) > 40 for t in tags) or len(tags) > 30:
                raise _invalid("Use up to 30 short tags separated by commas")
            cleaned[key] = ",".join(tags)
        elif key == "retention_offer_message":
            cleaned[key] = " ".join(text.split())[:300] or None
        elif key == "retention_offer_code":
            if not OFFER_CODE_RE.match(text):
                raise _invalid("Discount code may only contain letters, numbers, - and _")
            cleaned[key] = text or None
        elif key == "comment_dm_keywords":
            words = [w.strip().lower() for w in text.split(",") if w.strip()]
            if len(words) > 40 or any(len(w) > 40 for w in words):
                raise _invalid("Use up to 40 short keywords separated by commas")
            cleaned[key] = ", ".join(words) or None
        elif key == "comment_dm_message":
            cleaned[key] = " ".join(text.split())[:640] or None
        elif key == "plan_tier":
            if text not in PLAN_TIERS:
                raise _invalid(f"plan_tier must be one of {', '.join(PLAN_TIERS)}")
            cleaned[key] = text
        else:
            raise _invalid(f"Unknown field: {key}")
    return cleaned


async def _fetch_shop_profile(shop: str, access_token: str) -> dict[str, str]:
    """Store name + owner email from Shopify (best effort; {} if unavailable)."""
    for fields in ("name email contactEmail", "name email"):
        try:
            data = await shopify_graphql(shop, access_token, "query ShopProfile { shop { %s } }" % fields)
        except ShopifyAPIError:
            continue
        node = data.get("shop") or {}
        email = str(node.get("contactEmail") or node.get("email") or "").strip()
        return {
            "name": str(node.get("name") or "").strip(),
            "email": email if EMAIL_RE.match(email) else "",
        }
    logger.warning("Could not read the shop profile for %s", shop)
    return {}


async def _sync_profile_if_missing(pool: Any, tenant: dict[str, Any]) -> dict[str, Any]:
    """If a tenant has no alert email, pull it (and a nicer brand name) from Shopify."""
    if tenant.get("escalation_email"):
        return tenant
    profile = await _fetch_shop_profile(tenant["shop_domain"], tenant["access_token"])
    updates: dict[str, Any] = {}
    if profile.get("email"):
        updates["escalation_email"] = profile["email"]
    default_brand = tenant["shop_domain"].removesuffix(".myshopify.com")
    if profile.get("name") and tenant.get("brand_name") == default_brand:
        updates["brand_name"] = profile["name"]
    if not updates:
        return tenant
    return await database.update_tenant_settings(pool, tenant["shop_domain"], **updates) or tenant


# --------------------------------------------------------------------------
# Merchant dashboard: auth
# --------------------------------------------------------------------------
NO_STORE_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "frame-ancestors 'none'",
}


@dataclass(frozen=True)
class MerchantAuth:
    tenant: dict[str, Any]
    source: str  # "admin" | "query" | "cookie"


def _merchant_cookie_name(shop: str) -> str:
    return "mt_" + hashlib.sha256(shop.encode("utf-8")).hexdigest()[:12]


def _set_merchant_cookie(response: Response, shop: str, token: str) -> None:
    response.set_cookie(
        _merchant_cookie_name(shop),
        token,
        max_age=60 * 60 * 24 * 30,
        httponly=True,
        secure=True,
        samesite="lax",  # lax so the first click from an email can establish the session
        path=f"/merchant/{shop}",
    )


def _same(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


async def merchant_auth(
    request: Request,
    shop_domain: str,
    token: str | None = None,
    x_admin_secret: str | None = Header(default=None),
) -> MerchantAuth:
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[-1].strip() if forwarded else (request.client.host if request.client else "unknown")
    if dashboard_limiter.retry_after(f"merchant:{ip}") is not None:
        raise HTTPException(status_code=429, detail="Too many requests")

    denied = HTTPException(status_code=401, detail="This link is invalid or has expired.")
    if not _valid_shop(shop_domain):
        raise denied
    tenant = await database.get_tenant(request.app.state.db_pool, shop_domain)
    if tenant is None:
        raise denied  # same response as a bad token: no shop enumeration

    admin_secret = os.environ.get("ADMIN_SECRET", "")
    if x_admin_secret and admin_secret and _same(x_admin_secret, admin_secret):
        return MerchantAuth(tenant, "admin")

    expected = str(tenant.get("dashboard_token") or "")
    if expected:
        for source, supplied in (
            ("query", token),
            ("cookie", request.cookies.get(_merchant_cookie_name(shop_domain))),
        ):
            if supplied and _same(supplied, expected):
                return MerchantAuth(tenant, source)
    raise denied


def _require_csrf_header(request: Request, auth: MerchantAuth) -> None:
    """Cookie-authenticated writes must carry a custom header (cross-site forms cannot)."""
    if auth.source == "cookie" and request.headers.get("x-requested-with") != "dashboard":
        raise HTTPException(status_code=403, detail="Missing request header")


def _json(data: dict[str, Any], status_code: int = 200) -> JSONResponse:
    return JSONResponse(data, status_code=status_code, headers=NO_STORE_HEADERS)


# --------------------------------------------------------------------------
# Merchant dashboard: page
# --------------------------------------------------------------------------
DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta name="robots" content="noindex,nofollow">
<title>Support dashboard · __SHOP__</title>
<script src="https://cdn.tailwindcss.com/3.4.17"></script>
<script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.14.1/dist/cdn.min.js"></script>
<style>[x-cloak]{display:none!important}</style>
</head>
<body class="bg-slate-50 text-slate-800 antialiased">
<script type="application/json" id="init">__INIT__</script>
<div x-data="dashboard()" class="mx-auto max-w-6xl p-4 sm:p-6">
  <header class="flex flex-wrap items-center justify-between gap-3">
    <div>
      <h1 class="text-xl font-semibold sm:text-2xl">Support dashboard</h1>
      <p class="text-sm text-slate-500">__BRAND__ · __SHOP__</p>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      __EMBED_LINK__
      <button type="button" @click="settingsOpen = true"
        class="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700">Store settings</button>
    </div>
  </header>

  __BANNER__
  __SOCIAL__

  <section class="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-3">__CARDS__</section>
  <script>
  function savedForYou() {
    const base = JSON.parse(document.getElementById('init').textContent).base;
    return {
      data: null,
      async load() {
        try {
          const res = await fetch(base + '/saved', { headers: { 'X-Requested-With': 'dashboard' } });
          if (res.ok) this.data = await res.json();
        } catch (e) { this.data = null; }
      },
    };
  }
  </script>
  <section id="saved-for-you" x-data="savedForYou()" x-init="load()" x-show="data" x-cloak
           class="mt-4 rounded-xl border border-emerald-200 bg-emerald-50 p-5 shadow-sm">
    <div class="flex flex-wrap items-baseline justify-between gap-2">
      <h2 class="font-semibold text-emerald-900">Saved for you this month</h2>
      <p class="text-sm text-emerald-800" x-show="data">
        About <strong x-text="data && data.time_saved_label"></strong> of support work
        (<span x-text="data && data.minutes_per_action"></span> min per request handled without a ticket)</p>
    </div>
    <div class="mt-3 grid grid-cols-2 gap-3 text-sm sm:grid-cols-6">
      <template x-for="row in (data ? data.rows : [])" :key="row.key">
        <div class="rounded-lg bg-white p-3"><p class="text-xs text-slate-500" x-text="row.label"></p>
          <p class="mt-1 text-2xl font-semibold" x-text="row.value"></p></div>
      </template>
    </div>
  </section>

  <nav class="mt-8 flex flex-wrap gap-2 text-sm">__TABS__</nav>
  <section class="mt-3 overflow-x-auto rounded-xl border bg-white shadow-sm">
    <table class="min-w-full text-left text-sm">
      <thead class="bg-slate-100 text-xs uppercase tracking-wide text-slate-500">
        <tr>
          <th class="px-4 py-3">#</th><th class="px-4 py-3">Created</th><th class="px-4 py-3">Customer</th>
          <th class="px-4 py-3">Issue</th><th class="px-4 py-3">Status</th><th class="px-4 py-3">Actions</th>
        </tr>
      </thead>
      <tbody class="divide-y">__ROWS__</tbody>
    </table>
  </section>

  <!-- Chat transcript drawer -->
  <div x-show="chatOpen" x-cloak class="fixed inset-0 z-40 flex justify-end bg-black/40"
       @keydown.escape.window="chatOpen = false; settingsOpen = false" @click.self="chatOpen = false">
    <aside class="flex h-full w-full max-w-lg flex-col bg-white shadow-xl">
      <div class="flex items-center justify-between border-b p-4">
        <h2 class="font-semibold">Chat transcript</h2>
        <button type="button" @click="chatOpen = false" class="text-2xl leading-none text-slate-500" aria-label="Close">&times;</button>
      </div>
      <div x-show="chatMeta" class="border-b bg-slate-50 p-3 text-xs text-slate-600">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>Customer: <span x-text="(chatMeta && chatMeta.customer_email) || 'not provided'"></span></div>
          <div class="flex items-center gap-2">
            <span class="rounded-full px-2.5 py-0.5 text-xs font-semibold"
                  :class="chatMeta && chatMeta.human_takeover ? 'bg-amber-100 text-amber-800' : 'bg-green-100 text-green-800'"
                  x-text="chatMeta && chatMeta.human_takeover ? 'Human takeover active' : 'AI active'"></span>
            <button type="button" x-show="chatMeta && chatMeta.human_takeover" @click="release()" :disabled="replyBusy"
                    class="rounded-lg border px-2.5 py-1 text-xs font-semibold hover:bg-white disabled:opacity-50">Hand back to AI</button>
          </div>
        </div>
        <div class="mt-1 whitespace-pre-wrap" x-text="chatMeta && chatMeta.issue"></div>
      </div>
      <div class="flex-1 space-y-3 overflow-y-auto p-4" x-ref="chatLog">
        <p x-show="chatLoading" class="text-sm text-slate-500">Loading…</p>
        <p x-show="chatError" class="text-sm text-red-600" x-text="chatError"></p>
        <p x-show="!chatLoading && !chatError && messages.length === 0" class="text-sm text-slate-500">
          No transcript is available for this ticket (the conversation may have been deleted).</p>
        <template x-for="(m, i) in messages" :key="i">
          <div :class="m.role === 'customer' ? 'flex justify-end' : (m.role === 'system' ? 'flex justify-center' : 'flex justify-start')">
            <div class="max-w-[85%]">
              <p x-show="m.role === 'merchant'" class="mb-0.5 text-[11px] font-semibold text-emerald-700">Support Team</p>
              <div :class="m.role === 'customer' ? 'bg-indigo-600 text-white' : (m.role === 'merchant' ? 'bg-emerald-100 text-emerald-900' : (m.role === 'system' ? 'bg-slate-50 text-xs text-slate-500' : 'bg-slate-100 text-slate-800'))"
                   class="whitespace-pre-wrap rounded-2xl px-3 py-2 text-sm" dir="auto" x-text="m.text"></div>
              <button type="button" x-show="m.role === 'merchant'" @click="saveFaq(i)"
                      class="mt-1 text-[11px] font-semibold text-indigo-600 hover:underline">Save as FAQ</button>
            </div>
          </div>
        </template>
      </div>
      <div class="border-t p-3">
        <p x-show="replyErr" class="mb-1 text-xs text-red-600" x-text="replyErr"></p>
        <p x-show="replyNote" class="mb-1 text-xs text-slate-500" x-text="replyNote"></p>
        <textarea x-model="replyText" rows="3" maxlength="2000" dir="auto" @keydown.ctrl.enter="sendReply()"
                  placeholder="Write a reply to the shopper…" class="w-full rounded-lg border px-3 py-2 text-sm"></textarea>
        <div class="mt-2 flex items-center justify-between">
          <span class="text-xs text-slate-400" x-text="replyText.length + ' / 2000'"></span>
          <button type="button" @click="sendReply()" :disabled="replyBusy || !replyText.trim()"
                  class="rounded-lg bg-indigo-600 px-4 py-1.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                  x-text="replyBusy ? 'Sending…' : 'Send reply'"></button>
        </div>
        <p class="mt-1 text-[11px] text-slate-400">Sending a reply pauses the AI for this chat until you hand it back (or after 24 hours without a reply).</p>
      </div>
    </aside>
  </div>

  <!-- Settings drawer -->
  <div x-show="settingsOpen" x-cloak class="fixed inset-0 z-40 flex justify-end bg-black/40" @click.self="settingsOpen = false">
    <aside class="flex h-full w-full max-w-lg flex-col bg-white shadow-xl">
      <div class="flex items-center justify-between border-b p-4">
        <h2 class="font-semibold">Store settings</h2>
        <button type="button" @click="settingsOpen = false" class="text-2xl leading-none text-slate-500" aria-label="Close">&times;</button>
      </div>
      <div class="flex-1 space-y-4 overflow-y-auto p-4 text-sm">
        <label class="block"><span class="font-medium">Brand name</span>
          <input x-model="form.brand_name" maxlength="120" class="mt-1 w-full rounded-lg border px-3 py-2"></label>
        <label class="block"><span class="font-medium">Assistant tone</span>
          <input x-model="form.brand_tone" maxlength="300" class="mt-1 w-full rounded-lg border px-3 py-2"></label>
        <label class="block"><span class="font-medium">Alert email</span>
          <input x-model="form.escalation_email" type="email" class="mt-1 w-full rounded-lg border px-3 py-2"
                 placeholder="where new tickets are emailed"></label>
        <label class="block"><span class="font-medium">Slack / Discord / Zapier / n8n webhook URL</span>
          <input x-model="form.webhook_url" type="url" class="mt-1 w-full rounded-lg border px-3 py-2"
                 placeholder="https://hooks.slack.com/services/..."></label>
        <label class="block"><span class="font-medium">WhatsApp number (optional, included in webhook alerts)</span>
          <input x-model="form.whatsapp_number" class="mt-1 w-full rounded-lg border px-3 py-2" placeholder="+923001234567"></label>
        <label class="flex items-center gap-2"><input type="checkbox" x-model="form.allow_auto_cancel">
          <span>Let the assistant cancel unfulfilled orders (after the shopper confirms)</span></label>
        <div class="rounded-lg border p-3">
          <p class="font-medium">Order changes in chat</p>
          <p class="mt-1 text-xs text-slate-500">Only unshipped orders, and the shopper always confirms first.</p>
          <label class="mt-2 flex items-center gap-2"><input type="checkbox" x-model="form.allow_address_change">
            <span>Let shoppers change the shipping address</span></label>
          <label class="mt-2 flex items-center gap-2"><input type="checkbox" x-model="form.allow_item_swap">
            <span>Let shoppers swap an item's size, colour or other option</span></label>
          <label class="mt-2 flex items-center gap-2"><input type="checkbox" x-model="form.allow_price_change_swaps">
            <span>Also allow swaps that change the price (Shopify emails an invoice for any extra; refunds become a ticket)</span></label>
          <label class="mt-2 block"><span class="text-xs text-slate-600">Allow cancellations, address changes and swaps only within this many hours of ordering (0 = until the order ships)</span>
            <input x-model.number="form.edit_window_hours" type="number" min="0" max="8760" class="mt-1 w-full rounded-lg border px-3 py-2"></label>
        </div>
        <div class="rounded-lg border p-3">
          <p class="font-medium">Cancellation rules</p>
          <label class="mt-2 block"><span class="text-xs text-slate-600">Allow cancellation within this many hours of ordering (0 = no limit)</span>
            <input x-model.number="form.cancellation_window_hours" type="number" min="0" max="8760" class="mt-1 w-full rounded-lg border px-3 py-2"></label>
          <label class="mt-2 block"><span class="text-xs text-slate-600">Never cancel orders tagged (comma separated)</span>
            <input x-model="form.non_cancellable_tags" class="mt-1 w-full rounded-lg border px-3 py-2" placeholder="final-sale,custom-made"></label>
        </div>
        <div class="rounded-lg border p-3">
          <label class="flex items-center gap-2"><input type="checkbox" x-model="form.retention_offer_enabled">
            <span class="font-medium">Save-the-sale offer before cancelling</span></label>
          <label class="mt-2 block"><span class="text-xs text-slate-600">Message shown to the shopper</span>
            <textarea x-model="form.retention_offer_message" rows="2" maxlength="300" class="mt-1 w-full rounded-lg border px-3 py-2"
              placeholder="Before you go: take 10% off if you keep your order."></textarea></label>
          <label class="mt-2 block"><span class="text-xs text-slate-600">Discount code (optional)</span>
            <input x-model="form.retention_offer_code" maxlength="40" class="mt-1 w-full rounded-lg border px-3 py-2" placeholder="KEEP10"></label>
        </div>
        __SOCIAL_SETTINGS__
        <label class="block"><span class="font-medium">FAQ &amp; policies (Markdown)</span>
          <textarea x-model="form.faq_markdown" rows="10" class="mt-1 w-full rounded-lg border px-3 py-2 font-mono text-xs"></textarea></label>
        <p x-show="saveMsg" :class="saveFailed ? 'text-red-600' : 'text-green-700'" class="font-medium" x-text="saveMsg"></p>
        <div class="rounded-lg border border-amber-200 bg-amber-50 p-3">
          <p class="font-medium">Dashboard link</p>
          <p class="mt-1 text-xs text-slate-600">If your link was shared by mistake, create a new one. The old link stops working.</p>
          <button type="button" @click="rotate()" class="mt-2 rounded-lg border px-3 py-1.5 text-xs font-semibold hover:bg-white">Create new link</button>
          <input x-show="newLink" x-model="newLink" readonly @click="$el.select()" class="mt-2 w-full rounded border px-2 py-1 text-xs">
        </div>
      </div>
      <div class="border-t p-4">
        <button type="button" @click="save()" :disabled="saving"
          class="w-full rounded-lg bg-indigo-600 px-4 py-2 font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
          x-text="saving ? 'Saving…' : 'Save settings'"></button>
      </div>
    </aside>
  </div>
</div>

<script>
function dashboard() {
  const init = JSON.parse(document.getElementById('init').textContent);
  const base = init.base;
  const headers = { 'Content-Type': 'application/json', 'X-Requested-With': 'dashboard' };
  return {
    settingsOpen: false, chatOpen: false, chatLoading: false, chatError: '', chatMeta: null, messages: [],
    chatTicket: null, replyText: '', replyBusy: false, replyErr: '', replyNote: '',
    form: init.settings, saving: false, saveMsg: '', saveFailed: false, newLink: '',
    copy(text, el) {
      if (!navigator.clipboard) return;
      navigator.clipboard.writeText(text).then(() => {
        el.textContent = 'Copied';
        setTimeout(() => { el.textContent = 'Copy'; }, 1500);
      });
    },
    async resolve(id, el) {
      el.disabled = true;
      try {
        const res = await fetch(base + '/tickets/' + encodeURIComponent(id) + '/resolve', { method: 'POST', headers });
        if (!res.ok) throw new Error();
        location.reload();
      } catch (e) {
        el.disabled = false;
        alert('Could not mark this ticket as resolved. Please try again.');
      }
    },
    async openChat(id) {
      this.chatOpen = true; this.chatLoading = true; this.chatError = ''; this.messages = []; this.chatMeta = null;
      this.chatTicket = id; this.replyText = ''; this.replyErr = ''; this.replyNote = '';
      try {
        const res = await fetch(base + '/tickets/' + encodeURIComponent(id) + '/transcript', { headers });
        if (!res.ok) throw new Error();
        const data = await res.json();
        this.chatMeta = data; this.messages = data.messages || [];
      } catch (e) {
        this.chatError = 'Could not load this conversation.';
      }
      this.chatLoading = false;
    },
    scrollChat() {
      this.$nextTick(() => { const el = this.$refs.chatLog; if (el) el.scrollTop = el.scrollHeight; });
    },
    async sendReply() {
      const text = this.replyText.trim();
      if (!text || this.replyBusy || !this.chatTicket) return;
      this.replyBusy = true; this.replyErr = ''; this.replyNote = '';
      try {
        const res = await fetch(base + '/tickets/' + encodeURIComponent(this.chatTicket) + '/reply',
          { method: 'POST', headers, body: JSON.stringify({ reply_text: text }) });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not send the reply.');
        this.messages.push({ role: 'merchant', text: data.message.body });
        if (this.chatMeta) this.chatMeta.human_takeover = true;
        this.replyText = '';
        this.replyNote = data.delivery ? (data.delivery === 'sent_human_agent'
            ? 'Sent to the customer (as a human-agent reply, outside the 24-hour window).'
            : 'Sent to the customer on ' + (data.channel === 'instagram' ? 'Instagram.' : 'Messenger.'))
          : (data.email === 'queued' ? 'Sent. The shopper was also emailed.' : 'Sent.');
        this.scrollChat();
      } catch (e) { this.replyErr = e.message || 'Could not send the reply.'; }
      this.replyBusy = false;
    },
    async release() {
      if (!this.chatTicket || this.replyBusy) return;
      this.replyBusy = true; this.replyErr = ''; this.replyNote = '';
      try {
        const res = await fetch(base + '/tickets/' + encodeURIComponent(this.chatTicket) + '/release', { method: 'POST', headers });
        if (!res.ok) throw new Error();
        if (this.chatMeta) this.chatMeta.human_takeover = false;
        this.messages.push({ role: 'system', text: 'You handed this chat back to the AI assistant.' });
        this.scrollChat();
      } catch (e) { this.replyErr = 'Could not hand the chat back. Please try again.'; }
      this.replyBusy = false;
    },
    async saveFaq(index) {
      const reply = this.messages[index];
      if (!reply) return;
      let question = '';
      for (let i = index - 1; i >= 0; i--) {
        if (this.messages[i].role === 'customer') { question = this.messages[i].text; break; }
      }
      if (!question) { alert('There is no shopper message above this reply to use as the question.'); return; }
      if (!confirm('Add this to your FAQ so the AI can reuse it?\n\nQ: ' + question + '\nA: ' + reply.text)) return;
      try {
        const res = await fetch(base + '/faq/append', { method: 'POST', headers,
          body: JSON.stringify({ question: question.slice(0, 500), answer: reply.text.slice(0, 2000) }) });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not save to the FAQ.');
        this.replyNote = data.duplicate ? 'That answer is already in your FAQ.' : 'Saved to your FAQ.';
        this.replyErr = '';
      } catch (e) { this.replyErr = e.message || 'Could not save to the FAQ.'; }
    },
    async save() {
      this.saving = true; this.saveMsg = ''; this.saveFailed = false;
      try {
        const res = await fetch(base + '/settings', { method: 'POST', headers, body: JSON.stringify(this.form) });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Please check the fields and try again.');
        this.form = data.settings; this.saveMsg = 'Saved.';
      } catch (e) {
        this.saveFailed = true; this.saveMsg = e.message || 'Could not save.';
      }
      this.saving = false;
    },
    async disconnectSocial(pageId, el) {
      if (!confirm('Disconnect this account? The AI stops answering its Instagram/Messenger messages.')) return;
      el.disabled = true;
      try {
        const res = await fetch(base + '/social/' + encodeURIComponent(pageId) + '/disconnect', { method: 'POST', headers });
        if (!res.ok) throw new Error();
        location.reload();
      } catch (e) { el.disabled = false; alert('Could not disconnect this account. Please try again.'); }
    },
    async rotate() {
      if (!confirm('Create a new dashboard link? The old link will stop working.')) return;
      const res = await fetch(base + '/rotate-token', { method: 'POST', headers });
      const data = await res.json().catch(() => ({}));
      this.newLink = res.ok ? (data.dashboard_url || 'Link created. Reload this page.') : 'Could not create a new link.';
    },
  };
}
</script>
</body>
</html>
"""


def _settings_view(tenant: dict[str, Any]) -> dict[str, Any]:
    return {
        "brand_name": tenant.get("brand_name") or "",
        "brand_tone": tenant.get("brand_tone") or "",
        "faq_markdown": tenant.get("faq_markdown") or "",
        "escalation_email": tenant.get("escalation_email") or "",
        "webhook_url": tenant.get("webhook_url") or "",
        "whatsapp_number": tenant.get("whatsapp_number") or "",
        "allow_auto_cancel": bool(tenant.get("allow_auto_cancel")),
        "allow_address_change": tenant.get("allow_address_change") is not False,
        "allow_item_swap": tenant.get("allow_item_swap") is not False,
        "allow_price_change_swaps": bool(tenant.get("allow_price_change_swaps")),
        "edit_window_hours": int(tenant.get("edit_window_hours") or 0),
        "cancellation_window_hours": int(tenant.get("cancellation_window_hours") or 0),
        "non_cancellable_tags": tenant.get("non_cancellable_tags") or "",
        "retention_offer_enabled": bool(tenant.get("retention_offer_enabled")),
        "retention_offer_message": tenant.get("retention_offer_message") or "",
        "retention_offer_code": tenant.get("retention_offer_code") or "",
        **(_social_settings_view(tenant) if social_meta.meta_enabled() else {}),
    }


def _social_settings_view(tenant: dict[str, Any]) -> dict[str, Any]:
    return {
        "social_ai_enabled": tenant.get("social_ai_enabled") is not False,
        "comment_dm_enabled": bool(tenant.get("comment_dm_enabled")),
        "comment_dm_keywords": tenant.get("comment_dm_keywords") or social_meta.DEFAULT_COMMENT_KEYWORDS,
        "comment_dm_message": tenant.get("comment_dm_message") or "",
    }


def _channel_badge(channel: Any) -> str:
    label = {"instagram": "Instagram DM", "messenger": "Messenger"}.get(str(channel or ""))
    if not label:
        return ""
    return f"<div class='mt-1'><span class='rounded-full bg-pink-50 px-2 py-0.5 text-[11px] font-semibold text-pink-700'>{label}</span></div>"


def _render_ticket_row(ticket: dict[str, Any]) -> str:
    esc = html.escape
    ticket_id = int(ticket["ticket_id"])
    email = str(ticket.get("customer_email") or "")
    created = ticket["created_at"].strftime("%Y-%m-%d %H:%M UTC") if ticket.get("created_at") else ""
    issue = str(ticket.get("issue") or "")
    short = issue if len(issue) <= 180 else issue[:177] + "..."
    resolved = ticket.get("status") == "resolved"
    badge_class = "bg-green-100 text-green-800" if resolved else "bg-amber-100 text-amber-800"
    badge_text = "resolved" if resolved else "open"
    if email:
        email_cell = (
            f'<a class="text-indigo-600 hover:underline" href="mailto:{esc(quote(email, safe="@+"), quote=True)}">'
            f"{esc(email)}</a>"
            f'<button type="button" data-email="{esc(email, quote=True)}" '
            'class="ml-2 rounded border px-1.5 py-0.5 text-xs text-slate-500 hover:bg-slate-100" '
            '@click="copy($el.dataset.email, $el)">Copy</button>'
        )
    else:
        email_cell = '<span class="text-slate-400">not provided</span>'
    resolve_button = (
        ""
        if resolved
        else f'<button type="button" data-id="{ticket_id}" @click="resolve($el.dataset.id, $el)" '
        'class="rounded-lg bg-green-600 px-3 py-1 text-xs font-semibold text-white hover:bg-green-700">Mark resolved</button>'
    )
    alert_error = str(ticket.get("alert_error") or "")
    if ticket.get("alert_sent_at") and not alert_error:
        alert_note = "<div class='mt-1 text-xs text-green-700'>alert sent</div>"
    elif ticket.get("alert_sent_at"):
        alert_note = f"<div class='mt-1 text-xs text-amber-700' title='{esc(alert_error, quote=True)}'>alert partly sent</div>"
    elif alert_error:
        alert_note = f"<div class='mt-1 text-xs text-red-600' title='{esc(alert_error, quote=True)}'>alert failed</div>"
    else:
        alert_note = ""
    return (
        "<tr class='align-top'>"
        f"<td class='px-4 py-3 font-mono text-xs'>#{ticket_id}</td>"
        f"<td class='whitespace-nowrap px-4 py-3 text-slate-500'>{esc(created)}</td>"
        f"<td class='px-4 py-3'>{email_cell}{_channel_badge(ticket.get('channel'))}</td>"
        f"<td class='max-w-xs px-4 py-3' title='{esc(issue[:1000], quote=True)}'>{esc(short)}</td>"
        f"<td class='px-4 py-3'><span class='rounded-full px-2.5 py-0.5 text-xs font-semibold {badge_class}'>{badge_text}</span>{alert_note}</td>"
        "<td class='whitespace-nowrap px-4 py-3 space-x-2'>"
        f'<button type="button" data-id="{ticket_id}" @click="openChat($el.dataset.id)" '
        'class="rounded-lg border px-3 py-1 text-xs font-semibold hover:bg-slate-100">View chat</button>'
        f"{resolve_button}</td></tr>"
    )


def _embed_button(shop: str) -> str:
    link = _theme_editor_link(shop)
    if not link:
        return ""
    return (
        f"<a href='{html.escape(link, quote=True)}' target='_blank' rel='noopener' "
        "class='rounded-lg border px-3 py-2 text-sm font-semibold hover:bg-white'>Turn on chat widget</a>"
    )


SOCIAL_SETTINGS_HTML = """
        <div class="rounded-lg border p-3">
          <p class="font-medium">Instagram &amp; Messenger</p>
          <label class="mt-2 flex items-center gap-2"><input type="checkbox" x-model="form.social_ai_enabled">
            <span>Let the AI answer Instagram DMs and Messenger chats</span></label>
          <label class="mt-2 flex items-center gap-2"><input type="checkbox" x-model="form.comment_dm_enabled">
            <span>Comment-to-DM: when someone comments asking about price, size or a link, send them one private DM</span></label>
          <label class="mt-2 block"><span class="text-xs text-slate-600">Comment keywords (comma separated)</span>
            <input x-model="form.comment_dm_keywords" maxlength="500" class="mt-1 w-full rounded-lg border px-3 py-2"></label>
          <label class="mt-2 block"><span class="text-xs text-slate-600">Private DM text (optional; a friendly default that says it is an AI assistant is used when empty)</span>
            <textarea x-model="form.comment_dm_message" rows="2" maxlength="640" class="mt-1 w-full rounded-lg border px-3 py-2"></textarea></label>
        </div>"""


def _render_social_section(shop: str, accounts: list[dict[str, Any]]) -> str:
    esc = html.escape
    rows = ""
    for account in accounts:
        status = str(account.get("status") or "")
        page_id = str(account.get("page_id") or "")
        badge = {"active": "bg-green-100 text-green-800", "error": "bg-red-100 text-red-700"}.get(
            status, "bg-slate-100 text-slate-600"
        )
        ig = f" · Instagram @{esc(str(account['ig_username']))}" if account.get("ig_username") else ""
        note = (
            f"<div class='text-xs text-amber-700'>{esc(str(account['last_error']))}</div>"
            if account.get("last_error") else ""
        )
        action = (
            f'<button type="button" data-id="{esc(page_id, quote=True)}" @click="disconnectSocial($el.dataset.id, $el)" '
            "class='rounded-lg border px-2.5 py-1 text-xs font-semibold hover:bg-slate-100'>Disconnect</button>"
            if status != "disconnected" else ""
        )
        rows += (
            "<li class='flex flex-wrap items-center justify-between gap-2 py-2'>"
            f"<div><span class='font-medium'>Facebook: {esc(str(account.get('page_name') or page_id))}</span>{ig}{note}</div>"
            f"<div class='flex items-center gap-2'><span class='rounded-full px-2.5 py-0.5 text-xs font-semibold {badge}'>"
            f"{esc(status)}</span>{action}</div></li>"
        )
    listing = f"<ul class='mt-2 divide-y text-sm'>{rows}</ul>" if rows else (
        "<p class='mt-1 text-sm text-slate-500'>Connect your Facebook Page and the Instagram account linked to it. "
        "The same AI then answers Instagram DMs and Messenger chats, and you can reply from this dashboard.</p>"
    )
    return (
        "<section class='mt-4 rounded-xl border bg-white p-4 shadow-sm'>"
        "<div class='flex flex-wrap items-center justify-between gap-2'><h2 class='font-semibold'>Instagram &amp; Facebook</h2>"
        f"<a href='/merchant/{esc(shop, quote=True)}/social/connect' "
        "class='rounded-lg bg-slate-900 px-3 py-1.5 text-sm font-semibold text-white hover:bg-slate-700'>"
        f"{'Connect more accounts' if rows else 'Connect Instagram &amp; Facebook'}</a></div>{listing}</section>"
    )


def _render_dashboard(
    tenant: dict[str, Any],
    counts: dict[str, int],
    tickets: list[dict[str, Any]],
    status: str,
    social_accounts: list[dict[str, Any]] | None = None,
) -> str:
    shop = tenant["shop_domain"]
    card = (
        "<div class='rounded-xl border bg-white p-5 shadow-sm'><p class='text-sm text-slate-500'>{label}</p>"
        "<p class='mt-1 text-3xl font-semibold'>{value}</p></div>"
    )
    cards = "".join(
        card.format(label=label, value=int(counts[key]))
        for label, key in (
            ("Open tickets", "open_tickets"),
            ("Resolved tickets", "resolved_tickets"),
            ("Total conversations", "conversations"),
        )
    )
    tabs = ""
    for key, label in (("open", "Open"), ("resolved", "Resolved"), ("all", "All")):
        style = "bg-slate-900 text-white" if key == status else "border bg-white text-slate-600 hover:bg-slate-100"
        tabs += f'<a href="/merchant/{shop}?status={key}" class="rounded-full px-4 py-1.5 {style}">{label}</a>'
    rows = "".join(_render_ticket_row(t) for t in tickets) or (
        "<tr><td colspan='6' class='px-4 py-10 text-center text-slate-500'>No tickets here yet.</td></tr>"
    )
    banner = ""
    if not tenant.get("escalation_email") and not tenant.get("webhook_url"):
        banner = (
            "<div class='mt-4 rounded-lg border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900'>"
            "No alert channel is set, so new tickets only appear on this page. "
            "Open <strong>Store settings</strong> and add an alert email or webhook.</div>"
        )
    init = json.dumps({"base": f"/merchant/{shop}", "settings": _settings_view(tenant)}).replace("<", "\\u003c")
    return (
        DASHBOARD_HTML.replace("__INIT__", init)
        .replace("__EMBED_LINK__", _embed_button(shop))
        .replace("__SHOP__", html.escape(shop))
        .replace("__BRAND__", html.escape(str(tenant.get("brand_name") or shop)))
        .replace("__BANNER__", banner)
        .replace("__SOCIAL__", _render_social_section(shop, social_accounts) if social_accounts is not None else "")
        .replace("__SOCIAL_SETTINGS__", SOCIAL_SETTINGS_HTML if social_accounts is not None else "")
        .replace("__CARDS__", cards)
        .replace("__TABS__", tabs)
        .replace("__ROWS__", rows)
    )


@app.get("/merchant/{shop_domain}", response_class=HTMLResponse)
async def merchant_dashboard(
    request: Request,
    shop_domain: str,
    status: str = "open",
    auth: MerchantAuth = Depends(merchant_auth),
) -> Response:
    if status not in ("open", "resolved", "all"):
        status = "open"
    if auth.source == "query":
        # Move the token out of the URL (logs, history, referrers) into an HttpOnly cookie.
        redirect = RedirectResponse(f"/merchant/{shop_domain}?status={status}", status_code=303, headers=NO_STORE_HEADERS)
        _set_merchant_cookie(redirect, shop_domain, str(auth.tenant["dashboard_token"]))
        return redirect
    pool = request.app.state.db_pool
    counts = await database.ticket_counts(pool, shop_domain)
    tickets = await database.list_tickets(pool, shop_domain, status)
    social_accounts = (
        await database.list_social_accounts(pool, shop_domain) if social_meta.meta_enabled() else None
    )
    return HTMLResponse(
        _render_dashboard(auth.tenant, counts, tickets, status, social_accounts), headers=NO_STORE_HEADERS
    )


@app.post("/merchant/{shop_domain}/tickets/{ticket_id}/resolve")
async def merchant_resolve_ticket(
    request: Request,
    shop_domain: str,
    ticket_id: int,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    _require_csrf_header(request, auth)
    if not await database.resolve_ticket(request.app.state.db_pool, shop_domain, ticket_id):
        raise HTTPException(status_code=404, detail="Ticket not found")
    return _json({"ok": True})


async def _load_transcript(graph: Any, shop: str, conversation_id: str) -> list[dict[str, str]]:
    """Read the conversation from the LangGraph checkpoint (empty list if it is gone)."""
    try:
        snapshot = await graph.aget_state(
            {"configurable": {"thread_id": f"{shop}:{conversation_id}"}}
        )
    except Exception:  # noqa: BLE001
        logger.exception("Could not load transcript for %s:%s", shop, conversation_id)
        return []
    messages = (getattr(snapshot, "values", None) or {}).get("messages", [])
    transcript: list[dict[str, str]] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            role = "customer"
        elif isinstance(message, AIMessage) and not message.tool_calls:
            role = "assistant"
        else:
            continue
        text = _text_of(message.content)
        if role == "assistant" and text.startswith(SUPPORT_PREFIX):
            role, text = "merchant", text[len(SUPPORT_PREFIX):]
        if text:
            transcript.append({"role": role, "text": text[:4000]})
        if len(transcript) >= 200:
            break
    return transcript


@app.get("/merchant/{shop_domain}/tickets/{ticket_id}/transcript")
async def merchant_transcript(
    request: Request,
    shop_domain: str,
    ticket_id: int,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    ticket = await database.get_ticket(request.app.state.db_pool, shop_domain, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    if auth.source == "admin" or request.cookies.get("sa_imp") == "1":
        await database.audit_log(
            request.app.state.db_pool, "super-admin", "view_transcript", shop_domain,
            {"ticket_id": ticket_id}, _client_ip(request),
        )
    pool = request.app.state.db_pool
    conversation_id = ticket["conversation_id"]
    messages = await _load_transcript(request.app.state.graph, shop_domain, conversation_id)
    human_takeover = False
    try:
        # Handoff messages that could not be written into the checkpoint (a turn was pending) are
        # merged in here so the merchant always sees the complete conversation.
        known = {(m["role"], m["text"]) for m in messages}
        for row in await database.get_chat_messages_since(pool, shop_domain, conversation_id, 0, limit=200):
            role = {"merchant": "merchant", "shopper": "customer"}.get(row["sender"])
            if role and (role, row["body"]) not in known:
                messages.append({"role": role, "text": row["body"]})
        human_takeover = await database.is_human_takeover(pool, shop_domain, conversation_id)
    except Exception:  # noqa: BLE001 - the transcript itself must still load
        logger.exception("Could not load handoff messages for %s:%s", shop_domain, conversation_id)
    return _json(
        {
            "ticket_id": ticket_id,
            "customer_email": ticket.get("customer_email"),
            "issue": ticket.get("issue"),
            "messages": messages,
            "human_takeover": human_takeover,
            **({"channel": ticket["channel"]} if ticket.get("channel") in database.SOCIAL_CHANNELS else {}),
        }
    )


class ReplyBody(BaseModel):
    reply_text: str = Field(min_length=1, max_length=2000)


class FaqAppendBody(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    answer: str = Field(min_length=1, max_length=2000)


async def _audit_if_founder(
    request: Request, auth: "MerchantAuth", action: str, shop: str, details: dict[str, Any]
) -> None:
    """Founder actions inside a merchant dashboard are always audit-logged."""
    if auth.source == "admin" or request.cookies.get("sa_imp") == "1":
        await database.audit_log(
            request.app.state.db_pool, "super-admin", action, shop, details, _client_ip(request)
        )


async def _send_reply_email(message: EmailMessage) -> None:
    try:
        await asyncio.to_thread(_smtp_send, message)
    except Exception:  # noqa: BLE001
        logger.exception("Could not email the merchant reply")


def _queue_reply_email(tenant: dict[str, Any], ticket: dict[str, Any], text: str) -> str:
    """Email the reply to the shopper (for those who closed the tab). Returns 'queued' or 'skipped'."""
    to_email = str(ticket.get("customer_email") or "").strip()
    if not to_email or not EMAIL_RE.match(to_email) or not os.environ.get("SMTP_HOST"):
        return "skipped"
    brand = re.sub(r"[\x00-\x1f]", " ", str(tenant.get("brand_name") or tenant.get("shop_domain") or "the store"))
    brand = brand.strip()[:80] or "the store"
    message = EmailMessage()
    message["Subject"] = f"Reply from {brand} support"
    message["From"] = os.environ.get("SMTP_FROM", "support-agent@localhost")
    message["To"] = to_email
    reply_to = str(tenant.get("escalation_email") or "").strip()
    if reply_to and EMAIL_RE.match(reply_to):
        message["Reply-To"] = reply_to  # replying to the email reaches the store team
    footer = f"You are receiving this because you asked {brand} for help."
    message.set_content(f"{text}\n\n--\n{footer}\n")
    message.add_alternative(
        f"<div style='white-space:pre-wrap;font-family:system-ui,sans-serif'>{html.escape(text)}</div>"
        f"<p style='color:#6b7280;font-size:12px'>{html.escape(footer)}</p>",
        subtype="html",
    )
    task = asyncio.create_task(_send_reply_email(message))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return "queued"


@app.post("/merchant/{shop_domain}/tickets/{ticket_id}/reply")
async def merchant_reply(
    request: Request,
    shop_domain: str,
    ticket_id: int,
    body: ReplyBody,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    """Merchant answers an escalated shopper: stored, shown live in the widget, AI paused."""
    _require_csrf_header(request, auth)
    if reply_limiter.retry_after(f"reply:{shop_domain}") is not None:
        raise HTTPException(status_code=429, detail="Too many replies. Please wait a moment.")
    text = _clean_chat_text(body.reply_text, 2000)
    if not text:
        raise HTTPException(status_code=422, detail="Reply cannot be empty")
    pool = request.app.state.db_pool
    ticket = await database.get_ticket(pool, shop_domain, ticket_id)  # scoped to this shop
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    conversation_id = ticket["conversation_id"]
    social = (
        await database.get_social_conversation(pool, shop_domain, conversation_id)
        if social_meta.meta_enabled() else None
    )
    delivery: str | None = None
    if social is not None:
        delivery = await _deliver_social_reply(pool, shop_domain, social, text)
    try:
        message = await database.add_chat_message(pool, shop_domain, conversation_id, "merchant", text)
    except LookupError:
        raise HTTPException(status_code=404, detail="This conversation no longer exists") from None
    await database.set_human_takeover(pool, shop_domain, conversation_id, True)
    synced = await _sync_checkpoint(
        request.app.state.graph, shop_domain, conversation_id, AIMessage(content=f"{SUPPORT_PREFIX}{text}")
    )
    email_status = "skipped" if social is not None else _queue_reply_email(auth.tenant, ticket, text)
    await _audit_if_founder(request, auth, "send_reply", shop_domain, {"ticket_id": ticket_id})
    result = {
        "ok": True,
        "message": _chat_message_view(message),
        "human_takeover": True,
        "memory_synced": synced,
        "email": email_status,
    }
    if delivery is not None:
        result["channel"] = social["channel"]
        result["delivery"] = delivery
    return _json(result)


async def _deliver_social_reply(pool: Any, shop: str, social: dict[str, Any], text: str) -> str:
    """Send a merchant reply into an Instagram/Messenger thread, respecting Meta's windows.

    < 24 h since the shopper's last message: normal response. 24 h to 7 days: HUMAN_AGENT tag
    (a person is replying). Older: refused, because Meta would reject it.
    """
    window = social_meta.reply_window(social.get("last_inbound_at"))
    if window == "closed":
        raise HTTPException(
            status_code=409,
            detail="Meta only allows replies within 7 days of the customer's last message. "
                   "Ask them to message you again on Instagram or Messenger.",
        )
    account = await database.get_social_account_for_shop(pool, shop, str(social.get("social_page_id") or ""))
    if account is None or account.get("status") != "active" or not account.get("page_token"):
        raise HTTPException(status_code=409, detail="This Instagram/Facebook account is no longer connected. Reconnect it in your dashboard.")
    kwargs: dict[str, Any] = (
        {"messaging_type": "RESPONSE"} if window == "standard"
        else {"messaging_type": "MESSAGE_TAG", "tag": "HUMAN_AGENT"}
    )
    try:
        for part in social_meta.split_text(text, social["channel"]):
            mid = await social_meta.send_message(
                account["page_id"], account["page_token"], {"id": social["external_user"]}, {"text": part}, **kwargs
            )
            if mid:
                await database.claim_meta_event(pool, f"out:{mid}")
    except social_meta.MetaAPIError as exc:
        logger.warning("Merchant reply to %s failed for %s: %s", social["channel"], shop, exc)
        if exc.token_invalid:
            await database.mark_social_account_error(pool, account["page_id"], "Access was revoked or expired. Reconnect this account.")
        raise HTTPException(status_code=502, detail="Meta did not accept this reply, so it was not sent. Please try again.") from None
    return "sent" if window == "standard" else "sent_human_agent"


@app.post("/merchant/{shop_domain}/tickets/{ticket_id}/release")
async def merchant_release(
    request: Request,
    shop_domain: str,
    ticket_id: int,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    """Hand the conversation back to the AI."""
    _require_csrf_header(request, auth)
    pool = request.app.state.db_pool
    ticket = await database.get_ticket(pool, shop_domain, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    await database.set_human_takeover(pool, shop_domain, ticket["conversation_id"], False)
    if social_meta.meta_enabled() and ticket.get("channel") in database.SOCIAL_CHANNELS:
        # Moving from a person back to automation: the next AI reply discloses again (Meta policy).
        await database.set_ai_disclosed(pool, shop_domain, ticket["conversation_id"], False)
    try:
        await database.add_chat_message(
            pool, shop_domain, ticket["conversation_id"], "system",
            "The support team has handed this chat back to the AI assistant.",
        )
    except LookupError:
        pass
    await _audit_if_founder(request, auth, "release_takeover", shop_domain, {"ticket_id": ticket_id})
    return _json({"ok": True, "human_takeover": False})


SAVED_MINUTES_PER_ACTION = 4  # estimated agent minutes per request handled without a ticket
_SAVED_ROWS = (
    ("order_lookup", "Order & tracking answers"),
    ("order_cancelled", "Cancellations"),
    ("address_changed", "Address changes"),
    ("item_swapped", "Item swaps"),
)


def _minutes_per_action() -> int:
    try:
        return max(0, int(os.environ.get("SAVED_MINUTES_PER_ACTION", SAVED_MINUTES_PER_ACTION)))
    except ValueError:
        return SAVED_MINUTES_PER_ACTION


def saved_for_you_view(counts: dict[str, int]) -> dict[str, Any]:
    """Dashboard "Saved for you" numbers: requests solved without a human, and the time that saved."""
    solved = sum(int(counts.get(key, 0)) for key, _ in _SAVED_ROWS)
    tickets = int(counts.get("ticket_created", 0))
    minutes = solved * _minutes_per_action()
    hours, rest = divmod(minutes, 60)
    label = f"{hours} h {rest} min" if hours else f"{rest} min"
    rows = [{"key": key, "label": label_text, "value": int(counts.get(key, 0))} for key, label_text in _SAVED_ROWS]
    rows.append({"key": "solved", "label": "Solved without a ticket", "value": solved})
    rows.append({"key": "ticket_created", "label": "Tickets created", "value": tickets})
    return {
        "period": database.current_period(),
        "counts": {k: int(v) for k, v in counts.items()},
        "solved_without_ticket": solved,
        "tickets_created": tickets,
        "minutes_per_action": _minutes_per_action(),
        "minutes_saved": minutes,
        "time_saved_label": label,
        "rows": rows,
    }


@app.get("/merchant/{shop_domain}/saved")
async def merchant_saved_for_you(
    request: Request,
    shop_domain: str,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    """This month's self-service counts for the dashboard's "Saved for you" card."""
    try:
        counts = await database.self_service_counts(request.app.state.db_pool, shop_domain)
    except Exception:  # noqa: BLE001 - the card is informational; never break the dashboard
        logger.exception("Could not load self-service counts for %s", shop_domain)
        counts = {}
    return _json(saved_for_you_view(counts))


@app.post("/merchant/{shop_domain}/faq/append")
async def merchant_faq_append(
    request: Request,
    shop_domain: str,
    body: FaqAppendBody,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    """'Save as FAQ': append one Q/A line so the AI can reuse a human answer."""
    _require_csrf_header(request, auth)
    question = " ".join(_clean_chat_text(body.question, 500).split())
    answer = " ".join(_clean_chat_text(body.answer, 2000).split())
    if not question or not answer:
        raise HTTPException(status_code=422, detail="Question and answer are both required")
    line = f"Q: {question} / A: {answer}"
    if line in str(auth.tenant.get("faq_markdown") or ""):
        return _json({"ok": True, "duplicate": True})
    if not await database.append_faq_entry(request.app.state.db_pool, shop_domain, f"\n{line}\n"):
        raise HTTPException(status_code=422, detail="The FAQ is full (50,000 characters). Trim it in Store settings.")
    return _json({"ok": True, "duplicate": False})


class MerchantSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    brand_name: str | None = Field(default=None, max_length=120)
    brand_tone: str | None = Field(default=None, max_length=300)
    faq_markdown: str | None = Field(default=None, max_length=50_000)
    escalation_email: str | None = Field(default=None, max_length=254)
    webhook_url: str | None = Field(default=None, max_length=500)
    whatsapp_number: str | None = Field(default=None, max_length=30)
    allow_auto_cancel: bool | None = None
    allow_address_change: bool | None = None
    allow_item_swap: bool | None = None
    allow_price_change_swaps: bool | None = None
    edit_window_hours: int | None = Field(default=None, ge=0, le=8760)
    cancellation_window_hours: int | None = Field(default=None, ge=0, le=8760)
    non_cancellable_tags: str | None = Field(default=None, max_length=500)
    retention_offer_enabled: bool | None = None
    retention_offer_message: str | None = Field(default=None, max_length=300)
    retention_offer_code: str | None = Field(default=None, max_length=40)
    social_ai_enabled: bool | None = None
    comment_dm_enabled: bool | None = None
    comment_dm_keywords: str | None = Field(default=None, max_length=500)
    comment_dm_message: str | None = Field(default=None, max_length=640)


@app.post("/merchant/{shop_domain}/settings")
async def merchant_update_settings(
    request: Request,
    shop_domain: str,
    payload: MerchantSettings,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    _require_csrf_header(request, auth)
    fields = payload.model_dump(exclude_unset=True)
    if not fields:
        raise HTTPException(status_code=400, detail="No fields to update")
    cleaned = await _clean_tenant_fields(fields)
    updated = await database.update_tenant_settings(request.app.state.db_pool, shop_domain, **cleaned)
    if updated is None:
        raise HTTPException(status_code=404, detail="Store not found")
    return _json({"ok": True, "settings": _settings_view(updated)})


@app.post("/merchant/{shop_domain}/rotate-token")
async def merchant_rotate_token(
    request: Request,
    shop_domain: str,
    auth: MerchantAuth = Depends(merchant_auth),
) -> JSONResponse:
    _require_csrf_header(request, auth)
    new_token = await database.rotate_dashboard_token(request.app.state.db_pool, shop_domain)
    if new_token is None:
        raise HTTPException(status_code=404, detail="Store not found")
    url = dashboard_link({**auth.tenant, "dashboard_token": new_token})
    response = _json({"ok": True, "dashboard_url": url})
    _set_merchant_cookie(response, shop_domain, new_token)  # keep this browser signed in
    return response



# --------------------------------------------------------------------------
# Social AI: Meta webhooks (Instagram DMs, Messenger, comment-to-DM) and account connection.
# Every route here answers 404 unless META_APP_ID, META_APP_SECRET and META_VERIFY_TOKEN are set.
# --------------------------------------------------------------------------
social_limiter = SlidingWindowRateLimiter(limit=20, window=60.0)
META_STATE_COOKIE = "meta_oauth_nonce"


def _require_meta() -> None:
    if not social_meta.meta_enabled():
        raise HTTPException(status_code=404, detail="Not Found")


async def _remove_checkpoint_message(graph: Any, shop: str, conversation_id: str, message_id: str) -> None:
    """Drop one message (a customer's unsent DM) from the LangGraph history, if it is there."""
    thread_id = f"{shop}:{conversation_id}"
    config = {"configurable": {"thread_id": thread_id}}
    try:
        async with _lock_for(thread_id):
            snapshot = await graph.aget_state(config)
            if snapshot.next or any(getattr(task, "interrupts", ()) for task in snapshot.tasks):
                return
            messages = (getattr(snapshot, "values", None) or {}).get("messages", [])
            if any(getattr(m, "id", None) == message_id for m in messages):
                await graph.aupdate_state(config, {"messages": [RemoveMessage(id=message_id)]}, as_node="router")
    except Exception:  # noqa: BLE001
        logger.exception("Could not remove an unsent message from %s", thread_id)


def _social_context(request: Request) -> social_meta.SocialContext:
    return social_meta.SocialContext(
        pool=request.app.state.db_pool,
        graph=request.app.state.graph,
        run_turn=run_agent_turn,
        turn_error=AgentTurnError,
        sync_checkpoint=_sync_checkpoint,
        remove_message=_remove_checkpoint_message,
        allow_sender=lambda key: social_limiter.retry_after(key) is None,
    )


@app.get("/webhooks/meta")
async def meta_webhook_verify(request: Request) -> Response:
    """Meta's webhook verification handshake (hub.mode / hub.verify_token / hub.challenge)."""
    _require_meta()
    params = request.query_params
    supplied = params.get("hub.verify_token", "")
    challenge = params.get("hub.challenge", "")
    if (
        params.get("hub.mode") == "subscribe"
        and supplied
        and _same(supplied, social_meta.verify_token())
        and re.fullmatch(r"[A-Za-z0-9_\-]{1,200}", challenge)
    ):
        return PlainTextResponse(challenge)
    raise HTTPException(status_code=403, detail="Verification failed")


@app.post("/webhooks/meta")
async def meta_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: str | None = Header(default=None),
) -> Response:
    """Verify the signature, acknowledge at once, process the events after the response is sent."""
    _require_meta()
    body = await request.body()
    if not social_meta.verify_signature(body, x_hub_signature_256, social_meta.app_secret()):
        raise HTTPException(status_code=403, detail="Invalid signature")
    try:
        payload = json.loads(body or b"{}")
    except ValueError:
        return PlainTextResponse("EVENT_RECEIVED")
    background_tasks.add_task(social_meta.process_payload, _social_context(request), payload)
    return PlainTextResponse("EVENT_RECEIVED")


def _meta_redirect_uri() -> str:
    return f"{os.environ.get('APP_URL', '').rstrip('/')}/meta/callback"


@app.get("/merchant/{shop_domain}/social/connect")
async def merchant_social_connect(
    request: Request, shop_domain: str, auth: MerchantAuth = Depends(merchant_auth)
) -> Response:
    """Start Facebook Login for Business. The merchant picks Pages / Instagram accounts on Meta's side."""
    _require_meta()
    nonce = secrets.token_urlsafe(24)
    state = social_meta.sign_state(shop_domain, nonce)
    response = RedirectResponse(
        social_meta.login_url(state, _meta_redirect_uri()), status_code=303, headers=NO_STORE_HEADERS
    )
    response.set_cookie(
        META_STATE_COOKIE, nonce, max_age=900, httponly=True, secure=True, samesite="lax", path="/meta/callback"
    )
    await _audit_if_founder(request, auth, "social_connect_start", shop_domain, {})
    return response


def _social_result_page(shop: str, title: str, lines: list[str]) -> HTMLResponse:
    items = "".join(f"<li>{html.escape(line)}</li>" for line in lines)
    page = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' "
        "content='width=device-width, initial-scale=1'><meta name='robots' content='noindex'>"
        f"<title>{html.escape(title)}</title></head>"
        "<body style='font-family:system-ui,sans-serif;max-width:560px;margin:40px auto;padding:0 16px;color:#1e293b'>"
        f"<h1 style='font-size:20px'>{html.escape(title)}</h1><ul>{items}</ul>"
        f"<p><a href='/merchant/{html.escape(shop, quote=True)}'>Back to your dashboard</a></p></body></html>"
    )
    return HTMLResponse(page, headers=NO_STORE_HEADERS)


@app.get("/meta/callback", response_class=HTMLResponse)
async def meta_oauth_callback(request: Request) -> Response:
    """Facebook Login for Business callback: store Page tokens and subscribe each Page to the webhook."""
    _require_meta()
    params = request.query_params
    checked = social_meta.check_state(params.get("state", ""))
    nonce_cookie = request.cookies.get(META_STATE_COOKIE, "")
    if checked is None or not nonce_cookie or not _same(checked[1], nonce_cookie) or not _valid_shop(checked[0]):
        raise HTTPException(status_code=400, detail="This connection link is invalid or has expired. Start again from your dashboard.")
    shop = checked[0]
    pool = request.app.state.db_pool
    tenant = await database.get_tenant(pool, shop)
    if not tenant or tenant.get("is_demo"):
        raise HTTPException(status_code=404, detail="Store not found")
    if params.get("error") or not params.get("code"):
        response = _social_result_page(shop, "Connection cancelled", ["Nothing was connected. You can try again from your dashboard."])
        response.delete_cookie(META_STATE_COOKIE, path="/meta/callback")
        return response
    try:
        token = await social_meta.exchange_code(params["code"], _meta_redirect_uri())
        token = await social_meta.long_lived_user_token(token)
        meta_user = await social_meta.fetch_me(token)
        pages = await social_meta.fetch_pages(token)
    except social_meta.MetaAPIError as exc:
        logger.warning("Meta connect failed for %s: %s", shop, exc)
        await database.record_error(pool, shop, "social_connect", "MetaAPIError", str(exc))
        return _social_result_page(shop, "Could not connect", ["Meta did not accept the login. Please try again."])
    connected_by = database.keyed_hash(meta_user, "meta-user") if meta_user else None
    lines: list[str] = []
    for page in pages:
        ig = page.get("instagram_business_account") if isinstance(page.get("instagram_business_account"), dict) else {}
        page_id, page_token = str(page["id"]), str(page["access_token"])
        await database.upsert_social_account(
            pool, shop, page_id=page_id, page_name=str(page.get("name") or "")[:200] or None,
            page_token=page_token, ig_user_id=str(ig.get("id")) if ig.get("id") else None,
            ig_username=str(ig.get("username") or "")[:100] or None, connected_by=connected_by,
        )
        label = str(page.get("name") or page_id) + (f" + Instagram @{ig['username']}" if ig.get("username") else "")
        try:
            await social_meta.subscribe_page(page_id, page_token)
            lines.append(f"Connected: {label}")
        except social_meta.MetaAPIError as exc:
            await database.set_social_account_note(pool, page_id, f"Webhook subscription failed ({exc.code}). Reconnect to retry.")
            lines.append(f"Connected, but Meta refused the message subscription for {label}. Reconnect to retry.")
    if not pages:
        lines.append("No Facebook Page was shared. Choose at least one Page (and its Instagram account) when Meta asks.")
    await database.audit_log(pool, "merchant", "social_connect", shop, {"pages": len(pages)}, _client_ip(request))
    response = _social_result_page(shop, "Instagram & Facebook", lines)
    response.delete_cookie(META_STATE_COOKIE, path="/meta/callback")
    return response


@app.post("/merchant/{shop_domain}/social/{page_id}/disconnect")
async def merchant_social_disconnect(
    request: Request, shop_domain: str, page_id: str, auth: MerchantAuth = Depends(merchant_auth)
) -> JSONResponse:
    _require_meta()
    _require_csrf_header(request, auth)
    if not re.fullmatch(r"\d{1,30}", page_id):
        raise HTTPException(status_code=404, detail="Account not found")
    pool = request.app.state.db_pool
    account = await database.get_social_account_for_shop(pool, shop_domain, page_id)
    if account is None:
        raise HTTPException(status_code=404, detail="Account not found")
    if account.get("page_token"):
        try:
            await social_meta.unsubscribe_page(page_id, account["page_token"])
        except social_meta.MetaAPIError as exc:
            logger.info("Unsubscribe on disconnect failed for %s: %s", shop_domain, exc)
    await database.disconnect_social_account(pool, shop_domain, page_id)
    await _audit_if_founder(request, auth, "social_disconnect", shop_domain, {"page_id": page_id})
    return _json({"ok": True})


def _deletion_code(user_id: str) -> str:
    return database.keyed_hash(user_id, "meta-deletion")[:16]


@app.post("/meta/data-deletion")
async def meta_data_deletion(request: Request) -> JSONResponse:
    """Meta's Data Deletion Request Callback: forget the Pages this Facebook user connected."""
    _require_meta()
    form = {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8", "replace")).items() if v}
    data = social_meta.parse_signed_request(form.get("signed_request", ""), social_meta.app_secret())
    if not data or not data.get("user_id"):
        raise HTTPException(status_code=400, detail="Invalid signed_request")
    user_id = str(data["user_id"])
    deleted = await database.delete_social_accounts_connected_by(
        request.app.state.db_pool, database.keyed_hash(user_id, "meta-user")
    )
    code = _deletion_code(user_id)
    logger.info("Meta data deletion request handled (%s accounts)", deleted)
    base = os.environ.get("APP_URL", "").rstrip("/")
    return JSONResponse({"url": f"{base}/meta/data-deletion/status?code={code}", "confirmation_code": code})


@app.get("/meta/data-deletion/status", response_class=HTMLResponse)
async def meta_data_deletion_status(code: str = Query(default="", max_length=32)) -> HTMLResponse:
    _require_meta()
    safe = html.escape(re.sub(r"[^a-f0-9]", "", code)[:16])
    return HTMLResponse(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Data deletion</title></head>"
        "<body style='font-family:system-ui,sans-serif;max-width:560px;margin:40px auto;padding:0 16px'>"
        f"<h1 style='font-size:20px'>Deletion request {safe}</h1>"
        "<p>Completed. Agentsier deleted the Facebook Pages and Instagram accounts you connected, including "
        "their access tokens. Conversations are kept by the store you were helping and follow its own deletion "
        "rules (90 days after the last message at most).</p></body></html>",
        headers=NO_STORE_HEADERS,
    )



# --------------------------------------------------------------------------
# Super-admin (founder) dashboard
# --------------------------------------------------------------------------
SA_COOKIE = "sa_session"
SA_SESSION_SECONDS = 8 * 3600
SA_SHOP_RE = re.compile(r"^[a-z0-9][a-z0-9.\-]{0,100}\.(myshopify\.com|demo)$")
login_limiter = SlidingWindowRateLimiter(limit=8, window=300.0)


def _sa_key() -> bytes:
    secret = os.environ.get("ADMIN_SECRET", "")
    if not secret:
        raise HTTPException(status_code=503, detail="ADMIN_SECRET is not configured")
    return hashlib.sha256(("sa-session:" + secret).encode("utf-8")).digest()


def _sa_new_cookie() -> str:
    payload = f"{int(time.time()) + SA_SESSION_SECONDS}.{secrets.token_urlsafe(8)}"
    signature = hmac.new(_sa_key(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}.{signature}"


def _sa_cookie_valid(value: str | None) -> bool:
    """Stateless signed session (rotating ADMIN_SECRET signs everyone out)."""
    if not value:
        return False
    parts = value.split(".")
    if len(parts) != 3:
        return False
    try:
        expiry = int(parts[0])
        expected = hmac.new(_sa_key(), f"{parts[0]}.{parts[1]}".encode("utf-8"), hashlib.sha256).hexdigest()
    except (ValueError, HTTPException):
        return False
    return expiry > time.time() and hmac.compare_digest(expected, parts[2])


def _sa_actor(request: Request, x_admin_secret: str | None = None) -> str | None:
    admin_secret = os.environ.get("ADMIN_SECRET", "")
    if not admin_secret:
        return None
    if x_admin_secret and _same(x_admin_secret, admin_secret):
        return "admin-header"
    if _sa_cookie_valid(request.cookies.get(SA_COOKIE)):
        return "admin-session"
    return None


async def sa_auth(request: Request, x_admin_secret: str | None = Header(default=None)) -> str:
    actor = _sa_actor(request, x_admin_secret)
    if actor is None:
        raise HTTPException(status_code=401, detail="Sign in required")
    if actor == "admin-session" and request.method != "GET" and request.headers.get("x-requested-with") != "superadmin":
        raise HTTPException(status_code=403, detail="Missing request header")
    return actor


def _sa_shop(shop: str) -> str:
    if not SA_SHOP_RE.match(shop):
        raise HTTPException(status_code=404, detail="Unknown store")
    return shop


class LoginBody(BaseModel):
    password: str = Field(max_length=200)


class SuspendBody(BaseModel):
    reason: str = Field(default="Suspended by admin", max_length=300)


class QuotaBody(BaseModel):
    monthly_message_quota: int = Field(ge=0, le=10_000_000)
    plan_tier: str = Field(max_length=20)


class DemoBody(BaseModel):
    url: str = Field(min_length=4, max_length=300)


@app.post("/super-admin/login")
async def sa_login(body: LoginBody, request: Request) -> JSONResponse:
    ip = _client_ip(request)
    pool = request.app.state.db_pool
    if login_limiter.retry_after(f"sa-login:{ip}") is not None:
        raise HTTPException(status_code=429, detail="Too many attempts. Try again in a few minutes.")
    admin_secret = os.environ.get("ADMIN_SECRET", "")
    if not admin_secret or not _same(body.password, admin_secret):
        await database.audit_log(pool, "unknown", "login_failed", None, {}, ip)
        raise HTTPException(status_code=401, detail="Wrong password")
    if len(admin_secret) < 32:
        logger.warning("ADMIN_SECRET is shorter than 32 characters; use a longer random secret")
    await database.audit_log(pool, "admin-session", "login", None, {}, ip)
    response = _json({"ok": True})
    response.set_cookie(
        SA_COOKIE, _sa_new_cookie(), max_age=SA_SESSION_SECONDS,
        httponly=True, secure=True, samesite="strict", path="/super-admin",
    )
    return response


@app.post("/super-admin/logout")
async def sa_logout() -> JSONResponse:
    response = _json({"ok": True})
    response.delete_cookie(SA_COOKIE, path="/super-admin")
    return response


@app.post("/super-admin/tenants/{shop}/suspend")
async def sa_suspend(shop: str, body: SuspendBody, request: Request, actor: str = Depends(sa_auth)) -> JSONResponse:
    _sa_shop(shop)
    pool = request.app.state.db_pool
    found = await database.suspend_tenant(pool, shop, body.reason.strip() or "Suspended by admin", actor)
    await database.audit_log(pool, actor, "suspend", shop, {"reason": body.reason}, _client_ip(request))
    return _json({"ok": True, "tenant_found": found})


@app.post("/super-admin/tenants/{shop}/activate")
async def sa_activate(shop: str, request: Request, actor: str = Depends(sa_auth)) -> JSONResponse:
    _sa_shop(shop)
    pool = request.app.state.db_pool
    found = await database.activate_tenant(pool, shop)
    await database.audit_log(pool, actor, "activate", shop, {}, _client_ip(request))
    return _json({"ok": True, "tenant_found": found})


@app.post("/super-admin/tenants/{shop}/quota")
async def sa_quota(shop: str, body: QuotaBody, request: Request, actor: str = Depends(sa_auth)) -> JSONResponse:
    _sa_shop(shop)
    if body.plan_tier not in PLAN_TIERS:
        raise HTTPException(status_code=422, detail=f"plan_tier must be one of {', '.join(PLAN_TIERS)}")
    pool = request.app.state.db_pool
    if not await database.set_plan_and_quota(pool, shop, body.plan_tier, body.monthly_message_quota):
        raise HTTPException(status_code=404, detail="Store not found")
    await database.audit_log(
        pool, actor, "set_quota", shop,
        {"plan": body.plan_tier, "quota": body.monthly_message_quota}, _client_ip(request),
    )
    return _json({"ok": True})


@app.get("/super-admin/open/{shop}")
async def sa_open_merchant_dashboard(shop: str, request: Request, actor: str = Depends(sa_auth)) -> Response:
    """One-click jump into a store's merchant dashboard (audited; later transcript views too)."""
    _sa_shop(shop)
    pool = request.app.state.db_pool
    tenant = await database.get_tenant(pool, shop)
    if tenant is None or not tenant.get("dashboard_token"):
        raise HTTPException(status_code=404, detail="Store not found")
    await database.audit_log(pool, actor, "open_merchant_dashboard", shop, {}, _client_ip(request))
    response = RedirectResponse(f"/merchant/{shop}", status_code=303, headers=NO_STORE_HEADERS)
    _set_merchant_cookie(response, shop, str(tenant["dashboard_token"]))
    response.set_cookie(
        "sa_imp", "1", max_age=SA_SESSION_SECONDS, httponly=True, secure=True,
        samesite="lax", path=f"/merchant/{shop}",
    )
    return response


# ---- prospect demo generator -------------------------------------------------
def _strip_html(raw: str) -> str:
    text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _page_text(raw: str) -> str:
    main_block = re.search(r"(?is)<main\b.*?</main>", raw)
    return _strip_html(main_block.group(0) if main_block else raw)


def _product_node(item: dict[str, Any], host: str) -> dict[str, Any] | None:
    """Convert a public /products.json entry into the Admin-API-shaped node the tools expect."""
    handle = str(item.get("handle") or "")
    if not handle or not item.get("title"):
        return None
    option_names = [str(o.get("name") or "") for o in (item.get("options") or [])][:3]
    tags = item.get("tags") or []
    if isinstance(tags, str):
        tags = [t.strip() for t in tags.split(",") if t.strip()]
    edges = []
    for variant in item.get("variants") or []:
        try:
            variant_id = int(variant["id"])
        except (KeyError, TypeError, ValueError):
            continue
        selected = [
            {"name": name, "value": str(variant.get(f"option{index}"))}
            for index, name in enumerate(option_names, start=1)
            if variant.get(f"option{index}")
        ]
        edges.append(
            {
                "node": {
                    "id": f"gid://shopify/ProductVariant/{variant_id}",
                    "title": str(variant.get("title") or ""),
                    "price": str(variant.get("price") or ""),
                    "availableForSale": bool(variant.get("available", True)),
                    "inventoryQuantity": None,
                    "selectedOptions": selected,
                    "image": None,
                }
            }
        )
    images = item.get("images") or []
    first_image = images[0].get("src") if images and isinstance(images[0], dict) else None
    return {
        "title": str(item["title"]),
        "handle": handle,
        "description": _strip_html(str(item.get("body_html") or ""))[:300],
        "onlineStoreUrl": f"https://{host}/products/{handle}",
        "productType": str(item.get("product_type") or ""),
        "vendor": str(item.get("vendor") or ""),
        "tags": tags,
        "requiresSellingPlan": False,
        "featuredImage": {"url": first_image} if first_image else None,
        "variants": {"edges": edges},
    }


def _meta_content(raw: str, *names: str) -> str:
    """Value of the first <meta name|property=...> tag whose name is in `names` (attribute order free)."""
    wanted = {n.lower() for n in names}
    for tag in re.findall(r"(?is)<meta\b[^>]*>", raw[:200_000]):
        attrs = {k.lower(): v for k, _quote, v in re.findall(r"""([\w:-]+)\s*=\s*(["'])(.*?)\2""", tag)}
        key = (attrs.get("name") or attrs.get("property") or "").lower()
        if key in wanted and attrs.get("content"):
            return html.unescape(attrs["content"]).strip()
    return ""


def _https_image(value: str) -> str | None:
    value = (value or "").strip()
    if value.startswith("//"):
        value = "https:" + value
    return value[:500] if value.startswith("https://") else None


def _accessible_accent(value: str | None, fallback: str = "#111827") -> str:
    """The store's brand colour if white text on it is readable (WCAG AA), else a darker shade or the fallback."""
    match = re.fullmatch(r"#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", (value or "").strip())
    if not match:
        return fallback
    digits = match.group(1)
    if len(digits) == 3:
        digits = "".join(c * 2 for c in digits)
    rgb = [int(digits[i : i + 2], 16) for i in (0, 2, 4)]

    def luminance(channels: list[int]) -> float:
        lin = [(c / 255) / 12.92 if c / 255 <= 0.03928 else (((c / 255) + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    if luminance(rgb) > 0.6:  # near-white brand colours would become an invented grey: use the default
        return fallback
    for _ in range(12):
        if 1.05 / (luminance(rgb) + 0.05) >= 4.5:
            return "#{:02x}{:02x}{:02x}".format(*rgb)
        rgb = [int(c * 0.9) for c in rgb]
    return fallback


def _vivid_hex(rgb: tuple[int, int, int]) -> str:
    """"#rrggbb" if the colour is a real brand colour, "" for white, black and greys."""
    hue, sat, val = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
    return "#{:02x}{:02x}{:02x}".format(*rgb) if sat >= 0.25 and 0.12 <= val <= 0.95 else ""


def _brand_colour_from_html(raw: str) -> str:
    """The store's primary brand colour from its homepage, or "" when only neutrals were found.

    Order: theme-color meta, theme CSS variables such as --color-primary / --color-base-accent-1
    (hex or the "R, G, B" form that Dawn-based themes use), then the most frequent colour in the page.
    White, black and greys are skipped.
    """
    chunk = raw[:300_000]
    candidates: list[tuple[int, int, int]] = []

    def add_hex(value: str) -> None:
        digits = value.lstrip("#")
        if len(digits) == 3:
            digits = "".join(c * 2 for c in digits)
        if len(digits) == 6:
            candidates.append(tuple(int(digits[i : i + 2], 16) for i in (0, 2, 4)))  # type: ignore[arg-type]

    meta = _meta_content(chunk, "theme-color", "msapplication-tilecolor")
    if re.fullmatch(r"#[0-9a-fA-F]{3}|#[0-9a-fA-F]{6}", meta):
        add_hex(meta)
    names = r"--(?:color-)?(?:brand|primary|accent|button|base-accent-1|base-button)[\w-]*"
    for match in re.finditer(names + r"\s*:\s*(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b", chunk, re.I):
        add_hex(match.group(1))
    for match in re.finditer(names + r"\s*:\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})\s*;", chunk, re.I):
        rgb = tuple(int(g) for g in match.groups())
        if all(c <= 255 for c in rgb):
            candidates.append(rgb)  # type: ignore[arg-type]
    for value, _count in Counter(h.lower() for h in re.findall(r"#[0-9a-fA-F]{6}\b", chunk)).most_common(40):
        add_hex(value)
    for rgb in candidates:
        if colour := _vivid_hex(rgb):
            return colour
    return ""


def _logo_from_html(raw: str, host: str) -> str | None:
    """The store's real logo: JSON-LD Organization logo, else an <img> that looks like the header logo."""
    base = f"https://{host}/"
    head = raw[:300_000]
    for block in re.findall(r"(?is)<script[^>]+application/ld\+json[^>]*>(.*?)</script>", head):
        match = re.search(r'"logo"\s*:\s*(?:\{[^}]*?"url"\s*:\s*)?"([^"]+)"', block)
        if match:
            found = _https_image(urljoin(base, html.unescape(match.group(1).replace("\\/", "/")).strip()))
            if found:
                return found
    for tag in re.findall(r"(?is)<img\b[^>]*>", head):
        attrs = {k.lower(): v for k, _q, v in re.findall(r"""([\w:-]+)\s*=\s*(["'])(.*?)\2""", tag)}
        if "logo" not in (attrs.get("class", "") + " " + attrs.get("alt", "") + " " + attrs.get("src", "")).lower():
            continue
        src = attrs.get("src") or attrs.get("data-src") or ""
        if not src and attrs.get("srcset"):
            src = attrs["srcset"].split(",")[0].split()[0]
        if src and not src.startswith("data:"):
            found = _https_image(urljoin(base, html.unescape(src).strip()))
            if found:
                return found
    return None


def _icon_from_html(raw: str, host: str) -> str | None:
    """The store's apple-touch-icon or favicon as an https URL (apple-touch-icon is the sharper one)."""
    best: tuple[int, str] | None = None
    for tag in re.findall(r"(?is)<link\b[^>]*>", raw[:200_000]):
        attrs = {k.lower(): v for k, _quote, v in re.findall(r"""([\w:-]+)\s*=\s*(["'])(.*?)\2""", tag)}
        rel = attrs.get("rel", "").lower().split()
        href = html.unescape(attrs.get("href", "")).strip()
        if not href:
            continue
        rank = 0 if any(r.startswith("apple-touch-icon") for r in rel) else 1 if "icon" in rel else None
        if rank is not None and (best is None or rank < best[0]):
            best = (rank, href)
    if best is None:
        return None
    return _https_image(urljoin(f"https://{host}/", best[1]))


async def _fetch_public(client: httpx.AsyncClient, url: str, hops: int = 2) -> httpx.Response:
    """GET a public https URL, re-validating the host on every redirect hop."""
    for _ in range(hops + 1):
        host = urlparse(url).hostname or ""
        await asyncio.to_thread(database.validate_webhook_url, f"https://{host}/")
        response = await client.get(url)
        location = response.headers.get("location")
        if response.status_code in (301, 302, 303, 307, 308) and location:
            url = str(httpx.URL(url).join(location))
            if not url.startswith("https://"):
                raise ValueError("The store redirected to a non-https address")
            continue
        return response
    raise ValueError("Too many redirects")


async def _scrape_store(raw_url: str) -> dict[str, Any]:
    candidate = raw_url.strip()
    if "://" not in candidate:
        candidate = "https://" + candidate
    parsed = urlparse(candidate)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("Enter a public https store URL")
    headers = {"User-Agent": "AgentsierDemoBot/1.0 (demo generation)", "Accept": "application/json,text/html"}
    async with httpx.AsyncClient(timeout=15, follow_redirects=False, headers=headers) as client:
        try:
            response = await _fetch_public(client, f"https://{parsed.hostname}/products.json?limit=60")
        except httpx.HTTPError:
            raise ValueError("Could not reach that store") from None
        if response.status_code != 200:
            raise ValueError("That store doesn't expose /products.json (is it a Shopify store?)")
        try:
            raw_products = response.json().get("products") or []
        except ValueError:
            raise ValueError("Unexpected response from /products.json") from None
        if not raw_products:
            raise ValueError("No public products were found")
        host = response.url.host or parsed.hostname

        meta: dict[str, Any] = {}
        try:
            meta_response = await _fetch_public(client, f"https://{host}/meta.json")
            if meta_response.status_code == 200:
                meta = meta_response.json()
        except (httpx.HTTPError, ValueError):
            meta = {}

        # Branding for the demo page (all optional): theme colour and the social-share image.
        theme_color, hero_image, logo_url = "", None, None
        try:
            home = await _fetch_public(client, f"https://{host}/")
            if home.status_code == 200:
                theme_color = _brand_colour_from_html(home.text)
                hero_image = _https_image(_meta_content(home.text, "og:image", "og:image:secure_url"))
                logo_url = _logo_from_html(home.text, host) or _icon_from_html(home.text, host) or hero_image
        except (httpx.HTTPError, ValueError):
            pass

        # Best sellers first, so the four featured cards on the demo page are the store's real top products.
        best_raw: list[Any] = []
        try:
            best = await _fetch_public(client, f"https://{host}/collections/best-sellers/products.json?limit=12")
            if best.status_code == 200:
                best_raw = [p for p in (best.json().get("products") or []) if isinstance(p, dict)]
        except (httpx.HTTPError, ValueError, AttributeError):
            best_raw = []

        policies: list[str] = []
        for slug, title in (
            ("shipping-policy", "Shipping policy"),
            ("refund-policy", "Refund and return policy"),
            ("terms-of-service", "Terms of service"),
        ):
            try:
                page = await _fetch_public(client, f"https://{host}/policies/{slug}")
            except (httpx.HTTPError, ValueError):
                continue
            if page.status_code == 200:
                text = _page_text(page.text)[:3500]
                if len(text) > 80:
                    policies.append(f"## {title}\n{text}")

    best_handles = {str(p.get("handle") or "") for p in best_raw}
    ordered = best_raw + [p for p in raw_products if str(p.get("handle") or "") not in best_handles]
    products = [node for item in ordered[:60] if (node := _product_node(item, host))]
    if not products:
        raise ValueError("No usable products were found")
    brand = str(meta.get("name") or host).strip()[:120] or host
    faq = (
        f"This is a live demo of the assistant for {brand}. The policies below were copied from the "
        "store's public pages. Order lookups and changes are simulated in this demo.\n\n"
        + ("\n\n".join(policies) if policies else "No public policies were found; suggest contacting the store.")
    )
    return {
        "brand": brand,
        "origin": f"https://{host}",
        "catalog": {
            "currency": str(meta.get("currency") or ""), "host": host, "products": products,
            "theme_color": _accessible_accent(theme_color, ""), "hero_image": hero_image, "logo_url": logo_url,
        },
        "faq": faq,
    }


@app.post("/super-admin/demos")
async def sa_create_demo(body: DemoBody, request: Request, actor: str = Depends(sa_auth)) -> JSONResponse:
    pool = request.app.state.db_pool
    try:
        scraped = await _scrape_store(body.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    tenant = await database.create_demo_tenant(
        pool, scraped["brand"], scraped["origin"], scraped["catalog"], scraped["faq"]
    )
    link = f"{_demo_base()}/demo/{tenant['demo_slug']}"
    await database.audit_log(
        pool, actor, "create_demo", tenant["shop_domain"], {"source": scraped["origin"]}, _client_ip(request)
    )
    return _json({"ok": True, "link": link, "brand": scraped["brand"], "products": len(scraped["catalog"]["products"])})


@app.post("/super-admin/demos/{token}/delete")
async def sa_delete_demo(token: str, request: Request, actor: str = Depends(sa_auth)) -> JSONResponse:
    if not DEMO_TOKEN_RE.match(token):
        raise HTTPException(status_code=404, detail="Unknown demo")
    pool = request.app.state.db_pool
    if not await database.delete_demo(pool, token):
        raise HTTPException(status_code=404, detail="Unknown demo")
    await database.audit_log(pool, actor, "delete_demo", None, {}, _client_ip(request))
    return _json({"ok": True})


# ---- super-admin page ------------------------------------------------------------
SA_LOGIN_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex">
<title>Agentsier admin</title><script src="https://cdn.tailwindcss.com/3.4.17"></script></head>
<body class="grid min-h-screen place-items-center bg-slate-50">
<form id="f" class="w-full max-w-sm space-y-4 rounded-xl border bg-white p-6 shadow-sm">
  <h1 class="text-lg font-semibold">Agentsier admin</h1>
  <input id="pw" type="password" autocomplete="current-password" placeholder="Admin secret" class="w-full rounded-lg border px-3 py-2" required>
  <p id="msg" class="text-sm text-red-600"></p>
  <button class="w-full rounded-lg bg-indigo-600 px-4 py-2 font-semibold text-white hover:bg-indigo-700">Sign in</button>
</form>
<script>
document.getElementById('f').addEventListener('submit', async (e) => {
  e.preventDefault();
  const res = await fetch('/super-admin/login', { method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Requested-With': 'superadmin' },
    body: JSON.stringify({ password: document.getElementById('pw').value }) });
  if (res.ok) { location.reload(); return; }
  const data = await res.json().catch(() => ({}));
  document.getElementById('msg').textContent = data.detail || 'Could not sign in';
});
</script></body></html>"""

SUPER_ADMIN_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex,nofollow">
<meta name="referrer" content="no-referrer"><title>Agentsier · Super-admin</title>
<script src="https://cdn.tailwindcss.com/3.4.17"></script>
<script defer src="https://cdn.jsdelivr.net/npm/alpinejs@3.14.1/dist/cdn.min.js"></script>
<style>[x-cloak]{display:none!important}</style></head>
<body class="bg-slate-50 text-slate-800 antialiased">
<script type="application/json" id="init">__INIT__</script>
<div x-data="sa()" class="mx-auto max-w-7xl p-4 sm:p-6">
  <header class="flex flex-wrap items-center justify-between gap-3">
    <h1 class="text-xl font-semibold sm:text-2xl">Agentsier super-admin <span class="text-sm font-normal text-slate-500">· __PERIOD__</span></h1>
    <button type="button" @click="logout()" class="rounded-lg border px-3 py-1.5 text-sm hover:bg-white">Sign out</button>
  </header>

  <section class="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">__CARDS__</section>

  <h2 class="mt-8 text-lg font-semibold">Stores</h2>
  <section class="mt-2 overflow-x-auto rounded-xl border bg-white shadow-sm">
    <table class="min-w-full text-left text-sm">
      <thead class="bg-slate-100 text-xs uppercase tracking-wide text-slate-500"><tr>
        <th class="px-4 py-3">Store</th><th class="px-4 py-3">Plan</th><th class="px-4 py-3">Messages / quota</th>
        <th class="px-4 py-3">Tokens in / out</th><th class="px-4 py-3">Clicks</th><th class="px-4 py-3">Tickets</th>
        <th class="px-4 py-3">Errors</th><th class="px-4 py-3">Last seen</th><th class="px-4 py-3">Actions</th></tr></thead>
      <tbody class="divide-y">__TENANT_ROWS__</tbody>
    </table>
  </section>

  <h2 class="mt-8 text-lg font-semibold">Prospect demos</h2>
  <section class="mt-2 rounded-xl border bg-white p-4 shadow-sm">
    <p class="text-sm text-slate-600">Paste any public Shopify store URL. We copy its products and policies into a 7-day demo you can send to the owner.</p>
    <div class="mt-3 flex flex-col gap-2 sm:flex-row">
      <input x-model="demoUrl" placeholder="https://example-store.com" class="flex-1 rounded-lg border px-3 py-2 text-sm">
      <button type="button" @click="createDemo()" :disabled="demoBusy"
        class="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
        x-text="demoBusy ? 'Building demo…' : 'Generate demo'"></button>
    </div>
    <p x-show="demoMsg" class="mt-2 text-sm" :class="demoFailed ? 'text-red-600' : 'text-green-700'" x-text="demoMsg"></p>
    <input x-show="demoLink" x-model="demoLink" readonly @click="$el.select()" class="mt-2 w-full rounded border px-2 py-1 text-sm">
  </section>
  <section class="mt-3 overflow-x-auto rounded-xl border bg-white shadow-sm">
    <table class="min-w-full text-left text-sm">
      <thead class="bg-slate-100 text-xs uppercase tracking-wide text-slate-500"><tr>
        <th class="px-4 py-3">Demo</th><th class="px-4 py-3">Expires</th><th class="px-4 py-3">Messages</th><th class="px-4 py-3">Actions</th></tr></thead>
      <tbody class="divide-y">__DEMO_ROWS__</tbody>
    </table>
  </section>

  <div class="mt-8 grid gap-6 lg:grid-cols-2">
    <section><h2 class="text-lg font-semibold">Recent errors</h2>
      <div class="mt-2 overflow-x-auto rounded-xl border bg-white shadow-sm"><table class="min-w-full text-left text-xs"><tbody class="divide-y">__ERRORS__</tbody></table></div></section>
    <section><h2 class="text-lg font-semibold">Audit log</h2>
      <div class="mt-2 overflow-x-auto rounded-xl border bg-white shadow-sm"><table class="min-w-full text-left text-xs"><tbody class="divide-y">__AUDIT__</tbody></table></div></section>
  </div>

  <div x-show="quotaOpen" x-cloak class="fixed inset-0 z-40 grid place-items-center bg-black/40" @click.self="quotaOpen = false">
    <div class="w-full max-w-sm space-y-3 rounded-xl bg-white p-5 shadow-xl">
      <h3 class="font-semibold">Plan &amp; quota <span class="block text-xs font-normal text-slate-500" x-text="quotaShop"></span></h3>
      <label class="block text-sm">Plan
        <select x-model="quotaPlan" class="mt-1 w-full rounded-lg border px-3 py-2">
          <option>trial</option><option>starter</option><option>growth</option><option>pro</option><option>custom</option><option>demo</option></select></label>
      <label class="block text-sm">Monthly message quota (0 = unlimited)
        <input x-model.number="quotaValue" type="number" min="0" class="mt-1 w-full rounded-lg border px-3 py-2"></label>
      <p x-show="quotaErr" class="text-sm text-red-600" x-text="quotaErr"></p>
      <div class="flex justify-end gap-2">
        <button type="button" @click="quotaOpen = false" class="rounded-lg border px-3 py-1.5 text-sm">Cancel</button>
        <button type="button" @click="saveQuota()" class="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-semibold text-white">Save</button>
      </div>
    </div>
  </div>
</div>
<script>
function sa() {
  const headers = { 'Content-Type': 'application/json', 'X-Requested-With': 'superadmin' };
  const post = (url, body) => fetch(url, { method: 'POST', headers, body: JSON.stringify(body || {}) });
  return {
    quotaOpen: false, quotaShop: '', quotaPlan: 'starter', quotaValue: 2000, quotaErr: '',
    demoUrl: '', demoBusy: false, demoMsg: '', demoFailed: false, demoLink: '',
    async logout() { await post('/super-admin/logout'); location.reload(); },
    async suspend(shop) {
      const reason = prompt('Reason for suspending ' + shop + '? (the shop stays blocked, even after reinstall)');
      if (!reason) return;
      const res = await post('/super-admin/tenants/' + encodeURIComponent(shop) + '/suspend', { reason });
      res.ok ? location.reload() : alert('Could not suspend.');
    },
    async activate(shop) {
      if (!confirm('Activate ' + shop + ' again?')) return;
      const res = await post('/super-admin/tenants/' + encodeURIComponent(shop) + '/activate');
      res.ok ? location.reload() : alert('Could not activate.');
    },
    editQuota(el) {
      this.quotaShop = el.dataset.shop; this.quotaPlan = el.dataset.plan || 'starter';
      this.quotaValue = Number(el.dataset.quota || 0); this.quotaErr = ''; this.quotaOpen = true;
    },
    async saveQuota() {
      const res = await post('/super-admin/tenants/' + encodeURIComponent(this.quotaShop) + '/quota',
        { plan_tier: this.quotaPlan, monthly_message_quota: Number(this.quotaValue) });
      if (res.ok) { location.reload(); return; }
      const data = await res.json().catch(() => ({}));
      this.quotaErr = typeof data.detail === 'string' ? data.detail : 'Could not save.';
    },
    async createDemo() {
      this.demoBusy = true; this.demoMsg = ''; this.demoLink = ''; this.demoFailed = false;
      try {
        const res = await post('/super-admin/demos', { url: this.demoUrl });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Could not build the demo.');
        this.demoMsg = 'Demo ready for ' + data.brand + ' (' + data.products + ' products). Valid for 7 days.';
        this.demoLink = data.link;
      } catch (e) { this.demoFailed = true; this.demoMsg = e.message; }
      this.demoBusy = false;
    },
    async deleteDemo(token) {
      if (!confirm('Delete this demo?')) return;
      const res = await post('/super-admin/demos/' + encodeURIComponent(token) + '/delete');
      res.ok ? location.reload() : alert('Could not delete.');
    },
    copy(text, el) {
      if (!navigator.clipboard) return;
      navigator.clipboard.writeText(text).then(() => { el.textContent = 'Copied'; setTimeout(() => { el.textContent = 'Copy link'; }, 1500); });
    },
  };
}
</script></body></html>"""


def _fmt_ts(value: Any) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if hasattr(value, "strftime") else ""


def _render_sa_row(t: dict[str, Any]) -> str:
    esc = html.escape
    shop = str(t["shop_domain"])
    quota = int(t.get("monthly_message_quota") or 0)
    messages = int(t["messages"])
    percent = min(100, int(messages * 100 / quota)) if quota else 0
    bar = "bg-red-500" if percent >= 100 else "bg-amber-500" if percent >= 80 else "bg-indigo-500"
    suspended = t.get("suspended_at") is not None or not t.get("is_active")
    status = (
        f"<span class='rounded-full bg-red-100 px-2 py-0.5 text-xs font-semibold text-red-800' "
        f"title='{esc(str(t.get('suspended_reason') or ''), quote=True)}'>suspended</span>"
        if suspended
        else "<span class='rounded-full bg-green-100 px-2 py-0.5 text-xs font-semibold text-green-800'>active</span>"
    )
    toggle = (
        f"<button type='button' @click=\"activate($el.dataset.shop)\" data-shop='{esc(shop, quote=True)}' "
        "class='rounded-lg bg-green-600 px-2.5 py-1 text-xs font-semibold text-white'>Activate</button>"
        if suspended
        else f"<button type='button' @click=\"suspend($el.dataset.shop)\" data-shop='{esc(shop, quote=True)}' "
        "class='rounded-lg bg-red-600 px-2.5 py-1 text-xs font-semibold text-white'>Suspend</button>"
    )
    quota_label = f"{messages:,} / {quota:,}" if quota else f"{messages:,} / unlimited"
    return (
        "<tr class='align-top'>"
        f"<td class='px-4 py-3'><div class='font-medium'>{esc(str(t.get('brand_name') or shop))}</div>"
        f"<div class='text-xs text-slate-500'>{esc(shop)}</div><div class='mt-1'>{status}</div></td>"
        f"<td class='px-4 py-3'>{esc(str(t.get('plan_tier') or ''))}</td>"
        f"<td class='min-w-[10rem] px-4 py-3'><div class='text-xs'>{quota_label}</div>"
        f"<div class='mt-1 h-2 w-full rounded bg-slate-200'><div class='h-2 rounded {bar}' style='width:{percent}%'></div></div></td>"
        f"<td class='whitespace-nowrap px-4 py-3 text-xs'>{int(t['input_tokens']):,} / {int(t['output_tokens']):,}</td>"
        f"<td class='px-4 py-3'>{int(t['checkout_clicks'])}</td>"
        f"<td class='px-4 py-3'>{int(t['open_tickets'])} open</td>"
        f"<td class='px-4 py-3'>{int(t['errors'])}</td>"
        f"<td class='whitespace-nowrap px-4 py-3 text-xs text-slate-500'>{esc(_fmt_ts(t.get('last_seen_at')) or 'never')}</td>"
        "<td class='whitespace-nowrap px-4 py-3 space-x-1'>"
        f"<a href='/super-admin/open/{esc(shop, quote=True)}' class='rounded-lg border px-2.5 py-1 text-xs font-semibold hover:bg-slate-100'>Open dashboard</a>"
        f"<button type='button' @click='editQuota($el)' data-shop='{esc(shop, quote=True)}' "
        f"data-plan='{esc(str(t.get('plan_tier') or ''), quote=True)}' data-quota='{quota}' "
        "class='rounded-lg border px-2.5 py-1 text-xs font-semibold hover:bg-slate-100'>Plan &amp; quota</button>"
        f"{toggle}</td></tr>"
    )


def _render_demo_row(t: dict[str, Any]) -> str:
    esc = html.escape
    link = f"{_demo_base()}/demo/{t.get('demo_slug') or t.get('demo_token')}"
    return (
        "<tr class='align-top'>"
        f"<td class='px-4 py-3'><div class='font-medium'>{esc(str(t.get('brand_name') or ''))}</div>"
        f"<div class='text-xs text-slate-500'>{esc(str(t['shop_domain']))}</div></td>"
        f"<td class='whitespace-nowrap px-4 py-3 text-xs'>{esc(_fmt_ts(t.get('demo_expires_at')))}</td>"
        f"<td class='px-4 py-3'>{int(t['messages'])}</td>"
        "<td class='whitespace-nowrap px-4 py-3 space-x-1'>"
        f"<button type='button' data-link='{esc(link, quote=True)}' @click=\"copy($el.dataset.link, $el)\" "
        "class='rounded-lg border px-2.5 py-1 text-xs font-semibold hover:bg-slate-100'>Copy link</button>"
        f"<a href='{esc(link, quote=True)}' target='_blank' rel='noopener' class='rounded-lg border px-2.5 py-1 text-xs font-semibold hover:bg-slate-100'>Open</a>"
        f"<button type='button' data-token='{esc(str(t.get('demo_token') or ''), quote=True)}' @click=\"deleteDemo($el.dataset.token)\" "
        "class='rounded-lg bg-red-600 px-2.5 py-1 text-xs font-semibold text-white'>Delete</button></td></tr>"
    )


def _render_super_admin(
    tenants: list[dict[str, Any]], errors: list[dict[str, Any]], audit: list[dict[str, Any]]
) -> str:
    esc = html.escape
    stores = [t for t in tenants if not t.get("is_demo")]
    demos = [t for t in tenants if t.get("is_demo")]
    tokens_in = sum(int(t["input_tokens"]) for t in tenants)
    tokens_out = sum(int(t["output_tokens"]) for t in tenants)
    cost = "set GEMINI_INPUT_PRICE_PER_MTOK / GEMINI_OUTPUT_PRICE_PER_MTOK"
    try:
        price_in = float(os.environ["GEMINI_INPUT_PRICE_PER_MTOK"])
        price_out = float(os.environ["GEMINI_OUTPUT_PRICE_PER_MTOK"])
        cost = f"${tokens_in / 1e6 * price_in + tokens_out / 1e6 * price_out:,.2f}"
    except (KeyError, ValueError):
        pass
    card = (
        "<div class='rounded-xl border bg-white p-4 shadow-sm'><p class='text-xs text-slate-500'>{label}</p>"
        "<p class='mt-1 text-xl font-semibold'>{value}</p></div>"
    )
    cards = "".join(
        card.format(label=label, value=esc(str(value)))
        for label, value in (
            ("Active stores", sum(1 for t in stores if t.get("is_active"))),
            ("Suspended", sum(1 for t in stores if not t.get("is_active"))),
            ("Messages this month", f"{sum(int(t['messages']) for t in tenants):,}"),
            ("Gemini tokens in / out", f"{tokens_in:,} / {tokens_out:,}"),
            ("Checkout clicks", sum(int(t["checkout_clicks"]) for t in tenants)),
            ("Est. Gemini cost", cost),
        )
    )
    store_rows = "".join(_render_sa_row(t) for t in stores) or (
        "<tr><td colspan='9' class='px-4 py-8 text-center text-slate-500'>No stores have installed yet.</td></tr>"
    )
    demo_rows = "".join(_render_demo_row(t) for t in demos) or (
        "<tr><td colspan='4' class='px-4 py-6 text-center text-slate-500'>No active demos.</td></tr>"
    )
    error_rows = "".join(
        f"<tr><td class='whitespace-nowrap px-3 py-2 text-slate-500'>{esc(_fmt_ts(e['ts']))}</td>"
        f"<td class='px-3 py-2'>{esc(str(e.get('shop_domain') or '-'))}</td>"
        f"<td class='px-3 py-2'>{esc(str(e.get('source') or ''))}: {esc(str(e.get('error_class') or ''))}</td>"
        f"<td class='px-3 py-2' title='{esc(str(e.get('message') or '')[:300], quote=True)}'>{esc(str(e.get('message') or '')[:90])}</td></tr>"
        for e in errors
    ) or "<tr><td class='px-3 py-4 text-slate-500'>No errors recorded.</td></tr>"
    audit_rows = "".join(
        f"<tr><td class='whitespace-nowrap px-3 py-2 text-slate-500'>{esc(_fmt_ts(a['ts']))}</td>"
        f"<td class='px-3 py-2'>{esc(str(a.get('actor') or ''))}</td>"
        f"<td class='px-3 py-2 font-medium'>{esc(str(a.get('action') or ''))}</td>"
        f"<td class='px-3 py-2'>{esc(str(a.get('shop_domain') or ''))}</td></tr>"
        for a in audit
    ) or "<tr><td class='px-3 py-4 text-slate-500'>Nothing yet.</td></tr>"
    return (
        SUPER_ADMIN_HTML.replace("__INIT__", "{}")
        .replace("__PERIOD__", esc(database.current_period()))
        .replace("__CARDS__", cards)
        .replace("__TENANT_ROWS__", store_rows)
        .replace("__DEMO_ROWS__", demo_rows)
        .replace("__ERRORS__", error_rows)
        .replace("__AUDIT__", audit_rows)
    )


@app.get("/super-admin", response_class=HTMLResponse)
@app.get("/super-admin/", response_class=HTMLResponse)
async def super_admin_page(request: Request) -> HTMLResponse:
    if _sa_actor(request) is None:
        return HTMLResponse(SA_LOGIN_HTML, headers=NO_STORE_HEADERS)
    pool = request.app.state.db_pool
    tenants = await database.list_tenants_with_usage(pool)
    errors = await database.recent_errors(pool, 20)
    audit = await database.recent_audit(pool, 30)
    return HTMLResponse(_render_super_admin(tenants, errors, audit), headers=NO_STORE_HEADERS)


# --------------------------------------------------------------------------
# Prospect demo (public, token-protected, expires after 7 days)
# --------------------------------------------------------------------------
DEMO_TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]{10,64}$")
DEMO_KEY_RE = re.compile(r"^[A-Za-z0-9_\-]{2,64}$")  # a readable slug or an old random token

DEMO_PAGE_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><meta name="robots" content="noindex,nofollow">
<title>__BRAND__ · AI assistant demo</title>
__OG__
<style>
:root{--brand:__ACCENT__;--ink:#1f2937;--muted:#6b7280;--line:#e8e5df;--ground:#f6f4ef}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--ground);display:flex;flex-direction:column;overflow-x:hidden}
header.bar{flex:none;display:flex;align-items:center;justify-content:space-between;gap:1rem;padding:.8rem clamp(1rem,3vw,2rem);background:#fff;border-bottom:1px solid var(--line)}
.id{display:flex;align-items:center;gap:.8rem;min-width:0}
.mark{flex:none;position:relative;width:30px;height:30px;border-radius:8px;background:var(--brand);color:#fff;display:grid;place-items:center;font-weight:700;font-size:.9rem;overflow:hidden}
.mark img{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;padding:3px;background:#fff}
.name{font-weight:500;font-size:1rem;letter-spacing:.14em;text-transform:uppercase;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pill{flex:none;display:inline-flex;align-items:center;gap:.4rem;font-size:.72rem;color:var(--muted);background:var(--ground);border-radius:999px;padding:.22rem .65rem;white-space:nowrap}
.pill::before{content:"";width:6px;height:6px;border-radius:50%;background:#22a55a}
.cta{flex:none;background:#1f2937;color:#fff;text-decoration:none;font-size:.85rem;font-weight:600;padding:.55rem .95rem;border-radius:8px}
.cta:focus-visible,button:focus-visible,a:focus-visible{outline:3px solid #60a5fa;outline-offset:2px}
main{flex:1;min-height:0;display:flex;flex-direction:column;align-items:center;padding:clamp(.75rem,3vh,2rem) 1rem clamp(.75rem,3vh,1.5rem)}
.stage{width:100%;max-width:760px;flex:1;min-height:0;display:flex;flex-direction:column;background:#fff;border:1px solid var(--line);border-radius:18px;box-shadow:0 12px 36px rgba(31,41,55,.07);overflow:hidden}
.tabs{flex:none;display:flex;align-items:center;justify-content:center;gap:.5rem;padding:.9rem 1rem;border-bottom:1px solid var(--line);overflow-x:auto;scrollbar-width:none}
.tabs::-webkit-scrollbar{display:none}
.tab{flex:none;display:inline-flex;align-items:center;gap:.45rem;white-space:nowrap;border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:999px;font:inherit;font-size:.84rem;padding:.45rem .9rem;cursor:pointer}
.tab svg{flex:none}
.tab:hover{border-color:#1f2937}
.tab[aria-pressed="true"]{background:var(--brand);border-color:var(--brand);color:#fff}
.cta{background:var(--brand)}
.ctas{flex:none;display:flex;gap:.5rem;align-items:center}
.cta.ghost{background:#fff;color:var(--ink);border:1px solid var(--line)}
.by{color:var(--muted)}.by a{color:inherit}
.reset{border:0;background:none;color:var(--muted);font:inherit;padding:0;cursor:pointer;text-decoration:underline}
#chat{flex:1;min-height:0}
.caption{flex:none;margin:0;text-align:center;color:var(--muted);font-size:12px;line-height:1.5;padding:.35rem 1rem .85rem}
@media (max-width:767px){
 main{padding:0}
 .stage{max-width:none;border:0;border-radius:0;box-shadow:none}
 .pill{display:none}
 .name{letter-spacing:.1em}
 .tabs{justify-content:flex-start;padding:.7rem 1rem}
 .cta.ghost{display:none}
 .cta{padding:.5rem .75rem;font-size:.8rem}
}
</style></head><body>
<header class="bar"><div class="id"><span class="mark">__INITIAL____LOGO__</span><span class="name">__BRAND__</span><span class="pill">AI Concierge &middot; Demo</span></div>__CTA__</header>
<main>
<section class="stage" aria-label="Chat demo">
<div class="tabs" role="group" aria-label="Try a shopper scenario">
<button type="button" class="tab" aria-pressed="false" data-ask="I'm looking for something popular. What would you suggest?"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/></svg>Find a product</button>
<button type="button" class="tab" aria-pressed="false" data-ask="Hi, where is my order #1001?"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M21 8 12 3 3 8v8l9 5 9-5z"/><path d="m3 8 9 5 9-5M12 13v8"/></svg>Track an order</button>
<button type="button" class="tab" aria-pressed="false" data-ask="__CANCEL_ASK__"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="m5.6 5.6 12.8 12.8"/></svg>__CANCEL_TAB__</button>
<button type="button" class="tab" aria-pressed="false" data-ask="Can I still cancel order #1003?"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M3 7h11v9H3zM14 10h4l3 3v3h-7z"/><circle cx="7" cy="18" r="1.5"/><circle cx="17" cy="18" r="1.5"/></svg>Already delivered</button>
</div>
<div id="chat"></div>
<p class="caption">Preview built from __HOST__&rsquo;s public catalog and policies &middot; Order actions are simulated &middot; __EXPIRES__ &middot; <button type="button" class="reset" id="reset">Reset demo</button> &middot; <span class="by">Powered by <a href="https://agentsier.com" target="_blank" rel="noopener">Agentsier</a></span></p>
</section>
</main>
<script src="/widget.js" data-shop="__SHOP__" data-brand="__BRAND_ATTR__" data-color="__ACCENT__" data-endpoint="/demo/__TOKEN__/chat" data-demo="true" data-mount="#chat" data-headerless="true" data-seed="__SEED__" defer></script>
<script>
document.addEventListener('click', function (e) {
  var tab = e.target.closest ? e.target.closest('.tab') : null;
  if (tab && window.AgentsierWidget) {
    Array.prototype.forEach.call(document.querySelectorAll('.tab'), function (t) { t.setAttribute('aria-pressed', t === tab ? 'true' : 'false'); });
    window.AgentsierWidget.ask(tab.getAttribute('data-ask'));
  }
  if (e.target.id === 'reset' && window.AgentsierWidget) {
    Array.prototype.forEach.call(document.querySelectorAll('.tab'), function (t) { t.setAttribute('aria-pressed', 'false'); });
    window.AgentsierWidget.reset();
  }
});
</script></body></html>"""


def _demo_seed(brand: str, products: list[dict[str, Any]], host: str, currency: str) -> list[dict[str, Any]]:
    """One finished example exchange built from up to three real products of the store (never invented figures)."""
    cards: list[dict[str, Any]] = []
    first: tuple[str, str] | None = None
    for node in products:
        if len(cards) >= 3:
            break
        variants = [
            (edge.get("node") or {})
            for edge in ((node.get("variants") or {}).get("edges")) or []
            if _variant_in_stock(edge.get("node") or {})
        ]
        match = re.match(r"^gid://shopify/ProductVariant/(\d+)$", str(variants[0].get("id", ""))) if variants else None
        image = _https_image(str(((node.get("featuredImage") or {}).get("url")) or ""))
        title = str(node.get("title") or "").strip()
        price = _format_price(variants[0].get("price"), currency) if variants else ""
        if not (match and image and title and price):
            continue
        variant_id = match.group(1)
        cards.append({
            "title": title, "image": image,
            "variants": [{
                "id": variant_id, "title": "Standard", "price": price,
                "url": f"https://{host}/{CHECKOUT_PATH}/{variant_id}:1",
                "add_url": f"https://{host}/cart/add?id={variant_id}&quantity=1",
            }],
        })
        if first is None:
            first = (title, price)
    if not cards or first is None:
        return []
    title, price = first
    more = " Here are a few more favourites too." if len(cards) > 1 else ""
    return [
        {"role": "user", "text": "What would you recommend from your best sellers?"},
        {
            "role": "bot",
            "text": f"Happy to help! A popular choice at {brand} is {title}, priced at {price}.{more} "
            "Want me to check sizes, or tell you about delivery and returns?",
            "products": cards,
        },
    ]


def _demo_expiry_text(tenant: dict[str, Any]) -> str:
    expires = tenant.get("demo_expires_at")
    return f"link valid until {expires:%b %d, %Y}" if hasattr(expires, "strftime") else "link valid for 7 days"


async def _demo_tenant(request: Request, key: str) -> dict[str, Any]:
    if not DEMO_KEY_RE.match(key):
        raise HTTPException(status_code=404, detail="This demo is not available")
    tenant = await database.get_demo_by_slug_or_token(request.app.state.db_pool, key)
    if tenant is None or not tenant.get("is_active"):
        raise HTTPException(status_code=404, detail="This demo has expired")
    return tenant


@app.get("/demo/{token}", response_class=HTMLResponse)
async def demo_page(token: str, request: Request) -> HTMLResponse:
    tenant = await _demo_tenant(request, token)  # `token` is the readable slug, or an old random token
    esc = html.escape
    catalog = tenant.get("demo_catalog") or {}
    products = [p for p in (catalog.get("products") or []) if isinstance(p, dict)]
    brand = str(tenant.get("brand_name") or "")
    host = str(catalog.get("host") or "")
    currency = str(catalog.get("currency") or "")
    accent = _accessible_accent(str(catalog.get("theme_color") or ""))

    seed = _demo_seed(brand, products, host, currency)
    cod = demo_uses_cod(catalog)
    cancel_tab = "Cancel a COD order" if cod else "Cancel an order"
    cancel_ask = (
        "Can I cancel order #1002? I ordered Cash on Delivery." if cod
        else "Can I cancel order #1002? I changed my mind."
    )
    def _safe(url: str) -> str:
        url = url.strip()
        return url if url.startswith(("https://", "mailto:")) else ""

    book_url = _safe(os.environ.get("DEMO_BOOK_URL", "") or "https://agentsier.com/book-demo")
    install_url = _safe(os.environ.get("DEMO_CTA_URL", "")) or _safe(
        "mailto:sales@agentsier.com?subject=" + quote(f"Install Agentsier on {brand or host}")
    )
    cta_html = (
        "<div class='ctas'>"
        + (f"<a class='cta ghost' href='{esc(book_url, quote=True)}' target='_blank' rel='noopener'>Book a 15-min call</a>" if book_url else "")
        + (f"<a class='cta' href='{esc(install_url, quote=True)}' target='_blank' rel='noopener'>Get this for your store</a>" if install_url else "")
        + "</div>"
    )
    logo = str(catalog.get("logo_url") or "")
    logo = logo if logo.startswith("https://") else ""
    og_image = (seed[1]["products"][0]["image"] if seed else "") or logo
    og_title = f"{brand} · AI shopping assistant demo"
    og_desc = f"A private sandbox of the AI assistant, trained on {brand}'s own products and policies. Try it."
    og = (
        f"<meta property='og:type' content='website'><meta property='og:site_name' content='Agentsier'>"
        f"<meta property='og:title' content='{esc(og_title, quote=True)}'>"
        f"<meta property='og:description' content='{esc(og_desc, quote=True)}'>"
        + (f"<meta property='og:image' content='{esc(og_image, quote=True)}'>"
           f"<meta name='twitter:card' content='summary_large_image'>" if og_image else "")
    )
    page = (
        DEMO_PAGE_HTML.replace("__OG__", og)
        .replace("__BRAND_ATTR__", esc(brand, quote=True))
        .replace("__BRAND__", esc(brand))
        .replace("__INITIAL__", esc((brand.strip()[:1] or "?").upper()))
        .replace(
            "__LOGO__",
            f"<img src='{esc(logo, quote=True)}' alt='' referrerpolicy='no-referrer' onerror='this.remove()'>" if logo else "",
        )
        .replace("__ACCENT__", accent)
        .replace("__HOST__", esc(host))
        .replace("__EXPIRES__", esc(_demo_expiry_text(tenant)))
        .replace("__CTA__", cta_html)
        .replace("__CANCEL_TAB__", cancel_tab)
        .replace("__CANCEL_ASK__", esc(cancel_ask, quote=True))
        .replace("__SEED__", esc(json.dumps(seed), quote=True))
        .replace("__SHOP__", esc(str(tenant["shop_domain"]), quote=True))
        .replace("__TOKEN__", esc(str(tenant["demo_token"]), quote=True))
    )
    return HTMLResponse(page, headers={"Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"})


@app.post("/demo/{token}/chat")
async def demo_chat(token: str, body: ChatRequest, request: Request) -> JSONResponse:
    tenant = await _demo_tenant(request, token)
    return await _chat_core(
        request, tenant=tenant, body=body, logged_in_customer_id=None, client_ip=_client_ip(request)
    )


@app.post("/demo/{token}/click")
async def demo_click(token: str, body: ClickRequest, request: Request) -> Response:
    tenant = await _demo_tenant(request, token)
    return await _record_click(request, tenant, body, _client_ip(request))