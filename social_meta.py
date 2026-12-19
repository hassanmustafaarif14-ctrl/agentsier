"""Social AI: Instagram DMs, Facebook Messenger and comment-to-DM through Meta's Graph API.

Owns: configuration gating, the Graph API client, webhook signature checks and parsing, turning agent
replies into Messenger/Instagram messages, and processing webhook events. The agent turn itself is the
same one the storefront widget uses (``main.run_agent_turn``); it is passed in through ``SocialContext``
so this module never imports ``main``.

Facts about Meta (limits, windows, payload shapes) are documented with sources in
docs/SOCIAL_AI_RESEARCH.md. Nothing here logs tokens, the app secret, user ids or message text.
"""

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx
from langchain_core.messages import AIMessage, HumanMessage

import database

logger = logging.getLogger("social_meta")
# httpx logs full request URLs at INFO; Graph GET calls carry tokens in the query string.
logging.getLogger("httpx").setLevel(logging.WARNING)

GRAPH_BASE = "https://graph.facebook.com"
DEFAULT_GRAPH_VERSION = "v27.0"  # latest version on 2026-12-19 (see docs/SOCIAL_AI_RESEARCH.md)
PAGE_SUBSCRIBED_FIELDS = "messages,messaging_postbacks,message_echoes,feed"
DEFAULT_SCOPES = (
    "pages_show_list,pages_manage_metadata,pages_messaging,pages_read_engagement,"
    "instagram_basic,instagram_manage_messages,instagram_manage_comments,business_management"
)

MESSENGER_TEXT_LIMIT = 2000        # characters
INSTAGRAM_TEXT_LIMIT_BYTES = 1000  # UTF-8 bytes
MAX_TEXT_PARTS = 5
MAX_TEMPLATE_ELEMENTS = 10
TEMPLATE_TEXT_LIMIT = 80
BUTTON_TITLE_LIMIT = 20
QUICK_REPLY_TITLE_LIMIT = 20
STANDARD_WINDOW = timedelta(hours=24)
HUMAN_AGENT_WINDOW = timedelta(days=7)
DISCLOSURE_REFRESH = timedelta(days=7)
YES_PAYLOAD = "AGENTSIER_YES"
NO_PAYLOAD = "AGENTSIER_NO"
RETRYABLE_CODES = frozenset({1, 2, 4, 17, 32, 341, 613})
UNREACHABLE_CODES = frozenset({551, 10900, 10903})
UNREACHABLE_SUBCODES = frozenset({1545041, 2018108, 2018278})
RETRY_BASE_DELAY = 0.5   # seconds; tests set 0
ECHO_GRACE_SECONDS = 2.0  # wait before treating an unknown Instagram echo as a human reply; tests set 0
DEFAULT_COMMENT_KEYWORDS = (
    "price, how much, cost, link, size, sizes, available, availability, stock, buy, order, dm, "
    "shipping, delivery, details, kitni, kitne, qeemat, qimat"
)
ATTACHMENT_REPLY = (
    "Thanks! I can only read text messages here. Could you tell me in words what you need?"
)
SOCIAL_FALLBACK_REPLY = "Sorry, I ran into a problem just now. Please send your message again in a moment."
SENT_FROM_META_INBOX = "(reply sent from the Instagram/Facebook inbox)"


# --------------------------------------------------------------------------
# Configuration gating
# --------------------------------------------------------------------------
def meta_enabled() -> bool:
    """Social AI is on only when the app id, app secret and webhook verify token are all set."""
    return all(os.environ.get(name, "").strip() for name in ("META_APP_ID", "META_APP_SECRET", "META_VERIFY_TOKEN"))


def app_id() -> str:
    return os.environ.get("META_APP_ID", "").strip()


def app_secret() -> str:
    return os.environ.get("META_APP_SECRET", "").strip()


def verify_token() -> str:
    return os.environ.get("META_VERIFY_TOKEN", "").strip()


def config_id() -> str:
    return os.environ.get("META_CONFIG_ID", "").strip()


def graph_version() -> str:
    value = os.environ.get("META_GRAPH_VERSION", "").strip()
    return value if re.fullmatch(r"v\d{1,3}\.\d", value) else DEFAULT_GRAPH_VERSION


# --------------------------------------------------------------------------
# Signatures
# --------------------------------------------------------------------------
def verify_signature(body: bytes, header_value: str | None, secret: str) -> bool:
    """X-Hub-Signature-256: 'sha256=' + hex HMAC-SHA256 of the raw body with the app secret."""
    if not header_value or not secret:
        return False
    value = header_value.strip()
    if not value.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, value[len("sha256="):].lower())


def appsecret_proof(access_token: str, secret: str | None = None) -> str:
    key = (secret if secret is not None else app_secret()).encode("utf-8")
    return hmac.new(key, access_token.encode("utf-8"), hashlib.sha256).hexdigest()


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def parse_signed_request(signed_request: str, secret: str) -> dict[str, Any] | None:
    """Meta signed_request (data-deletion callback). None when the signature or format is wrong."""
    try:
        encoded_sig, payload = signed_request.split(".", 1)
        signature = _b64url_decode(encoded_sig)
        data = json.loads(_b64url_decode(payload))
    except (ValueError, TypeError):
        return None
    expected = hmac.new(secret.encode("utf-8"), payload.encode("utf-8"), hashlib.sha256).digest()
    if not secret or not hmac.compare_digest(signature, expected):
        return None
    if not isinstance(data, dict) or str(data.get("algorithm", "")).upper() != "HMAC-SHA256":
        return None
    return data


def sign_state(shop: str, nonce: str) -> str:
    digest = hmac.new(app_secret().encode("utf-8"), f"meta-connect:{shop}:{nonce}".encode("utf-8"), hashlib.sha256)
    return f"{shop}~{nonce}~{digest.hexdigest()}"


def check_state(state: str) -> tuple[str, str] | None:
    """Returns (shop, nonce) for a state this server signed, else None."""
    parts = (state or "").split("~")
    if len(parts) != 3 or not parts[0] or not parts[1]:
        return None
    if not hmac.compare_digest(sign_state(parts[0], parts[1]), state):
        return None
    return parts[0], parts[1]


# --------------------------------------------------------------------------
# Graph API client
# --------------------------------------------------------------------------
class MetaAPIError(Exception):
    """A Graph API failure. Carries only codes, never tokens or message text."""

    def __init__(self, code: int | None, subcode: int | None, status: int, kind: str | None = None) -> None:
        self.code = code
        self.subcode = subcode
        self.status = status
        self.kind = kind
        super().__init__(f"Meta API error code={code} subcode={subcode} status={status} type={kind}")

    @property
    def token_invalid(self) -> bool:
        return self.code == 190

    @property
    def unreachable(self) -> bool:
        return self.code in UNREACHABLE_CODES or self.subcode in UNREACHABLE_SUBCODES


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


async def graph_request(
    method: str,
    path: str,
    *,
    token: str | None = None,
    params: dict[str, Any] | None = None,
    data: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Call the Graph API with retries for transient errors.

    POST bodies are form-encoded (as in Meta's Instagram Send API examples) and carry the token, so
    tokens stay out of URLs. GET/DELETE put the token in the query string (httpx INFO logging is off).
    """
    url = f"{GRAPH_BASE}/{graph_version()}/{path.lstrip('/')}"
    query = {k: v for k, v in (params or {}).items() if v is not None}
    form = {k: v for k, v in (data or {}).items() if v is not None} if data is not None else None
    if token:
        auth = {"access_token": token, "appsecret_proof": appsecret_proof(token)}
        if method.upper() == "POST":
            form = {**(form or {}), **auth}
        else:
            query.update(auth)
    attempts = 3
    for attempt in range(attempts):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.request(method.upper(), url, params=query or None, data=form)
        except httpx.HTTPError as exc:
            if attempt < attempts - 1:
                await asyncio.sleep(RETRY_BASE_DELAY * (2 ** attempt))
                continue
            raise MetaAPIError(None, None, 0, type(exc).__name__) from None
        try:
            body = response.json()
        except ValueError:
            body = {}
        if not isinstance(body, dict):
            body = {"data": body}
        error = body.get("error") if isinstance(body.get("error"), dict) else None
        if response.status_code < 400 and error is None:
            return body
        error = error or {}
        code = _int_or_none(error.get("code"))
        subcode = _int_or_none(error.get("error_subcode"))
        retryable = response.status_code >= 500 or code in RETRYABLE_CODES or bool(error.get("is_transient"))
        if retryable and attempt < attempts - 1:
            await asyncio.sleep(RETRY_BASE_DELAY * (2 ** attempt))
            continue
        raise MetaAPIError(code, subcode, response.status_code, str(error.get("type") or "") or None)
    raise MetaAPIError(None, None, 0, "exhausted")  # pragma: no cover


async def send_message(
    page_id: str,
    page_token: str,
    recipient: dict[str, str],
    message: dict[str, Any],
    *,
    messaging_type: str | None = "RESPONSE",
    tag: str | None = None,
) -> str | None:
    """Send API. Returns Meta's message id."""
    data: dict[str, Any] = {
        "recipient": json.dumps(recipient, separators=(",", ":")),
        "message": json.dumps(message, ensure_ascii=False, separators=(",", ":")),
    }
    if messaging_type:
        data["messaging_type"] = messaging_type
    if tag:
        data["tag"] = tag
    body = await graph_request("POST", f"{page_id}/messages", token=page_token, data=data)
    mid = body.get("message_id")
    return str(mid) if mid else None


async def send_sender_action(page_id: str, page_token: str, user_id: str, action: str) -> None:
    await graph_request(
        "POST", f"{page_id}/messages", token=page_token,
        data={"recipient": json.dumps({"id": user_id}), "sender_action": action},
    )


async def subscribe_page(page_id: str, page_token: str) -> None:
    await graph_request(
        "POST", f"{page_id}/subscribed_apps", token=page_token,
        data={"subscribed_fields": PAGE_SUBSCRIBED_FIELDS},
    )


async def unsubscribe_page(page_id: str, page_token: str) -> None:
    await graph_request("DELETE", f"{page_id}/subscribed_apps", token=page_token)


def login_url(state: str, redirect_uri: str) -> str:
    params: dict[str, str] = {
        "client_id": app_id(),
        "redirect_uri": redirect_uri,
        "state": state,
        "response_type": "code",
    }
    if config_id():
        params["config_id"] = config_id()  # Facebook Login for Business configuration
        params["override_default_response_type"] = "true"
    else:
        params["scope"] = DEFAULT_SCOPES
    return f"https://www.facebook.com/{graph_version()}/dialog/oauth?{urlencode(params)}"


async def exchange_code(code: str, redirect_uri: str) -> str:
    body = await graph_request(
        "GET", "oauth/access_token",
        params={"client_id": app_id(), "client_secret": app_secret(), "redirect_uri": redirect_uri, "code": code},
    )
    token = str(body.get("access_token") or "")
    if not token:
        raise MetaAPIError(None, None, 200, "no_access_token")
    return token


async def long_lived_user_token(token: str) -> str:
    """Exchange a short-lived user token for a ~60 day one. Keeps the original if Meta refuses
    (for example for a business system-user token, which does not expire)."""
    try:
        body = await graph_request(
            "GET", "oauth/access_token",
            params={"grant_type": "fb_exchange_token", "client_id": app_id(),
                    "client_secret": app_secret(), "fb_exchange_token": token},
        )
    except MetaAPIError as exc:
        logger.info("Long-lived token exchange skipped (%s)", exc)
        return token
    return str(body.get("access_token") or token)


async def fetch_me(token: str) -> str:
    body = await graph_request("GET", "me", token=token, params={"fields": "id"})
    return str(body.get("id") or "")


async def fetch_pages(token: str) -> list[dict[str, Any]]:
    body = await graph_request(
        "GET", "me/accounts", token=token,
        params={"fields": "id,name,access_token,tasks,instagram_business_account{id,username}", "limit": 100},
    )
    pages = body.get("data")
    return [p for p in pages if isinstance(p, dict) and p.get("id") and p.get("access_token")] if isinstance(pages, list) else []


# --------------------------------------------------------------------------
# Formatting agent replies for Messenger / Instagram
# --------------------------------------------------------------------------
_MD_LINK = re.compile(r"\[([^\]]{1,200})\]\((https?://[^\s)]+)\)")
_MD_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1")
_MD_HEADING = re.compile(r"^#{1,6}\s+", re.MULTILINE)


def flatten_markdown(text: str) -> str:
    """Messenger and Instagram show plain text: turn [label](url) into 'label: url', drop ** and #."""

    def link(match: "re.Match[str]") -> str:
        label, url = match.group(1).strip(), match.group(2)
        return url if label == url else f"{label}: {url}"

    text = _MD_LINK.sub(link, text or "")
    text = _MD_EMPHASIS.sub(r"\2", text)
    text = _MD_HEADING.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _size(text: str, channel: str) -> int:
    return len(text.encode("utf-8")) if channel == "instagram" else len(text)


def _limit(channel: str) -> int:
    return INSTAGRAM_TEXT_LIMIT_BYTES if channel == "instagram" else MESSENGER_TEXT_LIMIT


def _hard_cut(text: str, channel: str, limit: int) -> tuple[str, str]:
    """Longest prefix that fits, never cutting a UTF-8 character in half."""
    if channel != "instagram":
        return text[:limit], text[limit:]
    cut = text.encode("utf-8")[:limit].decode("utf-8", errors="ignore")
    return cut, text[len(cut):]


def split_text(text: str, channel: str, max_parts: int = MAX_TEXT_PARTS) -> list[str]:
    """Split a reply into messages that fit the channel limit (Messenger: 2000 characters,
    Instagram: 1000 UTF-8 bytes), preferring paragraph, line, sentence, then word boundaries."""
    text = (text or "").strip()
    if not text:
        return []
    limit = _limit(channel)
    parts: list[str] = []
    rest = text
    while rest and len(parts) < max_parts:
        if _size(rest, channel) <= limit:
            parts.append(rest)
            rest = ""
            break
        window, _ = _hard_cut(rest, channel, limit)
        cut = -1
        for separator in ("\n\n", "\n", ". ", "! ", "? ", "。", " "):
            index = window.rfind(separator)
            if index > len(window) // 3:
                cut = index + len(separator)
                break
        if cut <= 0:
            cut = len(window)
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:  # too long even for max_parts: end the last part with an ellipsis
        last = parts[-1]
        while _size(last + " …", channel) > limit:
            last = last[:-1]
        parts[-1] = last.rstrip() + " …"
    return [p for p in parts if p]


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _https(url: Any) -> str | None:
    value = str(url or "").strip()
    return value if value.startswith("https://") and len(value) <= 2000 else None


def product_template(products: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Agent product cards -> one generic template (carousel). None when there is nothing to show."""
    elements: list[dict[str, Any]] = []
    for card in products[:MAX_TEMPLATE_ELEMENTS]:
        variants = [v for v in (card.get("variants") or []) if isinstance(v, dict) and _https(v.get("url"))]
        if not card.get("title") or not variants:
            continue
        first = variants[0]
        prices = list(dict.fromkeys(str(v.get("price") or "") for v in variants if v.get("price")))
        names = [str(v.get("title")) for v in variants if v.get("title") and v.get("title") != "Standard"]
        subtitle = " · ".join(filter(None, [
            " / ".join(prices[:2]),
            ", ".join(names[:4]) + (" …" if len(names) > 4 else ""),
        ])) or "In stock"
        buttons: list[dict[str, str]] = []
        if len(variants) == 1:
            buttons.append({"type": "web_url", "url": str(first["url"]), "title": "Buy now"})
            if _https(first.get("add_url")):
                buttons.append({"type": "web_url", "url": str(first["add_url"]), "title": "Add to cart"})
        else:
            for variant in variants[:3]:
                label = _clip(f"Buy {variant.get('title') or ''}".strip(), BUTTON_TITLE_LIMIT)
                buttons.append({"type": "web_url", "url": str(variant["url"]), "title": label})
        element: dict[str, Any] = {
            "title": _clip(card["title"], TEMPLATE_TEXT_LIMIT),
            "subtitle": _clip(subtitle, TEMPLATE_TEXT_LIMIT),
            "default_action": {"type": "web_url", "url": str(first["url"])},
            "buttons": buttons[:3],
        }
        image = _https(card.get("image"))
        if image:
            element["image_url"] = image
        elements.append(element)
    if not elements:
        return None
    return {"attachment": {"type": "template", "payload": {"template_type": "generic", "elements": elements}}}


def confirmation_quick_replies(labels: dict[str, str] | None) -> list[dict[str, str]]:
    yes = (labels or {}).get("yes") or "Yes"
    no = (labels or {}).get("no") or "No"
    return [
        {"content_type": "text", "title": _clip(yes, QUICK_REPLY_TITLE_LIMIT), "payload": YES_PAYLOAD},
        {"content_type": "text", "title": _clip(no, QUICK_REPLY_TITLE_LIMIT), "payload": NO_PAYLOAD},
    ]


def disclosure_text(brand: str) -> str:
    name = _clip(brand or "this store", 60)
    return f"Hi! I'm {name}'s AI assistant. Type \"human\" anytime to reach our team."


def build_outbound(
    reply: str,
    products: list[dict[str, Any]],
    channel: str,
    *,
    requires_confirmation: bool = False,
    confirm_labels: dict[str, str] | None = None,
    disclosure: str | None = None,
) -> list[dict[str, Any]]:
    """The list of Send API `message` objects for one agent turn, in sending order."""
    text = flatten_markdown(reply)
    if disclosure:
        text = f"{disclosure}\n\n{text}" if text else disclosure
    messages: list[dict[str, Any]] = [{"text": part} for part in split_text(text, channel)]
    if requires_confirmation:
        if not messages:
            messages.append({"text": "Please confirm."})
        messages[-1]["quick_replies"] = confirmation_quick_replies(confirm_labels)
        return messages
    template = product_template(products or [])
    if template:
        messages.append(template)
    return messages


def comment_matches(text: str, keywords: str | None) -> bool:
    """True when a comment asks something a DM can answer (price, link, size, ...)."""
    words = [k.strip().lower() for k in (keywords or DEFAULT_COMMENT_KEYWORDS).split(",") if k.strip()]
    lowered = " " + re.sub(r"[^\w\s?]", " ", (text or "").lower()) + " "
    for word in words:
        if word == "?" and "?" in lowered:
            return True
        if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", lowered):
            return True
    return False


def comment_reply_text(tenant: dict[str, Any], name: str | None) -> str:
    custom = " ".join(str(tenant.get("comment_dm_message") or "").split())
    if custom:
        return custom[:640]
    brand = _clip(tenant.get("brand_name") or "our store", 60)
    first = _clip((name or "").split(" ")[0], 30)
    greeting = f"Hi {first}!" if first else "Hi!"
    return (
        f"{greeting} Thanks for your comment. I'm {brand}'s AI assistant: reply here with any question "
        "about price, sizes, stock or delivery and I'll help right away."
    )


def reply_window(last_inbound_at: datetime | None, now: datetime | None = None) -> str:
    """'standard' (< 24 h), 'human_agent' (24 h to 7 days) or 'closed' for a merchant reply."""
    if last_inbound_at is None:
        return "closed"
    current = now or datetime.now(timezone.utc)
    if last_inbound_at.tzinfo is None:
        last_inbound_at = last_inbound_at.replace(tzinfo=timezone.utc)
    age = current - last_inbound_at
    if age < STANDARD_WINDOW:
        return "standard"
    if age < HUMAN_AGENT_WINDOW:
        return "human_agent"
    return "closed"


# --------------------------------------------------------------------------
# Webhook parsing
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SocialEvent:
    kind: str          # message | postback | echo | deleted | comment
    channel: str       # messenger | instagram
    account_id: str    # entry.id: Page id (messenger) or Instagram account id (instagram)
    user_id: str = ""  # the customer (PSID / IGSID); for echoes the recipient
    mid: str = ""
    text: str = ""
    quick_reply: str = ""
    has_attachments: bool = False
    app_id: str = ""
    timestamp: int = 0
    comment_id: str = ""
    commenter_name: str = ""


def _messaging_event(channel: str, account_id: str, item: dict[str, Any]) -> SocialEvent | None:
    sender = str((item.get("sender") or {}).get("id") or "")
    recipient = str((item.get("recipient") or {}).get("id") or "")
    timestamp = _int_or_none(item.get("timestamp")) or 0
    message = item.get("message")
    if isinstance(message, dict):
        mid = str(message.get("mid") or "")
        if message.get("is_echo"):
            return SocialEvent("echo", channel, account_id, user_id=recipient, mid=mid,
                               text=str(message.get("text") or ""), app_id=str(message.get("app_id") or ""),
                               timestamp=timestamp)
        if sender and sender == account_id:  # our own account, not an echo flag (defensive)
            return None
        if message.get("is_deleted"):
            return SocialEvent("deleted", channel, account_id, user_id=sender, mid=mid, timestamp=timestamp)
        quick = message.get("quick_reply") if isinstance(message.get("quick_reply"), dict) else {}
        return SocialEvent(
            "message", channel, account_id, user_id=sender, mid=mid,
            text=str(message.get("text") or ""), quick_reply=str(quick.get("payload") or ""),
            has_attachments=bool(message.get("attachments")) or bool(message.get("is_unsupported")),
            timestamp=timestamp,
        )
    postback = item.get("postback")
    if isinstance(postback, dict) and sender and sender != account_id:
        mid = str(postback.get("mid") or "")
        if not mid:
            raw = f"{sender}:{timestamp}:{postback.get('payload')}".encode("utf-8")
            mid = "pb-" + hashlib.sha256(raw).hexdigest()[:32]
        return SocialEvent("postback", channel, account_id, user_id=sender, mid=mid,
                           text=str(postback.get("title") or postback.get("payload") or ""),
                           quick_reply=str(postback.get("payload") or ""), timestamp=timestamp)
    return None  # reads, deliveries, reactions, referrals, optins: nothing to answer


def _comment_event(channel: str, account_id: str, change: dict[str, Any]) -> SocialEvent | None:
    field_name = change.get("field")
    value = change.get("value") if isinstance(change.get("value"), dict) else {}
    author = value.get("from") if isinstance(value.get("from"), dict) else {}
    author_id = str(author.get("id") or "")
    if channel == "instagram" and field_name == "comments":
        comment_id, text, name = str(value.get("id") or ""), str(value.get("text") or ""), str(author.get("username") or "")
    elif channel == "messenger" and field_name == "feed":
        if value.get("item") != "comment" or value.get("verb") != "add":
            return None
        comment_id, text, name = str(value.get("comment_id") or ""), str(value.get("message") or ""), str(author.get("name") or "")
    else:
        return None
    if not comment_id or not author_id or author_id == account_id:
        return None
    return SocialEvent("comment", channel, account_id, user_id=author_id, text=text,
                       comment_id=comment_id, commenter_name=name)


def parse_webhook(payload: Any) -> list[SocialEvent]:
    """Flatten a Meta webhook body into events. Unknown shapes are skipped, never raised."""
    if not isinstance(payload, dict):
        return []
    channel = {"page": "messenger", "instagram": "instagram"}.get(str(payload.get("object") or ""))
    if channel is None:
        return []
    events: list[SocialEvent] = []
    for entry in payload.get("entry") or []:
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        account_id = str(entry["id"])
        for item in entry.get("messaging") or []:  # 'standby' (another app owns the thread) is ignored
            if isinstance(item, dict):
                event = _messaging_event(channel, account_id, item)
                if event:
                    events.append(event)
        for change in entry.get("changes") or []:
            if isinstance(change, dict):
                event = _comment_event(channel, account_id, change)
                if event:
                    events.append(event)
    return events


# --------------------------------------------------------------------------
# Processing
# --------------------------------------------------------------------------
TurnRunner = Callable[..., Awaitable[Any]]


@dataclass
class SocialContext:
    """What the processor needs from the web app (injected by main.py)."""

    pool: Any
    graph: Any
    run_turn: TurnRunner                                   # main.run_agent_turn
    turn_error: type[Exception]                            # main.AgentTurnError
    sync_checkpoint: Callable[..., Awaitable[bool]]        # main._sync_checkpoint
    remove_message: Callable[..., Awaitable[None]]         # main._remove_checkpoint_message
    allow_sender: Callable[[str], bool]                    # per-sender rate limit


async def _account_and_tenant(ctx: SocialContext, event: SocialEvent) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if event.channel == "instagram":
        account = await database.get_social_account(ctx.pool, ig_user_id=event.account_id)
    else:
        account = await database.get_social_account(ctx.pool, page_id=event.account_id)
    if not account or not account.get("page_token"):
        return None
    tenant = await database.get_tenant(ctx.pool, account["shop_domain"])
    if not tenant or not tenant.get("is_active") or tenant.get("is_demo"):
        return None
    return account, tenant


async def _send(
    ctx: SocialContext,
    account: dict[str, Any],
    recipient: dict[str, str],
    message: dict[str, Any],
    **kwargs: Any,
) -> str | None:
    """Send one message and remember its id so the echo is recognised as ours."""
    try:
        mid = await send_message(account["page_id"], account["page_token"], recipient, message, **kwargs)
    except MetaAPIError as exc:
        if exc.token_invalid:
            await database.mark_social_account_error(ctx.pool, account["page_id"], "Access was revoked or expired. Reconnect this account.")
        raise
    if mid:
        await database.claim_meta_event(ctx.pool, f"out:{mid}")
    return mid


def _answer_text(event: SocialEvent) -> str:
    if event.quick_reply == YES_PAYLOAD:
        return "yes"
    if event.quick_reply == NO_PAYLOAD:
        return "no"
    return " ".join(event.text.split()) if event.kind == "postback" else event.text.strip()


async def _handle_message(ctx: SocialContext, event: SocialEvent, account: dict[str, Any], tenant: dict[str, Any]) -> None:
    if not event.mid or not event.user_id:
        return
    if not await database.claim_meta_event(ctx.pool, f"in:{event.mid}"):
        return  # Meta retry or duplicate delivery
    if tenant.get("social_ai_enabled") is False:
        return
    shop = tenant["shop_domain"]
    user_hash = database.social_user_hash(event.channel, account["page_id"], event.user_id)
    if not ctx.allow_sender(f"social:{shop}:{user_hash}"):
        logger.warning("Social sender rate limit hit for %s (%s)", shop, event.channel)
        return
    conversation = await database.get_or_create_social_conversation(
        ctx.pool, shop, event.channel, account["page_id"], event.user_id
    )
    conversation_id = str(conversation["conversation_id"])
    await database.touch_social_inbound(ctx.pool, shop, conversation_id)
    recipient = {"id": event.user_id}
    text = _answer_text(event)[:2000]

    # Human takeover is checked here (not only inside the turn) so the stored message keeps its Meta id,
    # which is needed if the customer later unsends it.
    if not conversation["created"] and await database.is_human_takeover(ctx.pool, shop, conversation_id):
        body = text or "[attachment]"
        try:
            stored = await database.add_chat_message(ctx.pool, shop, conversation_id, "shopper", body)
            await database.set_chat_message_mid(ctx.pool, int(stored["id"]), event.mid)
        except LookupError:
            pass
        await ctx.sync_checkpoint(ctx.graph, shop, conversation_id, HumanMessage(content=body, id=f"meta:{event.mid}"))
        return

    disclosed_at = conversation.get("ai_disclosed_at")
    if isinstance(disclosed_at, datetime) and disclosed_at.tzinfo is None:
        disclosed_at = disclosed_at.replace(tzinfo=timezone.utc)
    disclose = not isinstance(disclosed_at, datetime) or datetime.now(timezone.utc) - disclosed_at > DISCLOSURE_REFRESH
    disclosure = disclosure_text(str(tenant.get("brand_name") or "")) if disclose else None

    if not text:  # attachment-only, sticker, unsupported media
        outbound = build_outbound(ATTACHMENT_REPLY if event.has_attachments else "", [], event.channel,
                                  disclosure=disclosure)
    else:
        try:
            await send_sender_action(account["page_id"], account["page_token"], event.user_id, "typing_on")
        except MetaAPIError:
            pass  # cosmetic only
        try:
            turn = await ctx.run_turn(
                ctx.pool, ctx.graph,
                tenant=tenant,
                conversation_id=conversation_id,
                message=text,
                logged_in_customer_id=None,  # social users are never verified customers: order tools ask for email/phone
                client_key=database.keyed_hash(f"{event.channel}:{user_hash}", "lookup-ip"),
                existing_conversation=not conversation["created"],
                new_conversation=bool(conversation["created"]),
                message_id=f"meta:{event.mid}",
                error_source="social",
            )
        except ctx.turn_error:
            turn = None
        if turn is None:
            outbound = build_outbound(SOCIAL_FALLBACK_REPLY, [], event.channel)
            disclosure = None
        elif turn.human_takeover:
            return
        else:
            outbound = build_outbound(
                turn.reply, turn.products, event.channel,
                requires_confirmation=turn.requires_confirmation,
                confirm_labels=turn.confirm_labels,
                disclosure=disclosure,
            )
    sent_any = False
    for message in outbound:
        try:
            await _send(ctx, account, recipient, message)
            sent_any = True
        except MetaAPIError as exc:
            if not exc.unreachable:
                logger.warning("Could not send a %s reply for %s: %s", event.channel, shop, exc)
                await database.record_error(ctx.pool, shop, "social_send", "MetaAPIError", str(exc))
            break
    if sent_any and disclosure:
        await database.set_ai_disclosed(ctx.pool, shop, conversation_id, True)


async def _handle_echo(ctx: SocialContext, event: SocialEvent, account: dict[str, Any], tenant: dict[str, Any]) -> None:
    """Our own sends come back as echoes; anything else was typed by a person in Meta's inbox."""
    if event.app_id and event.app_id == app_id():
        return
    if event.mid and await database.meta_event_seen(ctx.pool, f"out:{event.mid}"):
        return
    if not event.app_id and ECHO_GRACE_SECONDS > 0:  # Instagram echoes may race our own send bookkeeping
        await asyncio.sleep(ECHO_GRACE_SECONDS)
        if event.mid and await database.meta_event_seen(ctx.pool, f"out:{event.mid}"):
            return
    if not event.user_id or (event.mid and not await database.claim_meta_event(ctx.pool, f"echo:{event.mid}")):
        return
    shop = tenant["shop_domain"]
    conversation_id = await database.find_social_conversation(
        ctx.pool, shop, event.channel, account["page_id"], event.user_id
    )
    if not conversation_id:
        return
    await database.set_human_takeover(ctx.pool, shop, conversation_id, True)
    body = event.text.strip() or SENT_FROM_META_INBOX
    try:
        await database.add_chat_message(ctx.pool, shop, conversation_id, "merchant", body)
    except LookupError:
        return
    await ctx.sync_checkpoint(ctx.graph, shop, conversation_id, AIMessage(content=f"[Support Team]: {body}"))


async def _handle_deleted(ctx: SocialContext, event: SocialEvent, account: dict[str, Any], tenant: dict[str, Any]) -> None:
    """The customer unsent a message: Meta requires us to delete it."""
    if not event.mid or not await database.claim_meta_event(ctx.pool, f"del:{event.mid}"):
        return
    shop = tenant["shop_domain"]
    await database.delete_chat_messages_by_mid(ctx.pool, shop, event.mid)
    conversation_id = await database.find_social_conversation(
        ctx.pool, shop, event.channel, account["page_id"], event.user_id
    )
    if conversation_id:
        await ctx.remove_message(ctx.graph, shop, conversation_id, f"meta:{event.mid}")


async def _handle_comment(ctx: SocialContext, event: SocialEvent, account: dict[str, Any], tenant: dict[str, Any]) -> None:
    if not tenant.get("comment_dm_enabled"):
        return
    own_ids = {account.get("page_id"), account.get("ig_user_id")}
    if event.user_id in own_ids:
        return
    if not comment_matches(event.text, tenant.get("comment_dm_keywords")):
        return
    key = f"pr:{event.comment_id}"
    if not await database.claim_meta_event(ctx.pool, key):
        return  # at most one private reply per comment
    try:
        await _send(ctx, account, {"comment_id": event.comment_id},
                    {"text": comment_reply_text(tenant, event.commenter_name)}, messaging_type=None)
    except MetaAPIError as exc:
        if not exc.unreachable:
            logger.warning("Private reply failed for %s: %s", tenant["shop_domain"], exc)
            await database.record_error(ctx.pool, tenant["shop_domain"], "social_comment", "MetaAPIError", str(exc))
        # The claim stays: Meta allows one private reply per comment and a retry could double-send.


_HANDLERS = {
    "message": _handle_message,
    "postback": _handle_message,
    "echo": _handle_echo,
    "deleted": _handle_deleted,
    "comment": _handle_comment,
}


async def process_payload(ctx: SocialContext, payload: Any) -> int:
    """Handle every event in a verified webhook body. Never raises. Returns the number of events seen."""
    events = parse_webhook(payload)
    for event in events:
        started = time.monotonic()
        try:
            found = await _account_and_tenant(ctx, event)
            if found is None:
                continue
            await _HANDLERS[event.kind](ctx, event, *found)
        except Exception:  # noqa: BLE001 - one bad event must not drop the rest of the batch
            logger.exception("Social event (%s, %s) failed", event.channel, event.kind)
        finally:
            elapsed = time.monotonic() - started
            if elapsed > 25:
                logger.warning("Slow social reply: %.1fs (%s)", elapsed, event.channel)
    return len(events)
