"""LangChain tools for the Shopify support / sales agent (Admin GraphQL 2026-10).

Security model
--------------
* Tools never accept ``shop_domain``, ``access_token`` or a customer ID from the
  LLM. They are read from trusted runtime state / config / the tenants table.
* Order tools verify ownership (logged-in customer OR order number + email)
  before returning or mutating anything.
* Mutations are gated behind LangGraph ``interrupt()`` confirmation.
"""

import asyncio
import hmac
import logging
import os
import re
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
import smtplib
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
import html
from typing import Annotated, Any
from urllib.parse import quote

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from langgraph.types import interrupt
from psycopg_pool import AsyncConnectionPool

import database

logger = logging.getLogger("shopify_tools")

API_VERSION = "2026-10"
BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0, 4.0)  # 1 attempt + 3 retries
ORDER_NOT_FOUND = "Order not found or the contact details do not match."
THROTTLED_REPLY = (
    "Too many unsuccessful lookups. Please wait about 15 minutes and try again, "
    "or contact the store directly."
)
DEMO_ORDER_REPLY = (
    "This is a demo store, so order lookups and changes are simulated. Once Agentsier is "
    "connected to your own Shopify store, I can check real orders here."
)
DEMO_ORDERS_HINT = (
    "This is a sandbox with three sample orders: #1001 (paid and shipped), #1002 (cash on delivery, "
    "not shipped yet) and #1003 (paid and delivered). Try one of those."
)
UNFULFILLED = "UNFULFILLED"
EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
VARIANT_GID_PATTERN = re.compile(r"^gid://shopify/ProductVariant/(\d+)$")
MAX_TEXT_LENGTH = 4000

_BACKGROUND_TASKS: set["asyncio.Task[None]"] = set()


class ShopifyAPIError(Exception):
    """Shopify returned an error (HTTP, GraphQL, or exhausted throttling)."""


class OrderVerificationError(Exception):
    """Order missing, or the shopper could not prove ownership."""


class ToolContextError(Exception):
    """Trusted runtime context is missing or inconsistent."""


# --------------------------------------------------------------------------
# Central GraphQL client
# --------------------------------------------------------------------------
def _is_throttled(error: Any) -> bool:
    if not isinstance(error, dict):
        return False
    extensions = error.get("extensions") or {}
    return extensions.get("code") == "THROTTLED"


async def shopify_graphql(
    shop_domain: str,
    access_token: str,
    query: str,
    variables: dict[str, Any] | None = None,
    *,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """POST a GraphQL document and return its ``data`` object.

    Leaky-bucket handling: on HTTP 429 or a GraphQL ``THROTTLED`` error, wait
    1s -> 2s -> 4s and retry (initial attempt + 3 retries).
    """
    url = f"https://{shop_domain}/admin/api/{API_VERSION}/graphql.json"
    headers = {
        "X-Shopify-Access-Token": access_token,
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    payload = {"query": query, "variables": variables or {}}

    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(len(BACKOFF_SECONDS) + 1):
            try:
                response = await client.post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                raise ShopifyAPIError(f"Network error: {type(exc).__name__}") from exc

            throttled = False
            if response.status_code == 429:
                throttled = True
            elif response.status_code >= 400:
                raise ShopifyAPIError(f"Shopify HTTP {response.status_code}")
            else:
                try:
                    body = response.json()
                except ValueError as exc:
                    raise ShopifyAPIError("Invalid JSON from Shopify") from exc
                errors = body.get("errors")
                if errors:
                    error_list = errors if isinstance(errors, list) else [errors]
                    if any(_is_throttled(err) for err in error_list):
                        throttled = True
                    else:
                        messages = "; ".join(
                            str(err.get("message", err)) if isinstance(err, dict) else str(err)
                            for err in error_list
                        )
                        raise ShopifyAPIError(f"GraphQL error: {messages[:300]}")
                else:
                    return body.get("data") or {}

            if throttled and attempt < len(BACKOFF_SECONDS):
                await asyncio.sleep(BACKOFF_SECONDS[attempt])
                continue
            break

    raise ShopifyAPIError("Shopify rate limit exceeded after retries")


# --------------------------------------------------------------------------
# Trusted context
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolContext:
    db_pool: AsyncConnectionPool
    shop_domain: str
    conversation_id: str
    tenant: dict[str, Any]
    access_token: str
    logged_in_customer_id: str | None
    client_key: str | None = None  # keyed hash of the shopper's IP, set by the API layer


async def _tool_context(state: dict[str, Any], config: RunnableConfig) -> ToolContext:
    configurable = config.get("configurable") or {}
    db_pool = configurable.get("db_pool")
    shop_domain = state.get("shop_domain")
    conversation_id = state.get("conversation_id")
    if db_pool is None or not shop_domain or not conversation_id:
        raise ToolContextError("Missing trusted runtime context")

    # Defense in depth: the checkpoint thread must belong to this shop.
    thread_id = str(configurable.get("thread_id", ""))
    if thread_id != f"{shop_domain}:{conversation_id}":
        raise ToolContextError("Thread does not match shop/conversation")

    tenant = await database.get_tenant(db_pool, shop_domain)
    if not tenant or not tenant.get("is_active"):
        raise ToolContextError("Store is not active")

    logged_in = state.get("logged_in_customer_id")
    logged_in = str(logged_in) if logged_in and str(logged_in).isdigit() else None
    return ToolContext(
        db_pool=db_pool,
        shop_domain=shop_domain,
        conversation_id=str(conversation_id),
        tenant=tenant,
        access_token=tenant["access_token"],
        logged_in_customer_id=logged_in,
        client_key=str(configurable.get("client_key") or "") or None,
    )


_CONTEXT_ERROR_REPLY = "I can't access this store's support system right now."
_API_ERROR_REPLY = (
    "I couldn't reach the store system just now. Please try again in a moment."
)


# --------------------------------------------------------------------------
# Order ownership: (order number) + (email OR phone) or the signed-in customer
# --------------------------------------------------------------------------
ORDER_QUERY = """
query VerifyOrder($query: String!) {
  orders(first: 5, query: $query) {
    edges {
      node {
        id
        name
        email
        phone
        createdAt
        cancelledAt
        tags
        displayFinancialStatus
        displayFulfillmentStatus
        totalOutstandingSet { shopMoney { amount currencyCode } }
        customer { id firstName lastName }
        billingAddress { firstName lastName phone }
        shippingAddress {
          firstName lastName company phone
          address1 city provinceCode zip countryCode
        }
        lineItems(first: 10) { edges { node { title quantity product { tags } } } }
        fulfillments { status trackingInfo { company number url } }
      }
    }
  }
}
"""


def normalize_phone(value: str | None) -> str:
    """Digits only; a leading 00 international prefix is dropped."""
    digits = re.sub(r"\D", "", value or "")
    return digits[2:] if digits.startswith("00") else digits


def phones_match(supplied: str | None, candidates: list[str | None]) -> bool:
    """Compare the last 10 digits so +92 300 1234567 equals 0300-1234567.

    At least 9 digits must be supplied, so a few trailing digits are never enough.
    """
    wanted = normalize_phone(supplied)
    if len(wanted) < 9:
        return False
    for candidate in candidates:
        other = normalize_phone(candidate)
        digits = min(len(wanted), len(other), 10)
        if digits >= 9 and wanted[-digits:] == other[-digits:]:
            return True
    return False


async def _verify_and_fetch_order(
    shop_domain: str,
    access_token: str,
    order_number: str,
    email: str,
    logged_in_customer_id: str | None = None,
    phone: str = "",
) -> dict[str, Any]:
    """Return the order only if the shopper proves ownership.

    ``order_number`` is reduced to digits (blocks ``*`` wildcard injection) and the name must
    match exactly. Ownership: the email matches (case-insensitive), OR the phone matches, OR the
    App-Proxy-verified logged-in customer owns the order.
    """
    clean_num = re.sub(r"\D", "", order_number or "")
    if not clean_num or len(clean_num) > 12:
        raise OrderVerificationError(ORDER_NOT_FOUND)

    supplied_email = (email or "").strip().lower()
    supplied_phone = normalize_phone(phone)
    logged_in_gid = (
        f"gid://shopify/Customer/{logged_in_customer_id}"
        if logged_in_customer_id and str(logged_in_customer_id).isdigit()
        else None
    )
    if not supplied_email and not supplied_phone and not logged_in_gid:
        raise OrderVerificationError(ORDER_NOT_FOUND)

    data = await shopify_graphql(
        shop_domain,
        access_token,
        ORDER_QUERY,
        {"query": f"name:#{clean_num}"},
    )
    edges = ((data.get("orders") or {}).get("edges")) or []
    for edge in edges:
        order = edge.get("node") or {}
        if str(order.get("name", "")).lstrip("#") != clean_num:
            continue
        order_email = (order.get("email") or "").strip().lower()
        email_ok = bool(supplied_email) and bool(order_email) and hmac.compare_digest(
            supplied_email.encode("utf-8"), order_email.encode("utf-8")
        )
        phone_ok = bool(supplied_phone) and phones_match(
            supplied_phone,
            [
                order.get("phone"),
                (order.get("shippingAddress") or {}).get("phone"),
                (order.get("billingAddress") or {}).get("phone"),
            ],
        )
        customer_gid = (order.get("customer") or {}).get("id")
        customer_ok = bool(logged_in_gid) and customer_gid == logged_in_gid
        if email_ok or phone_ok or customer_ok:
            return order
    raise OrderVerificationError(ORDER_NOT_FOUND)


async def _guarded_lookup(
    ctx: "ToolContext", order_number: str, email: str, phone: str
) -> dict[str, Any]:
    """Order verification with a failed-attempt throttle (5 failures / 15 min per order and per IP)."""
    clean_num = re.sub(r"\D", "", order_number or "")
    subjects = [database.keyed_hash(f"{ctx.shop_domain}:{clean_num}", "lookup-order")]
    if ctx.client_key:
        subjects.append(ctx.client_key)
    if await database.lookup_blocked(ctx.db_pool, ctx.shop_domain, subjects):
        raise OrderVerificationError(THROTTLED_REPLY)
    try:
        return await _verify_and_fetch_order(
            ctx.shop_domain, ctx.access_token, order_number, email,
            ctx.logged_in_customer_id, phone=phone,
        )
    except OrderVerificationError:
        await database.record_lookup_failure(ctx.db_pool, ctx.shop_domain, subjects)
        raise


async def _remember_customer(ctx: "ToolContext", order: dict[str, Any], supplied_email: str) -> None:
    """Link the conversation to the customer's email (as a hash) so GDPR redaction finds it."""
    await database.set_conversation_email_hash(
        ctx.db_pool, ctx.shop_domain, ctx.conversation_id,
        (supplied_email or "").strip() or order.get("email"),
    )


def _is_demo(ctx: "ToolContext") -> bool:
    return bool(ctx.tenant.get("is_demo"))


# Currencies of markets where cash on delivery is common; the demo only plays a COD order for these.
COD_CURRENCIES = frozenset({"PKR", "INR", "BDT", "LKR", "NPR", "AED", "SAR", "EGP"})


def demo_uses_cod(tenant_or_catalog: dict[str, Any]) -> bool:
    """True when the prospect's store sells in a cash-on-delivery market (so #1002 is a COD order)."""
    catalog = tenant_or_catalog.get("demo_catalog", tenant_or_catalog)
    return str((catalog or {}).get("currency") or "").upper() in COD_CURRENCIES


def _demo_order(tenant: dict[str, Any], order_number: str) -> dict[str, Any] | None:
    """A made-up order for the prospect sandbox: #1001 paid and shipped, #1002 cash on delivery and
    not shipped, #1003 paid and delivered. Items come from the prospect's own catalogue."""
    number = re.sub(r"\D", "", str(order_number or ""))
    if number not in {"1001", "1002", "1003"}:
        return None
    products = [
        p for p in ((tenant.get("demo_catalog") or {}).get("products") or []) if isinstance(p, dict)
    ]
    titles = [str(p.get("title") or "").strip() for p in products if str(p.get("title") or "").strip()]
    index = {"1001": 0, "1002": 1, "1003": 2}[number]
    title = titles[index % len(titles)] if titles else "Sample product"
    order: dict[str, Any] = {
        "id": f"gid://shopify/Order/demo{number}",
        "name": f"#{number}",
        "cancelledAt": None,
        "lineItems": {"edges": [{"node": {"quantity": 1, "title": title}}]},
        "shippingAddress": {
            "address1": "12 Sample Street", "city": "Lahore", "provinceCode": "PB",
            "zip": "54000", "countryCode": "PK",
        },
        "fulfillments": [],
    }
    if number == "1001":
        order.update(displayFinancialStatus="PAID", displayFulfillmentStatus="FULFILLED")
        order["fulfillments"] = [{"trackingInfo": [{"company": "Sample Courier", "number": "SC1001PK", "url": None}]}]
    elif number == "1002":
        # Cash on delivery where that is normal (nothing paid yet), a paid card order everywhere else.
        order.update(
            displayFinancialStatus="PENDING" if demo_uses_cod(tenant) else "PAID",
            displayFulfillmentStatus=UNFULFILLED,
        )
    else:
        order.update(displayFinancialStatus="PAID", displayFulfillmentStatus="FULFILLED")
        order["fulfillments"] = [{"trackingInfo": [{"company": "Sample Courier", "number": "SC1003PK", "url": None}]}]
    return order


def cancellation_block_reason(
    order: dict[str, Any], tenant: dict[str, Any], now: datetime | None = None
) -> str | None:
    """Merchant cancellation policy: time window and non-cancellable tags. None = allowed."""
    now = now or datetime.now(timezone.utc)
    window = tenant.get("cancellation_window_hours")
    created = order.get("createdAt")
    if window and int(window) > 0 and created:
        try:
            placed = datetime.fromisoformat(str(created).replace("Z", "+00:00"))
        except ValueError:
            placed = None
        if placed is not None and now - placed > timedelta(hours=int(window)):
            return f"Orders can only be cancelled within {int(window)} hours of being placed."

    blocked = {t.strip().lower() for t in str(tenant.get("non_cancellable_tags") or "").split(",") if t.strip()}
    if blocked:
        tags = {str(t).strip().lower() for t in (order.get("tags") or [])}
        for edge in ((order.get("lineItems") or {}).get("edges")) or []:
            product = (edge.get("node") or {}).get("product") or {}
            tags |= {str(t).strip().lower() for t in (product.get("tags") or [])}
        if blocked & tags:
            return "This order includes items that can't be cancelled (final sale or made to order)."
    return None


def _retention_offer_text(tenant: dict[str, Any]) -> str | None:
    """Save-the-sale message shown before the shopper confirms a cancellation."""
    if not tenant.get("retention_offer_enabled"):
        return None
    message = " ".join(str(tenant.get("retention_offer_message") or "").split())
    message = message or "Before you go, we'd love to keep your order."
    code = " ".join(str(tenant.get("retention_offer_code") or "").split())
    if code:
        message += f" Here's a discount code for you: {code}"
    return message[:500]


def _money(node: dict[str, Any] | None) -> tuple[float, str]:
    shop_money = ((node or {}).get("shopMoney")) or {}
    try:
        amount = float(shop_money.get("amount") or 0)
    except (TypeError, ValueError):
        amount = 0.0
    return amount, str(shop_money.get("currencyCode") or "")


def _format_order(order: dict[str, Any]) -> str:
    lines = [
        f"Order {order['name']}",
        f"Payment status: {order.get('displayFinancialStatus')}",
        f"Fulfillment status: {order.get('displayFulfillmentStatus')}",
    ]
    if order.get("cancelledAt"):
        lines.append("This order has been cancelled.")

    items = [
        f"{(e.get('node') or {}).get('quantity')} x {(e.get('node') or {}).get('title')}"
        for e in ((order.get("lineItems") or {}).get("edges") or [])
    ]
    lines.append("Items: " + ("; ".join(items) if items else "none listed"))

    address = order.get("shippingAddress")
    if address:
        lines.append(
            "Shipping address: "
            f"{address.get('address1')}, {address.get('city')}, "
            f"{address.get('provinceCode') or ''} {address.get('zip')}, "
            f"{address.get('countryCode')}"
        )

    tracking_lines: list[str] = []
    for fulfillment in order.get("fulfillments") or []:
        for info in fulfillment.get("trackingInfo") or []:
            parts = [info.get("company"), info.get("number")]
            label = " ".join(str(p) for p in parts if p) or "Tracking"
            url = info.get("url")
            tracking_lines.append(f"{label}: {url}" if url else label)
    if tracking_lines:
        lines.append("Tracking: " + " | ".join(tracking_lines))
    else:
        lines.append("Tracking: no tracking information available yet.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Merchant alerts (non-blocking)
# --------------------------------------------------------------------------
class AlertConfigError(Exception):
    """A channel is misconfigured; retrying will not help."""


def dashboard_link(tenant: dict[str, Any]) -> str | None:
    """One-click magic link to the merchant's ticket dashboard."""
    app_url = os.environ.get("APP_URL", "").rstrip("/")
    token = tenant.get("dashboard_token")
    if not app_url or not token or not tenant.get("shop_domain"):
        return None
    return f"{app_url}/merchant/{tenant['shop_domain']}?token={quote(str(token), safe='')}"


def _slack_escape(text: str) -> str:
    # Slack mrkdwn: escaping stops customer text from creating links or @channel mentions.
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_webhook_payload(
    url: str,
    ticket_id: int,
    shop_domain: str,
    issue: str,
    customer_email: str | None,
    link: str | None,
    whatsapp_number: str | None = None,
) -> dict[str, Any]:
    """Slack-compatible {"text"} for hooks.slack.com; rich JSON for Discord/Zapier/n8n."""
    headline = f"New support ticket #{ticket_id} for {shop_domain}"
    summary = issue if len(issue) <= 600 else issue[:597] + "..."
    contact = customer_email or "not provided"
    if "hooks.slack.com" in url:
        text = f"*{headline}*\nCustomer: {_slack_escape(contact)}\n{_slack_escape(summary)}"
        if link:
            text += f"\n<{link}|Open Ticket Dashboard>"
        return {"text": text}
    plain = f"{headline}\nCustomer: {contact}\n{summary}"
    if link:
        plain += f"\nOpen Ticket Dashboard: {link}"
    return {
        "text": plain,  # Slack-style consumers
        "content": plain,  # Discord
        "event": "support_ticket",
        "ticket_id": ticket_id,
        "shop_domain": shop_domain,
        "customer_email": customer_email,
        "issue": issue,
        "dashboard_url": link,
        "whatsapp_number": whatsapp_number,
    }


def _smtp_send(message: EmailMessage) -> None:
    host = os.environ["SMTP_HOST"]
    port = int(os.environ.get("SMTP_PORT", "587"))
    with smtplib.SMTP(host, port, timeout=15) as smtp:
        smtp.starttls()
        user = os.environ.get("SMTP_USER")
        if user:
            smtp.login(user, os.environ.get("SMTP_PASSWORD", ""))
        smtp.send_message(message)


def _build_email(
    shop_domain: str,
    to_email: str,
    ticket_id: int,
    issue: str,
    customer_email: str | None,
    link: str | None,
) -> EmailMessage:
    message = EmailMessage()
    message["Subject"] = f"[Support ticket #{ticket_id}] {shop_domain}"
    message["From"] = os.environ.get("SMTP_FROM", "support-agent@localhost")
    message["To"] = to_email
    contact = customer_email or "not provided"
    text = f"Store: {shop_domain}\nTicket: #{ticket_id}\nCustomer email: {contact}\n\n{issue}\n"
    if link:
        text += f"\nOpen Ticket Dashboard: {link}\n"
    message.set_content(text)
    button = (
        f'<p><a href="{html.escape(link, quote=True)}" style="background:#4f46e5;color:#fff;'
        'padding:10px 18px;border-radius:8px;text-decoration:none;font-weight:600">'
        "Open Ticket Dashboard</a></p>"
        if link
        else ""
    )
    message.add_alternative(
        f"<p><strong>New support ticket #{ticket_id}</strong> for {html.escape(shop_domain)}</p>"
        f"<p>Customer email: {html.escape(contact)}</p>"
        f"<blockquote style='white-space:pre-wrap'>{html.escape(issue)}</blockquote>{button}",
        subtype="html",
    )
    return message


async def _post_webhook(url: str, payload: dict[str, Any], *, validate: bool = True) -> None:
    if validate:
        try:
            await asyncio.to_thread(database.validate_webhook_url, url)
        except ValueError as exc:
            raise AlertConfigError(str(exc)) from exc
    # No redirects: a validated public host must not bounce us to an internal address.
    async with httpx.AsyncClient(timeout=10, follow_redirects=False) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()


async def _send_email_alert(message: EmailMessage) -> None:
    if not os.environ.get("SMTP_HOST"):
        raise AlertConfigError("SMTP_HOST is not configured")
    await asyncio.to_thread(_smtp_send, message)


async def _retry(label: str, factory: Any, attempts: int = 3) -> str | None:
    """Run an alert channel with up to 2 retries (1s, then 2s backoff).

    Never raises. Returns None on success, or a short error string.
    """
    for attempt in range(attempts):
        try:
            await factory()
            return None
        except AlertConfigError as exc:
            logger.warning("Alert channel %s skipped: %s", label, exc)
            return f"{label}: {exc}"
        except Exception as exc:  # noqa: BLE001 - alerts must never break a chat turn
            if attempt == attempts - 1:
                logger.exception("Alert channel %s failed after %d attempts", label, attempts)
                return f"{label}: {type(exc).__name__}"
            await asyncio.sleep(2**attempt)
    return f"{label}: failed"


async def _deliver_alerts(
    tenant: dict[str, Any],
    ticket_id: int,
    issue: str,
    customer_email: str | None,
    db_pool: Any = None,
) -> None:
    shop_domain = tenant["shop_domain"]
    link = dashboard_link(tenant)
    jobs: list[Any] = []

    to_email = tenant.get("escalation_email")
    if to_email:
        message = _build_email(shop_domain, to_email, ticket_id, issue, customer_email, link)
        jobs.append(_retry("email", lambda: _send_email_alert(message)))

    webhook_url = tenant.get("webhook_url")
    if webhook_url:
        payload = build_webhook_payload(
            webhook_url, ticket_id, shop_domain, issue, customer_email, link,
            tenant.get("whatsapp_number"),
        )
        jobs.append(_retry("store-webhook", lambda: _post_webhook(webhook_url, payload)))

    operator_url = os.environ.get("ESCALATION_WEBHOOK_URL")  # optional copy for you, the operator
    if operator_url:
        operator_payload = build_webhook_payload(
            operator_url, ticket_id, shop_domain, issue, customer_email, link
        )
        jobs.append(
            _retry("operator-webhook", lambda: _post_webhook(operator_url, operator_payload, validate=False))
        )

    if not jobs:
        logger.warning(
            "Ticket #%s for %s has no alert channel; it is visible in the dashboard only",
            ticket_id, shop_domain,
        )
        if db_pool is not None:
            await database.mark_ticket_alert(db_pool, ticket_id, False, "no alert channel configured")
        return

    results = await asyncio.gather(*jobs)
    errors = [r for r in results if r]
    if db_pool is not None:
        # "sent" means at least one channel delivered; errors list any channel that did not.
        await database.mark_ticket_alert(
            db_pool, ticket_id, len(errors) < len(jobs), "; ".join(errors) or None
        )


def _schedule_alert(
    tenant: dict[str, Any],
    ticket_id: int,
    issue: str,
    customer_email: str | None,
    db_pool: Any = None,
) -> None:
    """Fire-and-forget: email + webhook alerts run in parallel after the reply is sent."""
    task = asyncio.create_task(_deliver_alerts(tenant, ticket_id, issue, customer_email, db_pool))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------
@tool
async def fetch_order(
    order_number: str,
    email: str,
    phone: str,
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> str:
    """Look up an order's status, items, shipping address and tracking links.

    Provide the order number plus EITHER the email used at checkout OR the phone number on the
    order (pass an empty string for the one not given). If the shopper is logged in to their
    store account, pass empty strings for both.
    """
    try:
        ctx = await _tool_context(state, config)
        if _is_demo(ctx):
            demo = _demo_order(ctx.tenant, order_number)
            return (
                _format_order(demo) + "\n(Sandbox sample order: nothing here is real.)"
                if demo else DEMO_ORDERS_HINT
            )
        order = await _guarded_lookup(ctx, order_number, email, phone)
        await _remember_customer(ctx, order, email)
        return _format_order(order)
    except OrderVerificationError as exc:
        return str(exc)
    except ToolContextError:
        return _CONTEXT_ERROR_REPLY
    except ShopifyAPIError:
        logger.exception("fetch_order failed")
        return _API_ERROR_REPLY


_CANCEL_BODY = """
    jobResult: job { id done }
    orderCancelUserErrors { field message code }
    userErrors { field message }
  }
}
"""
# Paid orders refund to the original payment method. Unpaid orders (Cash on Delivery,
# payment pending) have nothing to refund, so refundMethod is omitted.
CANCEL_MUTATION_WITH_REFUND = (
    """
mutation CancelOrder($orderId: ID!) {
  orderCancel(
    orderId: $orderId
    reason: CUSTOMER
    restock: true
    notifyCustomer: true
    refundMethod: { originalPaymentMethodsRefund: true }
  ) {"""
    + _CANCEL_BODY
)
CANCEL_MUTATION_NO_REFUND = (
    """
mutation CancelOrder($orderId: ID!) {
  orderCancel(
    orderId: $orderId
    reason: CUSTOMER
    restock: true
    notifyCustomer: true
  ) {"""
    + _CANCEL_BODY
)
REFUNDABLE_STATUSES = frozenset({"PAID", "PARTIALLY_PAID", "PARTIALLY_REFUNDED"})

JOB_QUERY = """
query CancelJob($id: ID!) {
  job(id: $id) { id done }
}
"""
ORDER_STATE_QUERY = """
query OrderState($id: ID!) {
  order(id: $id) { id cancelledAt displayFinancialStatus }
}
"""


async def _await_cancellation(ctx: ToolContext, job_id: str | None, order_gid: str) -> str:
    """orderCancel is an async job. Returns 'cancelled', 'pending' or 'failed'."""
    done = job_id is None
    for _ in range(4):
        if job_id is not None:
            try:
                data = await shopify_graphql(ctx.shop_domain, ctx.access_token, JOB_QUERY, {"id": job_id})
                done = bool((data.get("job") or {}).get("done"))
            except ShopifyAPIError:
                done = False
        if done:
            break
        await asyncio.sleep(1.0)
    try:
        data = await shopify_graphql(ctx.shop_domain, ctx.access_token, ORDER_STATE_QUERY, {"id": order_gid})
    except ShopifyAPIError:
        return "pending"
    if (data.get("order") or {}).get("cancelledAt"):
        return "cancelled"
    return "failed" if done else "pending"


@tool
async def cancel_order(
    order_number: str,
    email: str,
    phone: str,
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> str:
    """Cancel an UNFULFILLED order after the shopper confirms.

    Provide the order number plus EITHER the checkout email OR the order's phone number (empty
    string for the one not given; both empty if the shopper is logged in). The shopper is asked to
    confirm before anything is cancelled, and store rules (time window, final-sale items) apply.
    """
    try:
        ctx = await _tool_context(state, config)
        if _is_demo(ctx):
            demo = _demo_order(ctx.tenant, order_number)
            if demo is None:
                return DEMO_ORDERS_HINT
            if demo["displayFulfillmentStatus"] != UNFULFILLED:
                return (
                    f"Order {demo['name']} is {demo['displayFulfillmentStatus']} "
                    "and can no longer be cancelled automatically. "
                    "I can log a support ticket for the team instead."
                )
            approved = interrupt(
                {
                    "type": "confirm_cancel",
                    "order_name": demo["name"],
                    "message": f"Please confirm: do you want me to cancel order {demo['name']}? "
                    "(Sandbox: no real order will change.)",
                    "retention_offer": False,
                    "yes_label": "Confirm Cancellation",
                    "no_label": "Keep Order",
                }
            )
            if not approved:
                return "Cancellation aborted by customer. The sample order is unchanged."
            paid = demo["displayFinancialStatus"] == "PAID"
            return (
                f"Order {demo['name']} has been cancelled in this sandbox. "
                + (
                    "The payment would be refunded to the original payment method. "
                    if paid else "No payment had been taken, so there is nothing to refund. "
                )
                + "On a real store, the merchant is alerted to restock the items and the shopper "
                "gets a cancellation email."
            )
        if not ctx.tenant.get("allow_auto_cancel"):
            return (
                "This store doesn't allow automatic cancellations. "
                "I can log a support ticket so the team can help."
            )

        order = await _guarded_lookup(ctx, order_number, email, phone)
        await _remember_customer(ctx, order, email)
        if order.get("cancelledAt"):
            return f"Order {order['name']} has already been cancelled."
        if order.get("displayFulfillmentStatus") != UNFULFILLED:
            return (
                f"Order {order['name']} is {order.get('displayFulfillmentStatus')} "
                "and can no longer be cancelled automatically. "
                "I can log a support ticket for the team instead."
            )
        blocked = cancellation_block_reason(order, ctx.tenant)
        if blocked:
            return f"{blocked} I can log a support ticket so the team can help."

        offer = _retention_offer_text(ctx.tenant)
        if offer:
            prompt = f"{offer}\n\nDo you still want me to cancel order {order['name']}?"
            yes_label, no_label = "Yes, cancel my order", "No, keep my order"
        else:
            prompt = f"Please confirm: do you want me to cancel order {order['name']}?"
            yes_label, no_label = "Yes, confirm", "No, cancel"
        approved = interrupt(
            {
                "type": "confirm_cancel",
                "order_name": order["name"],
                "message": prompt,
                "retention_offer": bool(offer),
                "yes_label": yes_label,
                "no_label": no_label,
            }
        )
        if offer:  # runs once, after the shopper answered
            await database.bump_usage(
                ctx.db_pool, ctx.shop_domain,
                retention_offers_shown=1, retention_saves=0 if approved else 1,
            )
        if not approved:
            return "Cancellation aborted by customer." + (" Your order is unchanged." if offer else "")

        fresh = await _verify_and_fetch_order(
            ctx.shop_domain, ctx.access_token, order_number, email,
            ctx.logged_in_customer_id, phone=phone,
        )
        if (
            fresh.get("cancelledAt")
            or fresh.get("displayFulfillmentStatus") != UNFULFILLED
            or cancellation_block_reason(fresh, ctx.tenant)
        ):
            return (
                f"Order {fresh['name']} changed status while we were talking and "
                "can no longer be cancelled automatically. Nothing was cancelled."
            )

        status = fresh.get("displayFinancialStatus")
        mutation = CANCEL_MUTATION_WITH_REFUND if status in REFUNDABLE_STATUSES else CANCEL_MUTATION_NO_REFUND
        data = await shopify_graphql(
            ctx.shop_domain, ctx.access_token, mutation, {"orderId": fresh["id"]}
        )
        payload = data.get("orderCancel") or {}
        errors = (payload.get("orderCancelUserErrors") or []) + (payload.get("userErrors") or [])
        if errors or not payload.get("jobResult"):
            detail = "; ".join(str(e.get("message")) for e in errors) or "no job was created"
            logger.warning("orderCancel failed for %s: %s", fresh["name"], detail)
            return (
                f"I couldn't cancel order {fresh['name']} ({detail}). "
                "I can log a support ticket so the team can help."
            )

        outcome = await _await_cancellation(ctx, (payload["jobResult"] or {}).get("id"), fresh["id"])
        if outcome == "failed":
            return (
                f"Shopify could not complete the cancellation of order {fresh['name']}, so it is "
                "still active. I can log a support ticket so the team can help."
            )
        if outcome == "pending":
            return (
                f"I've sent the cancellation for order {fresh['name']}. Shopify is still "
                "processing it, so you'll get an email when it's done. If you don't, please "
                "contact the store."
            )

        if status in REFUNDABLE_STATUSES:
            return (
                f"Order {fresh['name']} has been cancelled. Your refund to the original payment "
                "method has been started and a cancellation email is on its way."
            )
        reply = (
            f"Order {fresh['name']} has been cancelled. No payment had been taken, so there is "
            "nothing to refund. A cancellation email is on its way."
        )
        if status == "PENDING":
            # Shopify does not restock inventory when an unpaid order is cancelled.
            issue = (
                f"Unpaid (payment pending / COD) order {fresh['name']} was cancelled by the customer "
                "through chat. Shopify does not restock inventory for unpaid orders, so please "
                "restock the items manually."
            )
            ticket_email = (email or "").strip() or fresh.get("email") or None
            ticket_id = await database.create_ticket(
                ctx.db_pool, ctx.shop_domain, ctx.conversation_id, ticket_email, issue
            )
            _schedule_alert(ctx.tenant, ticket_id, issue, ticket_email, ctx.db_pool)
        return reply
    except OrderVerificationError as exc:
        return str(exc)
    except ToolContextError:
        return _CONTEXT_ERROR_REPLY
    except ShopifyAPIError:
        logger.exception("cancel_order failed")
        return _API_ERROR_REPLY


UPDATE_ADDRESS_MUTATION = """
mutation UpdateOrderAddress($input: OrderInput!) {
  orderUpdate(input: $input) {
    order {
      id
      name
      totalOutstandingSet { shopMoney { amount currencyCode } }
    }
    userErrors { field message }
  }
}
"""


@tool
async def update_address(
    order_number: str,
    email: str,
    phone: str,
    address1: str,
    city: str,
    province_code: str,
    zip_code: str,
    country_code: str,
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> str:
    """Change the shipping address of an UNFULFILLED order after confirmation.

    Provide the order number plus EITHER the checkout email OR the order's phone number (empty
    string for the one not given; both empty if logged in) and the new address. Changes to a
    different country or state/province are escalated to the team instead of applied.
    """
    try:
        ctx = await _tool_context(state, config)
        if _is_demo(ctx):
            return DEMO_ORDER_REPLY
        address1, city = address1.strip(), city.strip()
        province_code, zip_code = province_code.strip().upper(), zip_code.strip()
        country_code = country_code.strip().upper()
        if not address1 or not city or not zip_code:
            return "Please provide the street address, city and postal code."
        if not re.fullmatch(r"[A-Z]{2}", country_code):
            return "Please provide the country as a 2-letter code (for example PK, US, GB)."
        if province_code and not re.fullmatch(r"[A-Z0-9\-]{1,6}", province_code):
            return "Please provide the state/province as a short code (for example CA or SD)."
        if max(len(address1), len(city), len(zip_code)) > 120:
            return "One of the address fields is too long."
        if re.search(r"[\x00-\x1f\x7f]", address1 + city + zip_code):
            return "The address contains characters I can't use. Please retype it."

        order = await _guarded_lookup(ctx, order_number, email, phone)
        await _remember_customer(ctx, order, email)
        if order.get("cancelledAt") or order.get("displayFulfillmentStatus") != UNFULFILLED:
            return (
                f"Order {order['name']} is {order.get('displayFulfillmentStatus')} "
                "so its address can no longer be changed automatically. "
                "I can log a support ticket for the team instead."
            )

        current = order.get("shippingAddress") or {}
        current_country = str(current.get("countryCode") or "").upper()
        current_province = str(current.get("provinceCode") or "").upper()
        if (current_country and country_code != current_country) or (
            current_province and province_code != current_province
        ):
            # Shipping and tax are not recalculated by orderUpdate, so a human must review this.
            issue = (
                f"Address change needing review for order {order['name']}: the customer asked to "
                f"move it to {address1}, {city}, {province_code} {zip_code}, {country_code} "
                f"(currently {current_province} {current_country}). Country/state changes can "
                "alter shipping and tax, so it was not applied automatically."
                + (f" Customer phone: {phone.strip()}." if (phone or "").strip() else "")
            )
            ticket_email = (email or "").strip() or order.get("email") or None
            ticket_id = await database.create_ticket(
                ctx.db_pool, ctx.shop_domain, ctx.conversation_id, ticket_email, issue
            )
            _schedule_alert(ctx.tenant, ticket_id, issue, ticket_email, ctx.db_pool)
            return (
                "Changing the country or state/province can affect shipping and taxes, so I've "
                f"passed this to the store team (ticket #{ticket_id}). They will contact you to "
                "confirm the change. Nothing has been changed yet."
            )

        approved = interrupt(
            {
                "type": "confirm_address",
                "order_name": order["name"],
                "message": (
                    f"Please confirm: update shipping address for order {order['name']} to "
                    f"{address1}, {city}, {province_code} {zip_code}, {country_code}?"
                ),
                "yes_label": "Yes, confirm",
                "no_label": "No, cancel",
            }
        )
        if not approved:
            return "Address update aborted by customer."

        fresh = await _verify_and_fetch_order(
            ctx.shop_domain, ctx.access_token, order_number, email,
            ctx.logged_in_customer_id, phone=phone,
        )
        if fresh.get("cancelledAt") or fresh.get("displayFulfillmentStatus") != UNFULFILLED:
            return (
                f"Order {fresh['name']} changed status while we were talking, so its "
                "address was not changed."
            )

        previous = fresh.get("shippingAddress") or {}
        new_address: dict[str, Any] = {
            "address1": address1,
            "city": city,
            "zip": zip_code,
            "countryCode": country_code,
        }
        if province_code:
            new_address["provinceCode"] = province_code
        billing = fresh.get("billingAddress") or {}
        buyer = fresh.get("customer") or {}
        for key in ("firstName", "lastName"):
            value = previous.get(key) or billing.get(key) or buyer.get(key)
            if value:
                new_address[key] = value
        for key in ("company", "phone"):
            if previous.get(key):
                new_address[key] = previous[key]

        data = await shopify_graphql(
            ctx.shop_domain,
            ctx.access_token,
            UPDATE_ADDRESS_MUTATION,
            {"input": {"id": fresh["id"], "shippingAddress": new_address}},
        )
        payload = data.get("orderUpdate") or {}
        errors = payload.get("userErrors") or []
        updated = payload.get("order")
        if errors or not updated:
            detail = "; ".join(str(e.get("message")) for e in errors) or "no order returned"
            logger.warning("orderUpdate failed for %s: %s", fresh["name"], detail)
            return (
                f"I couldn't update the address on order {fresh['name']} ({detail}). "
                "I can log a support ticket so the team can help."
            )

        reply = (
            f"The shipping address for order {fresh['name']} is now "
            f"{address1}, {city}, {province_code} {zip_code}, {country_code}."
        )
        amount, currency = _money(updated.get("totalOutstandingSet"))
        if amount > 0:
            issue = (
                f"2026 tax recalculation balance: shipping address on order {fresh['name']} "
                f"was changed to {address1}, {city}, {province_code} {zip_code}, "
                f"{country_code}. An outstanding balance of {amount:.2f} {currency} "
                "now exists on the order. Please review and collect or adjust."
            )
            ticket_email = (email or "").strip() or fresh.get("email") or None
            ticket_id = await database.create_ticket(
                ctx.db_pool, ctx.shop_domain, ctx.conversation_id, ticket_email, issue
            )
            _schedule_alert(ctx.tenant, ticket_id, issue, ticket_email, ctx.db_pool)
            reply += (
                " The new address changed the tax calculation, so the store team has "
                "been notified and will contact you about the updated balance."
            )
        return reply
    except OrderVerificationError as exc:
        return str(exc)
    except ToolContextError:
        return _CONTEXT_ERROR_REPLY
    except ShopifyAPIError:
        logger.exception("update_address failed")
        return _API_ERROR_REPLY


_PRODUCT_FIELDS = """
        title
        handle
        description(truncateAt: 300)
        onlineStoreUrl
        productType
        vendor
        tags
        requiresSellingPlan
        featuredImage { url }
        variants(first: __VARIANTS__) {
          edges {
            node {
              id
              title
              price
              inventoryQuantity
              availableForSale
              selectedOptions { name value }
              image { url }
            }
          }
        }
"""


def _search_query(sort_key: str | None, variants_per_product: int = 40) -> str:
    """Products query. sort_key is one of our own constants (never user input), or None.

    Shopify caps a single query at 1000 cost points, so products-per-page and variants-per-product
    are chosen together by the caller (about products x (variants + 1)).
    """
    sort = f", sortKey: {sort_key}" if sort_key else ""
    return (
        """
query SearchProducts($query: String!, $first: Int!) {
  shop { currencyCode primaryDomain { host } }
  products(first: $first, query: $query"""
        + sort
        + """) {
    edges {
      node {"""
        + _PRODUCT_FIELDS.replace("__VARIANTS__", str(variants_per_product))
        + """      }
    }
  }
}
"""
    )


# Direct-checkout path on the store's primary domain: https://{host}/{CHECKOUT_PATH}/{variant}:1
CHECKOUT_PATH = os.environ.get("CHECKOUT_PATH", "cart")
MAX_PRODUCTS_SHOWN = 8
MAX_VARIANTS_PER_PRODUCT = 8

_STOPWORDS = frozenset(
    "the and for with you any some want need like please can have show give find get buy looking".split()
)
_GENERIC_WORDS = frozenset(
    "product products item items something anything everything recommend recommendation "
    "recommendations suggest popular best selling bestseller bestsellers all new store shop "
    "catalog stuff thing things".split()
)
_HANDLE_RE = re.compile(r"^[a-z0-9][a-z0-9\-_]{0,254}$")
_PUBLISHED_CACHE: dict[tuple[str, str], tuple[bool, float]] = {}
_PUBLISHED_TTL_SECONDS = 600.0


def _sanitize_search(query: str) -> str:
    cleaned = re.sub(r"[^\w\s\-]", " ", query or "", flags=re.UNICODE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:80]


def _search_tokens(text: str) -> list[str]:
    """Meaningful, lightly stemmed words ('boards' -> 'board'); generic words dropped."""
    tokens: list[str] = []
    for word in re.findall(r"\w+", text.lower()):
        if len(word) < 3 or word in _STOPWORDS:
            continue
        stem = word[:-1] if len(word) > 3 and word.endswith("s") else word
        if word in _GENERIC_WORDS or stem in _GENERIC_WORDS:
            continue
        tokens.append(stem)
    return tokens


def _wanted_words(text: str) -> frozenset[str]:
    """Every word of the request (including 1-2 letter sizes like 'm' or 'xl') for option matching."""
    cleaned = re.sub(r"['\u2019]s\b", "", (text or "").lower())
    return frozenset(re.findall(r"[^\W_]+", cleaned))


def _make_scorer(tokens: list[str]) -> Any:
    def scorer(product: dict[str, Any]) -> int:
        if not tokens:
            return 1
        haystack = " ".join(
            str(part or "")
            for part in (
                product.get("title"),
                product.get("productType"),
                product.get("vendor"),
                *(product.get("tags") or []),
            )
        ).lower()
        return sum(1 for token in tokens if token in haystack)

    return scorer


async def _storefront_published(host: str, handle: str) -> bool | None:
    """Ask the storefront itself whether a product page exists.

    True = published (200), False = not published (404), None = unknown (password page, error,
    timeout). Cached for 10 minutes. Independent of Admin API publication fields.
    """
    if not _HANDLE_RE.match(handle or ""):
        return None
    key = (host, handle)
    now = time.monotonic()
    cached = _PUBLISHED_CACHE.get(key)
    if cached and now - cached[1] < _PUBLISHED_TTL_SECONDS:
        return cached[0]
    try:
        async with httpx.AsyncClient(timeout=3.0, follow_redirects=False) as client:
            response = await client.get(f"https://{host}/products/{handle}.js")
    except httpx.HTTPError:
        return None
    if response.status_code == 200:
        result = True
    elif response.status_code == 404:
        result = False
    else:
        return None
    _PUBLISHED_CACHE[key] = (result, now)
    return result


_CURRENCY_STYLE: dict[str, tuple[str, int]] = {
    "PKR": ("Rs. ", 0), "INR": ("\u20b9", 0), "JPY": ("\u00a5", 0), "USD": ("$", 2), "CAD": ("CA$", 2),
    "AUD": ("A$", 2), "EUR": ("\u20ac", 2), "GBP": ("\u00a3", 2),
}


def _format_price(amount: Any, currency: str) -> str:
    """Retail-style price: 8500.00 PKR -> "Rs. 8,500"; 24.95 EUR -> "\u20ac24.95"; unknown codes keep the code."""
    text = str(amount or "").strip()
    try:
        value = Decimal(text)
    except InvalidOperation:
        return text
    code = (currency or "").strip().upper()
    prefix, decimals = _CURRENCY_STYLE.get(code, (f"{code} " if code else "", 2))
    value = value.quantize(Decimal(1) if decimals == 0 else Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{prefix}{value:,.{decimals}f}"


def _variant_in_stock(variant: dict[str, Any]) -> bool:
    """availableForSale covers tracked stock, untracked items and continue-selling backorders."""
    available = variant.get("availableForSale")
    if isinstance(available, bool):
        return available
    quantity = variant.get("inventoryQuantity")
    return isinstance(quantity, int) and quantity > 0


def _option_words(variant: dict[str, Any]) -> set[str]:
    return {
        word
        for option in (variant.get("selectedOptions") or [])
        for word in re.findall(r"[^\W_]+", str(option.get("value") or "").lower())
    }


async def _collect_cards(
    data: dict[str, Any],
    shop_domain: str,
    scorer: Any = None,
    wanted_words: frozenset[str] = frozenset(),
) -> tuple[list[str], list[dict[str, Any]]]:
    """Turn a products result into (text lines for the LLM, cards for the widget).

    Excludes selling-plan-only and unpublished products, keeps only in-stock variants, and when
    the shopper named an option (size/colour) shows the matching variants first.
    """
    shop = data.get("shop") or {}
    currency = shop.get("currencyCode") or ""
    host = ((shop.get("primaryDomain") or {}).get("host")) or shop_domain
    edges = ((data.get("products") or {}).get("edges")) or []
    products = [
        (edge.get("node") or {})
        for edge in edges
        if not (edge.get("node") or {}).get("requiresSellingPlan")
    ]

    unknown = [p for p in products if not p.get("onlineStoreUrl")]
    verdicts = await asyncio.gather(
        *(_storefront_published(host, str(p.get("handle") or "")) for p in unknown)
    )
    hidden = {str(p.get("handle")) for p, verdict in zip(unknown, verdicts) if verdict is False}

    ranked: list[tuple[int, list[str], dict[str, Any]]] = []
    for product in products:
        if str(product.get("handle")) in hidden:
            continue
        score = 1
        if scorer is not None:
            score = scorer(product)
            if score <= 0:
                continue
        eligible = [
            (edge.get("node") or {})
            for edge in ((product.get("variants") or {}).get("edges")) or []
            if _variant_in_stock(edge.get("node") or {})
            and VARIANT_GID_PATTERN.match(str((edge.get("node") or {}).get("id", "")))
        ]
        if wanted_words and eligible:
            hits = [len(_option_words(v) & wanted_words) for v in eligible]
            best = max(hits)
            if best > 0:
                eligible = [v for v, h in zip(eligible, hits) if h == best]
        product_image = (product.get("featuredImage") or {}).get("url")
        variants: list[dict[str, Any]] = []
        lines: list[str] = []
        for variant in eligible[:MAX_VARIANTS_PER_PRODUCT]:
            variant_id = VARIANT_GID_PATTERN.match(str(variant["id"])).group(1)  # type: ignore[union-attr]
            variant_title = variant.get("title") or ""
            if variant_title == "Default Title":
                variant_title = "Standard"
            price = _format_price(variant.get("price"), currency)
            url = f"https://{host}/{CHECKOUT_PATH}/{variant_id}:1"
            add_url = f"https://{host}/cart/add?id={variant_id}&quantity=1"
            image = (variant.get("image") or {}).get("url") or product_image or "none"
            lines.append(
                f"- {product.get('title')} | Variant: {variant_title} | Price: {price} | "
                f"In stock | Image: {image} | Checkout: {url}"
            )
            variants.append(
                {"id": variant_id, "title": variant_title, "price": price, "url": url, "add_url": add_url}
            )
        if variants:
            about = " ".join(str(product.get("description") or "").split())
            kind = product.get("productType") or ""
            if about or kind:
                lines.append(
                    f"  About {product.get('title')}: "
                    + (f"type {kind}. " if kind else "")
                    + (about if about else "no description available.")
                )
            card = {"title": product.get("title"), "image": product_image, "variants": variants}
            ranked.append((score, lines, card))

    ranked.sort(key=lambda item: -item[0])  # stable: keeps Shopify's order within a score
    top = ranked[:MAX_PRODUCTS_SHOWN]
    return [line for _, lines, _ in top for line in lines], [card for _, _, card in top]


def _demo_search_data(tenant: dict[str, Any]) -> dict[str, Any]:
    """Prospect-demo tenants search a scraped catalog instead of the Admin API."""
    catalog = tenant.get("demo_catalog") or {}
    return {
        "shop": {
            "currencyCode": catalog.get("currency") or "",
            "primaryDomain": {"host": catalog.get("host") or ""},
        },
        "products": {"edges": [{"node": node} for node in (catalog.get("products") or [])]},
    }


@tool(response_format="content_and_artifact")
async def search_products(
    query: str,
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> tuple[str, list[dict[str, Any]]]:
    """Search the store's in-stock products and show product cards with Buy Now / Add to Cart buttons.

    ALWAYS call this before recommending, listing or selling any product, even for follow-ups
    ("I want both"). Pass the product type or name plus any size or colour the shopper asked for
    (for example 'navy jacket size M'); for vague requests pass 'popular products'. Only
    published, directly purchasable products are returned. Results are top matches, not
    necessarily every product.
    """
    try:
        ctx = await _tool_context(state, config)
        sanitized = _sanitize_search(query)
        if not sanitized:
            return "Please tell me what kind of product you're looking for.", []
        tokens = _search_tokens(sanitized)
        wanted = _wanted_words(sanitized)

        if _is_demo(ctx):
            lines, cards = await _collect_cards(
                _demo_search_data(ctx.tenant), ctx.shop_domain, _make_scorer(tokens), wanted
            )
        else:
            data = await shopify_graphql(
                ctx.shop_domain,
                ctx.access_token,
                _search_query(None, 40),
                {"query": f"status:ACTIVE {sanitized}", "first": 12},
            )
            lines, cards = await _collect_cards(data, ctx.shop_domain, None, wanted)

            if not cards:
                # Shopify text search matches whole words ('boards' misses 'snowboard') and
                # fails on vague requests, so match against the best-selling catalog instead.
                catalog_variables = {"query": "status:ACTIVE", "first": 30}
                try:
                    data = await shopify_graphql(
                        ctx.shop_domain, ctx.access_token, _search_query("BEST_SELLING", 15), catalog_variables
                    )
                except ShopifyAPIError:
                    # Sorting is a nicety: fall back to Shopify's default order.
                    data = await shopify_graphql(
                        ctx.shop_domain, ctx.access_token, _search_query(None, 15), catalog_variables
                    )
                lines, cards = await _collect_cards(data, ctx.shop_domain, _make_scorer(tokens), wanted)

        if not cards:
            return f"No in-stock products matched '{sanitized}'.", []
        content = (
            "In-stock matches (top results only, not necessarily every product). "
            "Product cards with image, price, a variant picker and Buy Now / Add to Cart buttons "
            "are now shown to the shopper:\n" + "\n".join(lines)
        )
        return content, cards
    except ToolContextError:
        return _CONTEXT_ERROR_REPLY, []
    except ShopifyAPIError:
        logger.exception("search_products failed")
        return _API_ERROR_REPLY, []


@tool
async def read_faq(
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> str:
    """Read the store's FAQ and policies (shipping, returns, refunds, contact)."""
    try:
        ctx = await _tool_context(state, config)
    except ToolContextError:
        return _CONTEXT_ERROR_REPLY
    faq = (ctx.tenant.get("faq_markdown") or "").strip()
    if not faq:
        return "This store has not published any FAQ or policies yet."
    return faq[:15000]


_CUSTOMER_SCOPE_MISSING: set[str] = set()

CUSTOMER_EMAIL_QUERY = """
query CustomerEmail($id: ID!) {
  customer(id: $id) { email }
}
"""

ORDER_EMAIL_QUERY = """
query CustomerOrderEmail($query: String!) {
  orders(first: 1, query: $query) { edges { node { email } } }
}
"""


def _mask_email(email: str) -> str:
    name, _, domain = email.partition("@")
    return f"{name[:1]}***@{domain}"


async def _lookup_customer_email(ctx: ToolContext) -> str | None:
    """Email of the App-Proxy-verified logged-in customer (never taken from the LLM).

    1) customer(id) { email } needs the read_customers scope; if Shopify denies access it is
       skipped for that shop until restart. 2) Fallback: the customer's latest order's email,
       which works with the existing read_orders scope.
    """
    customer_id = ctx.logged_in_customer_id
    if not customer_id:
        return None

    if ctx.shop_domain not in _CUSTOMER_SCOPE_MISSING:
        try:
            data = await shopify_graphql(
                ctx.shop_domain, ctx.access_token, CUSTOMER_EMAIL_QUERY,
                {"id": f"gid://shopify/Customer/{customer_id}"},
            )
            email = str((data.get("customer") or {}).get("email") or "").strip()
            if EMAIL_PATTERN.match(email):
                return email
        except ShopifyAPIError as exc:
            if "access" in str(exc).lower():
                _CUSTOMER_SCOPE_MISSING.add(ctx.shop_domain)
            else:
                logger.warning("Customer email lookup failed: %s", exc)

    try:
        data = await shopify_graphql(
            ctx.shop_domain, ctx.access_token, ORDER_EMAIL_QUERY,
            {"query": f"customer_id:{customer_id}"},
        )
        for edge in ((data.get("orders") or {}).get("edges")) or []:
            email = str((edge.get("node") or {}).get("email") or "").strip()
            if EMAIL_PATTERN.match(email):
                return email
    except ShopifyAPIError as exc:
        logger.warning("Order-based email lookup failed: %s", exc)
    return None


@tool
async def save_support_ticket(
    issue: str,
    customer_email: str,
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> str:
    """Log a support ticket for the store team (refunds, unknown policies, complaints, handoff).

    Provide a clear summary of the issue. customer_email is the shopper's email; pass an empty
    string if they haven't given one and are logged in (it is looked up automatically).
    """
    try:
        ctx = await _tool_context(state, config)
        issue = (issue or "").strip()[:MAX_TEXT_LENGTH]
        email = (customer_email or "").strip()
        if not issue:
            return "Please describe the issue so I can log it."
        if _is_demo(ctx):
            return (
                "This is a demo store. In a live store this would create a ticket and alert the "
                "store team immediately."
            )

        looked_up = False
        if not EMAIL_PATTERN.match(email) or len(email) > 254:
            email = await _lookup_customer_email(ctx) or ""
            looked_up = bool(email)
        if not EMAIL_PATTERN.match(email) or len(email) > 254:
            return "I need a valid contact email address to log this ticket. Please ask the shopper for it."

        ticket_id = await database.create_ticket(
            ctx.db_pool, ctx.shop_domain, ctx.conversation_id, email, issue
        )
        await database.set_conversation_email_hash(ctx.db_pool, ctx.shop_domain, ctx.conversation_id, email)
        _schedule_alert(ctx.tenant, ticket_id, issue, email, ctx.db_pool)
        shown = _mask_email(email) if looked_up else email
        return (
            f"Support ticket #{ticket_id} has been logged. "
            f"The store team will follow up at {shown}."
        )
    except ToolContextError:
        return _CONTEXT_ERROR_REPLY