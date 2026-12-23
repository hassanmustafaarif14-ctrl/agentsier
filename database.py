"""Async PostgreSQL layer for the multi-tenant Shopify support backend.

Owns: connection pool lifecycle, schema, tenant CRUD, conversation
session-secret validation, tickets, and GDPR / uninstall data purging
(including LangGraph checkpoint rows).
"""

import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import unicodedata
import socket
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import urlparse

from cryptography.fernet import Fernet, InvalidToken, MultiFernet
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger("database")

DEFAULT_BRAND_TONE = "helpful, concise, and polite"
INVALID_SESSION_MESSAGE = "Invalid conversation session"

# Columns an operator may change through update_tenant_settings().
# access_token is intentionally excluded: it only changes through OAuth.
UPDATABLE_TENANT_FIELDS: frozenset[str] = frozenset(
    {
        "brand_name",
        "brand_tone",
        "faq_markdown",
        "escalation_email",
        "webhook_url",
        "whatsapp_number",
        "allow_auto_cancel",
        "cancellation_window_hours",
        "non_cancellable_tags",
        "retention_offer_enabled",
        "retention_offer_message",
        "retention_offer_code",
        "social_ai_enabled",
        "comment_dm_enabled",
        "comment_dm_keywords",
        "comment_dm_message",
        "plan_tier",
        "monthly_message_quota",
        "is_active",
    }
)

# Tables created by AsyncPostgresSaver.setup(); all are keyed by thread_id.
CHECKPOINT_TABLES: tuple[str, ...] = (
    "checkpoint_writes",
    "checkpoint_blobs",
    "checkpoints",
)

# --------------------------------------------------------------------------
# Encryption at rest + keyed hashes
# --------------------------------------------------------------------------
ENC_PREFIX = "enc1:"
LOOKUP_WINDOW_MINUTES = 15
LOOKUP_MAX_FAILURES = 5
RETENTION_DAYS = 90
HUMAN_TAKEOVER_TTL_HOURS = 24  # the AI resumes if the merchant has been silent this long
MAX_CHAT_BODY = 2000
CHAT_SENDERS = frozenset({"shopper", "merchant", "system"})


@lru_cache(maxsize=1)
def _fernet() -> MultiFernet:
    """ENCRYPTION_KEY: one or more comma-separated Fernet keys (first encrypts, all decrypt)."""
    raw = os.environ.get("ENCRYPTION_KEY", "").strip()
    if not raw:
        raise RuntimeError(
            "ENCRYPTION_KEY is not set. Generate one with: "
            'python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
        )
    try:
        return MultiFernet([Fernet(k.strip().encode("ascii")) for k in raw.split(",") if k.strip()])
    except (ValueError, UnicodeEncodeError) as exc:
        raise RuntimeError("ENCRYPTION_KEY must be url-safe base64 Fernet key(s)") from exc


def encrypt_secret(plain: str) -> str:
    return ENC_PREFIX + _fernet().encrypt(plain.encode("utf-8")).decode("ascii")


def decrypt_secret(stored: str) -> str:
    if not stored.startswith(ENC_PREFIX):
        return stored  # legacy plaintext row; encrypted at startup by init_db
    try:
        return _fernet().decrypt(stored[len(ENC_PREFIX):].encode("ascii")).decode("utf-8")
    except InvalidToken as exc:
        raise RuntimeError("A stored secret cannot be decrypted with ENCRYPTION_KEY") from exc


def keyed_hash(value: str, purpose: str) -> str:
    """HMAC-SHA256 of a value (emails, IPs) so raw values are never stored for lookups.

    Uses HASH_KEY if set, otherwise the first ENCRYPTION_KEY. Rotating the key changes the hashes.
    """
    key = os.environ.get("HASH_KEY") or os.environ.get("ENCRYPTION_KEY", "").split(",")[0]
    if not key.strip():
        raise RuntimeError("ENCRYPTION_KEY (or HASH_KEY) is required")
    return hmac.new(key.strip().encode("utf-8"), f"{purpose}:{value}".encode("utf-8"), hashlib.sha256).hexdigest()


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def current_period() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m")


def _tenant_row(row: Any) -> dict[str, Any]:
    data = dict(row)
    if data.get("access_token"):
        data["access_token"] = decrypt_secret(str(data["access_token"]))
    return data


# Self-service order changes (item swaps, merchant rules) and the "Saved for you" counter.
# Kept in their own tuple (run after _SCHEMA_STATEMENTS) so other branches can extend the main schema freely.
ORDER_RULE_FIELDS: frozenset[str] = frozenset(
    {"allow_address_change", "allow_item_swap", "allow_price_change_swaps", "edit_window_hours"}
)
UPDATABLE_TENANT_FIELDS = UPDATABLE_TENANT_FIELDS | ORDER_RULE_FIELDS

# Kinds of row in self_service_events. Everything but ticket_created was solved without a human.
SELF_SERVICE_KINDS: frozenset[str] = frozenset(
    {"order_cancelled", "address_changed", "item_swapped", "order_lookup", "ticket_created"}
)

_ORDER_EDIT_SCHEMA: tuple[str, ...] = (
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS allow_address_change BOOLEAN DEFAULT TRUE",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS allow_item_swap BOOLEAN DEFAULT TRUE",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS allow_price_change_swaps BOOLEAN DEFAULT FALSE",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS edit_window_hours INTEGER DEFAULT 0",
    """
    CREATE TABLE IF NOT EXISTS self_service_events (
        id          BIGSERIAL PRIMARY KEY,
        shop_domain TEXT NOT NULL REFERENCES tenants(shop_domain) ON DELETE CASCADE,
        kind        TEXT NOT NULL,
        order_ref   TEXT,
        created_at  TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_self_service_events_shop ON self_service_events(shop_domain, created_at)",
)


_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS tenants (
        shop_domain       TEXT PRIMARY KEY,
        access_token      TEXT NOT NULL,
        brand_name        TEXT NOT NULL,
        brand_tone        TEXT DEFAULT 'helpful, concise, and polite',
        faq_markdown      TEXT DEFAULT '',
        escalation_email  TEXT,
        allow_auto_cancel BOOLEAN DEFAULT TRUE,
        is_active         BOOLEAN DEFAULT TRUE,
        created_at        TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS conversations (
        conversation_id       TEXT PRIMARY KEY,
        shop_domain           TEXT NOT NULL
                              REFERENCES tenants(shop_domain) ON DELETE CASCADE,
        session_secret        TEXT NOT NULL,
        logged_in_customer_id TEXT,
        created_at            TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_id       SERIAL PRIMARY KEY,
        shop_domain     TEXT NOT NULL
                        REFERENCES tenants(shop_domain) ON DELETE CASCADE,
        conversation_id TEXT NOT NULL
                        REFERENCES conversations(conversation_id) ON DELETE CASCADE,
        customer_email  TEXT,
        issue           TEXT NOT NULL,
        status          TEXT DEFAULT 'open',
        created_at      TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    # Backward-compatible migrations: safe on both fresh and live databases.
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS webhook_url TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS whatsapp_number TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS dashboard_token TEXT",
    "ALTER TABLE tickets ADD COLUMN IF NOT EXISTS resolved_at TIMESTAMPTZ",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS plan_tier TEXT DEFAULT 'starter'",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS monthly_message_quota INTEGER DEFAULT 2000",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS cancellation_window_hours INTEGER DEFAULT 24",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS non_cancellable_tags TEXT DEFAULT 'final-sale,custom-made'",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS retention_offer_enabled BOOLEAN DEFAULT FALSE",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS retention_offer_message TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS retention_offer_code TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS suspended_at TIMESTAMPTZ",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS suspended_reason TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS last_seen_at TIMESTAMPTZ",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS is_demo BOOLEAN DEFAULT FALSE",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS demo_token TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS demo_slug TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS demo_expires_at TIMESTAMPTZ",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS demo_catalog JSONB",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS demo_source_url TEXT",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS customer_email_hash TEXT",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS last_active_at TIMESTAMPTZ DEFAULT NOW()",
    "ALTER TABLE tickets ADD COLUMN IF NOT EXISTS alert_sent_at TIMESTAMPTZ",
    "ALTER TABLE tickets ADD COLUMN IF NOT EXISTS alert_error TEXT",
    """
    CREATE TABLE IF NOT EXISTS blocked_shops (
        shop_domain TEXT PRIMARY KEY,
        reason      TEXT,
        blocked_by  TEXT,
        blocked_at  TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS tenant_usage_monthly (
        shop_domain            TEXT NOT NULL REFERENCES tenants(shop_domain) ON DELETE CASCADE,
        period                 TEXT NOT NULL,
        messages               INTEGER NOT NULL DEFAULT 0,
        conversations          INTEGER NOT NULL DEFAULT 0,
        input_tokens           BIGINT NOT NULL DEFAULT 0,
        output_tokens          BIGINT NOT NULL DEFAULT 0,
        checkout_clicks        INTEGER NOT NULL DEFAULT 0,
        tickets                INTEGER NOT NULL DEFAULT 0,
        errors                 INTEGER NOT NULL DEFAULT 0,
        retention_offers_shown INTEGER NOT NULL DEFAULT 0,
        retention_saves        INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY (shop_domain, period)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS admin_audit_log (
        id          BIGSERIAL PRIMARY KEY,
        ts          TIMESTAMPTZ DEFAULT NOW(),
        actor       TEXT NOT NULL,
        action      TEXT NOT NULL,
        shop_domain TEXT,
        details     JSONB,
        ip          TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS error_events (
        id          BIGSERIAL PRIMARY KEY,
        ts          TIMESTAMPTZ DEFAULT NOW(),
        shop_domain TEXT,
        source      TEXT NOT NULL,
        error_class TEXT,
        message     TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lookup_failures (
        id           BIGSERIAL PRIMARY KEY,
        shop_domain  TEXT NOT NULL,
        subject_hash TEXT NOT NULL,
        created_at   TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_lookup_failures ON lookup_failures(shop_domain, subject_hash, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_error_events_ts ON error_events(ts DESC)",
    "CREATE INDEX IF NOT EXISTS idx_audit_ts ON admin_audit_log(ts DESC)",
    "CREATE INDEX IF NOT EXISTS idx_conversations_last_active ON conversations(last_active_at)",
    "CREATE INDEX IF NOT EXISTS idx_tickets_conversation ON tickets(conversation_id)",
    "CREATE INDEX IF NOT EXISTS idx_tickets_shop_created ON tickets(shop_domain, created_at DESC)",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_tenants_demo_token ON tenants(demo_token) WHERE demo_token IS NOT NULL",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_tenants_demo_slug ON tenants(demo_slug) WHERE demo_slug IS NOT NULL",
    # Two-way human handoff (merchant replies to escalated shoppers).
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS human_takeover BOOLEAN DEFAULT FALSE",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS last_human_reply_at TIMESTAMPTZ",
    """
    CREATE TABLE IF NOT EXISTS chat_messages (
        id              SERIAL PRIMARY KEY,
        shop_domain     TEXT NOT NULL REFERENCES tenants(shop_domain) ON DELETE CASCADE,
        conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
        sender          TEXT NOT NULL CHECK (sender IN ('shopper', 'merchant', 'system')),
        body            TEXT NOT NULL,
        created_at      TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation ON chat_messages(shop_domain, conversation_id, id)",
    "CREATE INDEX IF NOT EXISTS idx_conversations_shop ON conversations(shop_domain)",
    """
    CREATE INDEX IF NOT EXISTS idx_conversations_customer
        ON conversations(shop_domain, logged_in_customer_id)
    """,
    "CREATE INDEX IF NOT EXISTS idx_tickets_shop_status ON tickets(shop_domain, status)",
    "CREATE INDEX IF NOT EXISTS idx_tickets_shop_email ON tickets(shop_domain, lower(customer_email))",
    # Social AI (Instagram DMs, Messenger, comment-to-DM). Unused unless META_* variables are set.
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS social_ai_enabled BOOLEAN DEFAULT TRUE",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS comment_dm_enabled BOOLEAN DEFAULT FALSE",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS comment_dm_keywords TEXT",
    "ALTER TABLE tenants ADD COLUMN IF NOT EXISTS comment_dm_message TEXT",
    """
    CREATE TABLE IF NOT EXISTS social_accounts (
        page_id      TEXT PRIMARY KEY,
        shop_domain  TEXT NOT NULL REFERENCES tenants(shop_domain) ON DELETE CASCADE,
        page_name    TEXT,
        ig_user_id   TEXT,
        ig_username  TEXT,
        page_token   TEXT NOT NULL DEFAULT '',
        status       TEXT NOT NULL DEFAULT 'active',
        last_error   TEXT,
        connected_by TEXT,
        connected_at TIMESTAMPTZ DEFAULT NOW(),
        updated_at   TIMESTAMPTZ DEFAULT NOW()
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_social_accounts_ig ON social_accounts(ig_user_id) WHERE ig_user_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_social_accounts_shop ON social_accounts(shop_domain)",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS channel TEXT DEFAULT 'web'",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS social_page_id TEXT",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS external_user_hash TEXT",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS external_user TEXT",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS last_inbound_at TIMESTAMPTZ",
    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS ai_disclosed_at TIMESTAMPTZ",
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_conversations_social_user
        ON conversations(shop_domain, external_user_hash) WHERE external_user_hash IS NOT NULL
    """,
    "ALTER TABLE chat_messages ADD COLUMN IF NOT EXISTS external_mid TEXT",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_mid ON chat_messages(external_mid) WHERE external_mid IS NOT NULL",
    """
    CREATE TABLE IF NOT EXISTS meta_webhook_events (
        event_key  TEXT PRIMARY KEY,
        created_at TIMESTAMPTZ DEFAULT NOW()
    )
    """,
)


# --------------------------------------------------------------------------
# Pool / schema lifecycle
# --------------------------------------------------------------------------
def create_pool() -> AsyncConnectionPool:
    """Build (but do not open) the shared async pool.

    autocommit + dict_row are required by AsyncPostgresSaver and used by every
    query in this module. Call ``await pool.open()`` from the app lifespan.
    """
    return AsyncConnectionPool(
        conninfo=os.environ["DATABASE_URL"],
        min_size=int(os.environ.get("DB_POOL_MIN_SIZE", "2")),
        max_size=int(os.environ.get("DB_POOL_MAX_SIZE", "10")),
        kwargs={"autocommit": True, "row_factory": dict_row},
        check=AsyncConnectionPool.check_connection,  # drop connections Railway has closed
        max_lifetime=float(os.environ.get("DB_POOL_MAX_LIFETIME", "1800")),
        open=False,
    )


async def init_db(pool: AsyncConnectionPool) -> None:
    """Create LangGraph checkpoint tables and the application schema."""
    _fernet()  # fail fast if ENCRYPTION_KEY is missing or malformed
    checkpointer = AsyncPostgresSaver(pool)  # type: ignore[arg-type]
    await checkpointer.setup()

    async with pool.connection() as conn:
        for statement in (*_SCHEMA_STATEMENTS, *_ORDER_EDIT_SCHEMA):
            await conn.execute(statement)

        # Give every pre-existing tenant a dashboard token, then enforce uniqueness.
        cursor = await conn.execute(
            "SELECT shop_domain FROM tenants WHERE dashboard_token IS NULL"
        )
        for row in await cursor.fetchall():
            await conn.execute(
                """
                UPDATE tenants SET dashboard_token = %s
                WHERE shop_domain = %s AND dashboard_token IS NULL
                """,
                (secrets.token_urlsafe(24), row["shop_domain"]),
            )
        await conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_tenants_dashboard_token "
            "ON tenants(dashboard_token)"
        )

        # Encrypt legacy plaintext Shopify tokens.
        cursor = await conn.execute(
            "SELECT shop_domain, access_token FROM tenants WHERE left(access_token, 5) <> 'enc1:'"
        )
        for row in await cursor.fetchall():
            await conn.execute(
                "UPDATE tenants SET access_token = %s WHERE shop_domain = %s",
                (encrypt_secret(row["access_token"]), row["shop_domain"]),
            )

        # Hash legacy plaintext session secrets (hex SHA-256 is exactly 64 characters).
        cursor = await conn.execute(
            "SELECT conversation_id, session_secret FROM conversations WHERE length(session_secret) <> 64"
        )
        for row in await cursor.fetchall():
            await conn.execute(
                "UPDATE conversations SET session_secret = %s WHERE conversation_id = %s",
                (sha256_hex(row["session_secret"]), row["conversation_id"]),
            )


# --------------------------------------------------------------------------
# Tenants
# --------------------------------------------------------------------------
async def upsert_tenant(
    pool: AsyncConnectionPool,
    shop_domain: str,
    access_token: str,
    brand_name: str | None = None,
    brand_tone: str | None = None,
    faq_markdown: str | None = None,
    escalation_email: str | None = None,
    allow_auto_cancel: bool | None = None,
) -> dict[str, Any]:
    """Insert a tenant or refresh its token on re-install.

    Optional fields that are ``None`` keep their stored value on conflict and
    fall back to defaults on insert. Re-installing re-activates the tenant.
    """
    default_brand = shop_domain.removesuffix(".myshopify.com")
    params = {
        "shop": shop_domain,
        "token": encrypt_secret(access_token),
        "brand_default": default_brand,
        "brand_name": brand_name,
        "brand_tone": brand_tone,
        "default_tone": DEFAULT_BRAND_TONE,
        "faq": faq_markdown,
        "esc": escalation_email,
        "auto": allow_auto_cancel,
        "dash": secrets.token_urlsafe(24),
    }
    query = """
        INSERT INTO tenants (
            shop_domain, access_token, brand_name, brand_tone,
            faq_markdown, escalation_email, allow_auto_cancel, is_active,
            dashboard_token
        )
        VALUES (
            %(shop)s,
            %(token)s,
            COALESCE(%(brand_name)s::text, %(brand_default)s::text),
            COALESCE(%(brand_tone)s::text, %(default_tone)s::text),
            COALESCE(%(faq)s::text, ''),
            %(esc)s::text,
            COALESCE(%(auto)s::boolean, TRUE),
            TRUE,
            %(dash)s
        )
        ON CONFLICT (shop_domain) DO UPDATE SET
            access_token      = EXCLUDED.access_token,
            brand_name        = COALESCE(%(brand_name)s::text, tenants.brand_name),
            brand_tone        = COALESCE(%(brand_tone)s::text, tenants.brand_tone),
            faq_markdown      = COALESCE(%(faq)s::text, tenants.faq_markdown),
            escalation_email  = COALESCE(%(esc)s::text, tenants.escalation_email),
            allow_auto_cancel = COALESCE(%(auto)s::boolean, tenants.allow_auto_cancel),
            is_active         = (tenants.suspended_at IS NULL),
            dashboard_token   = COALESCE(tenants.dashboard_token, EXCLUDED.dashboard_token)
        RETURNING *
    """
    async with pool.connection() as conn:
        cursor = await conn.execute(query, params)
        row = await cursor.fetchone()
    if row is None:  # pragma: no cover - RETURNING always yields a row
        raise RuntimeError("Tenant upsert returned no row")
    return _tenant_row(row)


async def get_tenant(
    pool: AsyncConnectionPool, shop_domain: str
) -> dict[str, Any] | None:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT * FROM tenants WHERE shop_domain = %s", (shop_domain,)
        )
        row = await cursor.fetchone()
    return _tenant_row(row) if row else None


async def update_tenant_settings(
    pool: AsyncConnectionPool, shop_domain: str, **fields: Any
) -> dict[str, Any] | None:
    """Update whitelisted tenant settings. Returns the new row or None."""
    unknown = set(fields) - UPDATABLE_TENANT_FIELDS
    if unknown:
        raise ValueError(f"Unsupported tenant fields: {', '.join(sorted(unknown))}")
    if not fields:
        return await get_tenant(pool, shop_domain)

    assignments = sql.SQL(", ").join(
        sql.SQL("{} = %s").format(sql.Identifier(name)) for name in fields
    )
    query = sql.SQL("UPDATE tenants SET {} WHERE shop_domain = %s RETURNING *").format(
        assignments
    )
    async with pool.connection() as conn:
        cursor = await conn.execute(query, (*fields.values(), shop_domain))
        row = await cursor.fetchone()
    return _tenant_row(row) if row else None


def _like_prefix(prefix: str) -> str:
    """Escape LIKE wildcards so a shop domain can only match itself."""
    escaped = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"{escaped}:%"


async def _purge_checkpoints(conn: Any, thread_pattern: str) -> None:
    for table in CHECKPOINT_TABLES:
        await conn.execute(
            sql.SQL("DELETE FROM {} WHERE thread_id LIKE %s ESCAPE '\\'").format(
                sql.Identifier(table)
            ),
            (thread_pattern,),
        )


async def delete_tenant_data(pool: AsyncConnectionPool, shop_domain: str) -> None:
    """Remove a tenant and every trace of its conversations.

    Used by the app/uninstalled and GDPR shop/redact webhooks. Checkpoint rows
    (thread_id = "{shop_domain}:{conversation_id}") are purged first; the
    tenant delete then cascades to conversations and tickets.
    """
    async with pool.connection() as conn:
        async with conn.transaction():
            await _purge_checkpoints(conn, _like_prefix(shop_domain))
            await conn.execute(
                "DELETE FROM tenants WHERE shop_domain = %s", (shop_domain,)
            )


async def redact_customer_data(
    pool: AsyncConnectionPool,
    shop_domain: str,
    customer_id: str | None,
    customer_email: str | None,
) -> int:
    """GDPR customers/redact: purge one shopper's conversations and tickets.

    Matches conversations by logged-in customer ID or by the keyed email hash (which also
    covers guest chats). Returns the number of conversations deleted.
    """
    email = (customer_email or "").strip().lower()
    email_hash = keyed_hash(email, "email") if email else None
    cust = str(customer_id) if customer_id else None
    deleted = 0
    async with pool.connection() as conn:
        async with conn.transaction():
            if cust or email_hash:
                cursor = await conn.execute(
                    """
                    SELECT conversation_id FROM conversations
                    WHERE shop_domain = %(shop)s AND (
                        (%(cust)s::text IS NOT NULL AND logged_in_customer_id = %(cust)s::text)
                        OR (%(hash)s::text IS NOT NULL AND customer_email_hash = %(hash)s::text)
                    )
                    """,
                    {"shop": shop_domain, "cust": cust, "hash": email_hash},
                )
                for row in await cursor.fetchall():
                    thread_id = f"{shop_domain}:{row['conversation_id']}"
                    for table in CHECKPOINT_TABLES:
                        await conn.execute(
                            sql.SQL("DELETE FROM {} WHERE thread_id = %s").format(
                                sql.Identifier(table)
                            ),
                            (thread_id,),
                        )
                    await conn.execute(
                        "DELETE FROM conversations WHERE conversation_id = %s",
                        (row["conversation_id"],),
                    )
                    deleted += 1
            if email:
                await conn.execute(
                    """
                    DELETE FROM tickets
                    WHERE shop_domain = %s AND lower(customer_email) = lower(%s)
                    """,
                    (shop_domain, email),
                )
    return deleted


# --------------------------------------------------------------------------
# Conversations (session-secret protected)
# --------------------------------------------------------------------------
async def verify_or_create_conversation(
    pool: AsyncConnectionPool,
    shop_domain: str,
    conversation_id: str | None,
    session_secret: str | None,
    logged_in_customer_id: str | None,
) -> tuple[str, str]:
    """Create a conversation, or validate an existing one.

    Returns ``(conversation_id, session_secret)``. Raises
    ``PermissionError("Invalid conversation session")`` when the conversation
    is unknown, belongs to another shop, or the secret does not match.
    """
    if conversation_id is None:
        new_id = str(uuid.uuid4())
        new_secret = secrets.token_urlsafe(32)
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO conversations
                    (conversation_id, shop_domain, session_secret, logged_in_customer_id)
                VALUES (%s, %s, %s, %s)
                """,
                (new_id, shop_domain, sha256_hex(new_secret), logged_in_customer_id),
            )
        return new_id, new_secret  # only the hash is stored

    if not session_secret or len(conversation_id) > 64 or len(session_secret) > 256:
        raise PermissionError(INVALID_SESSION_MESSAGE)

    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT shop_domain, session_secret, logged_in_customer_id
            FROM conversations WHERE conversation_id = %s
            """,
            (conversation_id,),
        )
        row = await cursor.fetchone()

        # Always run the constant-time comparison, even for unknown IDs.
        stored_hash = row["session_secret"] if row else sha256_hex(secrets.token_urlsafe(32))
        secret_matches = secrets.compare_digest(
            stored_hash.encode("utf-8"), sha256_hex(session_secret).encode("utf-8")
        )
        if row is None or not secret_matches or row["shop_domain"] != shop_domain:
            raise PermissionError(INVALID_SESSION_MESSAGE)

        stored_customer = row["logged_in_customer_id"]
        if (
            stored_customer
            and logged_in_customer_id
            and str(stored_customer) != str(logged_in_customer_id)
        ):
            raise PermissionError(INVALID_SESSION_MESSAGE)

        if logged_in_customer_id and not stored_customer:
            await conn.execute(
                """
                UPDATE conversations SET logged_in_customer_id = %s
                WHERE conversation_id = %s
                """,
                (logged_in_customer_id, conversation_id),
            )
        await conn.execute(
            "UPDATE conversations SET last_active_at = NOW() WHERE conversation_id = %s",
            (conversation_id,),
        )

    return conversation_id, session_secret


# --------------------------------------------------------------------------
# Tickets
# --------------------------------------------------------------------------
async def create_ticket(
    pool: AsyncConnectionPool,
    shop_domain: str,
    conversation_id: str,
    customer_email: str | None,
    issue: str,
) -> int:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            INSERT INTO tickets (shop_domain, conversation_id, customer_email, issue)
            VALUES (%s, %s, %s, %s)
            RETURNING ticket_id
            """,
            (shop_domain, conversation_id, customer_email, issue),
        )
        row = await cursor.fetchone()
    if row is None:  # pragma: no cover - RETURNING always yields a row
        raise RuntimeError("Ticket insert returned no row")
    await bump_usage(pool, shop_domain, tickets=1)
    await record_self_service_event(pool, shop_domain, "ticket_created")
    return int(row["ticket_id"])


# --------------------------------------------------------------------------
# Merchant dashboard support
# --------------------------------------------------------------------------
def validate_webhook_url(url: str) -> str:
    """Accept only public https URLs (blocks SSRF to localhost / private / metadata IPs).

    Blocking: performs DNS resolution. Call it via ``asyncio.to_thread`` from async code.
    """
    candidate = (url or "").strip()
    if len(candidate) > 500:
        raise ValueError("Webhook URL is too long")
    parsed = urlparse(candidate)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Webhook URL must be a public https:// address")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or 443, type=socket.SOCK_STREAM)
    except (socket.gaierror, ValueError):
        raise ValueError("Webhook host could not be resolved") from None
    for info in infos:
        try:
            address = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError:
            raise ValueError("Webhook host resolved to an invalid address") from None
        if not address.is_global or address.is_multicast:
            raise ValueError("Webhook URL must point to a public address")
    return candidate


_TICKET_COLUMNS = sql.SQL(
    "ticket_id, conversation_id, customer_email, issue, status, created_at, resolved_at, "
    "alert_sent_at, alert_error, "
    "(SELECT cv.channel FROM conversations cv WHERE cv.conversation_id = tickets.conversation_id) AS channel"
)


async def get_ticket(
    pool: AsyncConnectionPool, shop_domain: str, ticket_id: int
) -> dict[str, Any] | None:
    query = sql.SQL("SELECT {} FROM tickets WHERE shop_domain = %s AND ticket_id = %s").format(
        _TICKET_COLUMNS
    )
    async with pool.connection() as conn:
        cursor = await conn.execute(query, (shop_domain, ticket_id))
        row = await cursor.fetchone()
    return dict(row) if row else None


async def list_tickets(
    pool: AsyncConnectionPool, shop_domain: str, status: str = "open", limit: int = 200
) -> list[dict[str, Any]]:
    """status: 'open' (default), 'resolved' or 'all'. Newest first."""
    clauses = {
        "open": sql.SQL("AND status IS DISTINCT FROM 'resolved'"),
        "resolved": sql.SQL("AND status = 'resolved'"),
        "all": sql.SQL(""),
    }
    query = sql.SQL(
        "SELECT {} FROM tickets WHERE shop_domain = %s {} "
        "ORDER BY created_at DESC, ticket_id DESC LIMIT %s"
    ).format(_TICKET_COLUMNS, clauses.get(status, clauses["open"]))
    async with pool.connection() as conn:
        cursor = await conn.execute(query, (shop_domain, max(1, min(int(limit), 500))))
        rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def ticket_counts(pool: AsyncConnectionPool, shop_domain: str) -> dict[str, int]:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT
              (SELECT count(*) FROM tickets
                 WHERE shop_domain = %(s)s AND status IS DISTINCT FROM 'resolved') AS open_tickets,
              (SELECT count(*) FROM tickets
                 WHERE shop_domain = %(s)s AND status = 'resolved') AS resolved_tickets,
              (SELECT count(*) FROM conversations WHERE shop_domain = %(s)s) AS conversations
            """,
            {"s": shop_domain},
        )
        row = await cursor.fetchone()
    return {
        "open_tickets": int(row["open_tickets"]),
        "resolved_tickets": int(row["resolved_tickets"]),
        "conversations": int(row["conversations"]),
    }


async def resolve_ticket(pool: AsyncConnectionPool, shop_domain: str, ticket_id: int) -> bool:
    """Mark a ticket resolved (idempotent). False if it does not exist for this shop."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            UPDATE tickets
            SET status = 'resolved', resolved_at = COALESCE(resolved_at, NOW())
            WHERE shop_domain = %s AND ticket_id = %s
            RETURNING ticket_id
            """,
            (shop_domain, ticket_id),
        )
        row = await cursor.fetchone()
    return row is not None


async def rotate_dashboard_token(pool: AsyncConnectionPool, shop_domain: str) -> str | None:
    """Issue a new dashboard token, invalidating every existing magic link."""
    new_token = secrets.token_urlsafe(24)
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "UPDATE tenants SET dashboard_token = %s WHERE shop_domain = %s RETURNING shop_domain",
            (new_token, shop_domain),
        )
        row = await cursor.fetchone()
    return new_token if row else None



# --------------------------------------------------------------------------
# Ticket alert status + conversation email hash
# --------------------------------------------------------------------------
async def mark_ticket_alert(
    pool: AsyncConnectionPool, ticket_id: int, sent: bool, error: str | None
) -> None:
    """Record whether the merchant alert was delivered (never raises)."""
    try:
        async with pool.connection() as conn:
            await conn.execute(
                """
                UPDATE tickets
                SET alert_sent_at = CASE WHEN %s THEN NOW() ELSE NULL END, alert_error = %s
                WHERE ticket_id = %s
                """,
                (sent, (error or None) and str(error)[:500], ticket_id),
            )
    except Exception:  # noqa: BLE001
        logger.exception("Could not record alert status for ticket %s", ticket_id)


async def set_conversation_email_hash(
    pool: AsyncConnectionPool, shop_domain: str, conversation_id: str, email: str | None
) -> None:
    """Remember (as a keyed hash) which email a conversation belongs to, for GDPR redaction."""
    cleaned = (email or "").strip().lower()
    if not cleaned:
        return
    try:
        async with pool.connection() as conn:
            await conn.execute(
                """
                UPDATE conversations SET customer_email_hash = %s
                WHERE conversation_id = %s AND shop_domain = %s
                """,
                (keyed_hash(cleaned, "email"), conversation_id, shop_domain),
            )
    except Exception:  # noqa: BLE001
        logger.exception("Could not store the conversation email hash")


# --------------------------------------------------------------------------
# Usage metering
# --------------------------------------------------------------------------
USAGE_COUNTERS = frozenset(
    {"conversations", "checkout_clicks", "tickets", "errors", "retention_offers_shown", "retention_saves"}
)


async def reserve_message(pool: AsyncConnectionPool, shop_domain: str, quota: int | None) -> bool:
    """Atomically count one message against the monthly quota. False = quota exhausted.

    quota <= 0 or None means unlimited (the message is still counted).
    """
    period = current_period()
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE tenants SET last_seen_at = NOW() WHERE shop_domain = %s", (shop_domain,)
        )
        if quota and quota > 0:
            cursor = await conn.execute(
                """
                INSERT INTO tenant_usage_monthly (shop_domain, period, messages)
                VALUES (%s, %s, 1)
                ON CONFLICT (shop_domain, period) DO UPDATE
                    SET messages = tenant_usage_monthly.messages + 1
                    WHERE tenant_usage_monthly.messages < %s
                RETURNING messages
                """,
                (shop_domain, period, quota),
            )
        else:
            cursor = await conn.execute(
                """
                INSERT INTO tenant_usage_monthly (shop_domain, period, messages)
                VALUES (%s, %s, 1)
                ON CONFLICT (shop_domain, period) DO UPDATE
                    SET messages = tenant_usage_monthly.messages + 1
                RETURNING messages
                """,
                (shop_domain, period),
            )
        row = await cursor.fetchone()
    return row is not None


async def bump_usage(pool: AsyncConnectionPool, shop_domain: str, **counters: int) -> None:
    """Increment monthly counters. Metering must never break a chat, so errors are logged only."""
    clean = {k: int(v) for k, v in counters.items() if k in USAGE_COUNTERS and v}
    if not clean:
        return
    columns = sql.SQL(", ").join(sql.Identifier(k) for k in clean)
    values = sql.SQL(", ").join(sql.Placeholder() for _ in clean)
    updates = sql.SQL(", ").join(
        sql.SQL("{c} = tenant_usage_monthly.{c} + EXCLUDED.{c}").format(c=sql.Identifier(k))
        for k in clean
    )
    query = sql.SQL(
        "INSERT INTO tenant_usage_monthly (shop_domain, period, {cols}) VALUES (%s, %s, {vals}) "
        "ON CONFLICT (shop_domain, period) DO UPDATE SET {upd}"
    ).format(cols=columns, vals=values, upd=updates)
    try:
        async with pool.connection() as conn:
            await conn.execute(query, (shop_domain, current_period(), *clean.values()))
    except Exception:  # noqa: BLE001
        logger.exception("Could not record usage for %s", shop_domain)


async def add_tokens(
    pool: AsyncConnectionPool, shop_domain: str, input_tokens: int, output_tokens: int
) -> None:
    if not (input_tokens or output_tokens):
        return
    try:
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO tenant_usage_monthly (shop_domain, period, input_tokens, output_tokens)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (shop_domain, period) DO UPDATE SET
                    input_tokens  = tenant_usage_monthly.input_tokens  + EXCLUDED.input_tokens,
                    output_tokens = tenant_usage_monthly.output_tokens + EXCLUDED.output_tokens
                """,
                (shop_domain, current_period(), int(input_tokens), int(output_tokens)),
            )
    except Exception:  # noqa: BLE001
        logger.exception("Could not record token usage for %s", shop_domain)


# --------------------------------------------------------------------------
# "Saved for you": self-service events (no PII: only a keyed hash of the order number)
# --------------------------------------------------------------------------
def order_ref_hash(shop_domain: str, order_number: str | None) -> str | None:
    digits = re.sub(r"\D", "", str(order_number or ""))
    return keyed_hash(f"{shop_domain}:{digits}", "self-service-order") if digits else None


async def record_self_service_event(
    pool: AsyncConnectionPool, shop_domain: str, kind: str, order_number: str | None = None
) -> None:
    """Count one thing the assistant handled. Never raises: counting must not break a chat.

    Order lookups are counted once per order per 24 hours, so a shopper asking twice counts once.
    """
    if kind not in SELF_SERVICE_KINDS:
        raise ValueError(f"Unknown self-service event: {kind}")
    try:
        ref = order_ref_hash(shop_domain, order_number)
        async with pool.connection() as conn:
            if kind == "order_lookup" and ref:
                await conn.execute(
                    """
                    INSERT INTO self_service_events (shop_domain, kind, order_ref)
                    SELECT %(s)s, %(k)s, %(r)s
                    WHERE NOT EXISTS (
                        SELECT 1 FROM self_service_events
                        WHERE shop_domain = %(s)s AND kind = %(k)s AND order_ref = %(r)s
                          AND created_at > NOW() - INTERVAL '24 hours'
                    )
                    """,
                    {"s": shop_domain, "k": kind, "r": ref},
                )
            else:
                await conn.execute(
                    "INSERT INTO self_service_events (shop_domain, kind, order_ref) VALUES (%s, %s, %s)",
                    (shop_domain, kind, ref),
                )
    except Exception:  # noqa: BLE001
        logger.exception("Could not record self-service event for %s", shop_domain)


async def self_service_counts(pool: AsyncConnectionPool, shop_domain: str) -> dict[str, int]:
    """This calendar month's (UTC) self-service event counts, one key per kind (0 when none)."""
    counts = {kind: 0 for kind in SELF_SERVICE_KINDS}
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT kind, count(*) AS n FROM self_service_events
            WHERE shop_domain = %s AND created_at >= date_trunc('month', NOW() AT TIME ZONE 'UTC') AT TIME ZONE 'UTC'
            GROUP BY kind
            """,
            (shop_domain,),
        )
        for row in await cursor.fetchall():
            if row["kind"] in counts:
                counts[row["kind"]] = int(row["n"])
    return counts


async def list_tenants_with_usage(pool: AsyncConnectionPool) -> list[dict[str, Any]]:
    """Every tenant with this month's usage (for the super-admin table)."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT t.shop_domain, t.brand_name, t.plan_tier, t.monthly_message_quota, t.is_active,
                   t.suspended_at, t.suspended_reason, t.is_demo, t.demo_expires_at, t.created_at,
                   t.last_seen_at, t.escalation_email, t.demo_token, t.demo_slug,
                   COALESCE(u.messages, 0) AS messages,
                   COALESCE(u.conversations, 0) AS conversations,
                   COALESCE(u.input_tokens, 0) AS input_tokens,
                   COALESCE(u.output_tokens, 0) AS output_tokens,
                   COALESCE(u.checkout_clicks, 0) AS checkout_clicks,
                   COALESCE(u.tickets, 0) AS tickets,
                   COALESCE(u.errors, 0) AS errors,
                   COALESCE(u.retention_offers_shown, 0) AS retention_offers_shown,
                   COALESCE(u.retention_saves, 0) AS retention_saves,
                   (SELECT count(*) FROM tickets k
                      WHERE k.shop_domain = t.shop_domain AND k.status IS DISTINCT FROM 'resolved')
                      AS open_tickets
            FROM tenants t
            LEFT JOIN tenant_usage_monthly u ON u.shop_domain = t.shop_domain AND u.period = %s
            ORDER BY t.is_demo, COALESCE(u.messages, 0) DESC, t.shop_domain
            """,
            (current_period(),),
        )
        rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def set_plan_and_quota(
    pool: AsyncConnectionPool, shop_domain: str, plan_tier: str, monthly_message_quota: int
) -> bool:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            UPDATE tenants SET plan_tier = %s, monthly_message_quota = %s
            WHERE shop_domain = %s RETURNING shop_domain
            """,
            (plan_tier, monthly_message_quota, shop_domain),
        )
        return (await cursor.fetchone()) is not None


# --------------------------------------------------------------------------
# Suspension (survives uninstall / reinstall)
# --------------------------------------------------------------------------
async def is_blocked(pool: AsyncConnectionPool, shop_domain: str) -> bool:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT 1 FROM blocked_shops WHERE shop_domain = %s", (shop_domain,)
        )
        return (await cursor.fetchone()) is not None


async def suspend_tenant(
    pool: AsyncConnectionPool, shop_domain: str, reason: str, blocked_by: str = "super-admin"
) -> bool:
    """Kill switch: block the shop permanently (until activated) and deactivate its tenant row."""
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO blocked_shops (shop_domain, reason, blocked_by)
                VALUES (%s, %s, %s)
                ON CONFLICT (shop_domain) DO UPDATE
                    SET reason = EXCLUDED.reason, blocked_by = EXCLUDED.blocked_by, blocked_at = NOW()
                """,
                (shop_domain, reason[:300], blocked_by),
            )
            cursor = await conn.execute(
                """
                UPDATE tenants
                SET is_active = FALSE, suspended_at = NOW(), suspended_reason = %s
                WHERE shop_domain = %s RETURNING shop_domain
                """,
                (reason[:300], shop_domain),
            )
            return (await cursor.fetchone()) is not None


async def activate_tenant(pool: AsyncConnectionPool, shop_domain: str) -> bool:
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("DELETE FROM blocked_shops WHERE shop_domain = %s", (shop_domain,))
            cursor = await conn.execute(
                """
                UPDATE tenants
                SET is_active = TRUE, suspended_at = NULL, suspended_reason = NULL
                WHERE shop_domain = %s RETURNING shop_domain
                """,
                (shop_domain,),
            )
            return (await cursor.fetchone()) is not None


# --------------------------------------------------------------------------
# Failed order-lookup throttle (max 5 failures / 15 minutes per subject)
# --------------------------------------------------------------------------
async def lookup_blocked(pool: AsyncConnectionPool, shop_domain: str, subjects: list[str]) -> bool:
    if not subjects:
        return False
    async with pool.connection() as conn:
        cursor = await conn.execute(
            f"""
            SELECT subject_hash, count(*) AS failures FROM lookup_failures
            WHERE shop_domain = %s AND subject_hash = ANY(%s)
              AND created_at > NOW() - INTERVAL '{LOOKUP_WINDOW_MINUTES} minutes'
            GROUP BY subject_hash
            """,
            (shop_domain, subjects),
        )
        rows = await cursor.fetchall()
    return any(int(row["failures"]) >= LOOKUP_MAX_FAILURES for row in rows)


async def record_lookup_failure(
    pool: AsyncConnectionPool, shop_domain: str, subjects: list[str]
) -> None:
    try:
        async with pool.connection() as conn:
            for subject in subjects:
                await conn.execute(
                    "INSERT INTO lookup_failures (shop_domain, subject_hash) VALUES (%s, %s)",
                    (shop_domain, subject),
                )
    except Exception:  # noqa: BLE001
        logger.exception("Could not record a failed lookup")


# --------------------------------------------------------------------------
# Errors + audit log
# --------------------------------------------------------------------------
async def record_error(
    pool: AsyncConnectionPool, shop_domain: str | None, source: str, error_class: str, message: str
) -> None:
    try:
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO error_events (shop_domain, source, error_class, message) VALUES (%s, %s, %s, %s)",
                (shop_domain, source, error_class[:120], message[:500]),
            )
    except Exception:  # noqa: BLE001
        logger.exception("Could not record an error event")
    if shop_domain:
        await bump_usage(pool, shop_domain, errors=1)


async def recent_errors(pool: AsyncConnectionPool, limit: int = 20) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT ts, shop_domain, source, error_class, message FROM error_events ORDER BY ts DESC LIMIT %s",
            (limit,),
        )
        return [dict(r) for r in await cursor.fetchall()]


async def audit_log(
    pool: AsyncConnectionPool,
    actor: str,
    action: str,
    shop_domain: str | None = None,
    details: dict[str, Any] | None = None,
    ip: str | None = None,
) -> None:
    try:
        async with pool.connection() as conn:
            await conn.execute(
                """
                INSERT INTO admin_audit_log (actor, action, shop_domain, details, ip)
                VALUES (%s, %s, %s, %s::jsonb, %s)
                """,
                (actor, action, shop_domain, json.dumps(details or {}, default=str), ip),
            )
    except Exception:  # noqa: BLE001
        logger.exception("Could not write the audit log")


async def recent_audit(pool: AsyncConnectionPool, limit: int = 30) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT ts, actor, action, shop_domain, details FROM admin_audit_log ORDER BY ts DESC LIMIT %s",
            (limit,),
        )
        return [dict(r) for r in await cursor.fetchall()]


# --------------------------------------------------------------------------
# Demo (prospect sandbox) tenants
# --------------------------------------------------------------------------
async def create_demo_tenant(
    pool: AsyncConnectionPool,
    brand_name: str,
    source_url: str,
    catalog: list[dict[str, Any]],
    faq_markdown: str,
    days: int = 7,
    message_quota: int = 60,
) -> dict[str, Any]:
    shop_domain = f"demo-{secrets.token_hex(4)}.demo"
    token = secrets.token_urlsafe(18)  # the secret the page uses for chat calls; never shown in the link
    base = demo_slug_base(brand_name)
    async with pool.connection() as conn:
        taken_cursor = await conn.execute(
            "SELECT demo_slug FROM tenants WHERE demo_slug = %s OR demo_slug LIKE %s",
            (base, base.replace("%", "").replace("_", r"\_") + "-%"),
        )
        taken = {row["demo_slug"] for row in await taken_cursor.fetchall()}
        slug = base
        counter = 2
        while slug in taken:
            slug = f"{base}-{counter}"
            counter += 1
        cursor = await conn.execute(
            """
            INSERT INTO tenants (
                shop_domain, access_token, brand_name, faq_markdown, allow_auto_cancel, is_active,
                dashboard_token, is_demo, demo_token, demo_slug, demo_expires_at, demo_catalog,
                demo_source_url, monthly_message_quota, plan_tier
            ) VALUES (
                %s, %s, %s, %s, FALSE, TRUE, %s, TRUE, %s, %s,
                NOW() + make_interval(days => %s), %s::jsonb, %s, %s, 'demo'
            ) RETURNING *
            """,
            (
                shop_domain, encrypt_secret("demo"), brand_name[:120], faq_markdown,
                secrets.token_urlsafe(24), token, slug, days, json.dumps(catalog), source_url[:300],
                message_quota,
            ),
        )
        row = await cursor.fetchone()
    return _tenant_row(row)


def demo_slug_base(brand_name: str) -> str:
    """URL-safe readable name for a demo link: "Amir Adnan" -> "amir-adnan"."""
    folded = unicodedata.normalize("NFKD", brand_name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")[:40].strip("-")
    return slug if len(slug) >= 2 else "demo"


async def get_demo_by_token(pool: AsyncConnectionPool, token: str) -> dict[str, Any] | None:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT * FROM tenants WHERE is_demo AND demo_token = %s AND demo_expires_at > NOW()",
            (token,),
        )
        row = await cursor.fetchone()
    return _tenant_row(row) if row else None


async def get_demo_by_slug_or_token(pool: AsyncConnectionPool, key: str) -> dict[str, Any] | None:
    """The demo page link: a readable slug for new demos, the old random token for earlier ones."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT * FROM tenants WHERE is_demo AND (demo_slug = %s OR demo_token = %s) "
            "AND demo_expires_at > NOW() ORDER BY (demo_slug = %s) DESC LIMIT 1",
            (key, key, key),
        )
        row = await cursor.fetchone()
    return _tenant_row(row) if row else None


async def delete_demo(pool: AsyncConnectionPool, demo_token: str) -> bool:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT shop_domain FROM tenants WHERE is_demo AND demo_token = %s", (demo_token,)
        )
        row = await cursor.fetchone()
    if row is None:
        return False
    await delete_tenant_data(pool, row["shop_domain"])
    return True


# --------------------------------------------------------------------------
# Retention (90 days) + housekeeping
# --------------------------------------------------------------------------
async def run_retention_cleanup(
    pool: AsyncConnectionPool, retention_days: int = RETENTION_DAYS
) -> dict[str, int]:
    """Purge resolved tickets, idle conversations + checkpoints, expired demos, old logs."""
    stats = {"tickets": 0, "conversations": 0, "demos": 0}
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            DELETE FROM tickets
            WHERE status = 'resolved'
              AND COALESCE(resolved_at, created_at) < NOW() - make_interval(days => %s)
            RETURNING ticket_id
            """,
            (retention_days,),
        )
        stats["tickets"] = len(await cursor.fetchall())

        while True:  # conversations idle past retention, keeping any with an open ticket
            cursor = await conn.execute(
                """
                SELECT conversation_id, shop_domain FROM conversations cv
                WHERE cv.last_active_at < NOW() - make_interval(days => %s)
                  AND NOT EXISTS (
                      SELECT 1 FROM tickets k
                      WHERE k.conversation_id = cv.conversation_id AND k.status IS DISTINCT FROM 'resolved'
                  )
                LIMIT 200
                """,
                (retention_days,),
            )
            rows = await cursor.fetchall()
            if not rows:
                break
            thread_ids = [f"{r['shop_domain']}:{r['conversation_id']}" for r in rows]
            for table in CHECKPOINT_TABLES:
                await conn.execute(
                    sql.SQL("DELETE FROM {} WHERE thread_id = ANY(%s)").format(sql.Identifier(table)),
                    (thread_ids,),
                )
            await conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ANY(%s)",
                ([r["conversation_id"] for r in rows],),
            )
            stats["conversations"] += len(rows)

        cursor = await conn.execute(
            "SELECT shop_domain FROM tenants WHERE is_demo AND demo_expires_at < NOW()"
        )
        expired_demos = [r["shop_domain"] for r in await cursor.fetchall()]

        await conn.execute("DELETE FROM lookup_failures WHERE created_at < NOW() - INTERVAL '1 day'")
        await conn.execute("DELETE FROM error_events WHERE ts < NOW() - INTERVAL '30 days'")
        await conn.execute("DELETE FROM meta_webhook_events WHERE created_at < NOW() - INTERVAL '7 days'")

    for shop in expired_demos:
        await delete_tenant_data(pool, shop)
        stats["demos"] += 1
    return stats


# --------------------------------------------------------------------------
# Two-way human handoff: merchant replies <-> shopper widget
# --------------------------------------------------------------------------
# While a conversation is in "human takeover" the AI stays silent. Takeover is switched on by a
# merchant reply and expires by itself after HUMAN_TAKEOVER_TTL_HOURS without another reply, so a
# forgotten takeover can never silence the assistant forever.
_TAKEOVER_ACTIVE_SQL = (
    "(c.human_takeover AND c.last_human_reply_at IS NOT NULL "
    "AND c.last_human_reply_at > NOW() - make_interval(hours => %s))"
)


def _chat_row(row: Any) -> dict[str, Any]:
    return {
        "id": int(row["id"]),
        "sender": row["sender"],
        "body": row["body"],
        "created_at": row["created_at"],
    }


async def add_chat_message(
    pool: AsyncConnectionPool,
    shop_domain: str,
    conversation_id: str,
    sender: str,
    body: str,
) -> dict[str, Any]:
    """Store one handoff message. Raises LookupError if the conversation is not this shop's."""
    if sender not in CHAT_SENDERS:
        raise ValueError(f"Unknown sender: {sender}")
    cleaned = (body or "").strip()[:MAX_CHAT_BODY]
    if not cleaned:
        raise ValueError("Message body is empty")
    async with pool.connection() as conn:
        # Shop and conversation are copied from the conversations row, so a message can never be
        # attached to another tenant's conversation.
        cursor = await conn.execute(
            """
            INSERT INTO chat_messages (shop_domain, conversation_id, sender, body)
            SELECT shop_domain, conversation_id, %s, %s FROM conversations
            WHERE conversation_id = %s AND shop_domain = %s
            RETURNING id, sender, body, created_at
            """,
            (sender, cleaned, conversation_id, shop_domain),
        )
        row = await cursor.fetchone()
    if row is None:
        raise LookupError("Conversation not found for this shop")
    return _chat_row(row)


async def get_chat_messages_since(
    pool: AsyncConnectionPool,
    shop_domain: str,
    conversation_id: str,
    after_id: int = 0,
    limit: int = 100,
) -> list[dict[str, Any]]:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT id, sender, body, created_at FROM chat_messages
            WHERE shop_domain = %s AND conversation_id = %s AND id > %s
            ORDER BY id ASC LIMIT %s
            """,
            (shop_domain, conversation_id, max(0, int(after_id)), max(1, min(int(limit), 200))),
        )
        rows = await cursor.fetchall()
    return [_chat_row(row) for row in rows]


async def set_human_takeover(
    pool: AsyncConnectionPool, shop_domain: str, conversation_id: str, active: bool
) -> bool:
    """Switch takeover on (also refreshes last_human_reply_at) or off. False if not found."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            UPDATE conversations
            SET human_takeover = %s,
                last_human_reply_at = CASE WHEN %s THEN NOW() ELSE last_human_reply_at END
            WHERE conversation_id = %s AND shop_domain = %s
            RETURNING conversation_id
            """,
            (active, active, conversation_id, shop_domain),
        )
        return (await cursor.fetchone()) is not None


async def is_human_takeover(
    pool: AsyncConnectionPool, shop_domain: str, conversation_id: str
) -> bool:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            f"""
            SELECT {_TAKEOVER_ACTIVE_SQL} AS active FROM conversations c
            WHERE c.conversation_id = %s AND c.shop_domain = %s
            """,
            (HUMAN_TAKEOVER_TTL_HOURS, conversation_id, shop_domain),
        )
        row = await cursor.fetchone()
    return bool(row and row["active"])


async def get_conversation_poll_state(
    pool: AsyncConnectionPool, shop_domain: str, conversation_id: str
) -> dict[str, Any] | None:
    """One cheap read for widget polling: session hash, takeover flag and tenant status."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            f"""
            SELECT c.session_secret, {_TAKEOVER_ACTIVE_SQL} AS human_takeover, t.is_active
            FROM conversations c JOIN tenants t ON t.shop_domain = c.shop_domain
            WHERE c.conversation_id = %s AND c.shop_domain = %s
            """,
            (HUMAN_TAKEOVER_TTL_HOURS, conversation_id, shop_domain),
        )
        row = await cursor.fetchone()
    if row is None:
        return None
    return {
        "session_secret": row["session_secret"],
        "human_takeover": bool(row["human_takeover"]),
        "is_active": bool(row["is_active"]),
    }


async def append_faq_entry(
    pool: AsyncConnectionPool, shop_domain: str, entry: str, max_length: int = 50_000
) -> bool:
    """Atomically append text to the store FAQ. False if it would exceed max_length."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            UPDATE tenants SET faq_markdown = COALESCE(faq_markdown, '') || %s
            WHERE shop_domain = %s AND length(COALESCE(faq_markdown, '')) + length(%s) <= %s
            RETURNING shop_domain
            """,
            (entry, shop_domain, entry, max_length),
        )
        return (await cursor.fetchone()) is not None

# --------------------------------------------------------------------------
# Social AI: connected Facebook Pages / Instagram accounts and social conversations
# --------------------------------------------------------------------------
SOCIAL_CHANNELS = frozenset({"messenger", "instagram"})
_SOCIAL_ACCOUNT_COLUMNS = (
    "page_id, shop_domain, page_name, ig_user_id, ig_username, status, last_error, connected_at, updated_at"
)


def _social_account_row(row: Any, with_token: bool) -> dict[str, Any]:
    data = dict(row)
    token = data.pop("page_token", None)
    if with_token:
        data["page_token"] = decrypt_secret(str(token)) if token else ""
    return data


async def upsert_social_account(
    pool: AsyncConnectionPool,
    shop_domain: str,
    *,
    page_id: str,
    page_name: str | None,
    page_token: str,
    ig_user_id: str | None,
    ig_username: str | None,
    connected_by: str | None,
) -> dict[str, Any]:
    """Store (or refresh) a connected Page. A Page belongs to exactly one store: the latest connect wins.

    Only a person with a role on the Page can produce its token, so reconnecting from another store
    requires real Page access.
    """
    async with pool.connection() as conn:
        async with conn.transaction():
            if ig_user_id:  # an IG account can be linked to one Page only; drop a stale link
                await conn.execute(
                    "UPDATE social_accounts SET ig_user_id = NULL, ig_username = NULL "
                    "WHERE ig_user_id = %s AND page_id <> %s",
                    (ig_user_id, page_id),
                )
            cursor = await conn.execute(
                f"""
                INSERT INTO social_accounts
                    (page_id, shop_domain, page_name, ig_user_id, ig_username, page_token, status,
                     last_error, connected_by, connected_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, 'active', NULL, %s, NOW(), NOW())
                ON CONFLICT (page_id) DO UPDATE SET
                    shop_domain = EXCLUDED.shop_domain, page_name = EXCLUDED.page_name,
                    ig_user_id = EXCLUDED.ig_user_id, ig_username = EXCLUDED.ig_username,
                    page_token = EXCLUDED.page_token, status = 'active', last_error = NULL,
                    connected_by = EXCLUDED.connected_by, updated_at = NOW()
                RETURNING {_SOCIAL_ACCOUNT_COLUMNS}
                """,
                (page_id, shop_domain, page_name, ig_user_id, ig_username, encrypt_secret(page_token), connected_by),
            )
            row = await cursor.fetchone()
    if row is None:  # pragma: no cover - RETURNING always yields a row
        raise RuntimeError("Social account upsert returned no row")
    return dict(row)


async def list_social_accounts(pool: AsyncConnectionPool, shop_domain: str) -> list[dict[str, Any]]:
    """The store's connected Pages, without tokens (safe to show in the dashboard)."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            f"SELECT {_SOCIAL_ACCOUNT_COLUMNS} FROM social_accounts WHERE shop_domain = %s ORDER BY connected_at",
            (shop_domain,),
        )
        rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def get_social_account(
    pool: AsyncConnectionPool, *, page_id: str | None = None, ig_user_id: str | None = None
) -> dict[str, Any] | None:
    """Look up an active account (with its decrypted Page token) by Page id or Instagram account id."""
    if page_id:
        where, value = "page_id = %s", page_id
    elif ig_user_id:
        where, value = "ig_user_id = %s", ig_user_id
    else:
        return None
    async with pool.connection() as conn:
        cursor = await conn.execute(
            f"SELECT {_SOCIAL_ACCOUNT_COLUMNS}, page_token FROM social_accounts "
            f"WHERE {where} AND status = 'active'",
            (value,),
        )
        row = await cursor.fetchone()
    return _social_account_row(row, with_token=True) if row else None


async def get_social_account_for_shop(
    pool: AsyncConnectionPool, shop_domain: str, page_id: str
) -> dict[str, Any] | None:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            f"SELECT {_SOCIAL_ACCOUNT_COLUMNS}, page_token FROM social_accounts "
            "WHERE shop_domain = %s AND page_id = %s",
            (shop_domain, page_id),
        )
        row = await cursor.fetchone()
    return _social_account_row(row, with_token=True) if row else None


async def disconnect_social_account(pool: AsyncConnectionPool, shop_domain: str, page_id: str) -> bool:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            UPDATE social_accounts SET status = 'disconnected', page_token = '', updated_at = NOW()
            WHERE shop_domain = %s AND page_id = %s RETURNING page_id
            """,
            (shop_domain, page_id),
        )
        return (await cursor.fetchone()) is not None


async def mark_social_account_error(pool: AsyncConnectionPool, page_id: str, error: str) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE social_accounts SET status = 'error', last_error = %s, updated_at = NOW() WHERE page_id = %s",
            (error[:300], page_id),
        )


async def set_social_account_note(pool: AsyncConnectionPool, page_id: str, note: str | None) -> None:
    """Record a non-fatal problem (for example a failed webhook subscription) without disabling the Page."""
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE social_accounts SET last_error = %s, updated_at = NOW() WHERE page_id = %s",
            (note[:300] if note else None, page_id),
        )


async def delete_social_accounts_connected_by(pool: AsyncConnectionPool, connected_by: str) -> int:
    """Meta data-deletion callback: forget every Page this Facebook user connected."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "DELETE FROM social_accounts WHERE connected_by = %s RETURNING page_id", (connected_by,)
        )
        return len(await cursor.fetchall())


async def claim_meta_event(pool: AsyncConnectionPool, event_key: str) -> bool:
    """True the first time a key is seen (webhook dedupe / send-at-most-once), False afterwards."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "INSERT INTO meta_webhook_events (event_key) VALUES (%s) ON CONFLICT DO NOTHING RETURNING event_key",
            (event_key[:300],),
        )
        return (await cursor.fetchone()) is not None


async def release_meta_event(pool: AsyncConnectionPool, event_key: str) -> None:
    async with pool.connection() as conn:
        await conn.execute("DELETE FROM meta_webhook_events WHERE event_key = %s", (event_key[:300],))


async def meta_event_seen(pool: AsyncConnectionPool, event_key: str) -> bool:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT 1 AS seen FROM meta_webhook_events WHERE event_key = %s", (event_key[:300],)
        )
        return (await cursor.fetchone()) is not None


def social_user_hash(channel: str, account_id: str, user_id: str) -> str:
    return keyed_hash(f"{channel}:{account_id}:{user_id}", "social-user")


async def get_or_create_social_conversation(
    pool: AsyncConnectionPool, shop_domain: str, channel: str, page_id: str, user_id: str
) -> dict[str, Any]:
    """Find or create the conversation for one Instagram/Messenger user of one connected Page.

    Returns conversation_id, created (bool), last_inbound_at and ai_disclosed_at (before this message).
    """
    if channel not in SOCIAL_CHANNELS:
        raise ValueError(f"Unknown social channel: {channel}")
    user_hash = social_user_hash(channel, page_id, user_id)
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT conversation_id, last_inbound_at, ai_disclosed_at FROM conversations
            WHERE shop_domain = %s AND external_user_hash = %s
            """,
            (shop_domain, user_hash),
        )
        row = await cursor.fetchone()
        if row:
            return {**dict(row), "created": False}
        new_id = str(uuid.uuid4())
        cursor = await conn.execute(
            """
            INSERT INTO conversations
                (conversation_id, shop_domain, session_secret, channel, social_page_id,
                 external_user_hash, external_user)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (shop_domain, external_user_hash) WHERE external_user_hash IS NOT NULL DO NOTHING
            RETURNING conversation_id
            """,
            (new_id, shop_domain, sha256_hex(secrets.token_urlsafe(32)), channel, page_id, user_hash,
             encrypt_secret(user_id)),
        )
        inserted = await cursor.fetchone()
        if inserted is None:  # a concurrent webhook created it first
            cursor = await conn.execute(
                "SELECT conversation_id, last_inbound_at, ai_disclosed_at FROM conversations "
                "WHERE shop_domain = %s AND external_user_hash = %s",
                (shop_domain, user_hash),
            )
            row = await cursor.fetchone()
            return {**dict(row), "created": False}
    return {"conversation_id": new_id, "last_inbound_at": None, "ai_disclosed_at": None, "created": True}


async def find_social_conversation(
    pool: AsyncConnectionPool, shop_domain: str, channel: str, page_id: str, user_id: str
) -> str | None:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "SELECT conversation_id FROM conversations WHERE shop_domain = %s AND external_user_hash = %s",
            (shop_domain, social_user_hash(channel, page_id, user_id)),
        )
        row = await cursor.fetchone()
    return str(row["conversation_id"]) if row else None


async def touch_social_inbound(pool: AsyncConnectionPool, shop_domain: str, conversation_id: str) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE conversations SET last_inbound_at = NOW(), last_active_at = NOW() "
            "WHERE shop_domain = %s AND conversation_id = %s",
            (shop_domain, conversation_id),
        )


async def set_ai_disclosed(
    pool: AsyncConnectionPool, shop_domain: str, conversation_id: str, disclosed: bool
) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE conversations SET ai_disclosed_at = CASE WHEN %s THEN NOW() ELSE NULL END "
            "WHERE shop_domain = %s AND conversation_id = %s",
            (disclosed, shop_domain, conversation_id),
        )


async def get_social_conversation(
    pool: AsyncConnectionPool, shop_domain: str, conversation_id: str
) -> dict[str, Any] | None:
    """Channel details for a conversation. None for web chats (and unknown ids)."""
    async with pool.connection() as conn:
        cursor = await conn.execute(
            """
            SELECT channel, social_page_id, external_user, last_inbound_at FROM conversations
            WHERE shop_domain = %s AND conversation_id = %s AND channel IN ('messenger', 'instagram')
            """,
            (shop_domain, conversation_id),
        )
        row = await cursor.fetchone()
    if row is None:
        return None
    data = dict(row)
    data["external_user"] = decrypt_secret(str(data["external_user"])) if data.get("external_user") else ""
    return data


async def set_chat_message_mid(pool: AsyncConnectionPool, message_id: int, external_mid: str) -> None:
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE chat_messages SET external_mid = %s WHERE id = %s", (external_mid[:300], message_id)
        )


async def delete_chat_messages_by_mid(pool: AsyncConnectionPool, shop_domain: str, external_mid: str) -> int:
    async with pool.connection() as conn:
        cursor = await conn.execute(
            "DELETE FROM chat_messages WHERE shop_domain = %s AND external_mid = %s RETURNING id",
            (shop_domain, external_mid[:300]),
        )
        return len(await cursor.fetchall())
