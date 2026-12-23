# Social AI architecture (Instagram DMs, Instagram/Facebook comment-to-DM, Messenger)

Status: implemented on branch `social-ai`, tested only against fakes. Facts about Meta come from
`docs/SOCIAL_AI_RESEARCH.md`.

## Principles
1. **One agent.** Social messages run the exact same LangGraph graph, tools, quota, takeover and
   confirmation logic as the web widget. `_chat_core` was split: the turn itself now lives in
   `run_agent_turn()` (main.py) and both the widget and `social_meta.py` call it. Web responses are unchanged.
2. **Off unless configured.** If `META_APP_ID`, `META_APP_SECRET` or `META_VERIFY_TOKEN` is unset, every Meta route
   returns 404 and the dashboard shows no social section and no social settings.
3. **Acknowledge fast, work later.** The webhook verifies the signature, then returns `200 EVENT_RECEIVED` and
   processes events in a FastAPI background task (Meta wants a reply within 5 s).
4. **Tenant isolation by lookup, never by payload.** The tenant is found from our own `social_accounts` row for the
   Page id / IG account id in `entry[].id`; the thread id is always `shop:conversation_id` as on the web, so the tool
   layer's ownership check keeps working.

## Data model (database.py, created at startup with `IF NOT EXISTS`)
* `social_accounts` (one row per connected Facebook Page; the linked IG account rides on the same Page token)
  * `page_id` PK, `shop_domain` FK -> tenants ON DELETE CASCADE, `page_name`, `ig_user_id` (unique when set),
    `ig_username`, `page_token` (Fernet-encrypted, `enc1:` prefix), `status` (`active`|`disconnected`|`error`),
    `last_error`, `connected_by` (keyed hash of the merchant's app-scoped Facebook user id, for the data-deletion
    callback), `connected_at`, `updated_at`.
* `conversations` gains: `channel` (`web` default, `messenger`, `instagram`), `social_page_id`,
  `external_user_hash` (keyed hash of `channel:account:sender`, unique per shop+channel+page), `external_user`
  (Fernet-encrypted PSID/IGSID, needed to reply), `last_inbound_at` (drives the 24 h / 7 day windows),
  `ai_disclosed_at`. Social conversations get a random session secret hash (unused, column is NOT NULL).
* `chat_messages` gains `external_mid` so an unsent message can be deleted.
* `meta_webhook_events(event_key PK, created_at)`: dedupe + "claim once" table. Keys: `in:<mid>` (inbound message),
  `del:<mid>`, `out:<mid>` (ids we sent, used to recognise our own echoes), `pr:<comment_id>` (private reply sent), `echo:<mid>` (Meta-inbox reply already handled).
  Purged after 7 days by the existing daily retention job.
* `tenants` gains `social_ai_enabled` (default TRUE), `comment_dm_enabled` (default FALSE),
  `comment_dm_keywords`, `comment_dm_message`.

## Connect flow
1. Dashboard (only when Meta is configured) shows **Instagram & Facebook** with a **Connect Instagram & Facebook**
   button -> `GET /merchant/{shop}/social/connect` (merchant auth).
2. That sets an HttpOnly nonce cookie and redirects to Meta's OAuth dialog with `config_id=META_CONFIG_ID`
   (Facebook Login for Business; falls back to `scope=` if no config id) and a state = `shop.nonce.hmac(app_secret)`.
3. The merchant picks Pages / IG accounts in Meta's own asset picker (this is the "pick pages" step).
4. `GET /meta/callback`: check state signature + cookie nonce -> exchange code -> long-lived user token (best effort)
   -> `/me` (for the data-deletion mapping) -> `/me/accounts` with `instagram_business_account{id,username}` ->
   for each Page: store encrypted Page token, `POST /{page}/subscribed_apps` (`messages,messaging_postbacks,
   message_echoes,feed`). Failures are stored per Page in `status/last_error` and shown in the dashboard.
5. Disconnect: `POST /merchant/{shop}/social/{page_id}/disconnect` -> best-effort `DELETE subscribed_apps`, token wiped,
   status `disconnected`.
6. `POST /meta/data-deletion` (Meta signed_request) deletes the accounts that user connected and returns
   `{url, confirmation_code}`; `GET /meta/data-deletion/status` shows a plain status page.

## Webhook pipeline (`/webhooks/meta`)
```
GET  -> hub.mode=subscribe + constant-time verify_token check -> echo hub.challenge (text/plain)
POST -> X-Hub-Signature-256 check (raw body, app secret) -> 403 if bad
     -> parse JSON, queue background task, return 200 "EVENT_RECEIVED"
background:
  for entry in payload.entry:
    account = social_accounts by page_id (object=page) or ig_user_id (object=instagram); skip if none/inactive
    tenant  = get_tenant(account.shop_domain); skip if inactive, demo, or social_ai_enabled = false
    messaging[]:
      read/delivery/reaction/standby -> ignore
      is_echo -> ours (app_id == META_APP_ID or out:<mid> known) -> ignore
               -> otherwise a human replied from the Meta inbox -> human takeover on that conversation
      is_deleted -> claim del:<mid>, delete the stored message + remove it from the checkpoint
      message/postback -> claim in:<mid> (dedupe) -> per-sender rate limit -> conversation lookup/create
                       -> takeover? store for the merchant, no AI
                       -> typing_on -> run_agent_turn() -> format -> send (disclosure prefix on first reply)
    changes[] (field comments / feed item=comment verb=add):
      skip own comments; if comment_dm_enabled and keyword match -> claim pr:<comment_id> -> private reply once
```
* Quick-reply payloads `AGENTSIER_YES` / `AGENTSIER_NO` are turned into "yes"/"no" so the existing
  `_confirmation_decision()` resumes the LangGraph `interrupt()` exactly as the widget's buttons do.
* Attachment-only messages get a fixed "please describe it in text" reply (no Gemini call, no quota).
* Errors in the turn: recorded in `error_events` (source `social`) and the shopper gets a short fallback text.

## Outbound formatting (`social_meta.py`)
* Markdown is flattened (`[label](url)` -> `label: url`, `**x**` -> `x`).
* Splitting: Messenger 2000 characters, Instagram 1000 **UTF-8 bytes**; split at paragraph, line, sentence, then
  word boundaries; at most 5 parts per turn.
* Product cards -> one generic template (max 10 elements; title/subtitle 80 chars; image only if https; up to 3
  `web_url` buttons, 20-char titles: "Buy now", "Add to cart", "Buy <variant>").
* Confirmation -> text + 2 quick replies (labels truncated to 20 chars).
* AI disclosure ("I'm <brand>'s AI assistant. Type 'human' anytime to reach our team.") is prefixed to the first
  reply of a conversation, after the merchant hands a chat back to the AI, and after 7 days of silence.
* All Graph calls are form-encoded POSTs or GETs with `appsecret_proof`; tokens go in the body (POST) and httpx
  request logging is lowered to WARNING so GET URLs with tokens are never logged.

## Merchant replies to social threads
`POST /merchant/{shop}/tickets/{id}/reply` for a `messenger`/`instagram` conversation:
* last shopper message < 24 h -> `messaging_type=RESPONSE`
* 24 h to 7 days -> `MESSAGE_TAG` + `HUMAN_AGENT` (needs the Human Agent feature approved)
* > 7 days or unknown -> **409**, nothing stored, AI not paused
* The message is sent to Meta first; it is stored and the AI paused only if Meta accepted it (502 otherwise).
  No reply email is sent for social chats. Web chats keep the old behaviour.
* "Hand back to AI" resets `ai_disclosed_at` so the next AI reply re-discloses.

## Security
* Signature check on every POST; constant-time compares; signed OAuth state + nonce cookie.
* Page tokens and PSIDs/IGSIDs encrypted at rest (existing `ENCRYPTION_KEY`); lookups use keyed hashes (`HASH_KEY`).
* No tokens, app secret, PSIDs or message text in logs; `MetaAPIError` carries only code/subcode/type.
* Tenant derived from our DB row for the receiving account, never from user-controlled fields.
* Order tools keep the same rule: order number + email or phone (social users are never "logged in").

## Failure handling
* Graph 5xx / timeouts / rate-limit codes (4, 17, 32, 613) retried twice with backoff; 190 marks the account `error`
  ("reconnect needed"); 551/1545041 (user unavailable) and 10900 (already replied) are dropped quietly.
* Webhook processing never raises out of the background task (each event isolated).
* Dedupe makes Meta's retries harmless; private replies are claimed before sending so they go out at most once.

## Known limits (v1)
* Social conversations without a ticket are not listed in the dashboard (only escalations are).
* Handover protocol (multiple apps on one Page) is not implemented; `standby` events are ignored.
* No media understanding; attachments get a fixed text reply.
* Background tasks run in-process; if Render restarts mid-turn the message is lost (Meta has already had its 200).
