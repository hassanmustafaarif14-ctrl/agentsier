# Agentsier handoff

Written 2026-12-12 from a read-through of the code, a test run and an import check. It is not a
record of past decisions: anything marked "inferred" comes from the code, not from the author.

## Status
- Code complete enough to run: 37 routes, app imports, 85/85 tests pass (Python 3.13, pinned deps in `requirements.txt`).
- Tests use fakes for Shopify, Postgres and Gemini. **Nothing has been run against real Postgres, a real Shopify store or real Gemini.**
- Not deployed from this checkout. `Dockerfile`, `railway.json` and `shopify.app.toml.example` are included but untested against a real build.
- The two-way human handoff (`main_changes.diff`) is applied in `main.py`, and since 2026-12-12 the widget supports it too: it shows merchant replies by polling `POST /apps/ai-support/messages` (15 s normally, 4 s while a human is in the chat, only while the chat panel is open and the tab visible). Browser tests: `npm install && npm test` (9 tests, jsdom). Not yet seen working in a real browser against a real merchant reply.

## How a chat turn works
1. Widget posts to the store's `/apps/ai-support` (App Proxy). `verified_proxy` checks Shopify's HMAC and timestamp.
2. `_chat_core` rate-limits by shop+IP, checks the conversation secret (stored as a hash), then:
   - if a human has taken over, it stores the message for the merchant and returns no AI reply;
   - otherwise it reserves one message from the monthly quota and runs the graph.
3. `agent_graph.py`: router -> specialist (`order`, `sales`, `policy`, `escalation`) -> tool loop.
4. `cancel_order` and `update_address` use LangGraph `interrupt()`; the widget shows yes/no buttons and the next request resumes the graph.
5. Tools check the thread belongs to the shop (`thread_id == shop:conversation_id`) before touching Shopify.

## Prospect demo pages (redesigned 2026-12-12)
- `/demo/<token>` now looks like a private storefront preview for the prospect: their brand colour (from the homepage `theme-color` meta tag when present and readable with white text, otherwise the default dark), their social-share image as the hero, up to 8 real products with images and prices linking to the real store, and a "Private demo prepared for ..., link valid until ..." ribbon.
- The widget runs in demo mode (`data-demo`, `data-open`, `data-greeting`, `data-starters`): opens by itself on screens wider than 640 px, shows 3-4 starter questions as buttons built from the store's own catalog, and says "Demo · order actions are simulated" in its header.
- Design follows what vendors do (prospect's own site as backdrop, starter buttons inside the chat, clearly labelled demo). Not done: a live iframe or screenshot of the real homepage (many stores block framing and screenshots need a headless browser), a Desktop/Mobile switch, and a realistic sample order (order tools still just say orders are simulated).
- Needs a real run: generate a demo for a real Shopify store from the super-admin page and look at it on a phone.

## Decisions visible in the code (inferred)
- Order access needs order number plus email or phone, or a logged-in customer; failed lookups are counted and blocked.
- Only UNFULFILLED orders can be cancelled or have an address changed; country/state changes need team review.
- Revenue and merchant-admin tools are deliberately not available to the model.
- Checkout and add-to-cart links are rebuilt from tool data; any other buy/cart link in model output is stripped.
- Tokens are Fernet-encrypted (`ENCRYPTION_KEY`, never lose it); customer emails are keyed hashes (`HASH_KEY`).
- Schema is created and migrated at startup with `CREATE/ALTER ... IF NOT EXISTS` (no migration tool).

## Order edits, store rules and "Saved for you" (added 2026-12-23, branch `order-edits`)
- **Item swap (`change_item` tool, order specialist).** A shopper can change the size, colour or another option of an item on an UNFULFILLED order. Same identity rule as the other order tools (order number + email or phone, or logged in). The tool picks the line the shopper means (asks "which item?" when unclear), finds the variant of the same product with the requested option values (options not mentioned keep their value), checks `availableForSale`, asks a yes/no confirmation ("Swap Hoodie (Size M) -> Hoodie (Size L)"), re-reads the order after the answer, then runs Shopify order editing: `orderEditBegin` -> `orderEditAddVariant` (same quantity) -> `orderEditSetQuantity` 0 with `restock: true` on the old line -> `orderEditCommit` with `notifyCustomer: true` and a staff note.
- **Price differences.** By default only same-price swaps are made: if the new variant's price differs from the price paid (original unit price), the tool refuses before asking and offers a ticket. Even at the same list price, if the staged edit changes the order's outstanding balance (lost line discount, tax), the edit is NOT committed (an uncommitted edit session changes nothing). With **Also allow swaps that change the price** on: a higher price is committed and Shopify emails the customer an invoice for the difference; a lower price is committed and a ticket asks the merchant to refund the difference (Shopify does not refund automatically).
- **Not swapped:** fulfilled / partially fulfilled / cancelled orders, lines already (partly) shipped, lines Shopify marks not `merchantEditable`, products with one variant, swaps to a different product (ticket instead). Demo tenants simulate the swap on sample order #1002.
- **Store rules (Store settings > Order changes in chat), new tenant columns:** `allow_address_change` (default on), `allow_item_swap` (default on), `allow_price_change_swaps` (default off), `edit_window_hours` (default 0 = until the order ships; N = only within N hours of the order). Cancelling keeps using the existing `allow_auto_cancel` switch (not duplicated) plus its own `cancellation_window_hours` and tags. One shared guard (`order_change_block_reason` in `shopify_tools.py`) enforces the switch and the edit window in `cancel_order`, `update_address` and `change_item`, before the confirmation and again after it, and every refusal offers a ticket.
- **"Saved for you" card** on the dashboard home: table `self_service_events` (shop, kind, keyed hash of the order number, time; no names, emails or addresses) records order/tracking answers (once per order per 24 h), cancellations, address changes, item swaps and tickets created. The card loads `GET /merchant/<shop>/saved` and shows this month's counts (UTC), "solved without a ticket" vs "tickets created", and time saved at 4 minutes per solved request (`SAVED_MINUTES_PER_ACTION` env var to change). Rows are deleted with the tenant (cascade); demo chats are not counted.

### New Shopify scope: `write_order_edits` (action needed)
Item swaps need the `write_order_edits` access scope (per Shopify's order-editing guide; write access includes read). It is added to `shopify-app/shopify.app.toml`, `shopify-app/agentsier-support-ai/shopify.app.toml`, `shopify.app.toml.example` and `OAUTH_SCOPES` in `main.py`. Until a store grants it, `change_item` answers "I can't change items on this store's orders automatically yet" and offers a ticket; nothing else changes.
1. Merge the PR and deploy the backend on Render (Manual Deploy).
2. From the folder with your active `shopify.app.toml` run `shopify app deploy` (this releases the new scope list). The toml files still point at the old Railway URL; update them to `https://agentsier-api.onrender.com` in the same deploy if that has not been done yet.
3. Each installed store must approve the new permission: open the app from the store's Shopify admin and accept the update prompt, or simply reinstall via `https://agentsier-api.onrender.com/shopify/install?shop=<store>.myshopify.com` (re-runs OAuth and saves a token with the new scope). Do this first on `agentsier-demo`.
4. Test on a dev store: place an order for a product with sizes, ask the chat "change my hoodie to size L" with the order number + email, confirm, and check the order timeline in Shopify shows the edit.

## Left to do (priority order)
1. Run end to end on a Shopify dev store: install, chat, order lookup, cancel, address change, product cards, handoff.
2. Deploy with the included Dockerfile / `railway.json`; set all `.env.example` variables; freeze a full lock file after the first good deploy.
3. Billing: plan tiers and quotas exist but nothing charges merchants (Shopify Billing API not implemented).
4. Shopify app config: merge `shopify.app.toml.example` into your `shopify.app.toml` (declares the three compliance webhooks, scopes and app proxy; verify with `shopify app deploy`); request protected customer data access in the Partner dashboard; decide whether `read_all_orders` is needed (default `read_orders` covers about 60 days).
5. Review CORS (`allow_origins=["*"]`, harmless without credentials but wider than needed) and load-test the handoff polling endpoint. Each open widget polls the DB every 15 s; a backend `escalated` flag in chat replies would let idle chats skip polling.
   - Merchant replies only reach a shopper whose chat panel is open; closed-tab shoppers rely on the reply email (needs `SMTP_*`).
6. Add monitoring/alerting (errors are only written to the `error_events` table).
7. Test Urdu / Roman Urdu / Arabic replies against real Gemini.
8. Replace the migration-by-ALTER approach once the schema stops changing.

## Test notes
- `make_config()` uses conversation `c1`, matching `make_state()`. Tests must not pass another ID: the tool's thread-ownership check will (correctly) refuse it.
- On resume after a confirmation the tool re-runs from the top, so a status change is normally caught by the first check; the post-confirmation re-check is a second line of defence.

- `widget.js` and `extensions/agentsier-chat/assets/agentsier-widget.js` must stay identical (a Python test checks it); `tests_js/widget.test.js` tests the widget's behaviour.

## Social AI: Instagram DMs, Messenger, comment-to-DM (added 2026-12-19, branch `social-ai`)
Research with Meta sources: `docs/SOCIAL_AI_RESEARCH.md`. Design: `docs/SOCIAL_AI_ARCHITECTURE.md`.

- **Off by default.** Nothing changes until `META_APP_ID`, `META_APP_SECRET` and `META_VERIFY_TOKEN` are all set on Render. Without them every Meta route returns 404 and the dashboard has no social section.
- **Same agent.** `_chat_core` was split: `run_agent_turn()` in `main.py` now holds the turn (takeover check, quota, graph, confirmation resume) and both the widget and `social_meta.py` call it. The widget's JSON is unchanged (a test checks it).
- **Files:** `social_meta.py` (Graph API client, webhook signature + parsing, Messenger/IG formatting, event processing), routes and dashboard pieces in `main.py`, tables/columns and queries in `database.py`, tests in `test_social.py` (32 tests, fakes only).
- **Flow:** merchant clicks **Connect Instagram & Facebook** in their dashboard -> Facebook Login for Business -> picks Pages / IG accounts on Meta's screen -> `/meta/callback` stores encrypted Page tokens and subscribes each Page. Messages arrive at `/webhooks/meta`, are acknowledged at once and answered in a background task.
- **Rules kept:** order look-ups still need order number + email or phone in DMs. Merchant replies from the dashboard go to the DM: normal inside 24 h, `HUMAN_AGENT` tag from 24 h to 7 days, refused (409) after 7 days. A reply typed in the Instagram/Facebook inbox pauses the AI for that chat (24 h, like a dashboard reply). The first AI reply in a chat says it is an AI assistant.
- **Comment-to-DM** is off per store until the merchant ticks it in Store settings; it sends one private DM per matching comment (keywords like price, link, size) and never answers in public.
- **Not yet done / risks:** never run against real Meta, Postgres or Gemini (SQL was checked with Postgres's parser only). Social chats without a ticket are not listed in the dashboard. Handover protocol (several apps on one Page) not supported. Attachments get a fixed text reply. In-process background tasks: a Render restart mid-reply loses that reply. Render free instances sleep; Meta unsubscribes a Page after about 1 hour of failed deliveries, so use a paid instance (or an uptime ping) before going live.

### Meta setup checklist for Hassan
1. **Developer account** at developers.facebook.com (your own Facebook account), with 2FA on.
2. **Meta Business portfolio** (business.facebook.com) for Agentsier. Start **Business verification** early (legal name, address, phone, website agentsier.com, a document). Human Agent and Advanced Access need it.
3. **Create the app**: type Business (or the use cases "Engage with customers on Messenger from Meta" and "Manage messaging & content on Instagram"), connected to the Agentsier business portfolio. Facebook Login for Business is added automatically.
4. **Facebook Login for Business > Configurations > Create**: token type *System-user access token* (recommended, does not expire) or *User access token*; assets: Pages and Instagram accounts; permissions below. Copy the **Configuration ID** into `META_CONFIG_ID`. Add `https://agentsier-api.onrender.com/meta/callback` as a Valid OAuth Redirect URI.
5. **Permissions to request**: `pages_show_list`, `pages_manage_metadata`, `pages_messaging`, `pages_read_engagement`, `instagram_basic`, `instagram_manage_messages`, `instagram_manage_comments`, `business_management`, plus the **Human Agent** feature (and `public_profile`, which Login for Business apps need with Advanced Access).
6. **Webhooks**: callback `https://agentsier-api.onrender.com/webhooks/meta`, verify token = the value of `META_VERIFY_TOKEN`. Subscribe the **Page** object to `messages`, `messaging_postbacks`, `message_echoes`, `feed`, and the **Instagram** object to `messages`, `messaging_postbacks`, `comments`. Use the dashboard's "Test" button; it should show 200.
7. **Render env vars** (api service > Environment): `META_APP_ID`, `META_APP_SECRET`, `META_VERIFY_TOKEN` (generate: `python -c "import secrets; print(secrets.token_urlsafe(32))"`), `META_CONFIG_ID`; optional `META_GRAPH_VERSION` (default v27.0). Set the verify token on Render *before* saving the webhook in Meta. In App settings > Advanced you may switch on **Require App Secret** (every call sends `appsecret_proof`).
8. **App settings > Basic**: Privacy Policy URL (agentsier.com/privacy must mention Instagram/Messenger messages, what is stored, 90-day retention, how to delete), Terms URL, app icon, category, and **Data Deletion Request URL** = `https://agentsier-api.onrender.com/meta/data-deletion`.
9. **Testers before approval**: App roles > add each pilot brand owner as **Tester** (they accept at developers.facebook.com/requests). Their Page must be linked to their Instagram professional (Business/Creator) account, and the IG account must be public for comment webhooks. Until approval only people with an app role can message the bot and be answered. Publish the app (Live) so webhooks are delivered.
10. **App Review screencasts** (one recording can be reused; English captions, show the real app):
    - *pages_show_list / business_management / pages_manage_metadata*: log into the Agentsier dashboard, click Connect Instagram & Facebook, pick the Page and IG account in Meta's dialog, return to the dashboard showing the connected account. Say that business_management is a dependency for pages_messaging, pages_show_list and instagram_manage_messages.
    - *pages_messaging*: from a tester account send the Page a Messenger message ("where is my order #1001?"), show the AI reply within 30 s, product cards, the yes/no quick replies for a cancellation, then open the ticket in the dashboard and send a human reply that arrives in Messenger.
    - *instagram_basic / instagram_manage_messages*: same on Instagram DM; also **unsend** a message and show it disappears from the dashboard transcript; type "human" and show the escalation ticket and a human reply.
    - *instagram_manage_comments / pages_read_engagement*: turn on Comment-to-DM in Store settings, comment "price?" under a post, show the single private DM arriving.
    - *Human Agent*: explain merchants are small teams who often reply next day or after weekends; show a dashboard reply to a chat older than 24 h being delivered.
11. After approval, switch the pilot brands from Tester to normal users (they just connect from their dashboard).
