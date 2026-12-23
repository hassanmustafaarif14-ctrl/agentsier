# Agentsier: Shopify AI support and sales assistant

Multi-tenant SaaS: FastAPI + LangGraph + Postgres + Gemini, Shopify Admin GraphQL 2026-10, Shopify App Proxy.
Read `HANDOFF.md` (the handoff document) first for status, decisions and what is left.

## Layout
- `main.py`: FastAPI app (OAuth, App Proxy chat, webhooks, merchant dashboard, super-admin, demo pages)
- `agent_graph.py`: LangGraph router and specialist agents (order, sales, policy, escalation)
- `shopify_tools.py`: the six agent tools, Shopify GraphQL client, alerts
- `social_meta.py`: Social AI (Instagram DMs, Messenger, comment-to-DM): Graph API client, webhook parsing, formatting
- `database.py`: Postgres layer, migrations, encryption, metering, retention, handoff messages
- `widget.js`: storefront chat widget (Shadow DOM)
- `extensions/agentsier-chat/`: Shopify theme app extension (one-click widget install)
- `test_agent.py`: pytest suite (only against fakes, never real Postgres or Gemini)
- `test_social.py`: Social AI tests (fakes for Meta, Postgres and Gemini)
- `docs/SOCIAL_AI_RESEARCH.md`, `docs/SOCIAL_AI_ARCHITECTURE.md`: Meta research with sources, Social AI design
- `HANDOFF.md`: status, decisions, what is left
- `tests_js/`: widget tests (jsdom); `Dockerfile`, `railway.json`, `shopify.app.toml.example`: deployment
- `THEME_EXTENSION_SETUP.md`, `shopify.app.network-access.toml`: extension deployment
- `requirements.txt`, `.env.example`: dependencies and environment variables

## Run
    pip install -r requirements.txt
    cp .env.example .env   # fill it in
    uvicorn main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips="*"

## Test
    pytest -q test_agent.py test_social.py   # backend
    npm install && npm test         # widget (needs Node 20+)

Keep `extensions/agentsier-chat/assets/agentsier-widget.js` identical to `widget.js` (a test checks it).

## Order changes in chat
Shoppers can cancel, change the address of, or swap the size/colour of an item on an unshipped order (`change_item` uses Shopify order editing and needs the `write_order_edits` scope). Merchants control this in Store settings (on/off per action, same-price-only swaps, edit window in hours); the dashboard's "Saved for you" card counts what the assistant solved without a ticket. Details and the scope roll-out steps are in `HANDOFF.md`.
