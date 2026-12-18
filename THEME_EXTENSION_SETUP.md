# Agentsier theme app extension: setup

What this replaces: pasting a `<script>` tag into `theme.liquid`. After this, a merchant switches the
widget on in the theme editor (Online Store > Themes > Customize > App embeds).

## Files
- `extensions/agentsier-chat/` : the extension (`blocks/agentsier-chat.liquid`, `assets/agentsier-widget.js`, `shopify.extension.toml`)
- `shopify.app.network-access.toml` : the `[network_access]` section to add to your `shopify.app.toml`

## Deploy (once, from your computer; needs Node 20+)
1. `npm install -g @shopify/cli@latest`
2. Make an extension-only app folder and link it to your EXISTING app (same client ID as `SHOPIFY_CLIENT_ID`):
   `shopify app init --template none`, then `shopify app config link` and choose your existing app.
   Linking copies your current app settings (scopes, redirect URLs, app proxy) into `shopify.app.toml`. Check that
   `[app_proxy]` shows prefix `apps`, subpath `ai-support` and your Railway URL before you continue.
3. Copy the `extensions/agentsier-chat` folder into that project's `extensions/` folder.
4. Add the `[network_access]` section from `shopify.app.network-access.toml` to `shopify.app.toml`.
5. `shopify app deploy`. Read the summary of changes it prints and confirm.
6. In the theme editor, open App embeds, switch on "Agentsier AI chat", then Save. (The install page and the
   merchant dashboard also have a "Turn on chat widget" button that opens the editor with it selected.)
7. Delete the old manual `<script>` line from `theme.liquid` (a duplicate would not load twice, but remove it).

## When you change widget.js
Copy it over and deploy again, otherwise stores keep the old copy:
`cp widget.js extensions/agentsier-chat/assets/agentsier-widget.js` then `shopify app deploy`.
(`test_extension_ships_the_current_widget` fails when the two files differ.)

## If something does not work
- `shopify.extension.toml` rejected: run `shopify app generate extension --template theme_app_extension`, then copy
  `blocks/agentsier-chat.liquid` and `assets/agentsier-widget.js` into the folder it creates.
- The button opens the editor but the embed is not selected: switch it on by hand under App embeds. Shopify has
  no API to switch an app embed on for a merchant, so they must press Save themselves.
