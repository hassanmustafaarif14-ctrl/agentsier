# Social AI research: Instagram DMs, Instagram comment-to-DM, Facebook Messenger

Researched 2026-12-19 from Meta's official developer documentation (pages listed at the end were
actually fetched, not just searched). Graph API / Messenger Platform latest version at that date:
**v27.0** (stated on the Messenger changelog archive, the long-lived token guide and the Graph API
reference pages). Anything not confirmed on a fetched Meta page is marked **(unverified)**.

## 1. Which login: Facebook Login for Business (chosen)

| Option | What it gives | Fit for Agentsier |
|---|---|---|
| **Facebook Login for Business** (FLfB) | One login covers Messenger (Page), Instagram Messaging (IG account linked to a Page) and comments on both. Configuration ID replaces `scope`; the merchant picks Pages / IG accounts in Meta's own asset picker. Can issue User tokens or Business Integration System User (BISU) tokens. | **Chosen.** Meta calls it "the preferred authentication and authorization solution for tech providers building ... messaging ... solutions". Messenger needs a Page anyway. |
| Instagram API with Instagram Login | IG only, `graph.instagram.com`, Instagram User token, no Page needed. | Would need a second login for Messenger. Not chosen. |
| Instagram API with **Unified Login** (new in 2026) | IG via Instagram *or* Facebook login, BISU token, no Page needed, "recommended setup for new integrations; new Instagram API features are released only for this setup". | IG only (Messenger is not listed). Worth a later migration for IG-only brands without a Page. Not used now. |

An app may use either Facebook-based or Instagram-based login per product; we only use FLfB.

Token flow used:
1. `https://www.facebook.com/v27.0/dialog/oauth?client_id&redirect_uri&state&config_id&response_type=code&override_default_response_type=true`
2. Server exchanges `code` at `GET /v27.0/oauth/access_token` (client_id, client_secret, redirect_uri, code).
3. If the token is a normal User token, exchange it for a long-lived one (`grant_type=fb_exchange_token`, ~60 days).
4. `GET /me/accounts?fields=id,name,access_token,tasks,instagram_business_account{id,username}` returns Page
   tokens. Page tokens obtained from a long-lived user token **do not expire** (only invalidated, e.g.
   password change, app removal, permission loss).
5. For BISU tokens ("never expire", recommended by Meta for "sending automated responses as a Facebook
   Page"), the same `/me/accounts` call is expected to return the Pages assigned to the system user
   **(unverified for BISU; documented for user tokens)**.

## 2. Permissions (request only these)

| Permission | Why |
|---|---|
| `pages_show_list` | list the Pages the merchant granted |
| `pages_manage_metadata` | subscribe the Page to webhooks (`/{page-id}/subscribed_apps`) |
| `pages_messaging` | Send API on Messenger + private replies to FB comments |
| `pages_read_engagement` | Page `feed` webhooks (comments) and IG comment webhooks |
| `instagram_basic` | read the linked IG account id/username |
| `instagram_manage_messages` | IG DMs (receive + send) |
| `instagram_manage_comments` | IG `comments` webhooks + IG private replies |
| `business_management` | dependency for `pages_messaging`/`pages_show_list`/`instagram_manage_messages` under FLfB (state this in App Review) |
| Feature: **Human Agent** | `HUMAN_AGENT` tag (7-day human replies). Requires App Review **and** business verification. |

Advanced Access (App Review) is required to serve businesses Hassan does not own. Until then only people
with a role on the app (admins/developers/testers) produce webhooks and can be messaged.

## 3. Subscribing a Page

* Requirements: Page token from someone who can perform `MODERATE`, plus `pages_messaging` and `pages_manage_metadata`.
* `POST /{page-id}/subscribed_apps?subscribed_fields=messages,messaging_postbacks,message_echoes,feed` with the Page token.
* Instagram: the IG account must be linked to the Page. For "Facebook credentials" Meta says to POST the
  linked Page's `subscribed_apps` and select the Instagram fields (`messages`, `messaging_postbacks`, `comments`)
  on the app's Instagram webhook settings in the App Dashboard. Whether IG field names must also be listed in
  the Page `subscribed_fields` call is **(unverified)**; the code sends the Messenger/Page fields only.
* `DELETE /{page-id}/subscribed_apps` unsubscribes (used on disconnect).
* All messaging apps for the business must be subscribed; the app must be **published/Live** to receive webhooks.

## 4. Webhook verification and signatures

* Verification: `GET` with `hub.mode=subscribe`, `hub.verify_token`, `hub.challenge`; respond `200` with the
  challenge when the token matches, `403` otherwise.
* Every POST carries `X-Hub-Signature-256: sha256=<hex>` = HMAC-SHA256 of the **raw body** with the **App Secret**
  (Meta signs the escaped-unicode payload it sends, so hash the bytes as received, never re-serialised JSON).
* Respond `200` within **5 seconds** (Messenger docs). Process heavy work after acknowledging.
* Retries: Messenger retries "immediately ... a few more times"; alert after 15 min; after **1 hour** of failures
  the app is **unsubscribed from the Page/IG account** (Webhooks Disabled). Graph webhooks generally retry for up
  to 36 hours. Batches can carry up to 1000 updates. **Deduplicate** (Meta: "use the `mid` parameter").
* Ordering is not guaranteed; use `timestamp`.
* Optional mTLS (client cert CN `client.webhooks.fbclientcerts.com`) is available; not used (Render terminates TLS).

## 5. Payload shapes

Messenger (`object: "page"`, `entry[].id` = Page id):
```json
{"object":"page","entry":[{"id":"PAGE_ID","time":1,"messaging":[{"sender":{"id":"PSID"},"recipient":{"id":"PAGE_ID"},
 "timestamp":1,"message":{"mid":"m_1","text":"hi","quick_reply":{"payload":"X"}}}]}]}
```
* Postbacks: `messaging[].postback{title,payload,mid}`.
* Echoes (field `message_echoes`, Messenger only): `sender` = Page, `recipient` = PSID, `message.is_echo=true`,
  `message.app_id` = sending app. Since v12 messages typed in the **Page Inbox** carry app_id `263902037430900`.
* `standby` arrives when another app owns the thread (handover). We ignore it.

Instagram (`object: "instagram"`, `entry[].id` = IG professional account id):
* `messaging[]` with `sender.id` = IGSID, `message{mid,text,attachments,quick_reply,reply_to,is_echo,is_deleted,is_unsupported}`.
* There is **no separate echo field** on IG: our own sends come back on `messages` with `is_echo: true`.
* `is_deleted` = customer unsent a message: Meta requires deleting it ("Delete messages when you receive a
  webhooks notification to do so"; App Review tests "unsent message processing").
* GIFs/stickers produce no webhook; shares carry only a URL; story mentions arrive as attachments.

Comments:
* IG `changes[].field = "comments"`, `value{id, text, from{id, username}, media{id, media_product_type}, parent_id}`
  (Webhooks Reference: Instagram). Private accounts produce no comment webhooks; Advanced Access is required.
* FB `changes[].field = "feed"`, `value{item:"comment", verb:"add", comment_id, post_id, parent_id, from{id,name}, message}`
  (Webhooks Reference: Page). Ad posts do not send post webhooks but comments on ad posts do.

## 6. Sending

* `POST /v27.0/{page-id}/messages` with `recipient`, `messaging_type`, `message` (Page token). Instagram uses the
  same endpoint with the IGSID as recipient. The IG docs show form-encoded bodies
  (`recipient={...}&message={...}`), which lets us keep tokens out of URLs.
* `messaging_type`: `RESPONSE` (inside the window), `UPDATE`, `MESSAGE_TAG` (outside the window, with `tag`).
* **Standard messaging window: 24 hours** from the user's last action (up to 7 days after a click-to-message ad).
* **`HUMAN_AGENT` tag**: human (never automated) replies up to **7 days** after the user's last message; the only
  tag available on Instagram. Other tags (`CONFIRMED_EVENT_UPDATE`, `ACCOUNT_UPDATE`, `POST_PURCHASE_UPDATE`)
  return error 100 since 27 Apr 2026.
* Text limits: Messenger **2000 characters** (raised from 640 in 2017); Instagram **1000 bytes UTF-8**
  ("Text message must be less than 1,000 characters", "1,000 bytes or less"). Urdu/Arabic letters are 2 bytes each,
  so IG splitting must count bytes.
* Generic template (IG and Messenger): up to **10 elements**, `title` 80 chars, `subtitle` 80 chars, `image_url`,
  `default_action`, up to **3 buttons** (IG supports only `web_url` and `postback`). Not shown on IG web/desktop.
* Quick replies (IG): up to **13**, title truncated after **20 characters**, text only, not on desktop; tapping posts
  the title as a message and the webhook carries `message.quick_reply.payload`. Email/phone quick replies are
  disabled on IG.
* Sender actions: `typing_on` (auto-off after 20 s or when a reply is sent), `typing_off`, `mark_seen`.
* `appsecret_proof` = HMAC-SHA256(access_token, key=app_secret) hex; Meta recommends it on server calls and it
  can be required in App Settings > Advanced.

## 7. Private replies (comment-to-DM)

* One message per comment, within **7 days** of the comment (IG Live: only during the broadcast).
* `POST /{page-id}/messages` with `recipient: {"comment_id": "..."}` (FB also supports `post_id`).
* IG goes to the user's Inbox if they follow the account, else to Requests. The conversation can only continue
  once the user replies (then the normal 24 h window applies).
* Error `10900` "Activity already replied to"; `10903` "This user cant reply to this activity".
* IG private replies need `instagram_manage_comments` + `pages_messaging`, a Page token from someone with the
  `MESSAGING` task, the Human Agent feature and Advanced Access (per the IG Private Replies page).

## 8. Rate limits

* Messenger API: `200 * engaged users` calls per rolling 24 h.
* Send API: 300 calls/s per Page or IG account for text; 10/s for audio/video; per-thread throttling exists.
* Private replies: **750/hour per Page or IG account** for posts/reels; 100/s for IG Live comments.
* Conversations API: 2/s. High volume: a Page sending >40 msg/s, or an IG account above 72,000 messages, gets its
  inbox throttled.
* Error codes: 613 rate limit, 190 invalid token, 10/200 permissions, 551/1545041 person unavailable,
  368 abusive, 10904 Page has messaging disabled.

## 9. Policy items that shape the design

* **Bot disclosure**: where required by law (California, Germany called out) automated chats must disclose
  they are automated at the start of a thread, after a significant lapse of time, and when moving from human
  back to automation. Meta recommends it everywhere. We always disclose.
* **Responsiveness**: automated bots must respond to any user input within **30 seconds** (Messenger policy).
  We send `typing_on` immediately and a fallback text on errors.
* **Human escalation path is mandatory for IG messaging apps**: custom inbox in the same app, or Conversation
  Routing (handover) to the IG inbox. Agentsier's merchant dashboard (tickets + reply) is the custom inbox; native
  inbox replies are detected via echoes and pause the AI.
* Message tags must not carry promotional content.
* Handover protocol / Conversation Routing is only needed when several apps share a Page. Not implemented; we
  ignore `standby` and treat Page Inbox echoes as a human takeover.

## 10. App Review (apps for other businesses)

Screencast must show: logging into the app, granting permissions with FLfB (picking Pages/IG accounts), setting up
the automated experience, starting a conversation, the bot answering within 30 s, quick replies/templates,
**unsent message handling**, and human escalation (custom inbox reply). For `business_management` say it is a
dependency of `pages_messaging`, `pages_show_list`, `instagram_manage_messages`. Human Agent: explain why a reply
can take up to 7 days and record a human replying.

App Settings > Basic needs a Privacy Policy URL and either a data-deletion instructions URL or a
**Data Deletion Request Callback** (POST `signed_request`, HMAC-SHA256 of the payload with the app secret,
respond `{"url": ..., "confirmation_code": ...}`).

## 11. Not verified in Meta docs

* That `/me/accounts` returns Page tokens for BISU tokens (documented only for long-lived user tokens).
* Whether IG fields must also be passed to the Page `subscribed_apps` call (we rely on the app-level IG
  subscription in the dashboard plus the Page subscription).
* Whether IG echoes include `app_id` (documented for Messenger echoes only). The code also matches echoes
  against the message ids it sent itself.
* Whether an IG comment's `from.id` is the same IGSID that later appears as the DM `sender.id` (we do not rely on it).
* Exact error code/subcode Meta returns when sending outside the window (the code checks the window itself).
* Whether the Send API accepts JSON bodies with `access_token` in the body (we use form encoding, which is shown
  in the IG docs).

## Official pages fetched

* Messenger webhooks: https://developers.facebook.com/docs/messenger-platform/webhooks
* Graph webhooks getting started: https://developers.facebook.com/docs/graph-api/webhooks/getting-started
* Instagram messaging webhooks: https://developers.facebook.com/documentation/business-messaging/instagram-messaging/webhooks
* Instagram messaging overview: https://developers.facebook.com/documentation/business-messaging/instagram-messaging/overview.md
* Messenger + IG policy: https://developers.facebook.com/documentation/business-messaging/messenger-platform/policy.md
* Send a message (Messenger): https://developers.facebook.com/documentation/business-messaging/messenger-platform/send-messages.md
* Send a message (Instagram): https://developers.facebook.com/documentation/business-messaging/instagram-messaging/features/send-message.md
* Page messages reference v27.0 (tags, messaging_type, errors): https://developers.facebook.com/docs/graph-api/reference/page/messages/
* Human Agent feature: https://developers.facebook.com/documentation/development/features-reference/human-agent.md
* IG human agent escalation: https://developers.facebook.com/documentation/business-messaging/instagram-messaging/features/human-agent-escalation.md
* IG generic template: https://developers.facebook.com/documentation/business-messaging/instagram-messaging/generic-template.md
* IG quick replies: https://developers.facebook.com/documentation/business-messaging/instagram-messaging/features/quick-replies.md
* IG private replies: https://developers.facebook.com/documentation/business-messaging/instagram-messaging/features/private-replies.md
* Messenger private replies: https://developers.facebook.com/documentation/business-messaging/messenger-platform/discovery/private-replies.md
* Message echoes: https://developers.facebook.com/documentation/business-messaging/messenger-platform/webhooks/webhook-events/message-echoes.md
* Rate limits: https://developers.facebook.com/documentation/business-messaging/messenger-platform/overview/rate-limiting.md
* Changelog archive (v27.0, 2000-char limit, dedupe by mid): https://developers.facebook.com/documentation/business-messaging/messenger-platform/changelog/archive
* Instagram webhooks setup (FB / IG / Unified login): https://developers.facebook.com/documentation/instagram-platform/webhooks/setup
* Instagram webhooks reference (comments): https://developers.facebook.com/docs/graph-api/webhooks/reference/instagram
* Page webhooks reference (feed): https://developers.facebook.com/docs/graph-api/webhooks/reference/page
* Instagram API with Unified Login: https://developers.facebook.com/documentation/instagram-platform/instagram-api-with-unified-login
* Facebook Login for Business: https://developers.facebook.com/docs/facebook-login/facebook-login-for-business
* Long-lived tokens: https://developers.facebook.com/docs/facebook-login/guides/access-tokens/get-long-lived
* Secure requests / appsecret_proof: https://developers.facebook.com/docs/graph-api/guides/secure-requests
* IG App Review for other businesses: https://developers.facebook.com/documentation/business-messaging/instagram-messaging/app-review/apps-for-other-businesses.md
* Data deletion callback: https://developers.facebook.com/docs/development/create-an-app/app-dashboard/data-deletion-callback
