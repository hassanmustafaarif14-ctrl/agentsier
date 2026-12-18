/*!
 * AI Support chat widget — vanilla JS + Shadow DOM.
 *
 * Usage (theme or app embed):
 *   <script src="https://YOUR-APP/widget.js" data-shop="my-store.myshopify.com"
 *           data-brand="My Store" data-color="#111827" defer></script>
 *
 * Posts to the relative path /apps/ai-support so Shopify's App Proxy signs and
 * forwards the request to the FastAPI backend.
 */
(function () {
  "use strict";

  if (window.__aiSupportWidgetLoaded) return;

  var script =
    document.currentScript || document.querySelector("script[data-shop]");
  if (!script) return;

  var SHOP = (
    script.getAttribute("data-shop") ||
    (window.Shopify && window.Shopify.shop) ||
    ""
  ).trim();
  var BRAND = (script.getAttribute("data-brand") || "Support").trim();
  var colorAttr = (script.getAttribute("data-color") || "").trim();
  var ACCENT = /^#[0-9a-fA-F]{3,8}$/.test(colorAttr) ? colorAttr : "#111827";
  if (!SHOP) {
    console.warn("[ai-support] data-shop is required.");
    return;
  }
  window.__aiSupportWidgetLoaded = true;

  var PROACTIVE = (script.getAttribute("data-proactive") || "").toLowerCase() === "true";
  // Optional presentation settings (used by prospect demo pages; harmless elsewhere).
  var DEMO = (script.getAttribute("data-demo") || "").toLowerCase() === "true";
  var OPEN_ON_LOAD = (script.getAttribute("data-open") || "").toLowerCase() === "true";
  // data-mount="#selector": draw the chat inside that page element (always open, no launcher or
  // close button) instead of floating in the corner. Used by the split-screen prospect demo.
  var MOUNT_SELECTOR = (script.getAttribute("data-mount") || "").trim();
  var MOUNT_EL = null;
  if (MOUNT_SELECTOR) {
    try { MOUNT_EL = document.querySelector(MOUNT_SELECTOR); } catch (e) { MOUNT_EL = null; }
  }
  var EMBED = !!MOUNT_EL;
  // Optional header text for embedded demos: a title and an "online" status line with a green dot.
  var TITLE = (script.getAttribute("data-title") || "").trim().slice(0, 60);
  var STATUS = (script.getAttribute("data-status") || "").trim().slice(0, 40);
  var GREETING = (script.getAttribute("data-greeting") || "").trim().slice(0, 300);
  var STARTERS = [];
  try {
    var rawStarters = JSON.parse(script.getAttribute("data-starters") || "[]");
    if (Array.isArray(rawStarters)) {
      STARTERS = rawStarters
        .filter(function (x) { return typeof x === "string" && x.trim(); })
        .map(function (x) { return x.trim().slice(0, 60); })
        .slice(0, 5);
    }
  } catch (e) { /* ignore malformed starters */ }
  // data-seed: a finished first exchange shown when the chat is new (demo pages), so it looks alive on
  // arrival. It is only drawn: it is never saved or sent to the server.
  var SEED = [];
  try {
    var rawSeed = JSON.parse(script.getAttribute("data-seed") || "[]");
    if (Array.isArray(rawSeed)) {
      SEED = rawSeed
        .filter(function (m) { return m && (m.role === "user" || m.role === "bot") && typeof m.text === "string" && m.text.trim(); })
        .map(function (m) { return { role: m.role, text: m.text.trim().slice(0, 500), products: Array.isArray(m.products) ? m.products.slice(0, 2) : [] }; })
        .slice(0, 4);
    }
  } catch (e) { /* ignore a malformed seed */ }
  var HEADERLESS = (script.getAttribute("data-headerless") || "").toLowerCase() === "true";
  var endpointAttr = (script.getAttribute("data-endpoint") || "").trim();
  // Same-origin relative paths only, so the widget can never post to another site.
  var ENDPOINT = endpointAttr && /^\/[A-Za-z0-9_\-\/]*$/.test(endpointAttr) ? endpointAttr : "/apps/ai-support";
  var CLICK_URL = ENDPOINT.replace(/\/chat$/, "") + "/click";
  var NUDGE_KEY = "ai-support-nudge:" + SHOP;
  var STORAGE_KEY = "ai-support:" + SHOP;
  var MAX_STORED_MESSAGES = 60;
  var REQUEST_TIMEOUT_MS = 60000;
  var MAX_LENGTH = 2000;
  // Human handoff: merchant replies are fetched by polling (App Proxy cannot push). Only the real
  // storefront endpoint supports it; demo pages have no human takeover.
  var POLL_URL = /^\/apps\/[A-Za-z0-9_\-]+$/.test(ENDPOINT) ? ENDPOINT + "/messages" : null;
  var POLL_IDLE_MS = 15000;  // nobody has taken over: check rarely
  var POLL_LIVE_MS = 4000;   // a human is in the chat: check often

  /* ------------------------------------------------------------------ */
  /* State + persistence                                                 */
  /* ------------------------------------------------------------------ */
  var state = {
    conversation_id: null, session_secret: null, messages: [], pending: false, labels: null,
    last_id: 0,          // highest chat_messages id seen (poll cursor)
    human: false,        // a team member has taken over this conversation
    humanNoted: false    // the "team member joined" note was already shown
  };
  var busy = false;
  var polling = false;
  var pollDead = false;  // the server rejected our session: stop polling until a new one starts
  var pollTimer = null;

  function loadState() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      var parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        state.conversation_id = typeof parsed.conversation_id === "string" ? parsed.conversation_id : null;
        state.session_secret = typeof parsed.session_secret === "string" ? parsed.session_secret : null;
        state.messages = Array.isArray(parsed.messages) ? parsed.messages.slice(-MAX_STORED_MESSAGES) : [];
        state.pending = parsed.pending === true;
        state.labels = parsed.labels && typeof parsed.labels === "object" ? parsed.labels : null;
        state.last_id = typeof parsed.last_id === "number" && parsed.last_id > 0 ? parsed.last_id : 0;
        state.human = parsed.human === true;
        state.humanNoted = parsed.humanNoted === true;
      }
    } catch (e) {
      /* storage unavailable or corrupt: start fresh */
    }
  }

  function saveState() {
    try {
      state.messages = state.messages.slice(-MAX_STORED_MESSAGES);
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch (e) {
      /* storage may be blocked (private mode); the chat still works */
    }
  }

  function resetSession() {
    state.conversation_id = null;
    state.session_secret = null;
    state.pending = false;
    state.labels = null;
    state.last_id = 0;
    state.human = false;
    state.humanNoted = false;
    pollDead = false;
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    saveState();
  }

  /* ------------------------------------------------------------------ */
  /* Safe markdown rendering                                             */
  /* ------------------------------------------------------------------ */
  function escapeHtml(value) {
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  var BUY_URL = /\/(?:buy|cart)\/\d+:\d+(?:[?#].*)?$/;

  function linkHtml(label, url) {
    if (BUY_URL.test(url)) {
      return '<a class="buy" href="' + url + '" target="_blank" rel="noopener noreferrer">Buy Now \u2192</a>';
    }
    return '<a class="lnk" href="' + url + '" target="_blank" rel="noopener noreferrer">' + label + "</a>";
  }

  function renderInline(raw) {
    var stash = [];
    function hold(html) {
      stash.push(html);
      return "\u0000" + (stash.length - 1) + "\u0000";
    }
    var s = escapeHtml(String(raw).replace(/\u0000/g, ""));

    s = s.replace(/\[([^\]]+)\]\(((?:https?:\/\/|mailto:)[^\s)]+)\)/g, function (_m, label, url) {
      return hold(linkHtml(label, url));
    });
    s = s.replace(/(https?:\/\/[^\s<]*[^\s<.,;:!?)\]])/g, function (url) {
      return hold(linkHtml(url, url));
    });
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/(^|[^*])\*([^*\s][^*]*)\*(?!\*)/g, "$1<em>$2</em>");

    return s.replace(/\u0000(\d+)\u0000/g, function (_m, i) {
      return stash[Number(i)];
    });
  }

  function renderMarkdown(text) {
    var lines = String(text).replace(/\r\n/g, "\n").split("\n");
    var html = "";
    var paragraph = [];
    var listType = null;

    function flushParagraph() {
      if (paragraph.length) {
        html += "<p>" + paragraph.map(renderInline).join("<br>") + "</p>";
        paragraph = [];
      }
    }
    function closeList() {
      if (listType) {
        html += "</" + listType + ">";
        listType = null;
      }
    }

    lines.forEach(function (line) {
      var bullet = line.match(/^\s*[-*\u2022]\s+(.*)$/);
      var numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
      var heading = line.match(/^\s*#{1,6}\s+(.*)$/);
      if (bullet || numbered) {
        flushParagraph();
        var wanted = bullet ? "ul" : "ol";
        if (listType !== wanted) {
          closeList();
          html += "<" + wanted + ">";
          listType = wanted;
        }
        html += "<li>" + renderInline((bullet || numbered)[1]) + "</li>";
      } else if (heading) {
        flushParagraph();
        closeList();
        html += "<p><strong>" + renderInline(heading[1]) + "</strong></p>";
      } else if (line.trim() === "") {
        flushParagraph();
        closeList();
      } else {
        closeList();
        paragraph.push(line);
      }
    });
    flushParagraph();
    closeList();
    return html;
  }

  /* ------------------------------------------------------------------ */
  /* DOM + Shadow DOM CSS                                                */
  /* ------------------------------------------------------------------ */
  var CSS =
    ":host{all:initial;--accent:" + ACCENT + ";--bg:#ffffff;--fg:#111827;--muted:#6b7280;" +
    "--bubble:#f3f4f6;--border:#e5e7eb;--shadow:0 12px 40px rgba(0,0,0,.18);" +
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif}" +
    "@media (prefers-color-scheme:dark){:host{--bg:#1f2937;--fg:#f9fafb;--muted:#9ca3af;--bubble:#374151;--border:#374151}}" +
    "*,*::before,*::after{box-sizing:border-box}" +
    ".launcher{position:fixed;right:20px;bottom:calc(20px + env(safe-area-inset-bottom,0px));width:56px;height:56px;border-radius:50%;border:0;" +
    "background:var(--accent);color:#fff;cursor:pointer;box-shadow:var(--shadow);display:flex;" +
    "align-items:center;justify-content:center;z-index:2147483000;transition:transform .15s ease}" +
    ".launcher:hover{transform:scale(1.06)}" +
    ".launcher:focus-visible,.send:focus-visible,.close:focus-visible,.quick button:focus-visible{outline:3px solid #60a5fa;outline-offset:2px}" +
    ".launcher svg{width:26px;height:26px}" +
    ".panel{position:fixed;right:20px;bottom:calc(88px + env(safe-area-inset-bottom,0px));width:380px;max-width:calc(100vw - 24px);" +
    "height:560px;max-height:calc(100vh - 110px);background:var(--bg);color:var(--fg);border-radius:16px;" +
    "box-shadow:var(--shadow);display:none;flex-direction:column;overflow:hidden;z-index:2147483000;border:1px solid var(--border)}" +
    ".panel.open{display:flex}" +
    ":host(.embed){display:block;height:100%;color-scheme:light;--bg:#ffffff;--fg:#111827;--muted:#6b7280;--bubble:#f3f4f6;--border:#e5e7eb}" +
    ":host(.embed) .launcher,:host(.embed) .nudge,:host(.embed) .close.x{display:none}" +
    ":host(.embed.headerless) .head{display:none}" +
    ":host(.embed) .reset{font-size:13px;font-weight:600;border:1px solid rgba(255,255,255,.55);padding:5px 12px}" +
    ":host(.embed) .reset:hover{background:rgba(255,255,255,.15)}" +
    ".dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:#22c55e;margin-right:6px;vertical-align:baseline}" +
    ":host(.embed) .starters{flex-direction:row;flex-wrap:wrap;gap:8px;padding:10px 14px 0;margin:0;background:var(--bg)}" +
    ":host(.embed) .quick button,:host(.embed) .quick button.yes{background:#fff;color:#1f2937;border:1px solid #d6d3cc;border-radius:8px}" +
    ":host(.embed) .quick button:hover:not(:disabled){background:#1f2937;border-color:#1f2937;color:#fff}" +
    ":host(.embed) .log{padding:22px clamp(14px,4vw,28px);gap:12px}" +
    ":host(.embed) .msg{max-width:88%;font-size:15px}" +
    ":host(.embed) .bot{background:#fff;border:1px solid #e8e5df;border-radius:14px;color:var(--fg)}" +
    ":host(.embed) .user{background:#f1ede6;color:#1f2937;border-radius:14px}" +
    ":host(.embed) .botlabel{display:flex;align-items:center;gap:8px;align-self:flex-start;margin-top:4px;font-size:13px;font-weight:600;color:#1f2937}" +
    ":host(.embed) .avatar{width:26px;height:26px;border-radius:50%;background:#f1ede6;color:var(--accent);display:grid;place-items:center;font-size:13px}" +
    ":host(.embed) .cards{align-self:flex-start;width:100%;max-width:520px}" +
    ":host(.embed) .card{gap:0;padding:0;overflow:hidden;border-radius:14px;border-color:#e8e5df;background:#fff}" +
    ":host(.embed) .card img{width:112px;height:auto;aspect-ratio:3/4;border-radius:0;object-position:top center;align-self:stretch}" +
    ":host(.embed) .cbody{padding:14px 16px;gap:6px;justify-content:center}" +
    ":host(.embed) .ctitle{font-size:15px}:host(.embed) .cprice{font-size:14px}" +
    ".stock{display:inline-flex;align-items:center;gap:5px;align-self:flex-start;font-size:11px;font-weight:600;color:#15803d;background:#e8f6ee;border-radius:999px;padding:2px 9px}" +
    ".stock::before{content:'';width:6px;height:6px;border-radius:50%;background:#22a55a}" +
    ":host(.embed) .buy{background:#fff;color:#1f2937!important;border:1px solid #d6d3cc;border-radius:8px;padding:7px 14px;font-weight:600}" +
    ":host(.embed) .add{display:none}" +
    ".askmore{border:0;background:none;color:var(--muted);font:inherit;font-size:13px;text-decoration:underline;cursor:pointer;padding:6px 4px}" +
    ":host(.embed) .foot{border-top:0;padding:12px clamp(14px,4vw,28px) 4px}" +
    ":host(.embed) textarea{border-color:#d6d3cc;border-radius:12px;padding:12px 14px}" +
    ":host(.embed) textarea:focus{border-color:#1f2937}" +
    ":host(.embed) .send{width:42px;height:42px;padding:0;border-radius:10px;background:#1f2937;display:grid;place-items:center}" +
    ":host(.embed) .panel{position:static;display:flex;width:100%;max-width:none;height:100%;max-height:none;border-radius:0;box-shadow:none;border:0}" +
    ".head{background:var(--accent);color:#fff;padding:14px 16px;display:flex;align-items:center;justify-content:space-between}" +
    ".title{font-size:15px;font-weight:600}.sub{font-size:12px;opacity:.85;margin-top:2px}" +
    ".close{background:transparent;border:0;color:#fff;font-size:22px;line-height:1;cursor:pointer;padding:4px 8px;border-radius:8px}" +
    ".log{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px;scroll-behavior:smooth}" +
    ".msg{max-width:86%;padding:9px 12px;border-radius:14px;font-size:14px;line-height:1.45;word-wrap:break-word;overflow-wrap:anywhere}" +
    ".msg p{margin:0 0 6px}.msg p:last-child{margin-bottom:0}.msg ul,.msg ol{margin:4px 0 6px;padding-left:20px}" +
    ".msg code{background:rgba(127,127,127,.2);padding:1px 4px;border-radius:4px;font-size:13px}" +
    ".bot{background:var(--bubble);align-self:flex-start;border-bottom-left-radius:4px}" +
    ".agent{white-space:pre-wrap;border:1px solid var(--accent)}.agent .who{display:block;font-size:11px;font-weight:600;color:var(--accent);margin-bottom:2px}" +
    ".sys{align-self:center;max-width:92%;text-align:center;font-size:12px;color:var(--muted);padding:2px 8px}" +
    ".user{background:var(--accent);color:#fff;align-self:flex-end;border-bottom-right-radius:4px}" +
    ".lnk{color:#2563eb;text-decoration:underline}.user .lnk{color:#fff}" +
    ".buy{display:inline-block;margin:4px 0;padding:8px 16px;border-radius:999px;background:var(--accent);" +
    "color:#fff!important;font-weight:600;font-size:13px;text-decoration:none;transition:transform .12s ease,opacity .12s}" +
    ".buy:hover{transform:translateY(-1px);opacity:.92}" +
    ".quick{display:flex;gap:8px;align-self:flex-start;flex-wrap:wrap}" +
    ".quick button{border:1px solid var(--accent);background:var(--bg);color:var(--accent);padding:7px 14px;" +
    "border-radius:999px;font-size:13px;font-weight:600;cursor:pointer}" +
    ".quick button.yes{background:var(--accent);color:#fff}" +
    ".starters{display:flex;flex-direction:column;align-items:flex-start;gap:6px;margin-top:2px}" +
    ".starters button{border:1px solid var(--accent);background:var(--bg);color:var(--accent);padding:8px 14px;border-radius:999px;" +
    "font:inherit;font-size:13px;font-weight:600;cursor:pointer;text-align:left;max-width:100%;overflow-wrap:anywhere}" +
    ".starters button:hover{background:var(--accent);color:#fff}" +
    ".starters button:focus-visible{outline:3px solid #60a5fa;outline-offset:2px}" +
    ".quick button:disabled{opacity:.5;cursor:default}" +
    ".typing{display:flex;gap:4px;padding:12px 14px}.typing span{width:6px;height:6px;border-radius:50%;" +
    "background:var(--muted);animation:blink 1.2s infinite ease-in-out}" +
    ".typing span:nth-child(2){animation-delay:.15s}.typing span:nth-child(3){animation-delay:.3s}" +
    "@keyframes blink{0%,80%,100%{opacity:.25}40%{opacity:1}}" +
    ".foot{border-top:1px solid var(--border);padding:10px;display:flex;gap:8px;align-items:flex-end;background:var(--bg)}" +
    "textarea{flex:1;resize:none;border:1px solid var(--border);border-radius:12px;padding:9px 12px;font:inherit;" +
    "font-size:16px;max-height:96px;background:var(--bg);color:var(--fg);outline:none}" +
    "textarea:focus{border-color:var(--accent)}" +
    ".send{border:0;background:var(--accent);color:#fff;border-radius:12px;padding:0 16px;height:38px;font-weight:600;cursor:pointer}" +
    ".send:disabled{opacity:.5;cursor:default}" +
    ".cards{display:flex;flex-direction:column;gap:8px;align-self:stretch}" +
    ".card{display:flex;gap:10px;background:var(--bg);border:1px solid var(--border);border-radius:12px;padding:8px}" +
    ".card img{width:76px;height:76px;object-fit:cover;border-radius:8px;flex:none;background:var(--bubble)}" +
    ".cbody{display:flex;flex-direction:column;gap:4px;min-width:0;flex:1}" +
    ".ctitle{font-size:13px;font-weight:600;overflow-wrap:anywhere}.cprice{font-size:13px;color:var(--muted)}" +
    ".cbody select{font:inherit;font-size:12px;padding:4px 6px;border:1px solid var(--border);border-radius:8px;background:var(--bg);color:var(--fg);max-width:100%}" +
    ".cbody .buy{align-self:flex-start;margin:2px 0 0}" +
    ".btns{display:flex;flex-wrap:wrap;gap:6px;margin-top:2px}.btns .buy,.btns .add{margin:0}" +
    ".add{display:inline-block;padding:8px 14px;border-radius:999px;border:1px solid var(--accent);color:var(--accent)!important;background:var(--bg);font-weight:600;font-size:13px;text-decoration:none}" +
    ".nudge{position:fixed;right:20px;bottom:calc(88px + env(safe-area-inset-bottom,0px));max-width:260px;background:var(--bg);color:var(--fg);border:1px solid var(--border);border-radius:14px;padding:10px 30px 10px 12px;font-size:14px;box-shadow:var(--shadow);cursor:pointer;z-index:2147483000}" +
    ".nudge button{position:absolute;top:2px;right:4px;border:0;background:transparent;color:var(--muted);font-size:18px;cursor:pointer}" +
    "@media (max-width:480px){.panel{right:8px;left:8px;bottom:84px;width:auto;max-width:none;height:calc(100vh - 100px);height:calc(100dvh - 100px)}}" +
    "@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important;scroll-behavior:auto!important}}";

  var host = document.createElement("div");
  host.setAttribute("data-ai-support-widget", "");
  var root = host.attachShadow({ mode: "open" });

  var styleEl = document.createElement("style");
  styleEl.textContent = CSS;
  root.appendChild(styleEl);

  var launcher = document.createElement("button");
  launcher.className = "launcher";
  launcher.type = "button";
  launcher.setAttribute("aria-label", "Open chat with " + BRAND);
  launcher.setAttribute("aria-expanded", "false");
  launcher.innerHTML =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/></svg>';

  var panel = document.createElement("section");
  panel.className = "panel";
  panel.setAttribute("role", "dialog");
  panel.setAttribute("aria-label", BRAND + " support chat");

  var head = document.createElement("div");
  head.className = "head";
  var headText = document.createElement("div");
  var titleEl = document.createElement("div");
  titleEl.className = "title";
  titleEl.textContent = TITLE || BRAND;
  var subEl = document.createElement("div");
  subEl.className = "sub";
  var subText = document.createTextNode(
    STATUS || (DEMO ? "Demo \u00b7 order actions are simulated" : "Ask about orders, products or policies")
  );
  if (STATUS) {
    var dotEl = document.createElement("span");
    dotEl.className = "dot";
    subEl.appendChild(dotEl);
  }
  subEl.appendChild(subText);
  headText.appendChild(titleEl);
  headText.appendChild(subEl);
  var closeBtn = document.createElement("button");
  closeBtn.className = "close x";
  closeBtn.type = "button";
  closeBtn.setAttribute("aria-label", "Close chat");
  closeBtn.textContent = "\u00d7";
  var newBtn = document.createElement("button");
  newBtn.className = "close";
  newBtn.type = "button";
  newBtn.title = "New chat";
  newBtn.setAttribute("aria-label", "Start a new chat");
  newBtn.style.fontSize = "18px";
  newBtn.textContent = "\u21bb";
  var controls = document.createElement("div");
  controls.style.display = "flex";
  controls.style.alignItems = "center";
  controls.appendChild(newBtn);
  controls.appendChild(closeBtn);
  head.appendChild(headText);
  head.appendChild(controls);

  var log = document.createElement("div");
  log.className = "log";
  log.setAttribute("role", "log");
  log.setAttribute("aria-live", "polite");

  var foot = document.createElement("div");
  foot.className = "foot";
  var input = document.createElement("textarea");
  input.rows = 1;
  input.maxLength = MAX_LENGTH;
  input.placeholder = "Type your message\u2026";
  input.setAttribute("dir", "auto");
  input.setAttribute("aria-label", "Your message");
  var sendBtn = document.createElement("button");
  sendBtn.className = "send";
  sendBtn.type = "button";
  sendBtn.textContent = "Send";
  foot.appendChild(input);
  foot.appendChild(sendBtn);

  panel.appendChild(head);
  panel.appendChild(log);
  panel.appendChild(foot);
  root.appendChild(launcher);
  root.appendChild(panel);

  /* ------------------------------------------------------------------ */
  /* Rendering helpers                                                   */
  /* ------------------------------------------------------------------ */
  var quickEl = null;
  var typingEl = null;

  function scrollToEnd() {
    log.scrollTop = log.scrollHeight;
  }

  function safeUrl(value, pathPattern) {
    try {
      var u = new URL(value);
      if (u.protocol !== "https:") return null;
      if (pathPattern && !pathPattern.test(u.pathname)) return null;
      return u.href;
    } catch (e) {
      return null;
    }
  }

  function renderProducts(list) {
    var wrap = document.createElement("div");
    wrap.className = "cards";
    list.forEach(function (p) {
      var variants = (p.variants || []).filter(function (v) {
        return safeUrl(v.url, /\/(?:buy|cart)\/\d+:\d+$/);
      });
      if (!variants.length) return;

      var card = document.createElement("div");
      card.className = "card";
      var imgUrl = p.image ? safeUrl(p.image) : null;
      if (imgUrl) {
        var img = document.createElement("img");
        img.src = imgUrl;
        img.alt = p.title || "";
        img.loading = "lazy";
        img.referrerPolicy = "no-referrer";
        card.appendChild(img);
      }

      var body = document.createElement("div");
      body.className = "cbody";
      var title = document.createElement("div");
      title.className = "ctitle";
      title.textContent = p.title || "";
      title.setAttribute("dir", "auto");
      var price = document.createElement("div");
      price.className = "cprice";
      var btns = document.createElement("div");
      btns.className = "btns";
      var buy = document.createElement("a");
      buy.className = "buy";
      buy.target = "_blank";
      buy.rel = "noopener noreferrer";
      buy.textContent = "Buy Now \u2192";
      buy.addEventListener("click", function () { trackClick("buy"); });
      var add = document.createElement("a");
      add.className = "add";
      add.target = "_blank";
      add.rel = "noopener noreferrer";
      add.textContent = "Add to Cart";
      add.addEventListener("click", function () { trackClick("add"); });

      function sync(index) {
        var v = variants[index];
        price.textContent = v.price || "";
        buy.href = safeUrl(v.url);
        var addUrl = v.add_url ? safeUrl(v.add_url, /\/cart\/add$/) : null;
        if (addUrl) { add.href = addUrl; add.style.display = ""; } else { add.style.display = "none"; }
      }

      if (EMBED) {
        var badge = document.createElement("span");
        badge.className = "stock";
        badge.textContent = "In stock";  // only in-stock variants are ever returned as cards
        body.appendChild(badge);
      }
      body.appendChild(title);
      if (variants.length > 1) {
        var select = document.createElement("select");
        select.setAttribute("aria-label", "Choose option for " + (p.title || "product"));
        variants.forEach(function (v, i) {
          var opt = document.createElement("option");
          opt.value = String(i);
          opt.textContent = v.title || "Option " + (i + 1);
          select.appendChild(opt);
        });
        select.addEventListener("change", function () { sync(Number(select.value)); });
        body.appendChild(select);
      }
      body.appendChild(price);
      if (EMBED) buy.textContent = "Buy now";
      btns.appendChild(buy);
      btns.appendChild(add);
      if (EMBED) {
        var more = document.createElement("button");
        more.type = "button";
        more.className = "askmore";
        more.textContent = "Ask about this";
        more.addEventListener("click", function () { submit("Tell me more about " + (p.title || "this product")); });
        btns.appendChild(more);
      }
      body.appendChild(btns);
      sync(0);
      card.appendChild(body);
      wrap.appendChild(card);
    });
    return wrap.childNodes.length ? wrap : null;
  }

  function addBubble(role, text, products) {
    var el = document.createElement("div");
    var cls = role === "user" ? "msg user" : role === "agent" ? "msg bot agent" : role === "system" ? "msg sys" : "msg bot";
    el.className = cls;
    el.setAttribute("dir", "auto");
    if (role === "agent") {
      var who = document.createElement("span");
      who.className = "who";
      who.textContent = "Support team";
      el.appendChild(who);
      el.appendChild(document.createTextNode(text));  // plain text: never parsed as HTML
    } else if (role === "user" || role === "system") {
      el.textContent = text;
    } else {
      el.innerHTML = renderMarkdown(text);
    }
    if (EMBED && role === "bot") {
      var prev = log.lastElementChild;
      if (!prev || !(prev.classList.contains("bot") || prev.classList.contains("cards") || prev.classList.contains("botlabel"))) {
        var label = document.createElement("div");
        label.className = "botlabel";
        var avatar = document.createElement("span");
        avatar.className = "avatar";
        avatar.textContent = "\u2726";
        label.appendChild(avatar);
        label.appendChild(document.createTextNode(BRAND + " AI"));
        log.appendChild(label);
      }
    }
    log.appendChild(el);
    if (role === "bot" && Array.isArray(products) && products.length) {
      var cards = renderProducts(products);
      if (cards) log.appendChild(cards);
    }
    scrollToEnd();
    return el;
  }

  var startersEl = null;

  function clearStarters() {
    if (startersEl && startersEl.parentNode) startersEl.parentNode.removeChild(startersEl);
    startersEl = null;
  }

  // Suggested questions as buttons under the greeting: they show what the assistant can do and
  // remove the blank-input hesitation. They disappear as soon as the shopper sends anything.
  function showStarters() {
    clearStarters();
    if (!STARTERS.length) return;
    startersEl = document.createElement("div");
    startersEl.className = "starters";
    STARTERS.forEach(function (label) {
      var b = document.createElement("button");
      b.type = "button";
      b.textContent = label;
      b.setAttribute("dir", "auto");
      b.addEventListener("click", function () { submit(label); });
      startersEl.appendChild(b);
    });
    if (EMBED) {
      panel.insertBefore(startersEl, foot);  // embedded demo: suggestions sit just above the input
    } else {
      log.appendChild(startersEl);
      scrollToEnd();
    }
  }

  function clearQuickReplies() {
    if (quickEl && quickEl.parentNode) quickEl.parentNode.removeChild(quickEl);
    quickEl = null;
  }

  function showQuickReplies(labels) {
    clearQuickReplies();
    quickEl = document.createElement("div");
    quickEl.className = "quick";
    var yesLabel = labels && labels.yes ? String(labels.yes).slice(0, 40) : "Yes, confirm";
    var noLabel = labels && labels.no ? String(labels.no).slice(0, 40) : "No, cancel";
    [
      { label: yesLabel, cls: "yes" },
      { label: noLabel, cls: "no" },
    ].forEach(function (choice) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = choice.cls;
      b.textContent = choice.label;
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(quickEl.querySelectorAll("button"), function (x) {
          x.disabled = true;
        });
        submit(choice.label);
      });
      quickEl.appendChild(b);
    });
    log.appendChild(quickEl);
    scrollToEnd();
  }

  function showTyping() {
    typingEl = document.createElement("div");
    typingEl.className = "msg bot typing";
    typingEl.innerHTML = "<span></span><span></span><span></span>";
    typingEl.setAttribute("aria-label", "Assistant is typing");
    log.appendChild(typingEl);
    scrollToEnd();
  }

  function hideTyping() {
    if (typingEl && typingEl.parentNode) typingEl.parentNode.removeChild(typingEl);
    typingEl = null;
  }

  function setBusy(value) {
    busy = value;
    if (STATUS) subText.nodeValue = value ? "Thinking\u2026" : STATUS;
    sendBtn.disabled = value;
    input.disabled = value;
    if (!value && panel.classList.contains("open")) input.focus();
  }

  /* ------------------------------------------------------------------ */
  /* Network                                                             */
  /* ------------------------------------------------------------------ */
  function trackClick(kind) {
    if (!state.conversation_id || !state.session_secret) return;
    var payload = JSON.stringify({ conversation_id: state.conversation_id, session_secret: state.session_secret, kind: kind });
    try {
      if (navigator.sendBeacon && navigator.sendBeacon(CLICK_URL, new Blob([payload], { type: "application/json" }))) return;
    } catch (e) { /* fall through to fetch */ }
    try {
      fetch(CLICK_URL, { method: "POST", credentials: "same-origin", keepalive: true,
        headers: { "Content-Type": "application/json" }, body: payload });
    } catch (e) { /* tracking must never affect the shopper */ }
  }

  function postMessage(text) {
    var controller = typeof AbortController === "function" ? new AbortController() : null;
    var timer = controller ? setTimeout(function () { controller.abort(); }, REQUEST_TIMEOUT_MS) : null;
    return fetch(ENDPOINT, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({
        message: text,
        conversation_id: state.conversation_id,
        session_secret: state.session_secret,
      }),
      signal: controller ? controller.signal : undefined,
    }).then(
      function (res) { if (timer) clearTimeout(timer); return res; },
      function (err) { if (timer) clearTimeout(timer); throw err; }
    );
  }

  function handleReply(data) {
    if (data.conversation_id && data.session_secret) {
      state.conversation_id = data.conversation_id;
      state.session_secret = data.session_secret;
    }
    pollDead = false;
    if (data.human_takeover === true) {
      // A team member owns this chat: the AI stays silent and the reply is empty by design.
      state.human = true;
      state.pending = false;
      state.labels = null;
      if (!state.humanNoted) {
        state.humanNoted = true;
        var note = "A member of the support team is handling this chat. Their reply will appear here.";
        state.messages.push({ role: "system", text: note });
        addBubble("system", note);
      }
      saveState();
      schedulePoll();
      return;
    }
    state.human = false;
    state.humanNoted = false;
    var reply = typeof data.reply === "string" && data.reply ? data.reply : "Sorry, I didn't get that. Could you try again?";
    var products = Array.isArray(data.products) ? data.products : [];
    state.messages.push({ role: "bot", text: reply, products: products });
    state.pending = data.requires_confirmation === true;
    state.labels = state.pending && data.confirm_labels && typeof data.confirm_labels === "object" ? data.confirm_labels : null;
    saveState();
    addBubble("bot", reply, products);
    if (state.pending) showQuickReplies(state.labels);
    schedulePoll();
  }

  /* ------------------------------------------------------------------ */
  /* Human handoff polling                                               */
  /* ------------------------------------------------------------------ */
  function applyPoll(data) {
    var shown = false;
    (Array.isArray(data.messages) ? data.messages : []).forEach(function (m) {
      if (!m || typeof m.id !== "number" || m.id <= state.last_id || typeof m.body !== "string" || !m.body) return;
      var role = m.sender === "merchant" ? "agent" : "system";
      state.messages.push({ role: role, text: m.body, id: m.id });
      addBubble(role, m.body);
      if (role === "agent") state.humanNoted = true;
      shown = true;
    });
    if (typeof data.last_id === "number" && data.last_id > state.last_id) state.last_id = data.last_id;
    var human = data.human_takeover === true;
    if (!human && state.human) state.humanNoted = false;  // handed back to the AI
    state.human = human;
    if (shown || state.last_id) saveState();
  }

  function pollOnce() {
    if (!POLL_URL || polling || busy || pollDead || !state.conversation_id || !state.session_secret) {
      return Promise.resolve();
    }
    polling = true;
    var conversation = state.conversation_id;
    return fetch(POLL_URL, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      // POST keeps the session secret out of URLs and server access logs.
      body: JSON.stringify({ conversation_id: conversation, session_secret: state.session_secret, after_id: state.last_id }),
    })
      .then(function (res) {
        if (res.status === 403) { pollDead = true; return null; }
        return res.ok ? res.json() : null;  // 429 / 5xx: just try again later
      })
      .then(function (data) {
        if (data && conversation === state.conversation_id) applyPoll(data);
      })
      .catch(function () { /* offline: try again later */ })
      .then(function () { polling = false; });
  }

  function schedulePoll() {
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    if (!POLL_URL || pollDead || !state.conversation_id || !panel.classList.contains("open")) return;
    pollTimer = setTimeout(function () {
      pollTimer = null;
      if (document.hidden) { schedulePoll(); return; }
      pollOnce().then(schedulePoll);
    }, state.human ? POLL_LIVE_MS : POLL_IDLE_MS);
  }

  // The request did not reach the AI, so the server is still waiting for the shopper's yes/no.
  function restorePending(wasPending, labels) {
    if (!wasPending) return;
    state.pending = true;
    state.labels = labels;
    saveState();
    showQuickReplies(labels);
  }

  function submit(text) {
    text = String(text || "").trim();
    if (!text || busy) return;
    var wasPending = state.pending;
    var savedLabels = state.labels;
    clearQuickReplies();
    clearStarters();
    addBubble("user", text);
    state.messages.push({ role: "user", text: text });
    state.pending = false;
    state.labels = null;
    saveState();
    input.value = "";
    autosize();
    setBusy(true);
    showTyping();

    var retried = false;
    function attempt() {
      return postMessage(text).then(function (res) {
        if (res.status === 403 && !retried && state.conversation_id) {
          // Stale or invalid session: start a fresh conversation once.
          retried = true;
          resetSession();
          return attempt();
        }
        if (res.status === 429) {
          return { error: "You're sending messages too quickly. Please wait a moment and try again.", retry: true };
        }
        if (!res.ok) {
          return { error: "Sorry, something went wrong. Please try again in a moment." };
        }
        return res.json();
      });
    }

    attempt()
      .then(function (data) {
        hideTyping();
        if (data && data.error) {
          addBubble("bot", data.error);
          if (data.retry) restorePending(wasPending, savedLabels);
        } else {
          handleReply(data || {});
        }
      })
      .catch(function () {
        hideTyping();
        addBubble("bot", "I couldn't connect right now. Please check your connection and try again.");
        restorePending(wasPending, savedLabels);
      })
      .then(function () {
        setBusy(false);
      });
  }

  /* ------------------------------------------------------------------ */
  /* Events                                                              */
  /* ------------------------------------------------------------------ */
  function autosize() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 96) + "px";
  }

  function openPanel(auto) {
    hideNudge(true);
    panel.classList.add("open");
    launcher.setAttribute("aria-expanded", "true");
    if (auto !== true) input.focus();  // an automatic open must not pop the phone keyboard
    scrollToEnd();
    pollOnce().then(schedulePoll);
  }

  function closePanel() {
    if (EMBED) return;  // an embedded chat is always open
    if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
    panel.classList.remove("open");
    launcher.setAttribute("aria-expanded", "false");
    launcher.focus();
  }

  launcher.addEventListener("click", function () {
    if (panel.classList.contains("open")) closePanel();
    else openPanel();
  });
  closeBtn.addEventListener("click", closePanel);
  newBtn.addEventListener("click", function () {
    if (busy) return;
    clearQuickReplies();
    resetSession();
    state.messages = [];
    saveState();
    log.innerHTML = "";
    greet();
  });
  sendBtn.addEventListener("click", function () { submit(input.value); });
  input.addEventListener("input", autosize);
  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      submit(input.value);
    }
  });
  panel.addEventListener("keydown", function (e) {
    if (e.key === "Escape") closePanel();
  });

  /* ------------------------------------------------------------------ */
  /* Boot                                                                */
  /* ------------------------------------------------------------------ */
  var nudgeEl = null;

  function nudgeText() {
    var path = location.pathname || "";
    if (/\/products\//.test(path)) return "Questions about this product? Ask me!";
    if (/\/cart/.test(path)) return "Need help before you check out? Ask me!";
    return "Need help finding something? Ask me!";
  }

  function hideNudge(remember) {
    if (nudgeEl && nudgeEl.parentNode) nudgeEl.parentNode.removeChild(nudgeEl);
    nudgeEl = null;
    if (remember) {
      try { window.sessionStorage.setItem(NUDGE_KEY, "1"); } catch (e) { /* ignore */ }
    }
  }

  function showNudge() {
    if (panel.classList.contains("open") || nudgeEl) return;
    if (document.hidden) { setTimeout(showNudge, 5000); return; }
    nudgeEl = document.createElement("div");
    nudgeEl.className = "nudge";
    nudgeEl.setAttribute("role", "status");
    var text = document.createElement("span");
    text.setAttribute("dir", "auto");
    text.textContent = nudgeText();
    var close = document.createElement("button");
    close.type = "button";
    close.setAttribute("aria-label", "Dismiss");
    close.textContent = "\u00d7";
    close.addEventListener("click", function (e) { e.stopPropagation(); hideNudge(true); });
    nudgeEl.addEventListener("click", function () { openPanel(); });
    nudgeEl.appendChild(text);
    nudgeEl.appendChild(close);
    root.appendChild(nudgeEl);
  }

  // data-proactive="true": one gentle nudge after 25 seconds, once per browser session.
  function scheduleNudge() {
    if (!PROACTIVE || state.messages.length) return;
    try { if (window.sessionStorage.getItem(NUDGE_KEY)) return; } catch (e) { /* storage blocked: still nudge once */ }
    setTimeout(showNudge, 25000);
  }

  window.AgentsierWidget = {
    open: function () { openPanel(); },
    ask: function (text) { openPanel(); submit(text); },
    reset: function () { newBtn.click(); },
  };

  function greet() {
    if (SEED.length) {
      SEED.forEach(function (m) { addBubble(m.role, m.text, m.products); });
      showStarters();
      return;
    }
    addBubble("bot", GREETING || "Hi! I'm the " + BRAND + " assistant. I can check an order, help you find a product, or answer questions about shipping and returns.");
    showStarters();
  }

  function mount() {
    loadState();
    if (!state.messages.length) {
      greet();
    } else {
      state.messages.forEach(function (m) { addBubble(m.role, m.text, m.products); });
      if (state.pending) showQuickReplies(state.labels);
    }
    if (EMBED) {
      host.classList.add("embed");
      if (HEADERLESS) host.classList.add("headerless");
      sendBtn.setAttribute("aria-label", "Send");
      sendBtn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M3.4 20.4 21 12 3.4 3.6 3.3 10l12.6 2-12.6 2z"/></svg>';
      input.placeholder = "Ask anything as a shopper\u2026";
      newBtn.textContent = "Reset";
      newBtn.classList.add("reset");
      newBtn.style.fontSize = "";
      MOUNT_EL.appendChild(host);
      openPanel(true);
      return;
    }
    document.body.appendChild(host);
    // data-open: only where the chat sits beside the page. On a phone the open panel would cover the
    // whole page, so the visitor opens it from the launcher (or the page's own button) instead.
    if (OPEN_ON_LOAD && (window.innerWidth || 0) > 640) { openPanel(true); return; }
    scheduleNudge();
  }

  if (document.body) mount();
  else document.addEventListener("DOMContentLoaded", mount);
})();