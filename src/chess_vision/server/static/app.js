// Chess Vision — frontend vanilla.
// 1) MJPEG <img> tags consumen /stream.mjpg y /board.mjpg directamente.
// 2) SSE /api/events alimenta el panel de estado.
// 3) Botones envían POST /api/command; checkboxes idem.
// 4) Click sobre el frame original envía POST /api/corners con coords absolutas.

(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const conn = $("conn");

  // ---------- flash messages ----------
  let flashEl = null;
  function flash(msg, kind) {
    if (!flashEl) {
      flashEl = document.createElement("div");
      flashEl.className = "flash";
      document.body.appendChild(flashEl);
    }
    flashEl.textContent = msg;
    flashEl.className = "flash show " + (kind || "");
    clearTimeout(flash._t);
    flash._t = setTimeout(() => {
      flashEl.className = "flash " + (kind || "");
    }, 2200);
  }

  // ---------- API helpers ----------
  async function postJSON(url, body) {
    try {
      const r = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!r.ok) {
        const text = await r.text();
        throw new Error(`${r.status}: ${text}`);
      }
      return await r.json();
    } catch (err) {
      flash(`Error: ${err.message}`, "err");
      throw err;
    }
  }

  async function sendCommand(action) {
    const r = await postJSON("/api/command", { action });
    return r;
  }

  // ---------- buttons ----------
  document.querySelectorAll("button[data-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const action = btn.dataset.action;
      btn.disabled = true;
      try {
        await sendCommand(action);
        if (action === "save_pgn") flash("PGN guardado", "ok");
      } finally {
        btn.disabled = false;
      }
    });
  });

  // Checkbox toggle (sólo dispara el comando; el estado real lo refresca SSE).
  document.querySelectorAll('input[type="checkbox"][data-action]').forEach((cb) => {
    cb.addEventListener("change", () => sendCommand(cb.dataset.action));
  });

  // Settings checkboxes — POST /api/settings con la clave indicada.
  document.querySelectorAll('input[type="checkbox"][data-setting]').forEach((cb) => {
    cb.addEventListener("change", () => {
      const body = { [cb.dataset.setting]: cb.checked };
      postJSON("/api/settings", body).catch(() => {});
    });
  });

  // ---------- voz: anuncia la jugada sugerida ----------
  // Usa la Web Speech API del navegador. El audio sale por los altavoces del
  // cliente sin tocar el server. Algunos navegadores requieren un gesto de
  // usuario antes de hablar (el toggle inicial cuenta como gesto).
  const PROMO_ES = { q: "dama", r: "torre", b: "alfil", n: "caballo" };
  const voiceCb = $("t-voice");
  let voiceEnabled = false;
  let lastSpoken = "";

  function uciToSpoken(uci, side) {
    if (!uci || uci.length < 4) return uci || "";
    const from = uci.slice(0, 2);
    const to = uci.slice(2, 4);
    const promo = uci[4];
    const prefix = side === "w" ? "Blancas: " : side === "b" ? "Negras: " : "";
    let txt = `${prefix}${from[0]} ${from[1]}, ${to[0]} ${to[1]}`;
    if (promo && PROMO_ES[promo]) txt += `, corona ${PROMO_ES[promo]}`;
    return txt;
  }

  function speakMove(uci, side) {
    if (!voiceEnabled || !uci) return;
    const key = `${side || "?"}:${uci}`;
    if (key === lastSpoken) return;
    lastSpoken = key;
    if (!("speechSynthesis" in window)) return;
    const u = new SpeechSynthesisUtterance(uciToSpoken(uci, side));
    u.lang = "es-ES";
    u.rate = 0.95;
    speechSynthesis.cancel();
    speechSynthesis.speak(u);
  }

  voiceCb.addEventListener("change", () => {
    voiceEnabled = voiceCb.checked;
    if (!voiceEnabled) {
      speechSynthesis.cancel();
    } else {
      // Permite que el siguiente state SSE re-anuncie la jugada actual.
      lastSpoken = "";
    }
  });

  // ---------- modo de vista (cámara original / tablero cenital) ----------
  const main = $("main");
  const frameTitle = $("frame-title");
  const frameHint = $("frame-hint");
  const peekRow = $("peek-row");
  const peekCb = $("t-peek");

  let cornersLocked = false;
  let peekOriginal = false;

  function showingOriginal() {
    return !cornersLocked || peekOriginal;
  }

  function updateView() {
    const target = showingOriginal() ? "/stream.mjpg" : "/board.mjpg";
    const current = new URL(main.src, location.href).pathname;
    if (current !== target) {
      main.src = target;
    }
    if (showingOriginal()) {
      frameTitle.textContent = "Cámara";
      frameHint.textContent = cornersLocked ? "(vista temporal)" : "(click para marcar esquinas)";
      main.style.cursor = cornersLocked ? "default" : "crosshair";
    } else {
      frameTitle.textContent = "Tablero rectificado";
      frameHint.textContent = "";
      main.style.cursor = "default";
    }
    peekRow.hidden = !cornersLocked;
    if (!cornersLocked && peekOriginal) {
      peekOriginal = false;
      peekCb.checked = false;
    }
  }

  peekCb.addEventListener("change", () => {
    peekOriginal = peekCb.checked;
    updateView();
  });

  // ---------- click sobre la cámara original = esquina ----------
  // El <img> usa object-fit: contain, así que la caja del elemento puede
  // tener bandas vacías (letterbox) alrededor de la imagen real. Hay que
  // descontarlas para mapear el click al píxel correcto del frame natural.
  main.addEventListener("click", (e) => {
    if (cornersLocked) return; // ya hay 4 esquinas; ignora clicks
    if (!showingOriginal()) return;
    if (!main.naturalWidth) return;
    const rect = main.getBoundingClientRect();
    const nW = main.naturalWidth;
    const nH = main.naturalHeight;
    const scale = Math.min(rect.width / nW, rect.height / nH);
    const dispW = nW * scale;
    const dispH = nH * scale;
    const offX = (rect.width - dispW) / 2;
    const offY = (rect.height - dispH) / 2;
    const xImg = e.clientX - rect.left - offX;
    const yImg = e.clientY - rect.top - offY;
    if (xImg < 0 || yImg < 0 || xImg > dispW || yImg > dispH) return;
    const x = Math.round(xImg / scale);
    const y = Math.round(yImg / scale);
    postJSON("/api/corners", { x, y }).catch(() => {});
  });

  updateView();

  // ---------- SSE state ----------
  function applyState(s) {
    $("k-status").textContent = s.status || "—";
    $("k-turn").textContent = s.side_to_move
      ? (s.side_to_move === "w" ? "Blancas" : "Negras")
      : "—";
    $("k-moves").textContent = s.moves != null ? s.moves : 0;
    $("k-last").textContent = s.last_move || "—";

    let sugg = "—";
    if (s.suggestion) {
      const ev = s.eval != null
        ? (s.eval >= 0 ? "+" : "") + s.eval.toFixed(2)
        : "?";
      sugg = `${s.suggestion} (${ev})`;
    }
    $("k-sugg").textContent = sugg;
    $("k-fen").textContent = s.fen || "—";

    // Sincroniza checkbox de bboxes con el estado real del pipeline.
    const cb = $("t-bboxes");
    if (cb && cb.checked !== !!s.show_bboxes) cb.checked = !!s.show_bboxes;

    // Reglas: enroques (true si cualquiera de los 4 sigue habilitado).
    const cr = s.castling_rights || {};
    const anyCastling = !!(cr.K || cr.Q || cr.k || cr.q);
    const cbCastling = $("r-castling");
    if (cbCastling && cbCastling.checked !== anyCastling) cbCastling.checked = anyCastling;

    const cbEp = $("r-enpassant");
    if (cbEp && cbEp.checked !== !!s.en_passant_allowed) cbEp.checked = !!s.en_passant_allowed;

    if (cornersLocked !== !!s.corners_locked) {
      cornersLocked = !!s.corners_locked;
      updateView();
    }

    if (s.is_stable && s.in_sync && s.suggestion) {
      speakMove(s.suggestion, s.side_to_move);
    }
  }

  function connectSSE() {
    const es = new EventSource("/api/events");
    es.addEventListener("state", (ev) => {
      try {
        applyState(JSON.parse(ev.data));
        conn.textContent = "conectado";
        conn.className = "conn ok";
      } catch (_) {}
    });
    es.onopen = () => {
      conn.textContent = "conectado";
      conn.className = "conn ok";
    };
    es.onerror = () => {
      conn.textContent = "reconectando…";
      conn.className = "conn err";
      // EventSource reintenta automáticamente; no cerramos a mano.
    };
  }

  connectSSE();
})();
