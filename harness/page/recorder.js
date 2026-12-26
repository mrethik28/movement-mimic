(function () {
  "use strict";

  var state = {
    recording: false,
    t0: 0,
    events: [],
    meta: null,
    viewport: { width: 0, height: 0 },
  };

  function targetId(node) {
    if (!(node instanceof Element)) return null;
    var holder = node.closest("[data-testid]");
    if (holder) return holder.getAttribute("data-testid");
    if (node.id) return node.id;
    return null;
  }

  // Event timestamps share performance.now()'s time origin, so subtracting t0
  // yields a session-relative monotonic time. Fall back to performance.now()
  // for sources (e.g. scroll) that occasionally report a zero timestamp.
  function toSessionMs(stamp) {
    var raw = typeof stamp === "number" && stamp > 0 ? stamp : performance.now();
    var offset = raw - state.t0;
    if (!(offset >= 0)) offset = 0;
    return Math.round(offset * 1000) / 1000;
  }

  function push(event) {
    if (!state.recording) return;
    state.events.push(event);
  }

  function onPointerMove(event) {
    if (!state.recording) return;
    var samples = [];
    if (typeof event.getCoalescedEvents === "function") {
      samples = event.getCoalescedEvents();
    }
    if (!samples || samples.length === 0) samples = [event];

    var id = targetId(event.target);
    for (var i = 0; i < samples.length; i += 1) {
      var sample = samples[i];
      state.events.push({
        kind: "pointer",
        t_ms: toSessionMs(sample.timeStamp),
        x: sample.clientX,
        y: sample.clientY,
        buttons: event.buttons,
        target_id: id,
      });
    }
  }

  function onPointerButton(event) {
    if (!state.recording) return;
    state.events.push({
      kind: "pointer",
      t_ms: toSessionMs(event.timeStamp),
      x: event.clientX,
      y: event.clientY,
      buttons: event.buttons,
      target_id: targetId(event.target),
    });
  }

  function onKey(event) {
    if (!state.recording) return;
    if (event.type === "keydown" && event.repeat) return;
    state.events.push({
      kind: "key",
      t_ms: toSessionMs(event.timeStamp),
      key: event.key,
      phase: event.type === "keydown" ? "down" : "up",
      target_id: targetId(event.target),
    });
  }

  function onWheel(event) {
    if (!state.recording) return;
    state.events.push({
      kind: "wheel",
      t_ms: toSessionMs(event.timeStamp),
      dx: event.deltaX,
      dy: event.deltaY,
    });
  }

  function onScroll(event) {
    if (!state.recording) return;
    state.events.push({
      kind: "scroll",
      t_ms: toSessionMs(event.timeStamp),
      scroll_x: window.scrollX,
      scroll_y: window.scrollY,
    });
  }

  function onClick(event) {
    if (!state.recording) return;
    state.events.push({
      kind: "click",
      t_ms: toSessionMs(event.timeStamp),
      x: event.clientX,
      y: event.clientY,
      target_id: targetId(event.target),
    });
  }

  function onFocusIn(event) {
    if (!state.recording) return;
    state.events.push({
      kind: "focus",
      t_ms: toSessionMs(event.timeStamp),
      target_id: targetId(event.target),
    });
  }

  document.addEventListener("pointermove", onPointerMove, { capture: true, passive: true });
  document.addEventListener("pointerdown", onPointerButton, { capture: true, passive: true });
  document.addEventListener("pointerup", onPointerButton, { capture: true, passive: true });
  document.addEventListener("keydown", onKey, true);
  document.addEventListener("keyup", onKey, true);
  document.addEventListener("click", onClick, true);
  document.addEventListener("focusin", onFocusIn, true);
  window.addEventListener("wheel", onWheel, { capture: true, passive: true });
  window.addEventListener("scroll", onScroll, { capture: true, passive: true });

  window.__recorder = {
    start: function (meta) {
      state.recording = true;
      state.t0 = performance.now();
      state.events = [];
      state.meta = meta || {};
      state.viewport = { width: window.innerWidth, height: window.innerHeight };
    },
    stop: function () {
      state.recording = false;
      return state.events.length;
    },
    isRecording: function () {
      return state.recording;
    },
    dump: function () {
      state.recording = false;
      var meta = state.meta || {};
      return {
        schema_version: "0.1.0",
        id: meta.id || "unknown",
        label: meta.label || "synthetic",
        source: meta.source || "harness",
        persona_id: typeof meta.persona_id === "undefined" ? null : meta.persona_id,
        task_id: typeof meta.task_id === "undefined" ? null : meta.task_id,
        created_at: meta.created_at || new Date().toISOString(),
        viewport: state.viewport,
        sampling_rate_hz:
          typeof meta.sampling_rate_hz === "undefined" ? null : meta.sampling_rate_hz,
        metadata: meta.metadata || {},
        events: state.events.slice(),
      };
    },
  };
})();
