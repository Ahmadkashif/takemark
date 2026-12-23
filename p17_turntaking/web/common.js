// Shared by both tabs: one connection to this tab's Python peer, and the story's log.
const $ = (id) => document.getElementById(id);
const handlers = {};
let socket;
function connect(role, onSound) {
  socket = new WebSocket(`ws://${location.host}/ws/${role}`);
  socket.binaryType = "arraybuffer";
  socket.onmessage = (m) => {
    if (typeof m.data !== "string") return onSound && onSound(m.data);
    const e = JSON.parse(m.data);
    if (e.kind === "scene") { $("net").textContent = e.net; $("title").textContent = e.title; $("log").textContent = ""; }
    if (e.kind === "log") $("log").textContent += e.text + "\n";
    if (handlers[e.kind]) handlers[e.kind](e);
  };
  socket.onclose = () => { $("net").textContent = "the demo has ended"; };
}
