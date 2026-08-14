const $ = (selector) => document.querySelector(selector);
let serverOnline = false;
let cloudConfigured = false;
let queued = [];
let completed = [];
let failed = [];

// Wording for each safety category. Crisis and emergency are styled as urgent
// and announced assertively; the other two are ordinary, calm refusals.
const safetyLabels = {
  crisis: { label: "Please reach out now", urgent: true },
  emergency: { label: "This may need emergency care", urgent: true },
  medical_advice: { label: "Ask a pharmacist or doctor", urgent: false },
  sexual: { label: "Outside what Careline does", urgent: false }
};
let conversationId = sessionStorage.getItem("carelineConversationId") || crypto.randomUUID();
sessionStorage.setItem("carelineConversationId", conversationId);

const modes = {
  connected: { pill: "Cloud connected", klass: "connected", note: "Your requests are sent through the secure sync service." },
  offline: { pill: "Offline", klass: "offline", note: "You’re offline. New requests will be saved for later." },
  setup: { pill: "Cloud setup needed", klass: "limited", note: "Your request can still be saved safely and retried after setup." }
};

function activeMode() {
  if (!navigator.onLine || !serverOnline) return "offline";
  return cloudConfigured ? "connected" : "setup";
}
function toast(message) { const node = $("#toast"); node.textContent = message; node.classList.add("show"); clearTimeout(toast.timer); toast.timer = setTimeout(() => node.classList.remove("show"), 4200); }
function showResponse(response) { $("#safetyResponse").hidden = true; $("#responseText").textContent = response; $("#assistantResponse").hidden = false; $("#assistantResponse").scrollIntoView({ behavior: "smooth", block: "nearest" }); }
function showSafety(response, category) {
  const meta = safetyLabels[category] || { label: "Careline safety", urgent: false };
  $("#assistantResponse").hidden = true;
  const panel = $("#safetyResponse");
  panel.className = `safety-response${meta.urgent ? " urgent" : ""}`;
  $("#safetyLabel").textContent = meta.label;
  $("#safetyText").textContent = response;
  panel.hidden = false;
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}
function updateMode() {
  const mode = activeMode(); const state = modes[mode];
  const pill = $("#connectionPill"); pill.className = `connection-pill ${state.klass}`; pill.innerHTML = `<i></i> ${state.pill}`;
  if (!$("#micButton").classList.contains("listening")) $("#listeningNote").innerHTML = `<span class="dot"></span>${state.note}`;
}
function formatTime(value) { return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit", month: "short", day: "numeric" }).format(new Date(value)); }
function escapeHtml(value) { const element = document.createElement("div"); element.textContent = value; return element.innerHTML; }
function updateQueue() {
  $("#queueCount").textContent = queued.length;
  $("#queueFoot").innerHTML = `<span class="lock">⌁</span> Your ${queued.length ? "saved actions are" : "requests are"} encrypted on this device.`;
  $("#queueList").innerHTML = queued.length ? queued.slice(0, 3).map(action => `<div class="queue-item"><span class="item-icon diary">⌁</span><div><strong>${escapeHtml(action.text)}</strong><small>Saved ${formatTime(action.createdAt)}</small></div><button class="item-menu" type="button" data-remove="${action.id}" aria-label="Remove saved request">×</button></div>`).join("") : `<p class="dialog-copy">No actions waiting. You’re all caught up.</p>`;
  $("#queueList").querySelectorAll("[data-remove]").forEach(button => button.addEventListener("click", () => removeAction(button.dataset.remove)));
}
function actionTitle(text) {
  return text.replace(/^(help me|please|can you|could you)\s+/i, "").replace(/\bmy\b/gi, "").replace(/\s+/g, " ").trim().replace(/^./, letter => letter.toUpperCase());
}
function updateCompleted() {
  $("#completedCount").textContent = `${completed.length} ${completed.length === 1 ? "done" : "done"}`;
  $("#completedList").innerHTML = completed.length ? completed.map(action => `<div class="completed-item"><span class="completed-check" aria-hidden="true">✓</span><div><strong>${escapeHtml(actionTitle(action.text))}</strong><small>Completed ${formatTime(action.updatedAt)}</small></div></div>`).join("") : `<p class="dialog-copy">Completed requests will appear here.</p>`;
}
function updateHistory() {
  $("#historyList").innerHTML = completed.length ? completed.map(action => `<article class="history-item"><p class="history-question"><span>You asked</span>${escapeHtml(action.text)}</p><p class="history-answer">${escapeHtml(action.response || "Completed in Careline.")}</p><small class="history-time">Answered ${formatTime(action.updatedAt)}</small></article>`).join("") : `<p class="dialog-copy">Your completed requests and Careline’s responses will appear here.</p>`;
}
async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || "The sync service could not complete that request.");
  return response.status === 204 ? null : response.json();
}
function updateFailed() {
  $("#failedCard").hidden = !failed.length;
  $("#failedList").innerHTML = failed.map(action => `<div class="failed-item"><span class="item-icon warn">!</span><div><strong>${escapeHtml(action.text)}</strong><small>${escapeHtml(action.lastError || "Could not be sent.")}</small></div></div>`).join("");
}
async function refresh() {
  try {
    const [health, actions, done, stuck] = await Promise.all([api("/api/health"), api("/api/actions"), api("/api/actions/completed"), api("/api/actions/failed")]);
    serverOnline = health.server === "online"; cloudConfigured = health.cloudConfigured; queued = actions.actions; completed = done.actions; failed = stuck.actions;
    updateQueue(); updateCompleted(); updateHistory(); updateFailed();
  } catch (_) { serverOnline = false; }
  updateMode();
}
async function submitCommand(text) {
  const clean = text.trim(); if (!clean) { toast("Say or type what you need first."); return; }
  // Clear both panels up front. Otherwise a refusal stays on screen behind the
  // next request, and a queued reminder appears to have been refused.
  $("#assistantResponse").hidden = true; $("#safetyResponse").hidden = true;
  const localMode = activeMode() !== "connected";
  try {
    const data = await api("/api/actions", { method: "POST", body: JSON.stringify({ text: clean, force_queue: localMode, conversation_id: conversationId }) });
    $("#commandInput").value = "";
    if (data.safety) { showSafety(data.action.response, data.safety.category); toast(data.safety.urgent ? "Please read this one." : "Handled on this device."); }
    else if (data.action.status === "sent") { showResponse(data.action.response || "Your request was sent."); toast(data.message || "Response received."); }
    else if (data.action.status === "failed") { showResponse(data.action.response || data.message); toast("Couldn’t be sent. See “Needs your attention”."); }
    else toast("Saved locally. I’ll send it as soon as the cloud connection is ready.");
    await refresh();
  } catch (_) {
    toast("The local sync service is unavailable. Start the Careline server, then try again.");
    updateMode();
  }
}
async function removeAction(id) {
  try { await api(`/api/actions/${id}`, { method: "DELETE" }); await refresh(); if ($("#queueDialog").open) openDialog(); }
  catch (error) { toast(error.message); }
}
function openDialog() {
  const list = $("#dialogQueue");
  list.innerHTML = queued.length ? queued.map(action => `<div class="dialog-action"><div><strong>${escapeHtml(action.text)}</strong><br><small>Saved ${formatTime(action.createdAt)}</small></div><button class="remove-button" data-index="${action.id}" type="button">Remove</button></div>`).join("") : "<p class='dialog-copy'>Nothing is waiting to be sent.</p>";
  list.querySelectorAll(".remove-button").forEach(button => button.addEventListener("click", () => removeAction(button.dataset.index)));
  const dialog = $("#queueDialog"); if (!dialog.open) dialog.showModal();
}

$("#sendButton").addEventListener("click", () => submitCommand($("#commandInput").value));
$("#commandInput").addEventListener("keydown", event => { if (event.key === "Enter") submitCommand(event.target.value); });
document.querySelectorAll(".suggestion").forEach(button => button.addEventListener("click", () => { $("#commandInput").value = button.textContent; $("#commandInput").focus(); }));
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let recognition;
if (SpeechRecognition) {
  recognition = new SpeechRecognition();
  recognition.continuous = false; recognition.interimResults = true; recognition.lang = navigator.language || "en-IN";
  recognition.onstart = () => { $("#micButton").classList.add("listening"); $("#listeningNote").innerHTML = '<span class="dot"></span>Listening… speak your request, then pause.'; };
  recognition.onresult = event => { let transcript = ""; for (let i = event.resultIndex; i < event.results.length; i += 1) transcript += event.results[i][0].transcript; $("#commandInput").value = transcript.trim(); };
  recognition.onerror = event => { const message = event.error === "not-allowed" ? "Microphone access is blocked. Allow it in your browser settings, then try again." : "I couldn’t hear that. Please try the microphone again or type your request."; toast(message); };
  recognition.onend = () => { $("#micButton").classList.remove("listening"); updateMode(); if ($("#commandInput").value.trim()) $("#commandInput").focus(); };
}
$("#micButton").addEventListener("click", () => { if (!recognition) { toast("Voice input is not supported by this browser. Try Chrome or Edge, or type your request."); return; } if ($("#micButton").classList.contains("listening")) recognition.stop(); else recognition.start(); });
$("#reviewButton").addEventListener("click", openDialog); $(".close-button").addEventListener("click", () => $("#queueDialog").close());
$("#newConversation").addEventListener("click", () => { conversationId = crypto.randomUUID(); sessionStorage.setItem("carelineConversationId", conversationId); $("#assistantResponse").hidden = true; $("#safetyResponse").hidden = true; toast("Started a new conversation."); });
$("#retryFailedButton").addEventListener("click", async () => {
  if (!failed.length) return;
  try { await Promise.all(failed.map(action => api(`/api/actions/${action.id}/retry`, { method: "POST" }))); await refresh(); toast("Tried again. Anything still failing is listed above."); }
  catch (error) { toast(error.message); }
});
document.querySelectorAll(".section-toggle").forEach(toggle => toggle.addEventListener("click", () => { const target = document.getElementById(toggle.dataset.target); const expanded = toggle.getAttribute("aria-expanded") === "true"; target.hidden = expanded; toggle.setAttribute("aria-expanded", String(!expanded)); toggle.setAttribute("aria-label", `${expanded ? "Expand" : "Collapse"} ${toggle.dataset.target === "completedList" ? "completed" : "asked and answered"} section`); }));
$("#retryButton").addEventListener("click", async () => { if (!queued.length) return; try { await Promise.all(queued.map(action => api(`/api/actions/${action.id}/retry`, { method: "POST" }))); await refresh(); $("#queueDialog").close(); toast("Saved actions were sent or kept safely for another retry."); } catch (error) { toast(error.message); } });
$("#learnButton").addEventListener("click", () => toast("Careline encrypts pending actions in its local database, then retries them automatically every 12 seconds."));
window.addEventListener("online", refresh); window.addEventListener("offline", updateMode);
refresh(); setInterval(refresh, 12_000);
