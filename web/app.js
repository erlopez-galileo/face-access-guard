let account = null;
let manualSession = null;
let serviceRunning = true;
let lastEventsSignature = null;
let dashboardRefreshTimer = null;
let dashboardRefreshing = false;

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (response.status === 401) {
    window.location.href = "/login";
    throw new Error("Sesión requerida");
  }
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = await response.json();
      detail = payload.detail || detail;
    } catch {}
    throw new Error(detail);
  }
  return response.json();
}

function escapeHtml(value) {
  const element = document.createElement("span");
  element.textContent = value ?? "";
  return element.innerHTML;
}

function formatTimestamp(value) {
  if (!value) return "N/A";
  let text = String(value).trim();
  if (/^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$/.test(text)) {
    text = text.replace(" ", "T") + "Z";
  }
  const date = new Date(text);
  if (Number.isNaN(date.getTime())) return escapeHtml(value);
  return new Intl.DateTimeFormat("es-GT", {
    timeZone: "America/Guatemala",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(date);
}

const labelTranslations = {
  unauthorized: "No autorizado",
  alert_sent: "Alerta enviada",
  camera: "Cámara",
  camara: "Cámara",
  images: "Imágenes",
  imagenes: "Imágenes",
  legacy: "Base legacy",
  connected: "Conectada",
  detected: "Detectada",
  alert: "Alerta",
  manual: "Manual",
  recorded: "Registrado",
  auth: "Autenticación",
  authentication: "Autenticación",
  enrollment: "Enrolamiento",
  config: "Configuración",
  service: "Servicio",
  info: "Información",
  warning: "Advertencia",
  error: "Error",
  active: "Activo",
  inactive: "Inactivo",
};

function formatLabel(value) {
  const key = String(value ?? "").trim().toLowerCase();
  if (labelTranslations[key]) return labelTranslations[key];
  const words = key.replace(/[_-]+/g, " ");
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : "";
}

function showView(name) {
  document.querySelectorAll(".view").forEach((view) => view.classList.add("hidden"));
  document.getElementById(`${name}-view`).classList.remove("hidden");
  if (name === "dashboard") {
    loadHealth();
    loadEvents();
  }
  if (name === "logs") loadLogs();
  if (name === "settings") loadSettings();
  if (name === "enroll") loadEnrollCameras();
  if (name === "users") loadUsers();
}

document.querySelectorAll("[data-view]").forEach((button) => {
  button.addEventListener("click", () => showView(button.dataset.view));
});

document.querySelectorAll("[data-enroll-tab]").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("[data-enroll-tab]").forEach((tab) => tab.classList.remove("active"));
    button.classList.add("active");
    document.getElementById("enroll-images").classList.toggle("hidden", button.dataset.enrollTab !== "images");
    document.getElementById("enroll-camera").classList.toggle("hidden", button.dataset.enrollTab !== "camera");
  });
});

async function loadAccount() {
  account = await api("/api/auth/me");
  document.getElementById("account-name").textContent = account.username;
  if (account.role !== "admin") {
    document.querySelector('[data-view="settings"]').classList.add("hidden");
    document.getElementById("users-menu").classList.add("hidden");
  }
}

async function loadHealth() {
  const element = document.getElementById("health");
  try {
    const health = await api("/api/health");
    const running = health.service_status === "running";
    serviceRunning = running;
    element.textContent = running ? "Sistema en línea" : "Servicio detenido";
    element.className = running ? "health online" : "health offline";
    updateServiceControl(running);
  } catch {
    element.textContent = "Sistema desconectado";
    element.className = "health offline";
  }

  function updateServiceControl(running) {
    const control = document.getElementById("service-toggle");
    if (!control) return;
    control.textContent = running ? "Detener servicio" : "Iniciar servicio";
    control.dataset.running = running ? "true" : "false";
    if (account && account.role !== "admin") {
      control.classList.add("hidden");
    }
  }
}

async function loadCameras() {
  const data = await api("/api/cameras");
  const grid = document.getElementById("camera-grid");
  grid.replaceChildren();
  for (const cameraIndex of data.configured) {
    const camera = data.cameras.find((item) => item.camera_index === cameraIndex);
    const status = camera ? camera.status : "desconectada";
    const enabled = camera ? camera.enabled !== false : true;
    const card = document.createElement("article");
    card.className = "camera-card";
    card.innerHTML = `
      ${enabled ? `<img src="/api/stream/${cameraIndex}" alt="Cámara ${cameraIndex}">` :
        `<div class="camera-disabled"><strong>Cámara desactivada</strong></div>`}
      <div class="camera-meta">
        <strong>Cámara ${cameraIndex}</strong>
            <label class="camera-switch">
              <input type="checkbox" ${enabled ? "checked" : ""} ${serviceRunning ? "" : "disabled"}
                data-camera-index="${cameraIndex}">
          <span>${enabled ? "Activa" : "Desactivada"}</span>
        </label>
      </div>
    `;
    grid.append(card);
  }
  grid.querySelectorAll("[data-camera-index]").forEach((toggle) => {
    toggle.addEventListener("change", async () => {
      const cameraIndex = Number(toggle.dataset.cameraIndex);
      const endpoint = toggle.checked
        ? `/api/cameras/${cameraIndex}/enable`
        : `/api/cameras/${cameraIndex}/disable`;
      try {
        await api(endpoint, {method: "POST"});
        await loadCameras();
      } catch (error) {
        window.alert(error.message);
        toggle.checked = !toggle.checked;
      }
    });
  });
}

async function loadEvents({force = false} = {}) {
  const data = await api("/api/events?limit=100");
  const firstId = data.events[0]?.id ?? "none";
  const signature = `${data.events.length}:${firstId}`;
  if (!force && signature === lastEventsSignature) {
    return;
  }
  lastEventsSignature = signature;

  const container = document.getElementById("events");
  container.replaceChildren();
  if (!data.events.length) {
    container.innerHTML = '<div class="list-item">No hay eventos registrados</div>';
    return;
  }
  for (const event of data.events) {
    const item = document.createElement("button");
    item.className = "event-item";
    item.innerHTML = `
      <strong>${escapeHtml(formatLabel(event.event_type))}: ${escapeHtml(formatLabel(event.status))}</strong>
      <small>Cámara ${event.camera_index ?? "N/A"} · ${escapeHtml(formatTimestamp(event.created_at))}</small>
    `;
    item.addEventListener("click", () => openEvent(event.id));
    container.append(item);
  }
}

async function openEvent(eventId) {
  const event = await api(`/api/events/${eventId}`);
  const detail = document.getElementById("event-detail");
  let image = "";
  if (event.evidence_path) {
    const filename = event.evidence_path.split(/[\\\\/]/).pop();
    const url = `/api/evidence/${encodeURIComponent(filename)}`;
    image = `
      <img class="event-image" src="${url}" alt="Evidencia"
           onerror="this.style.display='none';this.nextElementSibling?.removeAttribute('hidden')">
      <p hidden>No se pudo cargar la imagen.</p>
      <a class="event-image-link" href="${url}" target="_blank" rel="noopener">Abrir imagen en pestaña nueva</a>
    `;
  }
  detail.innerHTML = `
    <p class="eyebrow">Evento #${event.id}</p>
    <h2>${escapeHtml(formatLabel(event.event_type))}: ${escapeHtml(formatLabel(event.status))}</h2>
    <dl>
      <dt>Cámara</dt><dd>${event.camera_index ?? "N/A"}</dd>
      <dt>Distancia L2</dt><dd>${event.distance == null ? "N/A" : Number(event.distance).toFixed(3)}</dd>
      <dt>Fecha</dt><dd>${escapeHtml(formatTimestamp(event.created_at))}</dd>
    </dl>
    ${image}
  `;
  document.getElementById("event-dialog").showModal();
}

async function loadLogs() {
  const data = await api("/api/logs?limit=300");
  const container = document.getElementById("logs-list");
  container.replaceChildren();
  for (const log of data.logs) {
    const item = document.createElement("div");
    item.className = `log-item ${escapeHtml(log.level)}`;
    let evidence = "";
    if (log.evidence_path) {
      const filename = String(log.evidence_path).split(/[\\\\/]/).pop();
      evidence = `<a class="log-evidence" href="/api/evidence/${encodeURIComponent(filename)}" target="_blank" rel="noopener">Ver evidencia</a>`;
    }
    item.innerHTML = `
      <strong>${escapeHtml(formatLabel(log.category))} · ${escapeHtml(formatLabel(log.level))}</strong>
      <p>${escapeHtml(log.message)}</p>
      <small>${escapeHtml(log.username || "sistema")} · ${escapeHtml(formatTimestamp(log.created_at))}</small>
      ${evidence}
    `;
    container.append(item);
  }
}

async function loadUsers() {
  const data = await api("/api/users");
  const container = document.getElementById("users-list");
  container.replaceChildren();
  for (const user of data.users) {
    const item = document.createElement("div");
    item.className = "log-item";
    item.innerHTML = `
      <strong>${escapeHtml(user.username)}</strong>
      <small>${user.active ? "Activo" : "Inactivo"} · ${escapeHtml(formatTimestamp(user.created_at))}</small>
    `;
    container.append(item);
  }
}

async function loadEnrollCameras() {
  const data = await api("/api/cameras");
  const select = document.getElementById("enroll-camera-select");
  select.replaceChildren();
  for (const cameraIndex of data.configured) {
    const option = document.createElement("option");
    option.value = cameraIndex;
    option.textContent = `Cámara ${cameraIndex}`;
    select.append(option);
  }
  await loadEnrolledProfiles();
}

async function loadEnrolledProfiles() {
  const data = await api("/api/profiles");
  const container = document.getElementById("enrolled-profiles");
  container.replaceChildren();
  if (!data.profiles.length) {
    container.innerHTML = '<div class="profile-empty">No hay usuarios enrolados.</div>';
    return;
  }
  for (const profile of data.profiles) {
    const meta = profile.configuration || {};
    const card = document.createElement("article");
    card.className = "profile-card";
    card.innerHTML = `
      <div class="profile-card-header">
        <strong>${escapeHtml(profile.name)}</strong>
        <button class="danger profile-delete" data-profile-name="${escapeHtml(profile.name)}">Eliminar</button>
      </div>
      <dl>
        <dt>Muestras</dt><dd>${profile.embeddings}</dd>
        <dt>Dimensión</dt><dd>${profile.embedding_size}</dd>
        <dt>Enrolamiento</dt><dd>${escapeHtml(formatLabel(meta.enrollment_method))}</dd>
        <dt>Cámara</dt><dd>${meta.camera_index == null ? "No aplica" : escapeHtml(String(meta.camera_index))}</dd>
        <dt>Umbral L2</dt><dd>${Number(meta.threshold_l2 ?? 0).toFixed(2)}</dd>
        <dt>Nitidez mínima</dt><dd>${Number(meta.blur_threshold ?? 0).toFixed(1)}</dd>
        <dt>Muestras mínimas</dt><dd>${meta.min_samples ?? "N/A"}</dd>
        <dt>Enrolado</dt><dd>${escapeHtml(meta.created_at ? formatTimestamp(meta.created_at) : "Base legacy")}</dd>
      </dl>
    `;
    container.append(card);
  }
  container.querySelectorAll(".profile-delete").forEach((button) => {
    button.addEventListener("click", async () => {
      const name = button.dataset.profileName;
      if (!window.confirm(`¿Eliminar el perfil de ${name}?`)) return;
      try {
        await api(`/api/profiles/${encodeURIComponent(name)}`, {method: "DELETE"});
        await loadEnrolledProfiles();
      } catch (error) {
        window.alert(error.message);
      }
    });
  });
}

async function loadSettings() {
  const data = await api("/api/config");
  const form = document.getElementById("settings-form");
  for (const [name, value] of Object.entries(data)) {
    if (form.elements[name]) form.elements[name].value = value;
  }
}

document.getElementById("enroll-images-submit").addEventListener("click", async () => {
  const name = document.getElementById("enroll-name-images").value.trim();
  const files = document.getElementById("enroll-files").files;
  const result = document.getElementById("enroll-images-result");
  if (!name || !files.length) {
    result.textContent = "Ingrese el nombre y seleccione imágenes.";
    return;
  }
  const form = new FormData();
  for (const file of files) form.append("files", file);
  try {
    const response = await fetch(`/api/enroll/images?name=${encodeURIComponent(name)}`, {
      method: "POST",
      body: form,
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Error de enrolamiento");
    result.textContent = `Perfil creado: ${payload.accepted} muestras aceptadas.`;
    await loadEnrolledProfiles();
  } catch (error) {
    result.textContent = error.message;
  }
});

document.getElementById("manual-start").addEventListener("click", async () => {
  const name = document.getElementById("enroll-name-camera").value.trim();
  const cameraIndex = Number(document.getElementById("enroll-camera-select").value);
  const result = document.getElementById("manual-result");
  if (!name) {
    result.textContent = "Ingrese el nombre.";
    return;
  }
  try {
    const payload = await api("/api/enroll/manual/start", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({name, camera_index: cameraIndex}),
    });
    manualSession = payload.session_id;
    document.getElementById("manual-preview").classList.remove("hidden");
    document.getElementById("manual-preview-image").src = `/api/stream/${cameraIndex}`;
    document.getElementById("manual-count").textContent = `0 / ${payload.target}`;
  } catch (error) {
    result.textContent = error.message;
  }
});

document.getElementById("manual-capture").addEventListener("click", async () => {
  if (!manualSession) return;
  const result = document.getElementById("manual-result");
  try {
    const payload = await api(`/api/enroll/manual/${manualSession}/capture`, {
      method: "POST",
    });
    result.textContent = payload.accepted ? "Muestra aceptada." : payload.reason;
    if (payload.accepted) {
      document.getElementById("manual-count").textContent =
        `${payload.count} / ${payload.target}`;
      document.getElementById("manual-finish").disabled = !payload.complete;
    }
  } catch (error) {
    result.textContent = error.message;
  }
});

document.getElementById("manual-finish").addEventListener("click", async () => {
  if (!manualSession) return;
  try {
    const payload = await api(`/api/enroll/manual/${manualSession}/finish`, {
      method: "POST",
    });
    document.getElementById("manual-result").textContent =
      `Perfil creado: ${payload.accepted} muestras.`;
    await loadEnrolledProfiles();
  } catch (error) {
    document.getElementById("manual-result").textContent = error.message;
  }
});

document.getElementById("settings-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const payload = Object.fromEntries(form.entries());
  try {
    await api("/api/config", {
      method: "PUT",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });

    document.getElementById("settings-result").textContent = "Configuración guardada.";
  } catch (error) {
    document.getElementById("settings-result").textContent = error.message;
  }
});

document.getElementById("users-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = event.currentTarget.querySelector('button[type="submit"]');
  submit.disabled = true;
  const form = new FormData(event.currentTarget);
  try {
    await api("/api/users", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(Object.fromEntries(form.entries())),
    });
    document.getElementById("users-result").textContent = "Usuario creado.";
    event.currentTarget.reset();
    await loadUsers();
  } catch (error) {
    document.getElementById("users-result").textContent = error.message;
  } finally {
    submit.disabled = false;
  }
});

document.getElementById("enrolled-refresh").addEventListener("click", loadEnrolledProfiles);

document.getElementById("logout").addEventListener("click", async () => {
  await fetch("/api/auth/logout", {method: "POST"});
  window.location.href = "/login";
});

document.getElementById("service-toggle").addEventListener("click", async (event) => {
  const running = event.currentTarget.dataset.running === "true";
  const action = running ? "detener" : "iniciar";
  if (!window.confirm(`¿Desea ${action} el servicio de monitoreo?`)) return;
  try {
    await api(running ? "/api/service/stop" : "/api/service/start", {
      method: "POST",
    });
    await loadHealth();
    await loadCameras();
  } catch (error) {
    document.getElementById("health").textContent = error.message;
  }
});

document.getElementById("account-menu-open").addEventListener("click", (event) => {
  event.stopPropagation();
  const menu = document.getElementById("account-menu");
  const open = menu.classList.toggle("hidden") === false;
  event.currentTarget.setAttribute("aria-expanded", open ? "true" : "false");
});

document.addEventListener("click", (event) => {
  if (!event.target.closest(".account-menu")) {
    document.getElementById("account-menu").classList.add("hidden");
    document.getElementById("account-menu-open").setAttribute("aria-expanded", "false");
  }
});

document.getElementById("event-close").addEventListener("click", () => {
  document.getElementById("event-dialog").close();
});

document.getElementById("change-password-open").addEventListener("click", () => {
  document.getElementById("password-dialog").showModal();
  document.getElementById("password-result").textContent = "";
});

document.getElementById("password-close").addEventListener("click", () => {
  document.getElementById("password-dialog").close();
});

document.getElementById("password-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const newPassword = form.get("new_password");
  const confirmPassword = form.get("confirm_password");
  const result = document.getElementById("password-result");
  if (newPassword !== confirmPassword) {
    result.textContent = "Las contraseñas nuevas no coinciden.";
    return;
  }
  try {
    await api("/api/auth/change-password", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        current_password: form.get("current_password"),
        new_password: newPassword,
      }),
    });
    window.location.href = "/login";
  } catch (error) {
    result.textContent = error.message;
  }
});

document.getElementById("refresh").addEventListener("click", async () => {
  await loadHealth();
  await Promise.all([loadCameras(), loadEvents({force: true})]);
});

function isDashboardVisible() {
  const view = document.getElementById("dashboard-view");
  return view && !view.classList.contains("hidden");
}

async function refreshDashboardData() {
  if (dashboardRefreshing || document.visibilityState !== "visible" || !isDashboardVisible()) {
    return;
  }
  dashboardRefreshing = true;
  try {
    await Promise.all([loadHealth(), loadEvents()]);
  } catch (error) {
    if (error.message !== "Sesión requerida") {
      console.warn("Error actualizando eventos recientes:", error);
    }
  } finally {
    dashboardRefreshing = false;
  }
}

function startEventsAutoRefresh() {
  if (dashboardRefreshTimer !== null) {
    clearInterval(dashboardRefreshTimer);
  }
  dashboardRefreshTimer = setInterval(refreshDashboardData, 4000);
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") {
    refreshDashboardData();
  }
});

async function init() {
  try {
    await loadAccount();
    await loadHealth();
    await Promise.all([loadCameras(), loadEvents({force: true})]);
    startEventsAutoRefresh();
  } catch (error) {
    if (error.message === "Sesión requerida") return;
    document.getElementById("health").textContent = error.message;
  }
}

init();
