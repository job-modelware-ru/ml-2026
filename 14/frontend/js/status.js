const apiStatus = document.getElementById("api-status");
const databaseStatus = document.getElementById("db-status");

function showStatus(element, message, state) {
  element.textContent = message;
  element.dataset.state = state;
}

async function probe(path) {
  try {
    const response = await fetch(path, {
      cache: "no-store",
      signal: AbortSignal.timeout(6000),
    });
    return { status: response.status, data: await response.json() };
  } catch {
    return null;
  }
}

async function refreshStatus() {
  const [live, ready] = await Promise.all([
    probe("/api/health/live"),
    probe("/api/health/ready"),
  ]);

  const apiAvailable = live?.status === 200 && live.data?.status === "ok";
  showStatus(apiStatus, apiAvailable ? "Работает" : "Недоступен", apiAvailable ? "ok" : "error");

  if (ready?.status === 200 && ready.data?.database === "ok") {
    showStatus(databaseStatus, "Подключена", "ok");
  } else if (ready?.status === 503 && ready.data?.database === "unavailable") {
    showStatus(databaseStatus, "Недоступна", "error");
  } else {
    showStatus(databaseStatus, "Статус неизвестен", "unknown");
  }
  window.setTimeout(refreshStatus, 15000);
}

refreshStatus();
