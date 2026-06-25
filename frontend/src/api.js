// In local development, the React dev server (Vite, port 5173) and the
// FastAPI backend (port 8000) run as two separate servers, so requests
// need the backend's full address. In production, FastAPI serves the
// built React app itself from the same origin, so a relative path is
// enough. `import.meta.env.DEV` is a built-in Vite flag — true while
// running `npm run dev`, false in a production build — so no extra
// config file is needed to switch between the two.
const API_BASE = import.meta.env.DEV ? "http://localhost:8000" : "";

export async function predictGame(payload) {
  const response = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.detail || "Prediction request failed.");
  }

  return response.json();
}