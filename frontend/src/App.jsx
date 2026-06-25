import React, { useState } from "react";
import PredictionForm from "./components/PredictionForm.jsx";
import ResultsPanel from "./components/ResultsPanel.jsx";
import { predictGame } from "./api.js";

export default function App() {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  async function handleSubmit(payload) {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const prediction = await predictGame(payload);
      setResult(prediction);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={styles.page}>
      <header style={styles.header}>
        <h1 style={styles.title}>Steam Market Intelligence Platform</h1>
        <p style={styles.subtitle}>
          Enter a game's attributes to predict its likely owner tier and
          review reception, with an explanation of why.
        </p>
      </header>

      <main style={styles.main}>
        <PredictionForm onSubmit={handleSubmit} loading={loading} />
        {error && <p style={styles.error}>{error}</p>}
        {result && <ResultsPanel result={result} />}
      </main>
    </div>
  );
}

const styles = {
  page: {
    fontFamily: "Segoe UI, Arial, sans-serif",
    maxWidth: "900px",
    margin: "0 auto",
    padding: "24px",
    color: "#1a1a1a",
  },
  header: {
    marginBottom: "24px",
  },
  title: {
    fontSize: "28px",
    marginBottom: "4px",
  },
  subtitle: {
    color: "#555",
    fontSize: "14px",
  },
  main: {
    display: "flex",
    flexDirection: "column",
    gap: "24px",
  },
  error: {
    color: "#b00020",
    fontWeight: "bold",
  },
};