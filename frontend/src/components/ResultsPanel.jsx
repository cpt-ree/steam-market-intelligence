import React from "react";

// A small, reusable horizontal bar chart for SHAP feature impacts.
// Defined locally instead of as a separate file since it's only ever
// used here, twice (once for the tier explanation, once for the review
// score explanation) with the exact same [{feature, impact}] shape.
function ShapBarChart({ title, impacts }) {
  const maxAbsImpact = Math.max(...impacts.map((item) => Math.abs(item.impact)), 0.0001);

  return (
    <div style={styles.shapContainer}>
      <h4 style={styles.shapTitle}>{title}</h4>
      {impacts.map((item) => {
        const widthPercent = (Math.abs(item.impact) / maxAbsImpact) * 100;
        const isPositive = item.impact >= 0;
        return (
          <div key={item.feature} style={styles.shapRow}>
            <span style={styles.shapFeatureName}>{item.feature}</span>
            <div style={styles.shapBarTrack}>
              <div
                style={{
                  ...styles.shapBarFill,
                  width: `${widthPercent}%`,
                  backgroundColor: isPositive ? "#2e7d32" : "#c62828",
                }}
              />
            </div>
            <span style={styles.shapValue}>{item.impact.toFixed(3)}</span>
          </div>
        );
      })}
      <p style={styles.shapLegend}>
        Green bars pushed the prediction up. Red bars pushed it down.
      </p>
    </div>
  );
}

export default function ResultsPanel({ result }) {
  const tierEntries = Object.entries(result.tier_probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <div style={styles.panel}>
      <div style={styles.cardRow}>
        <div style={styles.card}>
          <h3 style={styles.cardTitle}>Predicted Owner Tier</h3>
          <p style={styles.bigValue}>{result.predicted_tier}</p>
          {tierEntries.map(([label, probability]) => (
            <div key={label} style={styles.probabilityRow}>
              <span style={styles.probabilityLabel}>{label}</span>
              <div style={styles.probabilityTrack}>
                <div
                  style={{
                    ...styles.probabilityFill,
                    width: `${probability * 100}%`,
                  }}
                />
              </div>
              <span style={styles.probabilityValue}>{(probability * 100).toFixed(1)}%</span>
            </div>
          ))}
        </div>

        <div style={styles.card}>
          <h3 style={styles.cardTitle}>Predicted Review Score</h3>
          <p style={styles.bigValue}>{result.predicted_review_score.toFixed(1)}%</p>
          <div style={styles.probabilityTrack}>
            <div
              style={{
                ...styles.probabilityFill,
                width: `${result.predicted_review_score}%`,
              }}
            />
          </div>
        </div>
      </div>

      <ShapBarChart title="Why this owner tier?" impacts={result.tier_explanation} />
      <ShapBarChart title="Why this review score?" impacts={result.review_explanation} />
    </div>
  );
}

const styles = {
  panel: {
    display: "flex",
    flexDirection: "column",
    gap: "20px",
  },
  cardRow: {
    display: "flex",
    flexWrap: "wrap",
    gap: "16px",
  },
  card: {
    flex: "1",
    minWidth: "260px",
    border: "1px solid #ddd",
    borderRadius: "8px",
    padding: "16px",
  },
  cardTitle: {
    fontSize: "14px",
    color: "#555",
    marginBottom: "8px",
  },
  bigValue: {
    fontSize: "26px",
    fontWeight: "bold",
    marginBottom: "12px",
  },
  probabilityRow: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    marginBottom: "6px",
  },
  probabilityLabel: {
    width: "90px",
    fontSize: "12px",
  },
  probabilityTrack: {
    flex: 1,
    height: "10px",
    backgroundColor: "#eee",
    borderRadius: "5px",
    overflow: "hidden",
  },
  probabilityFill: {
    height: "100%",
    backgroundColor: "#1b2838",
  },
  probabilityValue: {
    width: "50px",
    fontSize: "12px",
    textAlign: "right",
  },
  shapContainer: {
    border: "1px solid #ddd",
    borderRadius: "8px",
    padding: "16px",
  },
  shapTitle: {
    fontSize: "15px",
    marginBottom: "10px",
  },
  shapRow: {
    display: "flex",
    alignItems: "center",
    gap: "8px",
    marginBottom: "6px",
  },
  shapFeatureName: {
    width: "180px",
    fontSize: "12px",
    overflow: "hidden",
    textOverflow: "ellipsis",
  },
  shapBarTrack: {
    flex: 1,
    height: "10px",
    backgroundColor: "#f0f0f0",
    borderRadius: "5px",
    overflow: "hidden",
  },
  shapBarFill: {
    height: "100%",
  },
  shapValue: {
    width: "55px",
    fontSize: "12px",
    textAlign: "right",
  },
  shapLegend: {
    fontSize: "11px",
    color: "#777",
    marginTop: "8px",
  },
};