import React, { useState } from "react";

// These four lists must exactly match the vocabularies defined in
// ml/feature_engineering.py and backend/app/feature_engineering.py. The
// trained models only recognize these specific values — selecting
// anything else wouldn't cause an error, it would just be silently
// ignored by the one-hot encoding on the backend, so only values the
// model actually understands are offered here.
const GENRE_OPTIONS = [
  "Indie", "Casual", "Action", "Adventure", "Simulation",
  "Strategy", "RPG", "Early Access", "Free To Play", "Sports",
];

const CATEGORY_OPTIONS = [
  "Single-player", "Multi-player", "Steam Achievements", "Full controller support",
  "Steam Cloud", "Steam Trading Cards", "PvP", "Co-op", "Steam Leaderboards", "Online Co-op",
];

const TAG_OPTIONS = [
  "Indie", "Singleplayer", "Adventure", "Action", "Casual", "2D", "Simulation",
  "Strategy", "Atmospheric", "RPG", "Puzzle", "Story Rich", "3D", "Exploration",
  "Pixel Graphics", "Cute", "First-Person", "Colorful", "Multiplayer", "Fantasy",
  "Horror", "Funny", "Anime", "Early Access", "Arcade", "Female Protagonist",
  "Retro", "Relaxing", "Shooter", "Family Friendly", "Sci-fi", "Platformer",
  "Action-Adventure", "Difficult", "Psychological Horror", "Open World", "Survival",
  "Visual Novel", "Free to Play", "Controller", "Great Soundtrack", "Third Person",
  "Co-op", "Comedy", "Stylized", "Mystery", "Realistic", "Dark", "Choices Matter",
  "Top-Down", "Point & Click", "Combat", "Violent", "FPS", "Multiple Endings",
  "Sandbox", "VR", "Cartoony", "Rogue-like", "Physics",
];

const LANGUAGE_OPTIONS = [
  "English", "German", "French", "Spanish", "Russian",
  "Simplified Chinese", "Japanese", "Portuguese",
];

function CheckboxGroup({ label, options, selected, onToggle }) {
  return (
    <fieldset style={styles.fieldset}>
      <legend style={styles.legend}>{label}</legend>
      <div style={styles.checkboxGrid}>
        {options.map((option) => (
          <label key={option} style={styles.checkboxLabel}>
            <input
              type="checkbox"
              checked={selected.includes(option)}
              onChange={() => onToggle(option)}
            />
            {option}
          </label>
        ))}
      </div>
    </fieldset>
  );
}

export default function PredictionForm({ onSubmit, loading }) {
  const [price, setPrice] = useState(9.99);
  const [dlcCount, setDlcCount] = useState(0);
  const [requiredAge, setRequiredAge] = useState(0);
  const [achievements, setAchievements] = useState(10);
  const [windows, setWindows] = useState(true);
  const [mac, setMac] = useState(false);
  const [linux, setLinux] = useState(false);
  const [releaseYear, setReleaseYear] = useState(2025);
  const [hasFullAudio, setHasFullAudio] = useState(false);
  const [genres, setGenres] = useState(["Indie", "Action"]);
  const [categories, setCategories] = useState(["Single-player"]);
  const [tags, setTags] = useState(["2D"]);
  const [languages, setLanguages] = useState(["English"]);

  function toggle(list, setList, value) {
    setList(
      list.includes(value) ? list.filter((item) => item !== value) : [...list, value]
    );
  }

  function handleSubmit(event) {
    event.preventDefault();
    onSubmit({
      price: Number(price),
      dlc_count: Number(dlcCount),
      required_age: Number(requiredAge),
      achievements: Number(achievements),
      windows,
      mac,
      linux,
      release_year: Number(releaseYear),
      genres,
      categories,
      tags,
      supported_languages: languages,
      full_audio_languages: hasFullAudio ? ["English"] : [],
    });
  }

  return (
    <form onSubmit={handleSubmit} style={styles.form}>
      <div style={styles.row}>
        <label style={styles.numberLabel}>
          Price (USD)
          <input
            type="number"
            min="0"
            step="0.01"
            value={price}
            onChange={(e) => setPrice(e.target.value)}
            style={styles.numberInput}
          />
        </label>

        <label style={styles.numberLabel}>
          DLC Count
          <input
            type="number"
            min="0"
            value={dlcCount}
            onChange={(e) => setDlcCount(e.target.value)}
            style={styles.numberInput}
          />
        </label>

        <label style={styles.numberLabel}>
          Required Age
          <input
            type="number"
            min="0"
            max="18"
            value={requiredAge}
            onChange={(e) => setRequiredAge(e.target.value)}
            style={styles.numberInput}
          />
        </label>

        <label style={styles.numberLabel}>
          Achievements
          <input
            type="number"
            min="0"
            value={achievements}
            onChange={(e) => setAchievements(e.target.value)}
            style={styles.numberInput}
          />
        </label>

        <label style={styles.numberLabel}>
          Release Year
          <input
            type="number"
            min="1997"
            max="2030"
            value={releaseYear}
            onChange={(e) => setReleaseYear(e.target.value)}
            style={styles.numberInput}
          />
        </label>
      </div>

      <fieldset style={styles.fieldset}>
        <legend style={styles.legend}>Platforms</legend>
        <div style={styles.checkboxGrid}>
          <label style={styles.checkboxLabel}>
            <input type="checkbox" checked={windows} onChange={() => setWindows(!windows)} />
            Windows
          </label>
          <label style={styles.checkboxLabel}>
            <input type="checkbox" checked={mac} onChange={() => setMac(!mac)} />
            Mac
          </label>
          <label style={styles.checkboxLabel}>
            <input type="checkbox" checked={linux} onChange={() => setLinux(!linux)} />
            Linux
          </label>
          <label style={styles.checkboxLabel}>
            <input
              type="checkbox"
              checked={hasFullAudio}
              onChange={() => setHasFullAudio(!hasFullAudio)}
            />
            Full audio voice acting
          </label>
        </div>
      </fieldset>

      <CheckboxGroup
        label="Genres"
        options={GENRE_OPTIONS}
        selected={genres}
        onToggle={(value) => toggle(genres, setGenres, value)}
      />

      <CheckboxGroup
        label="Store Categories"
        options={CATEGORY_OPTIONS}
        selected={categories}
        onToggle={(value) => toggle(categories, setCategories, value)}
      />

      <CheckboxGroup
        label="Community Tags"
        options={TAG_OPTIONS}
        selected={tags}
        onToggle={(value) => toggle(tags, setTags, value)}
      />

      <CheckboxGroup
        label="Supported Languages"
        options={LANGUAGE_OPTIONS}
        selected={languages}
        onToggle={(value) => toggle(languages, setLanguages, value)}
      />

      <button type="submit" disabled={loading} style={styles.submitButton}>
        {loading ? "Predicting..." : "Predict Tier & Review Score"}
      </button>
    </form>
  );
}

const styles = {
  form: {
    display: "flex",
    flexDirection: "column",
    gap: "16px",
    border: "1px solid #ddd",
    borderRadius: "8px",
    padding: "20px",
  },
  row: {
    display: "flex",
    flexWrap: "wrap",
    gap: "16px",
  },
  numberLabel: {
    display: "flex",
    flexDirection: "column",
    fontSize: "13px",
    fontWeight: "bold",
    gap: "4px",
  },
  numberInput: {
    padding: "6px",
    width: "120px",
    fontWeight: "normal",
  },
  fieldset: {
    border: "1px solid #ddd",
    borderRadius: "6px",
    padding: "12px",
  },
  legend: {
    fontWeight: "bold",
    fontSize: "13px",
  },
  checkboxGrid: {
    display: "flex",
    flexWrap: "wrap",
    gap: "10px 16px",
  },
  checkboxLabel: {
    display: "flex",
    alignItems: "center",
    gap: "6px",
    fontSize: "13px",
  },
  submitButton: {
    padding: "12px",
    fontSize: "15px",
    fontWeight: "bold",
    backgroundColor: "#1b2838",
    color: "#fff",
    border: "none",
    borderRadius: "6px",
    cursor: "pointer",
  },
};