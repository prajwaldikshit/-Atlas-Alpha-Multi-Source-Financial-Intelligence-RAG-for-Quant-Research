import React, { useState } from "react";

const API_BASE = "http://localhost:8000";

const INSIGHT_TYPES = [
  { key: "research_summary", label: "Research Summary" },
  { key: "risk_alert", label: "Risk Alert" },
  { key: "trade_hypothesis", label: "Trade Hypothesis" },
  { key: "macro_brief", label: "Macro Brief" },
  { key: "sector_outlook", label: "Sector Outlook" },
  { key: "earnings_analysis", label: "Earnings Analysis" },
];

const EXAMPLE_QUERIES = [
  "What macro risks could affect semiconductor stocks this quarter?",
  "Summarize key risks from the latest Tesla earnings call",
  "Are consumer discretionary companies warning about weak demand?",
  "What signals suggest a slowdown in global shipping demand?",
  "Identify potential long opportunities in AI infrastructure companies",
];

export default function App() {
  const [query, setQuery] = useState("");
  const [insightType, setInsightType] = useState("research_summary");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const runQuery = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const res = await fetch(`${API_BASE}/api/v1/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, insight_type: insightType, max_hops: 3, top_k: 10 }),
      });
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      const data = await res.json();
      setResult(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: 24, fontFamily: "system-ui, sans-serif" }}>
      <header style={{ marginBottom: 32 }}>
        <h1 style={{ fontSize: 28, fontWeight: 700 }}>🧭 Atlas Alpha</h1>
        <p style={{ color: "#666" }}>Multi-Source Financial Intelligence RAG</p>
      </header>

      <div style={{ display: "flex", gap: 12, marginBottom: 16 }}>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && runQuery()}
          placeholder="Enter your financial research query..."
          style={{ flex: 1, padding: "10px 14px", fontSize: 15, border: "1px solid #ccc", borderRadius: 6 }}
        />
        <select
          value={insightType}
          onChange={(e) => setInsightType(e.target.value)}
          style={{ padding: "10px 14px", borderRadius: 6, border: "1px solid #ccc" }}
        >
          {INSIGHT_TYPES.map((t) => (
            <option key={t.key} value={t.key}>{t.label}</option>
          ))}
        </select>
        <button
          onClick={runQuery}
          disabled={loading}
          style={{
            padding: "10px 20px", borderRadius: 6, border: "none",
            background: loading ? "#999" : "#2563eb", color: "#fff",
            fontWeight: 600, cursor: loading ? "wait" : "pointer",
          }}
        >
          {loading ? "Analyzing..." : "Analyze"}
        </button>
      </div>

      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 24 }}>
        {EXAMPLE_QUERIES.map((eq, i) => (
          <button
            key={i}
            onClick={() => { setQuery(eq); }}
            style={{
              padding: "6px 12px", fontSize: 12, borderRadius: 16,
              border: "1px solid #ddd", background: "#f8f8f8", cursor: "pointer",
            }}
          >
            {eq}
          </button>
        ))}
      </div>

      {error && (
        <div style={{ padding: 16, background: "#fef2f2", border: "1px solid #fca5a5", borderRadius: 8, marginBottom: 16 }}>
          <strong>Error:</strong> {error}
        </div>
      )}

      {result && (
        <div>
          <div style={{ padding: 16, background: "#f0fdf4", border: "1px solid #86efac", borderRadius: 8, marginBottom: 16 }}>
            <div style={{ fontWeight: 600, marginBottom: 8 }}>
              Signal — Confidence: {result.confidence}
            </div>
            <div>{result.signal}</div>
          </div>

          <div style={{ padding: 16, background: "#fff", border: "1px solid #e5e7eb", borderRadius: 8, marginBottom: 16 }}>
            <h3 style={{ fontSize: 16, fontWeight: 600, marginBottom: 12 }}>Analysis</h3>
            <div style={{ whiteSpace: "pre-wrap", lineHeight: 1.6 }}>{result.analysis}</div>
          </div>

          {result.evidence && result.evidence.length > 0 && (
            <div style={{ padding: 16, background: "#fff", border: "1px solid #e5e7eb", borderRadius: 8, marginBottom: 16 }}>
              <h3 style={{ fontSize: 16, fontWeight: 600, marginBottom: 12 }}>
                Evidence ({result.evidence.length} sources)
              </h3>
              {result.evidence.map((ev, i) => (
                <div key={i} style={{ padding: 12, background: "#f9fafb", borderRadius: 6, marginBottom: 8 }}>
                  <div style={{ fontSize: 12, color: "#666", marginBottom: 4 }}>
                    {ev.source} | {ev.company} | {ev.date} | Score: {ev.relevance_score}
                  </div>
                  <div style={{ fontSize: 14 }}>{ev.snippet}</div>
                </div>
              ))}
            </div>
          )}

          <div style={{ fontSize: 12, color: "#999" }}>
            Sources: {JSON.stringify(result.sources_used)} | Generated: {result.generated_at}
          </div>
        </div>
      )}
    </div>
  );
}