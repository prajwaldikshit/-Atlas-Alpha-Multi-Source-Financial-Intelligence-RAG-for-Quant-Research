"use client";

import { useState } from "react";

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
  "What signals suggest a slowdown in global shipping demand?",
  "Are consumer discretionary companies warning about weak demand?",
  "Identify potential long opportunities in AI infrastructure companies",
];

interface Evidence {
  chunk_id: string;
  source: string;
  company: string;
  date: string;
  relevance_score: number;
  snippet: string;
}

interface Insight {
  query: string;
  signal: string;
  analysis: string;
  confidence: string;
  evidence: Evidence[];
  sources_used: Record<string, number>;
  generated_at: string;
}

export default function Home() {
  const [query, setQuery] = useState("");
  const [insightType, setInsightType] = useState("research_summary");
  const [loading, setLoading] = useState(false);
  const [insight, setInsight] = useState<Insight | null>(null);
  const [error, setError] = useState("");

  const runQuery = async () => {
    if (!query.trim()) return;
    setLoading(true);
    setError("");
    setInsight(null);
    try {
      const res = await fetch(`${API_BASE}/api/v1/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, insight_type: insightType, max_hops: 3, top_k: 10 }),
      });
      if (!res.ok) throw new Error(`API error: ${res.status}`);
      const data = await res.json();
      setInsight(data);
    } catch (e: any) {
      setError(e.message || "Failed to fetch");
    } finally {
      setLoading(false);
    }
  };

  const confidenceColor = (c: string) =>
    c === "High" ? "#22c55e" : c === "Medium" ? "#eab308" : "#ef4444";

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: 32, fontFamily: "system-ui, sans-serif" }}>
      <h1 style={{ fontSize: 28, fontWeight: 700, marginBottom: 4 }}>
        🧭 Atlas Alpha
      </h1>
      <p style={{ color: "#888", marginBottom: 24 }}>
        Multi-Source Financial Intelligence RAG
      </p>

      {/* Query Input */}
      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && runQuery()}
          placeholder="Ask a financial research question..."
          style={{
            flex: 1, padding: "10px 14px", fontSize: 15, border: "1px solid #333",
            borderRadius: 8, background: "#111", color: "#eee",
          }}
        />
        <select
          value={insightType}
          onChange={(e) => setInsightType(e.target.value)}
          style={{
            padding: "10px 12px", borderRadius: 8, border: "1px solid #333",
            background: "#111", color: "#eee", fontSize: 14,
          }}
        >
          {INSIGHT_TYPES.map((t) => (
            <option key={t.key} value={t.key}>{t.label}</option>
          ))}
        </select>
        <button
          onClick={runQuery}
          disabled={loading}
          style={{
            padding: "10px 20px", borderRadius: 8, border: "none",
            background: "#2563eb", color: "#fff", fontWeight: 600, cursor: "pointer",
            opacity: loading ? 0.6 : 1,
          }}
        >
          {loading ? "Analyzing..." : "Analyze"}
        </button>
      </div>

      {/* Example Queries */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 24 }}>
        {EXAMPLE_QUERIES.map((q) => (
          <button
            key={q}
            onClick={() => setQuery(q)}
            style={{
              padding: "4px 10px", fontSize: 12, borderRadius: 12,
              border: "1px solid #333", background: "#1a1a1a", color: "#aaa", cursor: "pointer",
            }}
          >
            {q.length > 50 ? q.slice(0, 50) + "…" : q}
          </button>
        ))}
      </div>

      {error && (
        <div style={{ padding: 12, background: "#2d1111", border: "1px solid #ef4444", borderRadius: 8, color: "#ef4444", marginBottom: 16 }}>
          {error}
        </div>
      )}

      {/* Results */}
      {insight && (
        <div>
          {/* Signal Banner */}
          <div style={{ padding: 16, background: "#0a1628", border: "1px solid #1e3a5f", borderRadius: 8, marginBottom: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <span style={{ fontSize: 13, color: "#888" }}>Signal</span>
              <span style={{
                padding: "2px 10px", borderRadius: 12, fontSize: 12, fontWeight: 600,
                color: confidenceColor(insight.confidence),
                border: `1px solid ${confidenceColor(insight.confidence)}`,
              }}>
                {insight.confidence} Confidence
              </span>
            </div>
            <p style={{ fontSize: 16, fontWeight: 600, color: "#eee", margin: 0 }}>
              {insight.signal}
            </p>
          </div>

          {/* Analysis */}
          <div style={{ padding: 16, background: "#111", border: "1px solid #222", borderRadius: 8, marginBottom: 16 }}>
            <h3 style={{ fontSize: 14, color: "#888", marginBottom: 8 }}>Analysis</h3>
            <div style={{ color: "#ddd", whiteSpace: "pre-wrap", lineHeight: 1.6, fontSize: 14 }}>
              {insight.analysis}
            </div>
          </div>

          {/* Sources Used */}
          <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap" }}>
            {Object.entries(insight.sources_used).map(([src, count]) => (
              <span key={src} style={{
                padding: "4px 10px", borderRadius: 12, fontSize: 12,
                background: "#1a1a2e", color: "#7c8aff", border: "1px solid #2a2a4e",
              }}>
                {src}: {count}
              </span>
            ))}
          </div>

          {/* Evidence */}
          {insight.evidence.length > 0 && (
            <div style={{ padding: 16, background: "#111", border: "1px solid #222", borderRadius: 8 }}>
              <h3 style={{ fontSize: 14, color: "#888", marginBottom: 12 }}>Evidence ({insight.evidence.length} sources)</h3>
              {insight.evidence.map((e, i) => (
                <div key={i} style={{ padding: 12, background: "#0a0a0a", borderRadius: 6, marginBottom: 8, borderLeft: "3px solid #2563eb" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                    <span style={{ fontSize: 12, color: "#888" }}>
                      {e.source} • {e.company} • {e.date}
                    </span>
                    <span style={{ fontSize: 12, color: "#666" }}>
                      score: {e.relevance_score}
                    </span>
                  </div>
                  <p style={{ fontSize: 13, color: "#bbb", margin: 0 }}>{e.snippet}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}