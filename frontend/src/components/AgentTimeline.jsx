import { CheckCircle2, CircleDashed, Clock3, Cpu, AlertTriangle } from "lucide-react";
import React from "react";

// Match by the stable `agent` name field, not the display title string.
const agents = [
  { name: "data_preprocessing",  title: "Data Preprocessing Agent" },
  { name: "model_training",       title: "Model Selection and Training Agent" },
  { name: "model_evaluation",     title: "Model Evaluation Agent" },
  { name: "visualization",        title: "Visualization Agent" },
  { name: "insight",              title: "Insight Agent" },
  { name: "report",               title: "Report Agent" },
];

/**
 * Render agent output with visual section headers.
 * Lines starting with "▸ " become section headers.
 * Lines starting with "  • " become indented bullets.
 * Monospace-like table lines (containing "─" or "|") are rendered in a code block.
 * All other lines render as regular text.
 */
function AgentOutput({ text }) {
  if (!text) return <p className="agent-output-placeholder">Waiting for upstream context.</p>;

  const lines = text.split("\n");
  const elements = [];
  let tableLines = [];

  function flushTable() {
    if (tableLines.length) {
      elements.push(
        <pre key={`table-${elements.length}`} className="agent-output-table">
          {tableLines.join("\n")}
        </pre>
      );
      tableLines = [];
    }
  }

  lines.forEach((line, i) => {
    // Section header
    if (line.startsWith("▸ ")) {
      flushTable();
      elements.push(
        <p key={i} className="agent-section-header">{line.slice(2)}</p>
      );
    // Bullet point
    } else if (line.startsWith("  • ")) {
      flushTable();
      elements.push(
        <p key={i} className="agent-bullet">{line.slice(4)}</p>
      );
    // Legacy dash bullets from fallback text
    } else if (line.match(/^[-•]\s/)) {
      flushTable();
      elements.push(
        <p key={i} className="agent-bullet">{line.slice(2)}</p>
      );
    // Table / monospace line (contains ─ or pipe separators)
    } else if (line.includes("─") || (line.includes("|") && line.includes(":"))) {
      tableLines.push(line);
    // Numbered list items (report sections like "1. Dataset Overview")
    } else if (line.match(/^\d+\.\s/)) {
      flushTable();
      elements.push(
        <p key={i} className="agent-section-header">{line}</p>
      );
    // Blank line — add spacer
    } else if (line.trim() === "") {
      flushTable();
      elements.push(<div key={i} className="agent-output-spacer" />);
    // Regular text
    } else {
      flushTable();
      elements.push(
        <p key={i} className="agent-output-text">{line}</p>
      );
    }
  });

  flushTable();
  return <div className="agent-output-body">{elements}</div>;
}

function StatusIcon({ result, active }) {
  if (result) {
    if (result.status === "fallback") return <AlertTriangle size={20} className="icon-fallback" />;
    return <CheckCircle2 size={20} className="icon-complete" />;
  }
  if (active) return <Clock3 size={20} className="icon-active" />;
  return <CircleDashed size={20} className="icon-waiting" />;
}

function statusBadgeClass(status) {
  if (status === "complete") return "status-badge complete";
  if (status === "fallback") return "status-badge fallback";
  if (status === "waiting") return "status-badge waiting";
  if (status === "error") return "status-badge error";
  return "status-badge";
}

export function AgentTimeline({ results, isRunning }) {
  return (
    <section className="timeline-section">
      <div className="section-heading">
        <div className="panel-heading">
          <Cpu size={20} />
          <div>
            <h2>Agent Pipeline</h2>
            <p>Six agents execute in sequence — each enriches the shared analysis state.</p>
          </div>
        </div>
        <span>{results.length} / {agents.length}</span>
      </div>

      <div className="timeline">
        {agents.map(({ name, title }, index) => {
          const result = results.find((item) => item.agent === name);
          const active = isRunning && !result && results.length === index;
          const cardClass = result
            ? result.status === "fallback" ? "agent-card fallback" : "agent-card complete"
            : active ? "agent-card active" : "agent-card";

          return (
            <article className={cardClass} key={name}>
              <div className="agent-card-header">
                <StatusIcon result={result} active={active} />
                <div>
                  <h3>{title}</h3>
                  {result ? (
                    <span className={statusBadgeClass(result.status)}>{result.status}</span>
                  ) : (
                    <span className="status-badge">{active ? "running" : "waiting"}</span>
                  )}
                </div>
              </div>
              <AgentOutput text={result?.output} />
            </article>
          );
        })}
      </div>
    </section>
  );
}
