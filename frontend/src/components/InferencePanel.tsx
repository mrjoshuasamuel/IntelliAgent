import { useRef, useState } from 'react';
import type { InferenceData, InferenceTabType } from '../types';
import { askWithLLM, queryKnowledgeBase, type ChunkResult } from '../api';
import { FiCpu, FiCheckSquare, FiMessageCircle, FiFileText, FiSearch, FiSend, FiLoader, FiCode, FiFile } from 'react-icons/fi';

interface InferencePanelProps {
  readonly data: InferenceData;
}

const TABS: readonly { readonly id: InferenceTabType; readonly label: string; readonly icon: React.ReactNode }[] = [
  { id: 'summary', label: 'Summary', icon: <FiFileText className="w-3.5 h-3.5" /> },
  { id: 'actions', label: 'Action Items', icon: <FiCheckSquare className="w-3.5 h-3.5" /> },
  { id: 'qa', label: 'Q&A', icon: <FiMessageCircle className="w-3.5 h-3.5" /> },
  { id: 'search', label: 'Search', icon: <FiSearch className="w-3.5 h-3.5" /> },
];

export function InferencePanel({ data }: InferencePanelProps) {
  const [activeTab, setActiveTab] = useState<InferenceTabType>('summary');

  return (
    <div className="flex flex-col h-full bg-surface-raised rounded-lg border border-border-subtle overflow-hidden">
      <div className="flex items-center gap-2 px-4 py-2.5 border-b border-border-subtle">
        <FiCpu className="w-4 h-4 text-success" />
        <h2 className="text-sm font-medium text-text-primary">LLM Inference</h2>
      </div>

      <div className="flex gap-1 px-3 py-2 border-b border-border-subtle">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            onClick={() => setActiveTab(tab.id)}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
              activeTab === tab.id
                ? 'bg-accent/15 text-accent'
                : 'text-text-muted hover:text-text-secondary hover:bg-surface-overlay'
            }`}
          >
            {tab.icon}
            {tab.label}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto p-4 min-h-0">
        {activeTab === 'summary' && <SummaryContent summary={data.summary} />}
        {activeTab === 'actions' && <ActionsContent items={data.actionItems} />}
        {activeTab === 'qa' && <QAContent entries={data.qaHistory} />}
        {activeTab === 'search' && <SearchContent />}
      </div>
    </div>
  );
}

function SummaryContent({ summary }: { readonly summary: string }) {
  if (!summary) {
    return (
      <div className="flex flex-col items-center justify-center h-full text-text-muted gap-2">
        <FiFileText className="w-8 h-8 opacity-30" />
        <p className="text-sm">No summary yet</p>
        <p className="text-xs">Summary will appear as the meeting progresses</p>
      </div>
    );
  }

  return (
    <div className="prose prose-sm prose-invert max-w-none">
      {summary.split('\n\n').map((paragraph, i) => (
        <p key={i} className="text-sm text-text-secondary leading-relaxed mb-3">
          {paragraph}
        </p>
      ))}
    </div>
  );
}

function ActionsContent({ items }: { readonly items: InferenceData['actionItems'] }) {
  if (items.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-full text-text-muted gap-2">
        <FiCheckSquare className="w-8 h-8 opacity-30" />
        <p className="text-sm">No action items yet</p>
      </div>
    );
  }

  return (
    <div className="space-y-2">
      {items.map((item) => (
        <div
          key={item.id}
          className="flex items-start gap-3 p-3 rounded-md bg-surface-overlay/50 hover:bg-surface-overlay transition-colors"
        >
          <div
            className={`mt-0.5 w-4 h-4 rounded border-2 shrink-0 flex items-center justify-center ${
              item.completed
                ? 'bg-success/20 border-success'
                : 'border-border-subtle'
            }`}
          >
            {item.completed && (
              <svg className="w-2.5 h-2.5 text-success" viewBox="0 0 12 12" fill="none">
                <path d="M2 6l3 3 5-5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            )}
          </div>
          <div className="min-w-0">
            <p className={`text-sm ${item.completed ? 'text-text-muted line-through' : 'text-text-primary'}`}>
              {item.text}
            </p>
            {item.assignee && (
              <span className="text-xs text-text-muted mt-1 inline-block">
                Assigned to {item.assignee}
              </span>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

function QAContent({ entries }: { readonly entries: InferenceData['qaHistory'] }) {
  if (entries.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center h-full text-text-muted gap-2">
        <FiMessageCircle className="w-8 h-8 opacity-30" />
        <p className="text-sm">No Q&A yet</p>
        <p className="text-xs">Questions detected in the meeting will appear here with answers from your knowledge base</p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {entries.map((entry) => (
        <div key={entry.id} className="space-y-2">
          <div className="flex items-start gap-2">
            <span className="text-xs font-medium text-accent bg-accent/10 px-2 py-0.5 rounded shrink-0">Q</span>
            <p className="text-sm text-text-primary">{entry.question}</p>
          </div>
          <div className="flex items-start gap-2 ml-1">
            <span className="text-xs font-medium text-success bg-success/10 px-2 py-0.5 rounded shrink-0">A</span>
            <p className="text-sm text-text-secondary leading-relaxed">{entry.answer}</p>
          </div>
          <span className="text-xs text-text-muted block ml-7">{entry.timestamp}</span>
        </div>
      ))}
    </div>
  );
}

interface SearchEntry {
  readonly question: string;
  readonly answer: string;
  readonly model: string;
  readonly provider: string;
  readonly sources: readonly ChunkResult[];
  readonly timestamp: string;
}

function SearchContent() {
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState<readonly SearchEntry[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [showSources, setShowSources] = useState<Record<number, boolean>>({});
  const scrollRef = useRef<HTMLDivElement>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed || loading) return;

    setLoading(true);
    setError(null);

    try {
      const res = await askWithLLM(trimmed, 5);
      const entry: SearchEntry = {
        question: trimmed,
        answer: res.answer,
        model: res.model,
        provider: res.provider,
        sources: res.sources,
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      };
      setHistory((prev) => [...prev, entry]);
      setQuery('');
      setTimeout(() => scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' }), 50);
    } catch {
      setError('Failed to query. Check: backend running, folder indexed, LLM API key set in Settings.');
    } finally {
      setLoading(false);
    }
  }

  function getFileName(filePath: string): string {
    return filePath.split(/[\\/]/).pop() ?? filePath;
  }

  return (
    <div className="flex flex-col h-full -m-4">
      {/* Results area */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto p-4 space-y-5 min-h-0">
        {history.length === 0 && !error && (
          <div className="flex flex-col items-center justify-center h-full text-text-muted gap-2">
            <FiSearch className="w-8 h-8 opacity-30" />
            <p className="text-sm">Ask a question about your codebase</p>
            <p className="text-xs">Results are retrieved from the indexed knowledge base</p>
          </div>
        )}

        {history.map((entry, i) => (
          <div key={i} className="space-y-3">
            {/* Question */}
            <div className="flex items-start gap-2">
              <span className="text-xs font-medium text-accent bg-accent/10 px-2 py-0.5 rounded shrink-0 mt-0.5">Q</span>
              <div>
                <p className="text-sm text-text-primary font-medium">{entry.question}</p>
                <span className="text-xs text-text-muted">{entry.timestamp}</span>
              </div>
            </div>

            {/* LLM Answer */}
            <div className="flex items-start gap-2 ml-1">
              <span className="text-xs font-medium text-success bg-success/10 px-2 py-0.5 rounded shrink-0 mt-0.5">A</span>
              <div className="min-w-0 space-y-2">
                {entry.answer.split('\n').map((line, k) => (
                  line.trim() ? (
                    <p key={k} className="text-sm text-text-secondary leading-relaxed">{line}</p>
                  ) : null
                ))}
                <div className="flex items-center gap-2 mt-1">
                  <span className="text-xs text-text-muted">via {entry.provider}/{entry.model}</span>
                  {entry.sources.length > 0 && (
                    <button
                      onClick={() => setShowSources((prev) => ({ ...prev, [i]: !prev[i] }))}
                      className="text-xs text-accent hover:text-accent-dim transition-colors cursor-pointer"
                    >
                      {showSources[i] ? 'Hide sources' : `${entry.sources.length} sources`}
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Collapsible Sources */}
            {showSources[i] && entry.sources.length > 0 && (
              <div className="space-y-2 ml-7">
                {entry.sources.map((result, j) => (
                  <div key={j} className="rounded-md border border-border-subtle bg-surface-overlay/40 overflow-hidden">
                    <div className="flex items-center gap-2 px-3 py-1.5 bg-surface-overlay/60 border-b border-border-subtle">
                      {result.language === 'text' ? (
                        <FiFile className="w-3.5 h-3.5 text-speaker-4 shrink-0" />
                      ) : (
                        <FiCode className="w-3.5 h-3.5 text-accent shrink-0" />
                      )}
                      <span className="text-xs text-text-primary font-medium truncate">{getFileName(result.file_path)}</span>
                      <span className="text-xs text-text-muted shrink-0">L{result.start_line}-{result.end_line}</span>
                      <span className="text-xs text-text-muted ml-auto shrink-0">{(result.score * 100).toFixed(0)}%</span>
                    </div>
                    <pre className="px-3 py-2 text-xs text-text-secondary leading-relaxed overflow-x-auto max-h-[120px] overflow-y-auto">
                      <code>{result.text.trim()}</code>
                    </pre>
                  </div>
                ))}
              </div>
            )}

            {i < history.length - 1 && <div className="border-b border-border-subtle" />}
          </div>
        ))}

        {error && (
          <div className="text-sm text-danger bg-danger/10 rounded-md px-3 py-2">
            {error}
          </div>
        )}
      </div>

      {/* Input bar */}
      <form onSubmit={handleSubmit} className="flex items-center gap-2 p-3 border-t border-border-subtle bg-surface-raised">
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask about your codebase..."
          disabled={loading}
          className="flex-1 px-3 py-2 rounded-md bg-surface-overlay border border-border-subtle text-text-primary text-sm outline-none focus:border-accent placeholder:text-text-muted disabled:opacity-50"
        />
        <button
          type="submit"
          disabled={!query.trim() || loading}
          className="p-2 rounded-md bg-accent/15 text-accent hover:bg-accent/25 transition-colors cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed"
        >
          {loading ? <FiLoader className="w-4 h-4 animate-spin" /> : <FiSend className="w-4 h-4" />}
        </button>
      </form>
    </div>
  );
}
