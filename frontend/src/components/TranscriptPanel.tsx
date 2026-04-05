import { useEffect, useMemo, useRef, useState } from 'react';
import type { TranscriptEntryData } from '../types';
import { TranscriptEntry } from './TranscriptEntry';
import { FiMessageSquare, FiSearch, FiX, FiDownload } from 'react-icons/fi';

interface TranscriptPanelProps {
  readonly entries: readonly TranscriptEntryData[];
}

export function TranscriptPanel({ entries }: TranscriptPanelProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [showSearch, setShowSearch] = useState(false);

  const filtered = useMemo(() => {
    if (!searchQuery.trim()) return entries;
    const q = searchQuery.toLowerCase();
    return entries.filter(
      (e) =>
        e.text.toLowerCase().includes(q) ||
        e.speaker.toLowerCase().includes(q),
    );
  }, [entries, searchQuery]);

  useEffect(() => {
    if (!searchQuery && scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [entries, searchQuery]);

  function handleExport() {
    const lines = entries.map(
      (e) => `[${e.timestamp}] ${e.speaker}: ${e.text}`,
    );
    const blob = new Blob([lines.join('\n')], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `transcript-${new Date().toISOString().slice(0, 10)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <div className="flex flex-col h-full bg-surface-raised rounded-lg border border-border-subtle overflow-hidden">
      <div className="flex items-center gap-2 px-4 py-2.5 border-b border-border-subtle">
        <FiMessageSquare className="w-4 h-4 text-accent" />
        <h2 className="text-sm font-medium text-text-primary">Live Transcript</h2>

        <div className="ml-auto flex items-center gap-1">
          {showSearch && (
            <div className="flex items-center gap-1 mr-1">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter..."
                autoFocus
                className="px-2 py-0.5 rounded bg-surface-overlay border border-border-subtle text-text-primary text-xs w-[120px] outline-none focus:border-accent"
              />
              {searchQuery && (
                <span className="text-xs text-accent">{filtered.length}</span>
              )}
              <button
                onClick={() => { setShowSearch(false); setSearchQuery(''); }}
                className="p-0.5 text-text-muted hover:text-text-secondary cursor-pointer"
              >
                <FiX className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
          {!showSearch && (
            <span className="text-xs text-text-muted mr-1">{entries.length} entries</span>
          )}
          <button
            onClick={() => setShowSearch((prev) => !prev)}
            className="p-1 rounded text-text-muted hover:text-text-secondary hover:bg-surface-overlay transition-colors cursor-pointer"
            title="Search transcript (Ctrl+F)"
          >
            <FiSearch className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={handleExport}
            disabled={entries.length === 0}
            className="p-1 rounded text-text-muted hover:text-text-secondary hover:bg-surface-overlay transition-colors cursor-pointer disabled:opacity-30"
            title="Export transcript"
          >
            <FiDownload className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <div ref={scrollRef} className="flex-1 overflow-y-auto p-2 space-y-0.5">
        {entries.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-text-muted gap-2">
            <FiMessageSquare className="w-8 h-8 opacity-30" />
            <p className="text-sm">Waiting for audio...</p>
          </div>
        ) : filtered.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-text-muted gap-2">
            <FiSearch className="w-6 h-6 opacity-30" />
            <p className="text-sm">No matches for "{searchQuery}"</p>
          </div>
        ) : (
          filtered.map((entry) => (
            <TranscriptEntry key={entry.id} entry={entry} highlight={searchQuery} />
          ))
        )}
      </div>
    </div>
  );
}
