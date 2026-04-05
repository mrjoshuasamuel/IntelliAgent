import { useCallback, useEffect, useRef, useState } from 'react';
import { FiFolder, FiSettings, FiMic, FiMicOff, FiLoader, FiChevronRight } from 'react-icons/fi';
import { browsePath, type DirEntry } from '../api';

interface ToolbarProps {
  readonly selectedFolder: string | null;
  readonly isRecording: boolean;
  readonly isIndexing: boolean;
  readonly indexStats: { files: number; chunks: number } | null;
  readonly onFolderSelect: (folderPath: string) => void;
  readonly onToggleRecording: () => void;
  readonly onOpenSettings: () => void;
}

export function Toolbar({
  selectedFolder,
  isRecording,
  isIndexing,
  indexStats,
  onFolderSelect,
  onToggleRecording,
  onOpenSettings,
}: ToolbarProps) {
  const [pathInput, setPathInput] = useState('');
  const [showBrowser, setShowBrowser] = useState(false);
  const [entries, setEntries] = useState<DirEntry[]>([]);
  const [currentPath, setCurrentPath] = useState('');
  const [loading, setLoading] = useState(false);
  const [highlightIndex, setHighlightIndex] = useState(-1);
  const inputRef = useRef<HTMLInputElement>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const debounceRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const fetchEntries = useCallback(async (path: string) => {
    setLoading(true);
    try {
      const res = await browsePath(path);
      setEntries(res.entries);
      setCurrentPath(res.current_path);
      setHighlightIndex(-1);
    } catch {
      setEntries([]);
    } finally {
      setLoading(false);
    }
  }, []);

  function handleOpen() {
    setShowBrowser(true);
    setPathInput('');
    fetchEntries('');
    setTimeout(() => inputRef.current?.focus(), 50);
  }

  function handleClose() {
    setShowBrowser(false);
    setEntries([]);
    setPathInput('');
  }

  function handleInputChange(value: string) {
    setPathInput(value);
    if (debounceRef.current) clearTimeout(debounceRef.current);
    debounceRef.current = setTimeout(() => fetchEntries(value), 200);
  }

  function handleEntryClick(entry: DirEntry) {
    const newPath = entry.path;
    setPathInput(newPath + (newPath.endsWith('\\') || newPath.endsWith('/') ? '' : '\\'));
    fetchEntries(newPath);
    inputRef.current?.focus();
  }

  function handleSelectCurrent() {
    const target = pathInput.trim() || currentPath;
    if (target) {
      onFolderSelect(target);
      handleClose();
    }
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (e.key === 'Escape') {
      handleClose();
      return;
    }
    if (e.key === 'Enter') {
      if (highlightIndex >= 0 && highlightIndex < entries.length) {
        handleEntryClick(entries[highlightIndex]);
      } else {
        handleSelectCurrent();
      }
      return;
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setHighlightIndex((prev) => Math.min(prev + 1, entries.length - 1));
      return;
    }
    if (e.key === 'ArrowUp') {
      e.preventDefault();
      setHighlightIndex((prev) => Math.max(prev - 1, -1));
      return;
    }
    if (e.key === 'Tab' && entries.length > 0) {
      e.preventDefault();
      const idx = highlightIndex >= 0 ? highlightIndex : 0;
      handleEntryClick(entries[idx]);
    }
  }

  // Close on outside click
  useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        handleClose();
      }
    }
    if (showBrowser) {
      document.addEventListener('mousedown', handleClickOutside);
      return () => document.removeEventListener('mousedown', handleClickOutside);
    }
  }, [showBrowser]);

  // Scroll highlighted entry into view
  useEffect(() => {
    if (highlightIndex >= 0) {
      const el = dropdownRef.current?.querySelector(`[data-idx="${highlightIndex}"]`);
      el?.scrollIntoView({ block: 'nearest' });
    }
  }, [highlightIndex]);

  return (
    <div className="flex items-center gap-3 px-4 py-2.5 bg-surface-raised border-b border-border-subtle relative">
      <div className="flex items-center gap-2 text-accent font-semibold text-sm tracking-wide">
        <div className="w-2 h-2 rounded-full bg-accent" />
        IntelliAgent
      </div>

      <div className="mx-2 h-5 w-px bg-border-subtle" />

      {/* Folder picker */}
      <div className="relative" ref={dropdownRef}>
        {showBrowser ? (
          <div className="flex flex-col">
            <div className="flex items-center gap-2">
              <FiFolder className="w-4 h-4 text-accent shrink-0" />
              <input
                ref={inputRef}
                type="text"
                value={pathInput}
                onChange={(e) => handleInputChange(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Type a path or browse..."
                className="px-3 py-1.5 rounded-md bg-surface-overlay border border-accent/40 text-text-primary text-sm w-[400px] outline-none focus:border-accent"
              />
              <button
                type="button"
                onClick={handleSelectCurrent}
                disabled={!pathInput.trim() && !currentPath}
                className="px-3 py-1.5 rounded-md bg-accent/15 text-accent text-sm font-medium hover:bg-accent/25 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              >
                Index
              </button>
              <button
                type="button"
                onClick={handleClose}
                className="px-2 py-1.5 rounded-md text-text-muted text-sm hover:text-text-secondary transition-colors cursor-pointer"
              >
                Cancel
              </button>
            </div>

            {/* Dropdown */}
            {(entries.length > 0 || loading) && (
              <div className="absolute top-full left-0 mt-1 w-[500px] max-h-[320px] overflow-y-auto bg-surface-raised border border-border-subtle rounded-lg shadow-2xl z-50">
                {currentPath && (
                  <div className="px-3 py-1.5 text-xs text-text-muted border-b border-border-subtle truncate">
                    {currentPath}
                  </div>
                )}
                {loading ? (
                  <div className="flex items-center gap-2 px-3 py-3 text-text-muted text-sm">
                    <FiLoader className="w-3.5 h-3.5 animate-spin" />
                    Loading...
                  </div>
                ) : (
                  entries.map((entry, idx) => (
                    <button
                      key={entry.path}
                      data-idx={idx}
                      onClick={() => handleEntryClick(entry)}
                      onDoubleClick={() => {
                        setPathInput(entry.path);
                        handleSelectCurrent();
                      }}
                      className={`flex items-center gap-2 w-full text-left px-3 py-2 text-sm transition-colors cursor-pointer ${
                        idx === highlightIndex
                          ? 'bg-accent/15 text-accent'
                          : 'text-text-primary hover:bg-surface-overlay'
                      }`}
                    >
                      <FiFolder className={`w-4 h-4 shrink-0 ${idx === highlightIndex ? 'text-accent' : 'text-speaker-4'}`} />
                      <span className="truncate flex-1">{entry.name}</span>
                      <FiChevronRight className="w-3.5 h-3.5 text-text-muted shrink-0" />
                    </button>
                  ))
                )}
              </div>
            )}
          </div>
        ) : (
          <button
            onClick={handleOpen}
            className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-surface-overlay hover:bg-border-subtle text-text-secondary hover:text-text-primary text-sm transition-colors cursor-pointer"
          >
            <FiFolder className="w-4 h-4" />
            {selectedFolder ? selectedFolder.split(/[\\/]/).pop() : 'Select Folder'}
          </button>
        )}
      </div>

      {isIndexing && (
        <span className="flex items-center gap-1.5 text-xs text-warning">
          <FiLoader className="w-3.5 h-3.5 animate-spin" />
          Indexing...
        </span>
      )}

      {!isIndexing && indexStats && (
        <span className="text-xs text-text-muted">
          {indexStats.files} files / {indexStats.chunks} chunks
        </span>
      )}

      {selectedFolder && !showBrowser && (
        <span className="text-xs text-text-muted truncate max-w-[250px]">
          {selectedFolder}
        </span>
      )}

      <div className="flex-1" />

      <button
        onClick={onToggleRecording}
        className={`flex items-center gap-2 px-3 py-1.5 rounded-md text-sm transition-colors cursor-pointer ${
          isRecording
            ? 'bg-danger/15 text-danger hover:bg-danger/25'
            : 'bg-surface-overlay text-text-secondary hover:text-text-primary hover:bg-border-subtle'
        }`}
      >
        {isRecording ? (
          <>
            <span className="relative flex h-2.5 w-2.5">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-danger opacity-75" />
              <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-danger" />
            </span>
            <FiMic className="w-4 h-4" />
            Recording
          </>
        ) : (
          <>
            <FiMicOff className="w-4 h-4" />
            Start
          </>
        )}
      </button>

      <button onClick={onOpenSettings} className="p-1.5 rounded-md text-text-muted hover:text-text-secondary hover:bg-surface-overlay transition-colors cursor-pointer">
        <FiSettings className="w-4 h-4" />
      </button>
    </div>
  );
}
