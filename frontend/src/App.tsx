import { useCallback, useEffect, useRef, useState } from 'react';
import type { FileNode } from './types';
import { indexFolder, getStatus, getFileTree, type FileNodeAPI } from './api';
import { useResizable } from './hooks/useResizable';
import { useTranscriptStream } from './hooks/useTranscriptStream';
import { useInferenceStream } from './hooks/useInferenceStream';
import { Toolbar } from './components/Toolbar';
import { TranscriptPanel } from './components/TranscriptPanel';
import { FileBrowser } from './components/FileBrowser';
import { InferencePanel } from './components/InferencePanel';
import { SettingsModal } from './components/SettingsModal';
import { StatusBar } from './components/StatusBar';



function toFileNode(api: FileNodeAPI): FileNode {
  return {
    name: api.name,
    type: api.type as 'file' | 'folder',
    children: api.children?.map(toFileNode),
  };
}

function App() {
  const transcript = useTranscriptStream();
  const inference = useInferenceStream();
  const [selectedFolder, setSelectedFolder] = useState<string | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [isIndexing, setIsIndexing] = useState(false);
  const [indexStats, setIndexStats] = useState<{ files: number; chunks: number } | null>(null);
  const [fileTree, setFileTree] = useState<readonly FileNode[]>([]);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  // Resizable panels
  const hSplit = useResizable({ direction: 'horizontal', initialRatio: 0.5, minRatio: 0.3, maxRatio: 0.7 });
  const vSplit = useResizable({ direction: 'vertical', initialRatio: 0.6, minRatio: 0.25, maxRatio: 0.8 });

  // Keyboard shortcuts
  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      // Ctrl+K → focus search tab
      if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
        e.preventDefault();
        const searchBtn = document.querySelector<HTMLButtonElement>('button[class*="accent"]');
        const allBtns = [...document.querySelectorAll<HTMLButtonElement>('button')];
        const search = allBtns.find((b) => b.textContent?.includes('Search'));
        search?.click();
      }
      // Ctrl+, → open settings
      if ((e.ctrlKey || e.metaKey) && e.key === ',') {
        e.preventDefault();
        setShowSettings(true);
      }
      // Escape → close settings
      if (e.key === 'Escape' && showSettings) {
        setShowSettings(false);
      }
    }
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [showSettings]);

  const pollStatus = useCallback(() => {
    if (pollRef.current) clearInterval(pollRef.current);

    pollRef.current = setInterval(async () => {
      try {
        const status = await getStatus();
        setIndexStats({ files: status.files_indexed, chunks: status.total_chunks });

        if (status.total_chunks > 0) {
          setIsIndexing(false);
          if (pollRef.current) clearInterval(pollRef.current);
          pollRef.current = null;

          const treeRes = await getFileTree();
          setFileTree(treeRes.tree.map(toFileNode));
        }
      } catch {
        // Backend not ready yet, keep polling
      }
    }, 2000);
  }, []);

  useEffect(() => {
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  async function handleFolderSelect(folderPath: string) {
    setSelectedFolder(folderPath);
    setIsIndexing(true);
    setIndexStats(null);
    setFileTree([]);

    try {
      const res = await indexFolder(folderPath);
      setFileTree(res.tree.map(toFileNode));
      setIndexStats({ files: res.files_indexed, chunks: res.total_chunks });
      pollStatus();
    } catch {
      setIsIndexing(false);
      setIndexStats(null);
    }
  }

  const folderName = selectedFolder ? selectedFolder.split(/[\\/]/).pop() ?? null : null;

  return (
    <div className="h-screen flex flex-col bg-surface overflow-hidden">
      <Toolbar
        selectedFolder={selectedFolder}
        isRecording={transcript.isRecording}
        isIndexing={isIndexing}
        indexStats={indexStats}
        onFolderSelect={handleFolderSelect}
        onToggleRecording={transcript.toggleRecording}
        onOpenSettings={() => setShowSettings(true)}
      />
      <SettingsModal open={showSettings} onClose={() => setShowSettings(false)} />

      {/* Main content with resizable horizontal split */}
      <div ref={hSplit.containerRef} className="flex-1 flex p-2 gap-0 min-h-0">
        {/* Left half: transcript + file browser */}
        <div
          ref={vSplit.containerRef}
          className="flex flex-col gap-0 min-h-0 min-w-0"
          style={{ width: `${hSplit.ratio * 100}%` }}
        >
          <div className="min-h-0" style={{ height: `${vSplit.ratio * 100}%` }}>
            <TranscriptPanel entries={transcript.entries} />
          </div>

          {/* Vertical drag handle */}
          <div
            onMouseDown={vSplit.onMouseDown}
            className="h-1.5 cursor-row-resize flex items-center justify-center group shrink-0"
          >
            <div className="w-8 h-0.5 rounded-full bg-border-subtle group-hover:bg-accent transition-colors" />
          </div>

          <div className="flex-1 min-h-0">
            <FileBrowser tree={fileTree} folderName={folderName} />
          </div>
        </div>

        {/* Horizontal drag handle */}
        <div
          onMouseDown={hSplit.onMouseDown}
          className="w-1.5 cursor-col-resize flex items-center justify-center group shrink-0"
        >
          <div className="h-8 w-0.5 rounded-full bg-border-subtle group-hover:bg-accent transition-colors" />
        </div>

        {/* Right half: inference panel */}
        <div className="min-h-0 min-w-0" style={{ width: `${(1 - hSplit.ratio) * 100}%` }}>
          <InferencePanel data={inference.data} />
        </div>
      </div>

      <StatusBar />
    </div>
  );
}

export default App;
