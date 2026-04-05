import { useEffect, useState } from 'react';
import { getStatus, type IndexStatus } from '../api';

export function StatusBar() {
  const [status, setStatus] = useState<IndexStatus | null>(null);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    let active = true;

    async function poll() {
      try {
        const s = await getStatus();
        if (active) {
          setStatus(s);
          setConnected(true);
        }
      } catch {
        if (active) {
          setConnected(false);
          setStatus(null);
        }
      }
    }

    poll();
    const id = setInterval(poll, 5000);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, []);

  return (
    <div className="flex items-center gap-3 px-3 py-1 bg-surface-raised border-t border-border-subtle text-xs text-text-muted">
      <span className="flex items-center gap-1.5">
        <span className={`w-1.5 h-1.5 rounded-full ${connected ? 'bg-success' : 'bg-danger'}`} />
        {connected ? 'Backend connected' : 'Backend offline'}
      </span>

      {status && (
        <>
          <span className="h-3 w-px bg-border-subtle" />
          <span>{status.embedding_model}</span>
          {status.folder_path && (
            <>
              <span className="h-3 w-px bg-border-subtle" />
              <span>{status.files_indexed} files / {status.total_chunks} chunks</span>
              <span className="h-3 w-px bg-border-subtle" />
              <span className="flex items-center gap-1">
                <span className={`w-1.5 h-1.5 rounded-full ${status.watcher_active ? 'bg-success' : 'bg-text-muted'}`} />
                Watcher {status.watcher_active ? 'active' : 'inactive'}
              </span>
            </>
          )}
        </>
      )}

      <div className="flex-1" />
      <span className="text-text-muted/50">IntelliAgent v0.1</span>
    </div>
  );
}
