import type { FileNode } from '../types';
import { FileTreeNode } from './FileTreeNode';
import { FiFolder, FiHardDrive } from 'react-icons/fi';

interface FileBrowserProps {
  readonly tree: readonly FileNode[];
  readonly folderName: string | null;
}

export function FileBrowser({ tree, folderName }: FileBrowserProps) {
  return (
    <div className="flex flex-col h-full bg-surface-raised rounded-lg border border-border-subtle overflow-hidden">
      <div className="flex items-center gap-2 px-4 py-2.5 border-b border-border-subtle">
        <FiHardDrive className="w-4 h-4 text-speaker-4" />
        <h2 className="text-sm font-medium text-text-primary">File Browser</h2>
        {folderName && (
          <span className="text-xs text-text-muted ml-auto truncate max-w-[150px]">
            {folderName}
          </span>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {tree.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-text-muted gap-2">
            <FiFolder className="w-8 h-8 opacity-30" />
            <p className="text-sm">No folder selected</p>
          </div>
        ) : (
          tree.map((node) => (
            <FileTreeNode key={node.name} node={node} depth={0} />
          ))
        )}
      </div>
    </div>
  );
}
