import { useState } from 'react';
import type { FileNode } from '../types';
import { FiFolder, FiChevronRight, FiChevronDown, FiFile, FiCode, FiFileText } from 'react-icons/fi';

interface FileTreeNodeProps {
  readonly node: FileNode;
  readonly depth: number;
}

function getFileIcon(name: string) {
  if (name.endsWith('.ts') || name.endsWith('.tsx') || name.endsWith('.js') || name.endsWith('.jsx') || name.endsWith('.py')) {
    return <FiCode className="w-3.5 h-3.5 text-accent" />;
  }
  if (name.endsWith('.md') || name.endsWith('.txt') || name.endsWith('.yaml') || name.endsWith('.json')) {
    return <FiFileText className="w-3.5 h-3.5 text-speaker-4" />;
  }
  return <FiFile className="w-3.5 h-3.5 text-text-muted" />;
}

export function FileTreeNode({ node, depth }: FileTreeNodeProps) {
  const [expanded, setExpanded] = useState(depth < 1);

  const isFolder = node.type === 'folder';
  const paddingLeft = depth * 16 + 8;

  return (
    <div>
      <button
        onClick={() => isFolder && setExpanded((prev) => !prev)}
        className="flex items-center gap-1.5 w-full text-left py-1 hover:bg-surface-overlay/50 rounded text-sm transition-colors cursor-pointer"
        style={{ paddingLeft }}
      >
        {isFolder ? (
          <>
            {expanded ? (
              <FiChevronDown className="w-3.5 h-3.5 text-text-muted shrink-0" />
            ) : (
              <FiChevronRight className="w-3.5 h-3.5 text-text-muted shrink-0" />
            )}
            <FiFolder className={`w-3.5 h-3.5 shrink-0 ${expanded ? 'text-accent' : 'text-speaker-4'}`} />
          </>
        ) : (
          <>
            <span className="w-3.5" />
            {getFileIcon(node.name)}
          </>
        )}
        <span className={`truncate ${isFolder ? 'text-text-primary font-medium' : 'text-text-secondary'}`}>
          {node.name}
        </span>
      </button>

      {isFolder && expanded && node.children && (
        <div>
          {node.children.map((child) => (
            <FileTreeNode key={child.name} node={child} depth={depth + 1} />
          ))}
        </div>
      )}
    </div>
  );
}
