import type { TranscriptEntryData } from '../types';

const SPEAKER_COLORS = [
  'bg-speaker-1/15 text-speaker-1',
  'bg-speaker-2/15 text-speaker-2',
  'bg-speaker-3/15 text-speaker-3',
  'bg-speaker-4/15 text-speaker-4',
  'bg-speaker-5/15 text-speaker-5',
];

interface TranscriptEntryProps {
  readonly entry: TranscriptEntryData;
  readonly highlight?: string;
}

function highlightText(text: string, query: string): React.ReactNode {
  if (!query.trim()) return text;
  const regex = new RegExp(`(${query.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')})`, 'gi');
  const parts = text.split(regex);
  return parts.map((part, i) =>
    regex.test(part) ? (
      <mark key={i} className="bg-warning/30 text-text-primary rounded px-0.5">
        {part}
      </mark>
    ) : (
      part
    ),
  );
}

export function TranscriptEntry({ entry, highlight = '' }: TranscriptEntryProps) {
  const colorClass = SPEAKER_COLORS[entry.speakerIndex % SPEAKER_COLORS.length];

  return (
    <div className="flex gap-3 px-3 py-2 hover:bg-surface-overlay/50 rounded-md transition-colors group">
      <span className="text-xs text-text-muted pt-0.5 opacity-0 group-hover:opacity-100 transition-opacity shrink-0">
        {entry.timestamp}
      </span>
      <div className="flex flex-col gap-1 min-w-0">
        <span
          className={`inline-flex self-start px-2 py-0.5 rounded text-xs font-medium ${colorClass}`}
        >
          {entry.speaker}
        </span>
        <p className="text-sm text-text-primary leading-relaxed break-words">
          {highlightText(entry.text, highlight)}
        </p>
      </div>
    </div>
  );
}
