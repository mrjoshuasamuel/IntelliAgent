export interface TranscriptEntryData {
  readonly id: string;
  readonly speaker: string;
  readonly speakerIndex: number;
  readonly timestamp: string;
  readonly text: string;
}

export interface FileNode {
  readonly name: string;
  readonly type: 'file' | 'folder';
  readonly children?: readonly FileNode[];
}

export interface ActionItem {
  readonly id: string;
  readonly text: string;
  readonly completed: boolean;
  readonly assignee?: string;
}

export type InferenceTabType = 'summary' | 'actions' | 'qa' | 'search';

export interface InferenceData {
  readonly summary: string;
  readonly actionItems: readonly ActionItem[];
  readonly qaHistory: readonly QAEntry[];
}

export interface QAEntry {
  readonly id: string;
  readonly question: string;
  readonly answer: string;
  readonly timestamp: string;
}
