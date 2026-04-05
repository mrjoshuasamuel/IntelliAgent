import { useCallback, useEffect, useRef, useState } from 'react';
import type { ActionItem, InferenceData, QAEntry } from '../types';

const WS_URL = 'ws://localhost:8001/ws/inference';

export function useInferenceStream() {
  const [data, setData] = useState<InferenceData>({
    summary: '',
    actionItems: [],
    qaHistory: [],
  });
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) return;

    const ws = new WebSocket(WS_URL);

    ws.onopen = () => setConnected(true);

    ws.onmessage = (event) => {
      try {
        const msg = JSON.parse(event.data);
        if (msg.type === 'intel_update') {
          setData((prev) => ({
            ...prev,
            summary: msg.summary || prev.summary,
            actionItems: msg.actionItems || prev.actionItems,
          }));
        }
      } catch {
        // ignore
      }
    };

    ws.onclose = () => {
      setConnected(false);
      wsRef.current = null;
      reconnectRef.current = setTimeout(connect, 3000);
    };

    ws.onerror = () => ws.close();

    wsRef.current = ws;
  }, []);

  const disconnect = useCallback(() => {
    if (reconnectRef.current) {
      clearTimeout(reconnectRef.current);
      reconnectRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setConnected(false);
  }, []);

  // Connect on mount, disconnect on unmount
  useEffect(() => {
    connect();
    return disconnect;
  }, [connect, disconnect]);

  function addQAEntry(entry: QAEntry) {
    setData((prev) => ({
      ...prev,
      qaHistory: [...prev.qaHistory, entry],
    }));
  }

  function reset() {
    setData({ summary: '', actionItems: [], qaHistory: [] });
  }

  return { data, connected, addQAEntry, reset };
}
