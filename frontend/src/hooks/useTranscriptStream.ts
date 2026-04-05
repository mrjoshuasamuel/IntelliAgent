import { useCallback, useEffect, useRef, useState } from 'react';
import type { TranscriptEntryData } from '../types';

const WS_URL = 'ws://localhost:8001/ws/transcript';
const API_BASE = 'http://localhost:8001';

export function useTranscriptStream() {
  const [entries, setEntries] = useState<TranscriptEntryData[]>([]);
  const [isRecording, setIsRecording] = useState(false);
  const [connected, setConnected] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const connect = useCallback(() => {
    const current = wsRef.current;
    if (current && (current.readyState === WebSocket.OPEN || current.readyState === WebSocket.CONNECTING)) return;

    const ws = new WebSocket(WS_URL);

    ws.onopen = () => setConnected(true);

    ws.onmessage = (event) => {
      try {
        const entry: TranscriptEntryData = JSON.parse(event.data);
        setEntries((prev) => {
          // Deduplicate by ID — skip if already exists
          if (prev.some((e) => e.id === entry.id)) return prev;
          return [...prev, entry];
        });
      } catch {
        // ignore
      }
    };

    ws.onclose = () => {
      setConnected(false);
      // Only clear ref if this is still the active socket
      if (wsRef.current === ws) {
        wsRef.current = null;
      }
    };

    ws.onerror = () => ws.close();

    wsRef.current = ws;
  }, []);

  const disconnect = useCallback(() => {
    if (reconnectRef.current) {
      clearTimeout(reconnectRef.current);
      reconnectRef.current = null;
    }
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setConnected(false);
  }, []);

  // Poll backend audio status to detect recording state
  useEffect(() => {
    async function checkStatus() {
      try {
        const res = await fetch(`${API_BASE}/api/audio/status`);
        if (!res.ok) return;
        const status = await res.json();
        const backendRecording = status.state === 'recording' || status.state === 'starting';

        if (backendRecording && !isRecording) {
          setIsRecording(true);
          connect();
        } else if (!backendRecording && isRecording) {
          setIsRecording(false);
        }
      } catch {
        // backend unavailable
      }
    }

    checkStatus();
    pollRef.current = setInterval(checkStatus, 3000);

    return () => {
      if (pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, [isRecording, connect]);

  async function startRecording() {
    try {
      const res = await fetch(`${API_BASE}/api/audio/start`, { method: 'POST' });
      if (res.ok) {
        setIsRecording(true);
        setEntries([]);
        connect();
      }
    } catch {
      // backend not available
    }
  }

  async function stopRecording() {
    try {
      await fetch(`${API_BASE}/api/audio/stop`, { method: 'POST' });
    } catch {
      // ignore
    }
    setIsRecording(false);
    disconnect();
  }

  function toggleRecording() {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  }

  useEffect(() => {
    return () => disconnect();
  }, [disconnect]);

  return {
    entries,
    isRecording,
    connected,
    toggleRecording,
    startRecording,
    stopRecording,
    clearEntries: () => setEntries([]),
  };
}
