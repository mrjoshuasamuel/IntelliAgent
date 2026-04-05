import { useCallback, useRef, useState } from 'react';

interface UseResizableOptions {
  readonly direction: 'horizontal' | 'vertical';
  readonly initialRatio: number;
  readonly minRatio?: number;
  readonly maxRatio?: number;
}

export function useResizable({
  direction,
  initialRatio,
  minRatio = 0.15,
  maxRatio = 0.85,
}: UseResizableOptions) {
  const [ratio, setRatio] = useState(initialRatio);
  const containerRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);

  const onMouseDown = useCallback(
    (e: React.MouseEvent) => {
      e.preventDefault();
      dragging.current = true;

      const container = containerRef.current;
      if (!container) return;

      function onMouseMove(ev: MouseEvent) {
        if (!dragging.current || !container) return;
        const rect = container.getBoundingClientRect();
        let newRatio: number;
        if (direction === 'horizontal') {
          newRatio = (ev.clientX - rect.left) / rect.width;
        } else {
          newRatio = (ev.clientY - rect.top) / rect.height;
        }
        setRatio(Math.min(maxRatio, Math.max(minRatio, newRatio)));
      }

      function onMouseUp() {
        dragging.current = false;
        document.removeEventListener('mousemove', onMouseMove);
        document.removeEventListener('mouseup', onMouseUp);
        document.body.style.cursor = '';
        document.body.style.userSelect = '';
      }

      document.body.style.cursor = direction === 'horizontal' ? 'col-resize' : 'row-resize';
      document.body.style.userSelect = 'none';
      document.addEventListener('mousemove', onMouseMove);
      document.addEventListener('mouseup', onMouseUp);
    },
    [direction, minRatio, maxRatio],
  );

  return { ratio, containerRef, onMouseDown };
}
