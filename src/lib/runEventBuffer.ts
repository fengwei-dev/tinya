import { subscribeRunEvents } from "./tauri";
import type { MessageDeltaBatchItem } from "./store";
import type { AppRunEvent } from "./types";

export function subscribeBufferedRunEvents({
  applyRunEvent,
  appendDeltaBatch,
}: {
  applyRunEvent: (event: AppRunEvent) => void;
  appendDeltaBatch: (items: MessageDeltaBatchItem[]) => void;
}) {
  let queue: MessageDeltaBatchItem[] = [];
  let frame: number | undefined;

  const flush = () => {
    frame = undefined;
    if (queue.length === 0) return;
    const items = queue;
    queue = [];
    appendDeltaBatch(items);
  };

  const scheduleFlush = () => {
    if (frame !== undefined) return;
    frame = window.requestAnimationFrame(flush);
  };

  return subscribeRunEvents((event) => {
    if (event.eventType === "message.delta" && event.messageId && event.delta) {
      queue.push({
        conversationId: event.conversationId,
        messageId: event.messageId,
        delta: event.delta,
      });
      scheduleFlush();
      return;
    }

    flush();
    applyRunEvent(event);
  }).then((unsubscribe) => () => {
    if (frame !== undefined) {
      window.cancelAnimationFrame(frame);
    }
    flush();
    unsubscribe();
  });
}
