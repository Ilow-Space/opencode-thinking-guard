import json
import time
from typing import Callable, Iterator
from thinking_guard.detector import GuardConfig, LoopDetector, StallClock
from thinking_guard.adapters import make_adapter


def run_guarded_completion(
    payload: dict,
    api: str,
    upstream: Callable[[dict], Iterator[bytes]],
    emit: Callable[[bytes], None],
    config: GuardConfig,
    clock: Callable[[], float] = time.monotonic
) -> None:
    """
    Run a guarded completion that monitors for reasoning loops and stalls.
    
    Args:
        payload: The request payload (will be mutated on retry).
        api: API identifier ("openai" or "anthropic").
        upstream: Callable that takes payload and returns an iterator of raw SSE lines.
        emit: Callable that writes raw bytes to the client.
        config: Guard configuration.
        clock: Monotonic clock function for timing.
    """
    adapter = make_adapter(api)
    attempt = 0
    
    if api == "anthropic":
        # Anthropic branch with index re-framing
        while attempt < config.max_attempts:
            attempt += 1
            
            # Fresh detector and clock for each attempt
            detector = LoopDetector(config)
            stall = StallClock(config, clock)
            stall.start_attempt()
            
            # Get the upstream iterator
            it = iter(upstream(payload))
            
            loop_detected = False
            last_event = ""
            pending_event_line = None
            
            try:
                while True:
                    try:
                        line = next(it)
                    except StopIteration:
                        break
                    except TimeoutError:
                        # Treat a stalled read like a detected stall
                        loop_detected = True
                        break
                    
                    # Track the last event name for adapter parsing
                    stripped = line.strip()
                    if stripped.startswith(b"event:"):
                        last_event = stripped[6:].strip().decode("utf-8", errors="replace")
                        pending_event_line = line
                        continue
                    
                    # If we have a pending event line, emit it now (we have the data line)
                    if pending_event_line is not None:
                        emit(pending_event_line)
                        pending_event_line = None
                    
                    # Emit the current line (data or blank)
                    emit(line)
                    
                    # Mark activity
                    stall.mark()
                    
                    # Parse if it's a data line
                    if stripped.startswith(b"data:"):
                        data_str = stripped[5:].strip().decode("utf-8", errors="replace")
                        
                        try:
                            delta = adapter.parse_data(last_event, data_str)
                        except (json.JSONDecodeError, ValueError):
                            continue
                        
                        if delta is None:
                            continue
                        
                        # Feed detector or disarm based on delta kind
                        if delta.kind == "reasoning" and delta.text:
                            if detector.feed_reasoning(delta.text):
                                loop_detected = True
                                break
                        elif delta.kind in ("content", "tool"):
                            detector.disarm()
                    
                    # Check for stall between lines (but not after content/tool)
                    if not detector.disarmed and stall.stalled():
                        loop_detected = True
                        break
            
            finally:
                # Close the iterator if it's a generator
                getattr(it, "close", lambda: None)()
            
            # If no loop detected, we completed successfully
            if not loop_detected:
                return
            
            # Close any in-flight SSE data line
            emit(b"\n")
            
            # Loop detected - prepare for retry if not at max attempts
            if attempt < config.max_attempts:
                # Close block index 0
                emit(b"event: content_block_stop\n")
                emit(f'data: {json.dumps({"type": "content_block_stop", "index": 0})}\n'.encode("utf-8"))
                emit(b"\n")
                
                # Emit marker text block at index 1
                # Start the block
                emit(b"event: content_block_start\n")
                emit(f'data: {json.dumps({"type": "content_block_start", "index": 1, "content_block": {"type": "text"}})}\n'.encode("utf-8"))
                emit(b"\n")
                
                # Emit the marker text
                emit(b"event: content_block_delta\n")
                emit(f'data: {json.dumps({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "[thinking-guard: reasoning loop — retrying]"}})}\n'.encode("utf-8"))
                emit(b"\n")
                
                # Close the marker block
                emit(b"event: content_block_stop\n")
                emit(f'data: {json.dumps({"type": "content_block_stop", "index": 1})}\n'.encode("utf-8"))
                emit(b"\n")
                
                # Append to payload messages
                messages = payload.get("messages", [])
                
                # Check if last message is assistant
                if messages and messages[-1].get("role") == "assistant":
                    # Append only the user nudge
                    messages.append({
                        "role": "user",
                        "content": "SYSTEM GUARD: your reasoning repeated itself and was stopped to save tokens. Do not repeat yourself; proceed directly to the answer or tool call."
                    })
                else:
                    # Append both assistant marker and user nudge
                    messages.append({
                        "role": "assistant",
                        "content": "[stopped: repeated reasoning]"
                    })
                    messages.append({
                        "role": "user",
                        "content": "SYSTEM GUARD: your reasoning repeated itself and was stopped to save tokens. Do not repeat yourself; proceed directly to the answer or tool call."
                    })
                
                payload["messages"] = messages
                
                # Now relay the retry stream with index rewriting
                it = iter(upstream(payload))
                pending_event_line = None
                last_event = ""
                skip_until_blank = False
                
                try:
                    while True:
                        try:
                            line = next(it)
                        except StopIteration:
                            break
                        except TimeoutError:
                            # Timeout during retry stream - just break, we're already retrying
                            break
                        
                        stripped = line.strip()
                        
                        # Track event names
                        if stripped.startswith(b"event:"):
                            event_name = stripped[6:].strip().decode("utf-8", errors="replace")
                            last_event = event_name
                            
                            # Drop message_start, ping, and message_stop
                            if event_name in ("message_start", "ping", "message_stop"):
                                skip_until_blank = True
                                continue
                            
                            # Buffer the event line
                            pending_event_line = line
                            continue
                        
                        # If we're in skip mode, skip data and wait for blank
                        if skip_until_blank:
                            if not stripped:
                                skip_until_blank = False
                            continue
                        
                        # If we have a pending event line, process the data line
                        if pending_event_line is not None:
                            if stripped.startswith(b"data:"):
                                # Rewrite content_block_* events
                                if last_event in ("content_block_start", "content_block_delta", "content_block_stop"):
                                    data_str = stripped[5:].strip().decode("utf-8", errors="replace")
                                    try:
                                        data_obj = json.loads(data_str)
                                        # Add 2 to index (attempt 1 used 0, marker used 1)
                                        if "index" in data_obj:
                                            data_obj["index"] = data_obj["index"] + 2
                                        
                                        # Emit the buffered event line
                                        emit(pending_event_line)
                                        # Emit rewritten data line
                                        emit(f'data: {json.dumps(data_obj)}\n'.encode("utf-8"))
                                        pending_event_line = None
                                        continue
                                    except (json.JSONDecodeError, ValueError):
                                        pass
                                
                                # For message_delta and other events, emit as-is
                                emit(pending_event_line)
                                emit(line)
                                pending_event_line = None
                                continue
                        
                        # Emit blank lines
                        if not stripped:
                            emit(line)
                
                finally:
                    getattr(it, "close", lambda: None)()
                
                # Retry stream completed successfully
                return
            else:
                # Exhausted all attempts - emit final message
                emit(b"event: content_block_start\n")
                emit(f'data: {json.dumps({"type": "content_block_start", "index": 1, "content_block": {"type": "text"}})}\n'.encode("utf-8"))
                emit(b"\n")
                
                emit(b"event: content_block_delta\n")
                emit(f'data: {json.dumps({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "[thinking-guard: reasoning kept looping after retries]"}})}\n'.encode("utf-8"))
                emit(b"\n")
                
                emit(b"event: content_block_stop\n")
                emit(f'data: {json.dumps({"type": "content_block_stop", "index": 1})}\n'.encode("utf-8"))
                emit(b"\n")
                
                emit(b"event: message_stop\n")
                emit(f'data: {json.dumps({"type": "message_stop"})}\n'.encode("utf-8"))
                emit(b"\n")
                return
        
        return
    
    # OpenAI branch
    if api != "openai":
        raise ValueError(f"Unknown API: {api}")
    
    while attempt < config.max_attempts:
        attempt += 1
        
        # Fresh detector and clock for each attempt
        detector = LoopDetector(config)
        stall = StallClock(config, clock)
        stall.start_attempt()
        
        # Get the upstream iterator
        it = iter(upstream(payload))
        
        loop_detected = False
        last_id = "thinking-guard"
        last_created = int(time.time())
        last_model = payload.get("model", "")
        
        try:
            while True:
                try:
                    line = next(it)
                except StopIteration:
                    break
                except TimeoutError:
                    # Treat a stalled read like a detected stall
                    loop_detected = True
                    break
                
                # Emit the line first (relay everything)
                emit(line)
                
                # Mark activity
                stall.mark()
                
                # Parse if it's a data line
                stripped = line.strip()
                if stripped.startswith(b"data:"):
                    data_str = stripped[5:].strip().decode("utf-8", errors="replace")
                    
                    # Skip [DONE] and unparseable JSON
                    if data_str == "[DONE]":
                        continue
                    
                    try:
                        raw_obj = json.loads(data_str)
                        if isinstance(raw_obj, dict):
                            if "id" in raw_obj: last_id = raw_obj["id"]
                            if "created" in raw_obj: last_created = raw_obj["created"]
                            if "model" in raw_obj: last_model = raw_obj["model"]
                    except Exception:
                        pass

                    try:
                        delta = adapter.parse_data("", data_str)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    
                    if delta is None:
                        continue
                    
                    # Feed detector or disarm based on delta kind
                    if delta.kind == "reasoning" and delta.text:
                        if detector.feed_reasoning(delta.text):
                            loop_detected = True
                            break
                    elif delta.kind in ("content", "tool"):
                        detector.disarm()
                
                # Check for stall between lines (but not after content/tool)
                if not detector.disarmed and stall.stalled():
                    loop_detected = True
                    break
        
        finally:
            # Close the iterator if it's a generator
            getattr(it, "close", lambda: None)()
        
        # If no loop detected, we completed successfully
        if not loop_detected:
            return
        
        # Close in-flight SSE event before sending marker
        emit(b"\n")
        
        # Loop detected - prepare for retry if not at max attempts
        if attempt < config.max_attempts:
            # Emit the guard marker with valid OpenAI chunk schema
            marker_chunk = {
                "id": last_id,
                "object": "chat.completion.chunk",
                "created": last_created,
                "model": last_model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": "\n[thinking-guard: reasoning loop — retrying]\n"
                    },
                    "finish_reason": None
                }]
            }
            emit(f"data: {json.dumps(marker_chunk)}\n\n".encode("utf-8"))
            
            # Append to payload messages
            messages = payload.get("messages", [])
            
            # Check if last message is assistant
            if messages and messages[-1].get("role") == "assistant":
                # Append only the user nudge
                messages.append({
                    "role": "user",
                    "content": "SYSTEM GUARD: your reasoning repeated itself and was stopped to save tokens. Do not repeat yourself; proceed directly to the answer or tool call."
                })
            else:
                # Append both assistant marker and user nudge
                messages.append({
                    "role": "assistant",
                    "content": "[stopped: repeated reasoning]"
                })
                messages.append({
                    "role": "user",
                    "content": "SYSTEM GUARD: your reasoning repeated itself and was stopped to save tokens. Do not repeat yourself; proceed directly to the answer or tool call."
                })
            
            payload["messages"] = messages
        else:
            # Exhausted all attempts - emit final message and done
            final_chunk = {
                "id": last_id,
                "object": "chat.completion.chunk",
                "created": last_created,
                "model": last_model,
                "choices": [{
                    "index": 0,
                    "delta": {
                        "content": "\n[thinking-guard: reasoning kept looping after retries]\n"
                    },
                    "finish_reason": "stop"
                }]
            }
            emit(f"data: {json.dumps(final_chunk)}\n\n".encode("utf-8"))
            emit(b"data: [DONE]\n\n")
            return
