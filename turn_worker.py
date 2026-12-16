"""Keep ATD's CUDA device synchronizations out of llama.cpp's graph capture context."""

import multiprocessing
import traceback


def _run(conn, directory):
    try:
        from turns import TurnDetector

        atd = TurnDetector(directory)
        conn.send(("ok", None))
        while True:
            packet = conn.recv()
            if packet is None:
                break
            pcm, playing = packet
            try:
                if pcm is None:
                    atd.reset()
                    result = []
                else:
                    result = atd.feed(pcm, playing)
                conn.send(("ok", result))
            except Exception:
                conn.send(("error", traceback.format_exc()))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()


class TurnWorker:
    """Private IPC. Callers serialize methods using Runtime.turn_lock."""

    def __init__(self, directory):
        context = multiprocessing.get_context("spawn")
        self.conn, child = context.Pipe()
        self.proc = context.Process(
            target=_run, args=(child, str(directory)), daemon=True
        )
        self.proc.start()
        child.close()
        try:
            self._result(240)
        except Exception:
            self.close()
            raise

    def _result(self, timeout=10):
        if not self.conn.poll(timeout):
            self.close()
            raise TimeoutError("Turn detection timed out")
        kind, value = self.conn.recv()
        if kind != "ok":
            raise RuntimeError(value)
        return value

    def feed(self, pcm, playing=False):
        self.conn.send((pcm, playing))
        return self._result()

    def reset(self):
        self.conn.send((None, False))
        self._result()

    def close(self):
        if not self.conn.closed:
            try:
                self.conn.send(None)
            except (EOFError, OSError):
                pass
            self.conn.close()
        self.proc.join(timeout=1)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=3)
