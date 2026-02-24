# task_queue.py
import queue
import threading
from utils.logger import get_logger

logger = get_logger('TaskQueue')


class TaskQueue:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.initialized = False
        return cls._instance

    def __init__(self):
        if self.initialized:
            return
        self.q = queue.Queue(maxsize=200)
        self.workers = []
        self._active_tasks = 0
        self._lock = threading.Lock()

        for i in range(4):
            t = threading.Thread(target=self._worker, daemon=True, name=f"AI-Worker-{i}")
            t.start()
            self.workers.append(t)
        logger.info(f"已启动 {len(self.workers)} 个工作线程")
        self.initialized = True

    def _worker(self):
        while True:
            try:
                func, args, kwargs = self.q.get()

                with self._lock:
                    self._active_tasks += 1

                func(*args, **kwargs)
            except Exception as e:
                logger.error(f"工作线程异常: {e}", exc_info=True)
            finally:
                with self._lock:
                    self._active_tasks -= 1
                self.q.task_done()

    def put(self, func, *args, **kwargs):
        self.q.put((func, args, kwargs))

    def qsize(self):
        return self.q.qsize()

    def active_tasks(self):
        with self._lock:
            return self._active_tasks

    def total_pending(self):
        return self.qsize() + self.active_tasks()


def get_task_queue():
    return TaskQueue()
