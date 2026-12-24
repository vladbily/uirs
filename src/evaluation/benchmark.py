"""Замеры задержки и пропускной способности на CPU."""

from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil

from src.config.settings import Settings
from src.models.embedding import encode


class PeakRSS:
    """Измеряет пиковый объём резидентной памяти процесса."""
    def __init__(self, interval=Settings.RSS_INTERVAL):
        """Настраивает фоновый опрос памяти с заданным интервалом."""
        self.interval = interval
        self.process = psutil.Process()
        self.peak_bytes = 0
        self.done = Event()
        self.thread = Thread(target=self.sample, daemon=True)

    def sample(self):
        """Обновляет пик резидентной памяти до сигнала остановки."""
        while True:
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            if self.done.wait(self.interval):
                return

    def __enter__(self):
        """Запускает фоновый опрос памяти."""
        self.thread.start()
        return self

    def __exit__(self, *_):
        """Останавливает опрос и учитывает последнее измерение памяти."""
        self.done.set()
        self.thread.join()
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)


def benchmark_latency(model, texts, repeats=Settings.LATENCY_REPEATS, warmup=Settings.LATENCY_WARMUP):
    """Измеряет задержку кодирования отдельных запросов после прогрева."""
    if not texts or repeats < 1 or warmup < 0:
        raise ValueError(
            "Для замера задержки нужны тексты, положительное число повторов и неотрицательное число прогревов."
        )
    for index in range(warmup):
        encode(model, [texts[index % len(texts)]], batch_size=Settings.LATENCY_BATCH_SIZE)
    samples = []
    for _ in range(repeats):
        run = []
        for text in texts:
            start = perf_counter()
            encode(model, [text], batch_size=Settings.LATENCY_BATCH_SIZE)
            run.append((perf_counter() - start) * 1000)
        samples.append(run)
    return {
        "latency_samples_ms": samples,
        "latency_warmup": warmup,
        "latency_batch_size": Settings.LATENCY_BATCH_SIZE,
        "latency_mean_ms": float(np.mean(samples)),
        "latency_p50_ms": float(np.percentile(samples, 50)),
        "latency_p95_ms": float(np.percentile(samples, 95)),
    }


def benchmark_corpus(model, texts, batch_size=Settings.BATCH_SIZE, repeats=Settings.CORPUS_REPEATS):
    """Измеряет скорость кодирования корпуса и возвращает матрицу последнего прогона."""
    if not texts or repeats < 1 or batch_size < 1:
        raise ValueError(
            "Для замера пропускной способности нужны тексты, положительный размер батча и положительное число повторов."
        )
    encode(model, texts[:batch_size], batch_size=batch_size)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        matrix = encode(model, texts, batch_size=batch_size)
        times.append(perf_counter() - start)
    median = float(np.median(times))
    return {
        "corpus_samples_sec": times,
        "corpus_sec": median,
        "corpus_range_sec": [min(times), max(times)],
        "docs_per_sec": len(texts) / median,
    }, matrix
