"""CPU latency and throughput measurements."""

from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil

from src.models.embedding import encode

WARMUP = 30
LATENCY_REPEATS = 3
CORPUS_REPEATS = 3
RSS_INTERVAL = 0.01


class PeakRSS:
    def __init__(self, interval=RSS_INTERVAL):
        self.interval = interval
        self.process = psutil.Process()
        self.peak_bytes = 0
        self.done = Event()
        self.thread = Thread(target=self.sample, daemon=True)

    def sample(self):
        while True:
            self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)
            if self.done.wait(self.interval):
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join()
        self.peak_bytes = max(self.peak_bytes, self.process.memory_info().rss)


def benchmark_latency(model, texts, repeats=LATENCY_REPEATS, warmup=WARMUP):
    if not texts or repeats < 1 or warmup < 0:
        raise ValueError("Latency requires texts, positive repeats and nonnegative warmup")
    for index in range(warmup):
        encode(model, [texts[index % len(texts)]], batch_size=1)
    samples = []
    for _ in range(repeats):
        run = []
        for text in texts:
            start = perf_counter()
            encode(model, [text], batch_size=1)
            run.append((perf_counter() - start) * 1000)
        samples.append(run)
    return {
        "latency_samples_ms": samples,
        "latency_warmup": warmup,
        "latency_batch_size": 1,
        "latency_mean_ms": float(np.mean(samples)),
        "latency_p50_ms": float(np.percentile(samples, 50)),
        "latency_p95_ms": float(np.percentile(samples, 95)),
    }


def benchmark_corpus(model, texts, batch_size=32, repeats=CORPUS_REPEATS):
    if not texts or repeats < 1 or batch_size < 1:
        raise ValueError("Throughput requires texts and positive batch size and repeats")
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
