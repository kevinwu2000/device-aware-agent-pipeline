"""One FIFO per stage. Only the back worker touches generation state."""
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue
from random import Random
from threading import Event
from time import perf_counter as now
import math


def trace(questions, seed, repeats=1, rate=None):
    if not questions or repeats < 1 or (rate is not None and (rate <= 0 or not math.isfinite(rate))):
        raise ValueError("Invalid workload")
    rows = []
    rng, arrivals = Random(seed+291), Random(seed)
    when = 0.
    for _ in range(repeats):
        order = list(questions)
        rng.shuffle(order)
        for q in order:
            if rate:
                when += arrivals.expovariate(rate)
            rows.append((q, when if rate else None))
    return rows


def run(jobs, clients, front, engine, finish, wait_ms=0):
    """One request per closed client. Arrival deadlines use an independent clock."""
    if not jobs or clients < 1 or engine.limit < 1 or not math.isfinite(wait_ms) or wait_ms < 0:
        raise ValueError("Invalid concurrency or batching parameters")
    opened = jobs[0][1] is not None
    if any((t is not None) != opened for _, t in jobs):
        raise ValueError("Mixed arrival modes")
    incoming, ready = Queue(), Queue()
    stop = Event()
    start = now()

    def submit(i, client, arrival):
        incoming.put(dict(i=i, q=jobs[i][0], client=client, arrival=arrival,
                          scheduled_s=jobs[i][1], enqueued=now()))

    def producer():
        for i, (_, offset) in enumerate(jobs):
            if stop.wait(max(0., start+offset-now())):
                return
            submit(i, None, start+offset)

    def prepare():
        try:
            while not stop.is_set():
                row = incoming.get()
                if row is None:
                    return
                row['front_start'] = now()
                row.update(front(row['q']))
                row['ready'] = now()
                ready.put(row)
        except BaseException as exc:
            ready.put(exc)

    def take(timeout=None):
        row = ready.get(timeout=timeout)
        if isinstance(row, BaseException):
            raise row
        return row

    count = 0
    active = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        pool.submit(prepare)
        try:
            if opened:
                source = pool.submit(producer)
            else:
                count = min(clients, len(jobs))
                for i in range(count):
                    submit(i, i, now())
            completed = 0
            while completed < len(jobs):
                new = []
                if not active:
                    new.append(take())
                deadline = new[0]['ready'] + wait_ms/1000 if new else 0.
                while len(active)+len(new) < engine.limit:
                    try:
                        new.append(take(max(0., deadline-now())))
                    except Empty:
                        break
                for row in new:
                    row['admit'] = now()
                    active[row['i']] = row
                    engine.add(row['i'], row['prompt'])
                for row in active.values():
                    row['max_active'] = max(row.get('max_active', 0), len(active))
                finished = engine.step()
                for i, result in finished:
                    row = active.pop(i)
                    end = result.pop('end')
                    row.update(result)
                    completed += 1
                    if not opened and count < len(jobs):
                        submit(count, row['client'], end)
                        count += 1
                    q = row.pop('q')
                    row.pop('prompt')
                    times = [row.pop(key) for key in ('arrival','enqueued','front_start','ready','admit')]
                    arrival, enqueued, fs, fe, admit = times
                    row.update(arrival_s=arrival-start, end_s=end-start, enqueue_ms=(enqueued-arrival)*1000,
                               front_start_s=fs-start, ready_s=fe-start, admit_s=admit-start,
                               wait_front_ms=(fs-arrival)*1000, wait_back_ms=(admit-fe)*1000,
                               front_ms=(fe-fs)*1000, gen_ms=(end-admit)*1000, latency_ms=(end-arrival)*1000)
                    finish(q, row)
            if opened:
                source.result()
        finally:
            stop.set()
            incoming.put(None)
    return end-start
