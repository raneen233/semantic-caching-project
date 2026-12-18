import threading, time, json, urllib.request, random
URL = "http://semcache-alb-1966643822.eu-north-1.elb.amazonaws.com/query"
random.seed(1)
WORDS = "cloud server cache vector query latency cost model database network storage compute scale cluster index memory thread request response embedding similarity threshold dataset python deploy monitor balance subnet gateway".split()
PROMPTS = [" ".join(random.choice(WORDS) for _ in range(180)) + "?" for _ in range(40)]
DURATION, THREADS = 1200, 150
stop = time.time() + DURATION
ok = err = 0
lock = threading.Lock()

def worker():
    global ok, err
    while time.time() < stop:
        body = json.dumps({"prompt": random.choice(PROMPTS)}).encode()
        req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=60).read()
            with lock: ok += 1
        except Exception:
            with lock: err += 1

ts = [threading.Thread(target=worker) for _ in range(THREADS)]
[t.start() for t in ts]
while time.time() < stop:
    time.sleep(30); print(f"ok={ok} err={err}")
[t.join() for t in ts]
print("done", ok, err)
