import threading, time, json, urllib.request, random
URL = "http://semcache-alb-1966643822.eu-north-1.elb.amazonaws.com/query"
PROMPTS = ["How can I learn Python quickly?", "What is the fastest way to learn Python?",
           "How do I lose weight fast?", "What is the best way to reduce weight quickly?",
           "How does photosynthesis work?", "Explain how plants make energy from light"]
DURATION, THREADS = 600, 40
stop = time.time() + DURATION
ok = err = 0
lock = threading.Lock()

def worker():
    global ok, err
    while time.time() < stop:
        body = json.dumps({"prompt": random.choice(PROMPTS)}).encode()
        req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=30).read()
            with lock: ok += 1
        except Exception:
            with lock: err += 1

ts = [threading.Thread(target=worker) for _ in range(THREADS)]
[t.start() for t in ts]
while time.time() < stop:
    time.sleep(30); print(f"ok={ok} err={err}")
[t.join() for t in ts]
print("done", ok, err)
