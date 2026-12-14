"""Decision service: the Workflow's Webhook Sink posts every frame here, and this decides the tray.

  POST /frame   {"detections": [{x, y, width, height, class, confidence, tracker_id}],
                 "count_in", "count_out"}
  GET  /status  {"pos", "totals", "line": {...}, "frames"}        GET /  live status page
usage: python edge/decision_service.py --arm <cardputer-ip> [--port 8099]
This is the "custom code" end of the webhook. Swap go() for a PLC/OPC UA write on a real line;
the Cardputer never needs reflashing: it only receives "go to position 1 / 2".
"""

import argparse
import csv
import json
import sys
import threading
import time
import urllib.request
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# calibrated on the rig: Position 2 (95 deg) drops into the pink bin, Position 1 (170 deg) into the teal bin
CLASS_POS = {"pistachio": "fire", "chickpea": "rest"}


class Sorter:
    """dets: [(x, y, cls, track_id, conf)] in pixels, already limited to the belt zone by the Workflow.
    Commits the tray to the item nearest the drop-off end and serves it until it leaves the belt, then holds
    hold_s while it drops; side-by-side items can't make it flip-flop. Counts a item once, with its locked
    class, when its track crosses the exit line (same rule as the Workflow's line counter), so fragments
    that start past the line, or die before it, aren't counted."""

    def __init__(self, exit_x=215, zone_px=260, hold_s=0.8, min_conf=0.4):
        self.exit_x, self.zone_px, self.hold_s, self.min_conf = exit_x, zone_px, hold_s, min_conf
        self.prev = {}  # track id -> x in the previous frame
        self.line_x = exit_x + 45  # the Workflow's exit line (x=260)
        self.votes = defaultdict(Counter)  # track_id -> class votes (class lock)
        self.pos = None
        self.busy_until = 0.0  # the last item is still dropping
        self.tid = None  # track id of the item the tray is set for
        self.totals = Counter()  # running total of items that reached the drop-off, per class
        self.counted = set()

    def cls(self, tid, c):
        if tid is None:
            return c
        self.votes[tid][c] += 1
        return self.votes[tid].most_common(1)[0][0]

    def update(self, dets, t):
        on_belt = [(x, self.cls(tid, c), tid) for x, y, c, tid, conf in dets if conf >= self.min_conf]
        seen = {tid: c for _, c, tid in on_belt if tid is not None}
        for x, c, tid in on_belt:  # count a item once, as its track crosses the exit line
            px = self.prev.get(tid)
            if tid is not None and tid not in self.counted and px is not None and px > self.line_x >= x:
                self.counted.add(tid)
                self.totals[c] += 1
        self.prev = {tid: x for x, _, tid in on_belt if tid is not None}
        if self.tid is not None:  # committed to one item: serve it until it leaves the belt
            if self.tid in seen:
                self.pos = CLASS_POS.get(seen[self.tid], self.pos)  # its class lock may still settle
                return self.pos
            self.tid = None
            self.busy_until = t + self.hold_s  # gone over the edge: hold while it drops
        if not on_belt or t < self.busy_until:
            return self.pos
        x, c, tid = min(on_belt, key=lambda o: o[0])  # nearest the drop-off end (belt runs right -> left)
        if x <= self.exit_x + self.zone_px and c in CLASS_POS:
            self.pos, self.tid = CLASS_POS[c], tid
        return self.pos


def parse(body):
    """webhook JSON -> Sorter tuples; tolerant of 'class'/'class_name' and string numbers."""
    out = []
    for d in body.get("detections") or []:
        tid = d.get("tracker_id")
        out.append(
            (
                float(d["x"]),
                float(d["y"]),
                str(d.get("class") or d.get("class_name")),
                None if tid in (None, "") else int(tid),
                float(d.get("confidence") if d.get("confidence") is not None else 1.0),
            )
        )
    return out


_latest = {"pos": None}


def go(arm, pos, tries=3):
    """Send the tray command; retry on a Wi-Fi hiccup unless a newer command has replaced it."""
    _latest["pos"] = pos

    def _go():
        for i in range(tries):
            if _latest["pos"] != pos:
                return
            try:
                urllib.request.urlopen(
                    urllib.request.Request(f"http://{arm}/api/go?pos={pos}", method="POST"), timeout=1
                ).read()
                return
            except Exception as e:
                print(f"arm {arm} try {i + 1}/{tries} failed: {e}", file=sys.stderr)

    threading.Thread(target=_go, daemon=True).start()


PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Sorting line</title><body style="font:20px system-ui;background:#111;color:#eee;padding:20px">
<h2>Sorting line · operator view</h2>
<img id=v src=/view.jpg style="max-width:100%;border:1px solid #444"><div id=s>...</div><script>
setInterval(()=>{document.getElementById('v').src='/view.jpg?'+Date.now()},250);
setInterval(async()=>{const s=await (await fetch('/status')).json();document.getElementById('s').innerHTML=
`<p>Tray: <b>${s.pos==='fire'?'PISTACHIO → pink':s.pos==='rest'?'CHICKPEA → teal':'-'}</b></p>
<p>On-belt totals: pistachio <b>${s.totals.pistachio||0}</b> · chickpea <b>${s.totals.chickpea||0}</b></p>
<p>Exit line (Workflow line counter): in ${s.line.count_in} · out ${s.line.count_out}</p>
<p>Frames received: ${s.frames} · last ${s.age_s}s ago · tray moves: ${s.moves}</p>`},500)</script>"""


def serve(arm, port, exit_x, log_path, hold_s=0.8):
    s, lock = Sorter(exit_x=exit_x, hold_s=hold_s), threading.Lock()
    st = {"frames": 0, "line": {"count_in": 0, "count_out": 0}, "last": 0.0, "moves": 0}
    logf = open(log_path, "w", newline="")
    log = csv.writer(logf)
    log.writerow(["t", "frame", "pos", "pistachio", "chickpea", "count_out"])
    logf.flush()
    print(f"decision service on :{port} -> arm {arm}; log {log_path}")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            if self.path != "/frame":
                return self._send(404, "{}")
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                dets = parse(body)
            except Exception as e:
                return self._send(400, json.dumps({"error": str(e)}))
            with lock:
                before = s.pos
                pos = s.update(dets, time.time())
                st["frames"] += 1
                st["last"] = time.time()
                st["line"] = {k: body.get(k, st["line"][k]) for k in ("count_in", "count_out")}
                if pos != before and pos is not None:
                    st["moves"] += 1
                    go(arm, pos)
                    print(f"frame {st['frames']}: tray -> {pos} | totals {dict(s.totals)}")
                    log.writerow(
                        [
                            round(time.time(), 2),
                            st["frames"],
                            pos,
                            s.totals["pistachio"],
                            s.totals["chickpea"],
                            st["line"]["count_out"],
                        ]
                    )
                    logf.flush()
            self._send(200, json.dumps({"pos": pos}))

        def do_GET(self):
            if self.path.startswith("/view.jpg"):  # latest annotated frame written by run_workflow.py
                try:
                    b = (Path(__file__).resolve().parent.parent / "out/latest.jpg").read_bytes()
                except OSError:
                    return self._send(404, "{}")
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return self.wfile.write(b)
            if self.path == "/status":
                with lock:
                    return self._send(
                        200,
                        json.dumps(
                            {
                                "pos": s.pos,
                                "totals": dict(s.totals),
                                "line": st["line"],
                                "frames": st["frames"],
                                "moves": st["moves"],
                                "age_s": round(time.time() - st["last"], 1) if st["last"] else None,
                            }
                        ),
                    )
            self._send(200, PAGE, "text/html; charset=utf-8")

    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()


def demo():
    s = Sorter(exit_x=215, hold_s=0.8)
    assert s.update([(900, 360, "pistachio", 1, 0.9)], 0.0) is None  # far away: no decision yet
    assert s.update([(400, 360, "pistachio", 1, 0.9)], 0.1) == "fire"  # in the zone: tray to pink
    assert s.update([(240, 360, "pistachio", 1, 0.9), (420, 360, "chickpea", 2, 0.9)], 0.2) == "fire"
    assert s.update([(420, 360, "chickpea", 2, 0.9)], 0.5) == "fire"  # pistachio still dropping: hold
    assert s.update([(380, 360, "chickpea", 2, 0.9)], 1.2) == "fire"  # still within the 0.8 s hold
    assert s.update([(360, 360, "chickpea", 2, 0.9)], 1.4) == "rest"  # hold over: tray to teal
    assert dict(s.totals) == {"pistachio": 1}  # counted once, when its track ended
    s2 = Sorter(215)  # class lock: one bad frame can't flip it
    for i, c in enumerate(["chickpea", "chickpea", "pistachio"]):
        p = s2.update([(400, 360, c, 7, 0.9)], i * 0.1)
    assert p == "rest"
    s4 = Sorter(215)  # a fragment starting past the line: not counted
    for i in range(25):
        s4.update(
            [(600 - 15 * i, 360, "chickpea", 5, 0.9)]
            + ([(250 - 5 * i, 360, "chickpea", 6, 0.9)] if i < 3 else []),
            i * 0.1,
        )
    assert dict(s4.totals) == {"chickpea": 1}
    s3 = Sorter(215)  # side by side at the exit: no flip-flop
    seq = [
        s3.update([(300 + (i % 2) * 8, 360, "pistachio", 1, 0.9), (304, 360, "chickpea", 2, 0.9)], i * 0.07)
        for i in range(10)
    ]
    assert seq == ["fire"] * 10
    assert parse(
        {"detections": [{"x": "10", "y": 20, "class_name": "chickpea", "tracker_id": 3, "confidence": 0.8}]}
    ) == [(10.0, 20.0, "chickpea", 3, 0.8)]


if __name__ == "__main__":
    demo()
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, help="Cardputer IP on the line network")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--exit-x", type=int, default=215)
    ap.add_argument(
        "--hold", type=float, default=0.8, help="seconds to keep the tray after an item leaves view"
    )
    a = ap.parse_args()
    out = Path(__file__).resolve().parent.parent / "out"
    out.mkdir(exist_ok=True)
    serve(a.arm, a.port, a.exit_x, out / f"decisions_{time.strftime('%Y%m%d_%H%M%S')}.csv", a.hold)
