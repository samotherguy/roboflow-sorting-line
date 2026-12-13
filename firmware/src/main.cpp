// Tray actuator for the sorting line, on an M5Stack Cardputer ADV (ESP32-S3) driving an MG90S servo on G13.
//
// The edge box moves the tray over HTTP; the Cardputer holds no model and no sorting logic.
//   POST /api/go?pos=rest|fire   move to Position 1 (rest, teal bin) or Position 2 (fire, pink bin) and stay
//   GET  /                       calibration page: angle slider, save both positions and the pulse length
//   GET  /api/cfg                saved positions as JSON
// Calibration is kept in NVS namespace "arm".
// A UDP listener on port 5005 (REJECT / GOOD / PING / RESET) is kept for latency checks.
// Keys: t = test fire, r = reset counters, p = pin check.
// Wi-Fi networks are read from NVS namespace "wifi" (n, s0/p0, s1/p1, ...), so no credentials live in this
// code. Write them once with Preferences from a small sketch, or add multi.addAP() calls for a local build.
#include <M5Cardputer.h>
#include <WiFi.h>
#include <WiFiMulti.h>
#include <WiFiUdp.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include <WebServer.h>

namespace {
constexpr int SERVO_PIN = 13;            // side socket G13
constexpr int SERVO_CH = 0;
int REST_DEG = 0, FIRE_DEG = 70, FIRE_MS = 220;   // calibration, set from the web page and kept in NVS "arm"
constexpr uint16_t PORT = 5005;
constexpr const char* HOST = "reject-arm";
constexpr int QMAX = 16;

WiFiMulti multi;
WiFiUDP udp;
WebServer web(80);
int manualDeg = -1;                       // last angle set from the slider, -1 = none
uint32_t good = 0, rejected = 0, lastLatency = 0;
uint32_t fireAt[QMAX];                   // pending fire times (millis), 0 = free
uint32_t releaseAt = 0;
bool netUp = false, dirty = true, probe = false;
uint32_t lastTry = 0;

void servoDeg(int deg) {                 // 50 Hz, 14-bit (the ESP32-S3 LEDC maximum): 0.5 ms .. 2.5 ms pulse
  uint32_t us = 500 + (uint32_t)deg * 2000 / 180;
  ledcWrite(SERVO_CH, us * 16383UL / 20000UL);
}

void schedule(uint32_t delayMs) {
  for (auto& t : fireAt) if (!t) { t = millis() + delayMs + 1; return; }   // +1 keeps 0 meaning "free"
}

void drawProbe() {                      // G4 driven LOW; G13 and G40 read with pull-ups
  auto& d = M5Cardputer.Display;
  bool g13 = digitalRead(13) == LOW, g40 = digitalRead(40) == LOW;
  d.fillScreen(BLACK);
  d.setTextSize(2); d.setTextColor(WHITE); d.setCursor(6, 6); d.printf("PIN CHECK");
  d.setTextColor(g13 ? GREEN : DARKGREY); d.setCursor(6, 34); d.printf("G13 %s", g13 ? "LINKED" : "open");
  d.setTextColor(g40 ? GREEN : DARKGREY); d.setCursor(6, 60); d.printf("G40 %s", g40 ? "LINKED" : "open");
  d.setTextSize(1); d.setTextColor(LIGHTGREY);
  d.setCursor(6, 92);  d.printf("A: holes 2+6 -> G13 = power row");
  d.setCursor(6, 106); d.printf("B: holes 2+4 -> G40 = right end");
  d.setCursor(6, 122); d.printf("p = back to normal");
}

void draw() {
  if (probe) { drawProbe(); return; }
  auto& d = M5Cardputer.Display;
  d.fillScreen(BLACK);
  d.setTextSize(2);
  d.setTextColor(GREEN, BLACK);  d.setCursor(6, 8);  d.printf("GOOD   %lu", (unsigned long)good);
  d.setTextColor(RED, BLACK);    d.setCursor(6, 36); d.printf("REJECT %lu", (unsigned long)rejected);
  uint32_t tot = good + rejected;
  d.setTextSize(1);
  d.setTextColor(LIGHTGREY, BLACK);
  d.setCursor(6, 68);  d.printf("reject rate %.1f%%", tot ? 100.0 * rejected / tot : 0.0);
  d.setCursor(6, 84);  d.printf("%s", netUp ? ("http://" + WiFi.localIP().toString()).c_str() : "wifi: connecting...");
  d.setCursor(6, 100); d.printf("last cmd latency %lu ms", (unsigned long)lastLatency);
  d.setCursor(6, 118); d.printf("rest %d fire %d %dms  t r p", REST_DEG, FIRE_DEG, FIRE_MS);
  dirty = false;
}


const char PAGE[] PROGMEM = R"HTML(<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1">
<title>Reject arm</title><style>
body{font-family:system-ui,sans-serif;margin:16px;max-width:520px;background:#111;color:#eee}
input[type=range]{width:100%;height:42px}button{font-size:17px;padding:12px 14px;margin:6px 6px 0 0;border:0;border-radius:10px;background:#2d6cdf;color:#fff}
.go{font-size:22px;padding:22px 10px;width:48%;margin:0 1% 0 0}.g{background:#2a9d5c}.r{background:#c93a3a}
.big{font-size:52px;font-weight:700;text-align:center}.row{margin:16px 0}small{color:#999}.set{background:#444;font-size:15px;width:48%;margin:6px 1% 0 0}
</style></head><body>
<h2>Reject arm</h2>
<div class=row><button class="go g" onclick="go('rest')">&#8592; Position 1<br><small style="color:#dfd">GOOD</small><br><span id=p1></span>&deg;</button><button class="go r" onclick="go('fire')">Position 2 &#8594;<br><small style="color:#fdd">REJECT</small><br><span id=p2></span>&deg;</button></div>
<div class=big><span id=deg>0</span>&deg;</div>
<input id=s type=range min=0 max=180 value=0>
<div class=row><button onclick="nudge(-5)">-5</button><button onclick="nudge(-1)">-1</button><button onclick="nudge(1)">+1</button><button onclick="nudge(5)">+5</button></div>
<div class=row><button class=set onclick="save('rest')">Save slider as Position 1</button><button class=set onclick="save('fire')">Save slider as Position 2</button></div>
<div class=row>Pulse (auto reject hold): <b id=msv></b> ms<input id=ms type=range min=60 max=800 step=10></div>
<div class=row><button onclick="save('ms')">Save pulse</button><button class=r onclick="fetch('/api/fire',{method:'POST'})">Test reject pulse</button></div>
<p><small id=cfg></small></p>
<script>
const s=document.getElementById('s'),deg=document.getElementById('deg'),ms=document.getElementById('ms'),msv=document.getElementById('msv');
let t=0,C={};function send(){deg.textContent=s.value;clearTimeout(t);t=setTimeout(()=>fetch('/api/angle?d='+s.value),40)}
function nudge(n){s.value=Math.max(0,Math.min(180,+s.value+n));send()}
s.oninput=send;ms.oninput=()=>msv.textContent=ms.value;
function show(c){C=c;p1.textContent=c.rest;p2.textContent=c.fire;document.getElementById('cfg').textContent='saved: position 1 = '+c.rest+'°, position 2 = '+c.fire+'°, pulse '+c.ms+' ms'}
async function save(k){const v=k=='ms'?ms.value:s.value;show(await (await fetch('/api/save?'+k+'='+v,{method:'POST'})).json())}
async function go(k){const r=await (await fetch('/api/go?pos='+k,{method:'POST'})).json();s.value=r.deg;deg.textContent=r.deg}
fetch('/api/cfg').then(r=>r.json()).then(c=>{s.value=c.rest;deg.textContent=c.rest;ms.value=c.ms;msv.textContent=c.ms;show(c)});
</script></body></html>)HTML";

String cfgJson() { return "{\"rest\":" + String(REST_DEG) + ",\"fire\":" + String(FIRE_DEG) + ",\"ms\":" + String(FIRE_MS) + "}"; }

void webRoutes() {
  web.on("/", HTTP_GET, [] { web.send_P(200, "text/html", PAGE); });
  web.on("/api/cfg", HTTP_GET, [] { web.send(200, "application/json", cfgJson()); });
  web.on("/api/angle", HTTP_GET, [] {
    int d = constrain(web.arg("d").toInt(), 0, 180);
    manualDeg = d; if (!probe) servoDeg(d);
    web.send(200, "application/json", "{\"deg\":" + String(d) + "}");
  });
  web.on("/api/go", HTTP_POST, [] {        // move to a saved position and stay there
    int d = web.arg("pos") == "fire" ? FIRE_DEG : REST_DEG;
    manualDeg = d; if (!probe) servoDeg(d);
    web.send(200, "application/json", "{\"deg\":" + String(d) + "}");
  });
  web.on("/api/fire", HTTP_POST, [] { manualDeg = -1; schedule(0); rejected++; dirty = true; web.send(200, "application/json", cfgJson()); });
  web.on("/api/save", HTTP_POST, [] {
    Preferences p; p.begin("arm", false);
    if (web.hasArg("rest")) { REST_DEG = constrain(web.arg("rest").toInt(), 0, 180); p.putInt("rest", REST_DEG); }
    if (web.hasArg("fire")) { FIRE_DEG = constrain(web.arg("fire").toInt(), 0, 180); p.putInt("fire", FIRE_DEG); }
    if (web.hasArg("ms"))   { FIRE_MS = constrain(web.arg("ms").toInt(), 60, 800);   p.putInt("ms", FIRE_MS); }
    p.end(); dirty = true;
    web.send(200, "application/json", cfgJson());
  });
}

void handle(char* msg, IPAddress from, uint16_t port) {
  char cmd[8] = {0}; long a = 0, b = 0;
  int n = sscanf(msg, "%7s %ld %ld", cmd, &a, &b);
  if (n < 1) return;
  Serial.printf("[udp] %s\n", msg);
  if (!strcmp(cmd, "REJECT")) { schedule(n >= 3 && b > 0 ? b : 0); rejected++; dirty = true; }
  else if (!strcmp(cmd, "GOOD")) { good++; dirty = true; }
  else if (!strcmp(cmd, "RESET")) { good = rejected = 0; dirty = true; }
  else if (!strcmp(cmd, "PING")) {
    char out[48]; snprintf(out, sizeof out, "PONG %ld %lu", a, (unsigned long)millis());
    udp.beginPacket(from, port); udp.print(out); udp.endPacket();
  }
}
}  // namespace

void setup() {
  auto cfg = M5.config();
  M5Cardputer.begin(cfg, true);
  M5Cardputer.Display.setRotation(1);
  Serial.printf("[servo] ledc %u Hz\n", (unsigned)ledcSetup(SERVO_CH, 50, 14));
  ledcAttachPin(SERVO_PIN, SERVO_CH);
  { Preferences a; a.begin("arm", true);
    REST_DEG = a.getInt("rest", REST_DEG); FIRE_DEG = a.getInt("fire", FIRE_DEG); FIRE_MS = a.getInt("ms", FIRE_MS); a.end(); }
  servoDeg(REST_DEG);

  Preferences p; p.begin("wifi", true);
  int nets = p.getInt("n", 0);
  for (int i = 0; i < nets; i++)
    multi.addAP(p.getString(("s" + String(i)).c_str()).c_str(), p.getString(("p" + String(i)).c_str()).c_str());
  p.end();
  Serial.printf("[net] %d saved network(s)\n", nets);
  WiFi.setHostname(HOST);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                  // modem sleep adds 100+ ms to UDP latency
  draw();
}

void loop() {
  M5Cardputer.update();
  uint32_t now = millis();

  // WiFiMulti::run() rescans and restarts the join on every call, so give each attempt time to finish.
  if (!netUp && (lastTry == 0 || now - lastTry > 10000)) {
    lastTry = now;
    if (multi.run(8000) == WL_CONNECTED) {
      netUp = true; udp.begin(PORT); MDNS.begin(HOST); MDNS.addService("reject", "udp", PORT); dirty = true;
      static bool routed = false; if (!routed) { webRoutes(); routed = true; } web.begin();
      Serial.printf("[net] up %s:%u\n", WiFi.localIP().toString().c_str(), PORT);
    } else Serial.println("[net] join failed, retrying in 10 s");
  } else if (netUp && WiFi.status() != WL_CONNECTED) { netUp = false; dirty = true; Serial.println("[net] lost"); }

  if (netUp) {
    web.handleClient();
    int len = udp.parsePacket();
    if (len > 0) {
      uint32_t t0 = millis();
      char buf[64]; len = udp.read(buf, sizeof buf - 1); buf[len > 0 ? len : 0] = 0;
      handle(buf, udp.remoteIP(), udp.remotePort());
      lastLatency = millis() - t0;
    }
  }

  if (M5Cardputer.Keyboard.isChange() && M5Cardputer.Keyboard.isPressed()) {
    auto ks = M5Cardputer.Keyboard.keysState();
    for (char c : ks.word) {
      if (c == 't') { manualDeg = -1; schedule(0); rejected++; dirty = true; }
      if (c == 'r') { good = rejected = 0; dirty = true; }
      if (c == 'p') {                    // pin check: G13 as input with pull-up, no servo signal
        probe = !probe; dirty = true;
        if (probe) {                     // only GPIO-to-GPIO or GPIO-to-GND links are possible in this test
          ledcDetachPin(SERVO_PIN); pinMode(13, INPUT_PULLUP); pinMode(40, INPUT_PULLUP);
          pinMode(4, OUTPUT); digitalWrite(4, LOW);
        } else {
          pinMode(4, INPUT); pinMode(40, INPUT);
          ledcAttachPin(SERVO_PIN, SERVO_CH); servoDeg(REST_DEG);
        }
      }
    }
  }

  for (auto& t : fireAt) {                // fire anything due; one pulse covers overlapping requests
    if (t && (int32_t)(now - t) >= 0) { t = 0; if (!probe) { manualDeg = -1; servoDeg(FIRE_DEG); releaseAt = now + FIRE_MS; } }
  }
  if (releaseAt && (int32_t)(now - releaseAt) >= 0) { servoDeg(REST_DEG); releaseAt = 0; }

  static uint32_t lastProbe = 0;
  if (probe && now - lastProbe > 150) { lastProbe = now; dirty = true; }
  if (dirty) draw();
  delay(1);
}
