"""
dashboard_server.py
낙상 감지 결과를 간호사 화면 / 보호자 화면(웹페이지)으로 실시간 보여 주는 작은 웹 서버

- realtime_fall_detection.py 가 --serve 옵션과 함께 실행되면 이 파일을 불러와서 같은 PC에서 서버를 엽니다.
- 화면으로 보내는 것은 '관절 좌표(점 33개)와 단계, 낙상 확률'뿐입니다. 웹캠 영상은 서버로도, 화면으로도 보내지 않습니다.
- 파이썬 기본 라이브러리만 사용합니다 (추가 설치 없음).

주소 (실행하면 터미널에 같은 내용이 출력됩니다)
  간호사 화면  http://localhost:8000/nurse
  보호자 화면  http://<이 PC의 IP>:8000/guardian   (같은 와이파이의 휴대폰에서 열기)

주의: 로그인 같은 접근 제한은 아직 없습니다. 같은 와이파이 안에서 주소를 아는 사람은 누구나 열 수 있으므로
      시험용으로만 쓰고, 실제 병원 적용 전에는 접근 제한(로그인)을 추가해야 합니다.
"""

import csv
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RANK = {"정상": 0, "위험행동": 1, "낙상위험": 2, "낙상": 3}
REARM_PROB = 0.50      # 조치 후에도 '낙상' 단계가 이어질 때, 확률이 이 값 아래로 내려갔다가
REFALL_PROB = 0.90     # 이 값 이상으로 다시 오르면 재낙상으로 보고 새 알림을 띄움 (초기값)
RENOTIFY_SEC = 60          # 낙상 후 이 시간 동안 확인이 없으면 재알림 (초기값, 조정 예정)
FALSE_ALARM_CSV = "false_alarms.csv"
BIAS_MAX = 0.15            # 고위험군일 때 '낙상위험' 문턱값(0.85)을 최대 이만큼 낮춤 -> 0.70 (= 위험행동 문턱값). 초기값, 조정 예정
RISK_BASE_THR = 0.85       # 낙상위험 기본 문턱값 (realtime_fall_detection.py 의 STAGES 와 같게)
BIAS_HOLD_SEC = 0.33       # 보정 문턱값 이상이 이 시간 이어져야 낙상위험으로 올림 (기본 규칙의 연속 4회 ≈ 0.33초)


def risk_ratio(test, score):
    """낙상위험도 검사 점수를 0~1로 정규화 (0 = 보정 없음, 1 = 최대 보정)
    MFS   : 0~24점(저위험)=0, 45점 이상(고위험)=1, 그 사이는 직선
    BMFRAS: 0점=0, 15점 이상(고위험)=1, 그 사이는 직선
    """
    if test == "MFS":
        r = (score - 24) / (45 - 24)
    elif test == "BMFRAS":
        r = score / 15
    else:
        return 0.0
    return max(0.0, min(1.0, r))


def clock():
    return time.strftime("%H:%M:%S")


class Shared:
    """감지 프로그램(쓰는 쪽)과 웹 화면(읽는 쪽)이 같이 쓰는 현재 상태"""

    def __init__(self, camera="카메라 1", place="[설치 장소 입력]", mirror=False, bias_max=BIAS_MAX):
        self.lock = threading.Lock()
        self.bias_max, self.risk = bias_max, None      # risk: {"test","score","r"}  간호사가 입력한 낙상위험도 검사 결과
        self.bias_since, self.biased = None, False
        self.camera, self.place, self.mirror = camera, place, mirror
        self.pose, self.aspect = None, 4 / 3
        self.stage, self.prob = "정상", 0.0
        self.alert, self.status = False, "idle"      # status: idle / waiting / confirmed / dispatched / done / false
        self.alert_clock, self.alert_wall, self.alert_prob = "", 0.0, 0.0
        self.renotified, self.rearm = False, False
        self.log = [{"t": clock(), "msg": f"{camera} 연결됨"}]
        self.updated = time.time()

    # ---- 감지 프로그램이 매 프레임 호출 ----
    def update(self, coords, aspect, shown, prob):
        with self.lock:
            if coords is None:
                self.pose = None
            else:
                pts = [[coords[2 * i], coords[2 * i + 1]] for i in range(33)]
                if self.mirror:
                    pts = [[1.0 - x, y] for x, y in pts]
                self.pose = [[round(x, 4), round(y, 4)] for x, y in pts]
            self.aspect, self.prob, self.updated = round(aspect, 4), float(prob), time.time()
            shown = self._apply_bias(shown, self.prob)
            prev, self.stage = self.stage, shown
            if not self.alert and shown == "낙상" and shown == prev:
                # 조치가 끝났는데 '낙상' 단계가 이어지는 중: 확률이 한 번 내려갔다가 다시 오르면 재낙상
                if self.prob < REARM_PROB:
                    self.rearm = True
                elif self.rearm and self.prob >= REFALL_PROB:
                    self._open_alert("재낙상 감지")
                    return
            if shown == prev:
                if self.alert:
                    self.alert_prob = max(self.alert_prob, self.prob)
                return
            if RANK[shown] >= 1:
                note = {"위험행동": "색 표시만, 알림 없음", "낙상위험": "간호사 화면 주의 표시",
                        "낙상": "간호사·보호자에게 즉시 알림"}[shown]
                if shown == "낙상위험" and self.biased:
                    note = f"고위험군 보정({self.risk['test']} {self.risk['score']}점) · 간호사 화면 주의 표시"
                self._log(f"{shown} 감지 · {self.camera} · 확률 {self.prob:.0%} · {note}")
            elif RANK[prev] >= 2:
                self._log("정상으로 돌아옴")
            if shown == "낙상" and not self.alert:
                self._open_alert()

    def _open_alert(self, why=None):
        self.alert, self.status = True, "waiting"
        self.alert_clock, self.alert_wall, self.alert_prob = clock(), time.time(), self.prob
        self.renotified, self.rearm = False, False
        if why:
            self._log(f"{why} · {self.camera} · 확률 {self.prob:.0%} · 간호사·보호자에게 즉시 알림")

    def _apply_bias(self, shown, prob):
        """고위험군 보정: 기본 판정이 '위험행동'일 때만 '낙상위험' 문턱값을 낮춰서 낙상위험으로 올림.
        정상은 그대로, 낙상은 그대로 (그 사이 구간만 보정)."""
        self.biased = False
        r = self.risk["r"] if self.risk else 0.0
        if r > 0 and shown == "위험행동":
            thr = RISK_BASE_THR - self.bias_max * r
            if prob >= thr:
                if self.bias_since is None:
                    self.bias_since = time.time()
                if time.time() - self.bias_since >= BIAS_HOLD_SEC:
                    self.biased = True
                    return "낙상위험"
            else:
                self.bias_since = None
        else:
            self.bias_since = None
        return shown

    def set_risk(self, test, score):
        try:
            score = int(score)
        except (TypeError, ValueError):
            return False
        top = {"MFS": 125, "BMFRAS": 34}.get(test)
        if top is None or not 0 <= score <= top:
            return False
        with self.lock:
            r = risk_ratio(test, score)
            self.risk = {"test": test, "score": score, "r": round(r, 3)}
            thr = RISK_BASE_THR - self.bias_max * r
            self._log(f"낙상위험도 검사 반영 · {test} {score}점 · 보정 {r:.0%} (낙상위험 문턱값 {RISK_BASE_THR:.2f} → {thr:.2f})")
        return True

    def clear_risk(self):
        with self.lock:
            self.risk, self.bias_since, self.biased = None, None, False
            self._log("낙상위험도 검사 반영 해제 · 보정 없음")
        return True

    def _log(self, msg):
        self.log.insert(0, {"t": clock(), "msg": msg})
        del self.log[12:]

    # ---- 간호사 화면 버튼 ----
    def action(self, name):
        with self.lock:
            if name in ("confirm", "dispatch") and not self.alert:
                # 감지 알림이 없는 상태에서 간호사가 직접 접수 (재낙상, 미탐지 상황 등)
                self._open_alert("간호사 수동 접수")
                self.status = "confirmed" if name == "confirm" else "dispatched"
                self._log("간호사 확인 · 보호자 화면: 확인 중" if name == "confirm" else "출동 중 · 보호자 화면: 출동 중")
            elif name == "confirm" and self.alert and self.status == "waiting":
                self.status = "confirmed"
                self._log("간호사 확인 · 보호자 화면: 확인 중")
            elif name == "dispatch" and self.alert and self.status in ("waiting", "confirmed"):
                self.status = "dispatched"
                self._log("출동 중 · 보호자 화면: 출동 중")
            elif name == "done" and self.status == "dispatched":
                self.status, self.alert = "done", False
                self._log("조치 완료 · 보호자 화면: 조치 완료")
            elif name == "false" and self.alert and self.status in ("waiting", "confirmed"):
                self._false_alarm()
                self.status, self.alert = "false", False
                self._log("오경보로 처리 · 이 카메라의 기준값 조정 자료에 기록")
            else:
                return False
            return True

    def _false_alarm(self):
        try:
            new = False
            try:
                open(FALSE_ALARM_CSV, "r").close()
            except OSError:
                new = True
            with open(FALSE_ALARM_CSV, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["시각", "카메라", "낙상확률(최대)"])
                w.writerow([time.strftime("%Y-%m-%d ") + self.alert_clock, self.camera, f"{self.alert_prob:.3f}"])
        except OSError:
            pass

    # ---- 웹 화면이 1초에 여러 번 읽음 ----
    def snapshot(self):
        with self.lock:
            elapsed = 0
            if self.alert and self.status == "waiting":
                elapsed = int(time.time() - self.alert_wall)
                if elapsed >= RENOTIFY_SEC and not self.renotified:
                    self.renotified = True
                    self._log("60초 미확인 · 다른 직원·보호자에게 재알림")
            return {
                "pose": self.pose, "aspect": self.aspect, "stage": self.stage, "prob": round(self.prob, 3),
                "alert": self.alert, "status": self.status, "alert_clock": self.alert_clock,
                "elapsed": min(elapsed, RENOTIFY_SEC), "renotified": self.renotified,
                "risk": self.risk, "biased": self.biased, "bias_max": self.bias_max, "thr_risk": round(RISK_BASE_THR - self.bias_max * (self.risk["r"] if self.risk else 0), 3),
                "log": list(self.log), "camera": self.camera, "place": self.place,
                "stale": time.time() - self.updated > 3.0,
            }


def make_handler(shared):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="text/html; charset=utf-8"):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/state":
                self._send(200, json.dumps(shared.snapshot(), ensure_ascii=False), "application/json; charset=utf-8")
            elif p in ("/nurse", "/"):
                self._send(200, NURSE_HTML)
            elif p == "/guardian":
                self._send(200, GUARDIAN_HTML)
            else:
                self._send(404, "not found", "text/plain; charset=utf-8")

        def do_POST(self):
            if self.path not in ("/nurse/action", "/nurse/risk"):
                self._send(404, "not found", "text/plain; charset=utf-8")
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                body = {}
            if self.path == "/nurse/action":
                ok = shared.action(body.get("name", ""))
            elif body.get("clear"):
                ok = shared.clear_risk()
            else:
                ok = shared.set_risk(body.get("test"), body.get("score"))
            self._send(200, json.dumps({"ok": ok}), "application/json")

    return Handler


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def start_server(shared, port=8000):
    try:
        srv = ThreadingHTTPServer(("0.0.0.0", port), make_handler(shared))
    except OSError as e:
        raise SystemExit(f"포트 {port}를 열 수 없습니다 ({e}). 다른 번호로 --serve 8001 처럼 실행해 보세요.")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ip = local_ip()
    print(f"대시보드 서버 시작:  간호사 화면 http://localhost:{port}/nurse   보호자 화면 http://{ip}:{port}/guardian (같은 와이파이의 휴대폰)")
    print("  화면으로는 관절 좌표·단계·확률만 보내고, 웹캠 영상은 보내지 않습니다.")
    return srv


# =====================================================================
# 화면(HTML). 두 화면 모두 /state 를 0.1초마다 읽어서 그림
# =====================================================================
COMMON_JS = r"""
const CONN = [[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],[11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],
[12,14],[14,16],[16,18],[16,20],[16,22],[18,20],[11,23],[12,24],[23,24],[23,25],[24,26],[25,27],[26,28],[27,29],[28,30],
[29,31],[30,32],[27,31],[28,32]];
const PT = {'정상':'#3DBE75','위험행동':'#F2C230','낙상위험':'#FF8A3D','낙상':'#FF6B6B'};
function drawPose(cv, s){
  const c = cv.getContext('2d'), W = cv.width, H = cv.height;
  c.fillStyle = '#000'; c.fillRect(0, 0, W, H);
  if (!s.pose) {
    c.fillStyle = '#8795A1'; c.font = '20px sans-serif'; c.textAlign = 'center';
    c.fillText(s.stale ? '감지 프로그램 신호 없음' : '사람이 잡히지 않음', W/2, H/2);
    return;
  }
  const a = s.aspect || 4/3;
  let w = W, h = W / a;
  if (h > H) { h = H; w = H * a; }
  const ox = (W - w) / 2, oy = (H - h) / 2, col = PT[s.stage] || PT['정상'];
  const P = s.pose.map(p => [ox + p[0] * w, oy + p[1] * h]);
  c.strokeStyle = col; c.lineWidth = 3; c.lineCap = 'round';
  CONN.forEach(([i, j]) => { c.beginPath(); c.moveTo(P[i][0], P[i][1]); c.lineTo(P[j][0], P[j][1]); c.stroke(); });
  c.fillStyle = col;
  P.forEach(p => { c.beginPath(); c.arc(p[0], p[1], 4.5, 0, 6.2832); c.fill(); });
}
function darkInit(){
  try { if (localStorage.getItem('dark') === '1') document.body.classList.add('dark'); } catch (e) {}
}
function darkToggle(){
  document.body.classList.toggle('dark');
  try { localStorage.setItem('dark', document.body.classList.contains('dark') ? '1' : '0'); } catch (e) {}
}
async function poll(cb, onFail){
  try { const r = await fetch('/state', {cache: 'no-store'}); cb(await r.json()); }
  catch (e) { onFail(); }
}
function esc(t){ return String(t).replace(/[&<>"]/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m])); }
"""

BASE_CSS = r"""
:root{--bg:#F4F6F8;--card:#FFFFFF;--tx:#14202B;--mu:#4A5865;--ln:#D5DCE3;--chip:#E8EDF2}
body.dark{--bg:#0E1419;--card:#18212A;--tx:#EAF0F5;--mu:#A9B6C2;--ln:#2C3944;--chip:#26323D}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);font-family:'Noto Sans KR','Malgun Gothic',system-ui,sans-serif;font-size:16px;line-height:1.5}
button{font-family:inherit;cursor:pointer}
button:disabled{cursor:not-allowed;opacity:.5}
.card{background:var(--card);border:1px solid var(--ln);border-radius:14px}
"""

NURSE_HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>낙상 감지 알림 · 간호사 화면</title>
<style>""" + BASE_CSS + r"""
.wrap{max-width:1360px;margin:0 auto;padding:20px 24px 32px;display:flex;flex-direction:column;gap:16px}
.row{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start}
.btn{min-height:48px;padding:0 18px;border-radius:10px;border:2px solid var(--ln);background:var(--card);color:var(--tx);font-size:16px;font-weight:700}
.bar{display:none;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;padding:16px 20px;border-radius:12px;color:#fff}
.bar .btn{background:transparent;color:#fff;border-color:#fff}
.act{min-height:56px;border-radius:12px;font-size:18px;font-weight:700;border:2px solid transparent;color:#fff}
h1{margin:0;font-size:28px;font-weight:900} h2{margin:0;font-size:18px;font-weight:700}
.mu{color:var(--mu)}
.legend{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}
.legend>div{border:1px solid var(--ln);border-radius:10px;padding:12px 14px;display:flex;flex-direction:column;gap:4px}
li{display:flex;gap:12px;padding:10px 0;border-top:1px solid var(--ln);font-size:15px}
.qq{padding:14px 20px;border-top:1px solid var(--ln)}
.qq .t{font-weight:800;margin-bottom:8px}.qq .n{display:block;font-weight:400;font-size:13px;color:var(--mu)}
.op{display:flex;gap:9px;align-items:flex-start;padding:9px 12px;margin-bottom:6px;border:1px solid var(--ln);border-radius:9px;cursor:pointer}
.op input{margin-top:5px}.op .pt{margin-left:auto;font-weight:800;color:#175cd3;white-space:nowrap;padding-left:10px}
body.dark .op .pt{color:#7aa7ec}
.tabb{flex:1;min-height:48px;border:1px solid var(--ln);background:var(--card);color:var(--tx);font-weight:800;border-radius:10px}
.tabb.on{background:#175cd3;color:#fff;border-color:#175cd3}
</style></head>
<body><div class="wrap">

<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px">
  <div><h1>낙상 감지 알림 · 간호사 화면</h1><div class="mu" id="cam"></div></div>
  <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px">
    <span id="conn" class="card" style="padding:8px 14px;border-radius:999px;font-weight:700"></span>
    <button class="btn" id="darkBtn" onclick="darkToggle()">다크 모드</button>
  </div>
</div>

<div id="fallbar" class="bar" role="alert" style="background:#C4161C">
  <div><div style="font-size:24px;font-weight:900">낙상 감지 · 즉시 확인해 주세요</div>
  <div>알림음이 울립니다 · 보호자에게 알림이 전송됩니다</div></div>
  <button class="btn" id="soundBtn" onclick="toggleSound()">알림음 켜기</button>
</div>
<div id="riskbar" class="bar" role="alert" style="background:#B84A00">
  <div><div style="font-size:22px;font-weight:900">낙상위험 주의</div>
  <div>환자 상태를 확인해 주세요. 보호자에게는 알리지 않습니다.</div></div>
  <button class="btn" onclick="closeRisk()">닫기</button>
</div>

<div class="row">
 <div style="flex:999 1 560px;min-width:0;display:flex;flex-direction:column;gap:16px">
  <div class="card" style="overflow:hidden">
    <div id="banner" style="padding:20px 24px">
      <div style="font-size:14px;font-weight:700;opacity:.9">현재 단계</div>
      <div id="stageName" style="font-size:44px;font-weight:900;line-height:1.1"></div>
      <div id="stageDesc" style="font-size:18px;max-width:520px"></div>
    </div>
    <div style="display:flex;flex-wrap:wrap">
      <div style="flex:1 1 360px;min-width:0;padding:16px 20px;display:flex;flex-direction:column;gap:8px">
        <canvas id="cv" width="640" height="480" style="width:100%;max-width:640px;border-radius:10px;border:1px solid var(--ln);background:#000"></canvas>
      </div>
      <div style="flex:1 1 240px;min-width:0;padding:16px 20px;display:flex;flex-direction:column;gap:12px;border-left:1px solid var(--ln)">
        <b>낙상 확률</b>
        <div id="prob" style="font-size:56px;font-weight:900;line-height:1"></div>
        <div style="height:14px;border-radius:7px;background:var(--ln);overflow:hidden"><div id="probbar" style="height:100%;width:0"></div></div>
        <div class="mu" style="font-size:14px">확률이 기준 이상으로 일정 횟수 이어지면 단계가 올라갑니다.</div>
      </div>
    </div>
  </div>
  <div class="card" style="padding:16px 20px;display:flex;flex-direction:column;gap:12px">
    <h2>단계별 알림 방식</h2>
    <div class="legend">
      <div><b style="color:#1E7A46">● 정상</b><span class="mu">초록색으로만 표시. 알림 없음.</span></div>
      <div><b>■ 위험행동</b><span class="mu">노란색으로만 표시. 알림 없음.</span></div>
      <div><b style="color:#D9600B">▲ 낙상위험</b><span class="mu">주황색 표시와 팝업. 간호사 화면에만 표시.</span></div>
      <div><b style="color:#E5484D">⬣ 낙상</b><span class="mu">빨간색 표시, 알림음, 간호사·보호자에게 즉시 알림.</span></div>
    </div>
  </div>
 </div>

 <div style="flex:1 1 340px;min-width:0;display:flex;flex-direction:column;gap:16px">
  <div class="card" style="padding:16px 20px;display:flex;flex-direction:column;gap:10px">
    <h2>낙상위험도 반영</h2>
    <div id="riskInfo" style="font-weight:700"></div>
    <div id="thrInfo" class="mu" style="font-size:14px"></div>
    <div style="display:flex;gap:10px;flex-wrap:wrap">
      <button class="btn" onclick="openAssess()">검사하기 (MFS · BMFRAS)</button>
      <button class="btn" id="riskClear" onclick="clearRisk()">반영 해제</button>
    </div>
    <div class="mu" style="font-size:13px">고위험군일수록 '위험행동'이 '낙상위험'으로 더 쉽게 올라갑니다. 정상과 낙상 판정은 바뀌지 않습니다.</div>
  </div>
  <div class="card" style="padding:16px 20px;display:flex;flex-direction:column;gap:14px">
    <h2>조치</h2>
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">
      <span class="mu">처리 상태</span><b id="status" style="padding:6px 14px;border-radius:999px;background:var(--chip)"></b></div>
    <div id="cd" style="display:none;flex-direction:column;gap:6px">
      <div style="display:flex;justify-content:space-between;font-size:14px"><span>미확인 경과</span><b id="el"></b></div>
      <div style="height:10px;border-radius:5px;background:var(--ln);overflow:hidden"><div id="elbar" style="height:100%;background:#E5484D;width:0"></div></div>
      <div id="renote" class="mu" style="font-size:14px">60초 동안 확인이 없으면 다른 직원과 보호자에게 다시 알립니다. (초기값, 조정 예정)</div>
    </div>
    <div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px">
      <button class="act" id="b_confirm" style="background:#0B5CAD" onclick="act('confirm')">확인</button>
      <button class="act" id="b_dispatch" style="background:#B84A00" onclick="act('dispatch')">출동 중</button>
      <button class="act" id="b_done" style="background:#1E7A46" onclick="act('done')">조치 완료</button>
      <button class="act" id="b_false" style="background:#3C4854" onclick="act('false')">오경보</button>
    </div>
    <div class="mu" style="font-size:14px">오경보로 누른 기록은 false_alarms.csv 에 남고, 카메라별 기준값을 조정하는 자료로 씁니다.</div>
  </div>
  <div class="card" style="padding:16px 20px;display:flex;flex-direction:column;gap:10px">
    <h2>이벤트 기록</h2>
    <div class="mu" style="font-size:14px">시각 · 카메라 이름 · 단계 · 낙상 확률 · 처리 상태</div>
    <ul id="log" style="margin:0;padding:0;list-style:none"></ul>
  </div>
 </div>
</div>

<div class="mu" style="font-size:14px"><b style="color:var(--tx)">이 시스템은 보조 수단이며 미탐지가 있을 수 있습니다.</b><br>
영상은 저장하지 않고 관절 점과 선만 표시합니다.</div>
</div>

<div id="modal" style="display:none;position:fixed;inset:0;background:rgba(0,0,0,.55);z-index:50;overflow:auto;padding:20px">
 <div class="card" style="max-width:820px;margin:0 auto;overflow:hidden">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:16px 20px">
    <div><h2 style="font-size:22px">낙상위험도 검사</h2><div class="mu" style="font-size:14px">항목을 모두 고르고 결과를 확인한 뒤 '감지에 반영'을 누르세요.</div></div>
    <button class="btn" onclick="closeAssess()">닫기</button>
  </div>
  <div style="display:flex;gap:8px;padding:0 20px 14px">
    <button class="tabb on" id="tab_mfs" onclick="setTab('mfs')">MFS 검사</button>
    <button class="tabb" id="tab_bmfras" onclick="setTab('bmfras')">BMFRAS 검사</button>
  </div>
  <form id="f_mfs"></form><form id="f_bmfras" style="display:none"></form>
  <div id="aErr" style="display:none;color:#C4161C;font-weight:700;padding:0 20px 10px">모든 항목에 응답해 주세요.</div>
  <div style="display:flex;flex-wrap:wrap;gap:9px;padding:16px 20px;border-top:1px solid var(--ln)">
    <button class="btn" style="background:#175cd3;color:#fff;border-color:#175cd3" onclick="calcAssess()">결과 보기</button>
    <button class="btn" id="applyBtn" disabled onclick="applyAssess()">감지에 반영</button>
    <button class="btn" onclick="resetAssess()">초기화</button>
  </div>
  <div id="aRes" style="display:none;margin:0 20px 20px;padding:16px;border-radius:12px;border:1px solid var(--ln);background:var(--chip)"></div>
  <div class="mu" style="font-size:13px;padding:0 20px 18px">제공된 평가표의 항목과 배점을 전산화한 보조 도구입니다. 실제 임상 적용 시에는 기관 지침과 의료진 판단을 우선하세요. 입력한 이름 등 개인 정보는 저장하지 않고 점수만 반영합니다.</div>
 </div>
</div>

<script>""" + COMMON_JS + r"""
const ST = {
 '정상':    {bg:'#1E7A46', fg:'#fff',    desc:'움직임이 평소와 같습니다. 알림은 없습니다.'},
 '위험행동':{bg:'#F2C230', fg:'#1F1700', desc:'평소와 다른 움직임이 보입니다. 색으로만 표시하며 알림은 보내지 않습니다.'},
 '낙상위험':{bg:'#B84A00', fg:'#fff',    desc:'낙상 가능성이 높아졌습니다. 환자 상태를 확인해 주세요.'},
 '낙상':    {bg:'#C4161C', fg:'#fff',    desc:'낙상이 감지되었습니다. 지금 바로 확인이 필요합니다.'}
};
const MARK = {'정상':'● ','위험행동':'■ ','낙상위험':'▲ ','낙상':'⬣ '};
const SN = {idle:'해당 없음', waiting:'미확인', confirmed:'확인 중', dispatched:'출동 중', done:'조치 완료', false:'오경보 처리'};
const $ = id => document.getElementById(id);
let soundOn = false, riskClosed = false, lastStage = '', actx = null, beepT = null;
// ---- 낙상위험도 검사 (MFS / BMFRAS) ----
const MFS_Q = [
 {t:"1. 낙상 과거력 (최근 또는 과거)", o:[["아니요",0],["예",25]]},
 {t:"2. 이차 진단명", n:"의무기록에 등록된 2개 이상의 의학적 진단", o:[["아니요",0],["예",15]]},
 {t:"3. 보행 보조", o:[["없음 / 침상안정 / 간호사가 도와줌",0],["목발 / 지팡이 / 보행기 사용",15],["가구를 잡고 보행",30]]},
 {t:"4. 정맥수액요법 / 헤파린 록", o:[["아니요",0],["예",20]]},
 {t:"5. 걸음걸이", o:[["정상 / 침상안정 / 휠체어",0],["허약함",10],["장애가 있음",20]]},
 {t:"6. 정신상태", o:[["자신의 기능 수준을 잘 알고 있음",0],["기능 수준을 과대평가하거나 잊어버림",15]]}
];
const BM_Q = [
 {t:"1. 나이", o:[["60세 미만",0],["60세 이상 70세 미만",1],["70세 이상 80세 미만",2],["80세 이상",3]]},
 {t:"2. 낙상 과거력", o:[["없음",0],["지난 1년 이내 낙상",1],["지난 1~5개월 이내 낙상",2],["지난 4주 이내 낙상",3]]},
 {t:"3. 활동 수준", o:[["와상 상태",0],["1명 이상의 많은 도움으로 휠체어 이동 가능",1],["1명의 약간의 도움으로 휠체어 이동 가능",5],["보조도구나 한 사람의 도움으로 보행 가능",8]]},
 {t:"4. 의식 상태", o:[["지남력 있음 × 3 (시간·장소·사람)",0],["사정 못함 (Uncheckable)",2],["지남력 있음 × 2 (장소·사람)",4],["지남력 있음 × 1 (사람)",6],["지남력 없음",8]]},
 {t:"5. 의사소통", o:[["정상",0],["청력 상실",1],["언어 장애",2],["청력 및 언어 장애",3]]},
 {t:"6. 위험요인", n:"수면장애, 배뇨장애, 시력장애, 어지러움, 우울, 흥분, 불안", o:[["없음",0],["1~2개",1],["3개",2],["4개 이상",3]]},
 {t:"7. 관련 질환", n:"뇌졸중, 고혈압/저혈압, 치매, 파킨슨질환, 골다공증, 신장장애, 근골격계 질환(관절염 포함), 발작장애", o:[["없음",0],["1~2개",1],["3개",2],["4개 이상",3]]},
 {t:"8. 약물", n:"A: 고혈압제·이뇨제·강심제 / B: 최면진정제·항우울제·항불안제·항파킨슨제·항전간제", o:[["A 0개, B 0~2개",0],["A 1~3개, B 0~2개",1],["A 0개, B 3~6개",2],["A 1~3개, B 3~6개",3]]}
];
let tab = 'mfs', cur = null, BIASMAX = 0.15;
function buildQ(id, qs, pre){
  $(id).innerHTML = qs.map((q, i) => '<div class="qq"><div class="t">' + q.t + (q.n ? '<span class="n">' + q.n + '</span>' : '') + '</div>' +
    q.o.map(o => '<label class="op"><input type="radio" name="' + pre + i + '" value="' + o[1] + '"><span>' + o[0] + '</span><span class="pt">' + o[1] + '점</span></label>').join('') + '</div>').join('');
}
buildQ('f_mfs', MFS_Q, 'm'); buildQ('f_bmfras', BM_Q, 'b');
function openAssess(){ $('modal').style.display = 'block'; }
function closeAssess(){ $('modal').style.display = 'none'; }
function setTab(t){
  tab = t; cur = null; $('aRes').style.display = 'none'; $('aErr').style.display = 'none'; $('applyBtn').disabled = true;
  $('f_mfs').style.display = t === 'mfs' ? 'block' : 'none'; $('f_bmfras').style.display = t === 'bmfras' ? 'block' : 'none';
  $('tab_mfs').className = 'tabb' + (t === 'mfs' ? ' on' : ''); $('tab_bmfras').className = 'tabb' + (t === 'bmfras' ? ' on' : '');
}
function ratio(test, sc){
  const r = test === 'mfs' ? (sc - 24) / (45 - 24) : sc / 15;
  return Math.max(0, Math.min(1, r));
}
function calcAssess(){
  const qs = tab === 'mfs' ? MFS_Q : BM_Q, pre = tab === 'mfs' ? 'm' : 'b';
  const picked = qs.map((_, i) => document.querySelector('input[name="' + pre + i + '"]:checked'));
  if (picked.some(x => !x)) { $('aErr').style.display = 'block'; $('aRes').style.display = 'none'; $('applyBtn').disabled = true; cur = null; return; }
  $('aErr').style.display = 'none';
  const sc = picked.reduce((a, el) => a + Number(el.value), 0);
  let risk;
  if (tab === 'mfs') risk = sc < 25 ? '저위험' : (sc < 45 ? '중등도 위험' : '고위험');
  else risk = sc >= 15 ? '고위험' : '일반 위험군';
  const r = ratio(tab, sc);
  cur = {test: tab === 'mfs' ? 'MFS' : 'BMFRAS', score: sc};
  $('aRes').style.display = 'block';
  $('aRes').innerHTML = '<div style="font-size:32px;font-weight:900">' + sc + '점 · ' + risk + '</div><div>' + cur.test +
    ' 점수를 0~1로 정규화한 보정 강도: <b>' + Math.round(r * 100) + '%</b> (낙상위험 문턱값 0.85 → ' + (0.85 - BIASMAX * r).toFixed(2) + ')</div>';
  $('applyBtn').disabled = false;
}
function resetAssess(){
  document.querySelectorAll('#modal input[type=radio]').forEach(e => e.checked = false);
  cur = null; $('aRes').style.display = 'none'; $('aErr').style.display = 'none'; $('applyBtn').disabled = true;
}
async function applyAssess(){
  if (!cur) return;
  try { await fetch('/nurse/risk', {method:'POST', body: JSON.stringify(cur)}); } catch (e) {}
  closeAssess();
}
async function clearRisk(){
  try { await fetch('/nurse/risk', {method:'POST', body: JSON.stringify({clear:true})}); } catch (e) {}
}


function toggleSound(){
  soundOn = !soundOn;
  if (soundOn && !actx) { try { actx = new (window.AudioContext || window.webkitAudioContext)(); } catch (e) {} }
  $('soundBtn').textContent = soundOn ? '알림음 끄기' : '알림음 켜기';
}
function beep(){
  if (!actx) return;
  const o = actx.createOscillator(), g = actx.createGain();
  o.frequency.value = 1100; g.gain.value = 0.15; o.connect(g); g.connect(actx.destination);
  o.start(); o.stop(actx.currentTime + 0.35);
}
function closeRisk(){ riskClosed = true; $('riskbar').style.display = 'none'; }
async function act(name){
  try { await fetch('/nurse/action', {method:'POST', body: JSON.stringify({name})}); } catch (e) {}
}

function render(s){
  const st = ST[s.stage] || ST['정상'];
  $('cam').textContent = s.camera + ' · 설치 장소: ' + s.place;
  const conn = $('conn');
  if (s.stale) { conn.textContent = '감지 프로그램 신호 없음'; conn.style.color = '#C4161C'; }
  else { conn.textContent = '● ' + s.camera + ' 연결됨'; conn.style.color = '#1E7A46'; }
  $('banner').style.background = st.bg; $('banner').style.color = st.fg;
  $('stageName').textContent = MARK[s.stage] + s.stage;
  $('stageDesc').textContent = st.desc + (s.biased ? ' (고위험군 보정 적용)' : '');
  if (s.risk) {
    $('riskInfo').textContent = s.risk.test + ' ' + s.risk.score + '점 · 보정 ' + Math.round(s.risk.r * 100) + '%';
    $('thrInfo').textContent = '낙상위험 문턱값 0.85 → ' + s.thr_risk.toFixed(2) + ' (위험행동에서 낙상위험으로 올라가는 기준)';
  } else {
    $('riskInfo').textContent = '반영된 검사 없음 · 보정 없음';
    $('thrInfo').textContent = '낙상위험 문턱값 0.85 (기본)';
  }
  $('riskClear').disabled = !s.risk;
  BIASMAX = s.bias_max;
  $('prob').textContent = Math.round(s.prob * 100) + '%';
  $('probbar').style.width = Math.round(s.prob * 100) + '%'; $('probbar').style.background = PT[s.stage];
  drawPose($('cv'), s);

  if (s.stage !== lastStage) { if (s.stage !== '낙상위험') riskClosed = false; lastStage = s.stage; }
  $('fallbar').style.display = (s.alert && s.status === 'waiting') ? 'flex' : 'none';
  $('riskbar').style.display = (s.stage === '낙상위험' && !s.alert && !riskClosed) ? 'flex' : 'none';
  if (s.alert && s.status === 'waiting' && soundOn) { if (!beepT) { beep(); beepT = setInterval(beep, 1000); } }
  else if (beepT) { clearInterval(beepT); beepT = null; }

  $('status').textContent = SN[s.status] || '';
  const waiting = s.alert && s.status === 'waiting';
  $('cd').style.display = waiting ? 'flex' : 'none';
  $('el').textContent = s.elapsed + ' / 60초'; $('elbar').style.width = Math.round(s.elapsed / 60 * 100) + '%';
  $('renote').textContent = s.renotified ? '60초 미확인 · 다른 직원과 보호자에게 재알림을 보냈습니다.'
                                         : '60초 동안 확인이 없으면 다른 직원과 보호자에게 다시 알립니다. (초기값, 조정 예정)';
  $('b_confirm').disabled = s.alert && s.status !== 'waiting';
  $('b_dispatch').disabled = s.alert && !(s.status === 'waiting' || s.status === 'confirmed');
  $('b_done').disabled = s.status !== 'dispatched';
  $('b_false').disabled = !(s.alert && (s.status === 'waiting' || s.status === 'confirmed'));
  $('log').innerHTML = s.log.map(e => '<li><b style="min-width:62px;font-variant-numeric:tabular-nums">' + esc(e.t) + '</b><span>' + esc(e.msg) + '</span></li>').join('');
}
darkInit();
setInterval(() => poll(render, () => { $('conn').textContent = '서버와 연결 끊김'; $('conn').style.color = '#C4161C'; }), 100);
</script></body></html>
"""

GUARDIAN_HTML = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>낙상 알림 · 보호자</title>
<style>""" + BASE_CSS + r"""
.wrap{max-width:480px;margin:0 auto;padding:20px 16px 28px;display:flex;flex-direction:column;gap:14px}
.card{border-radius:16px}
.btn{min-height:44px;padding:0 14px;border-radius:10px;border:2px solid var(--ln);background:var(--card);color:var(--tx);font-size:14px;font-weight:700}
.step{border-radius:12px;padding:12px 6px;text-align:center;border:2px solid var(--ln);color:var(--mu)}
.step b{display:block;font-size:20px;line-height:1.3}
.step span{font-size:15px;font-weight:700}
.step.on{background:#0B5CAD;border-color:#0B5CAD;color:#fff}
.step.past{color:var(--tx)}
</style></head>
<body><div class="wrap">
<div style="display:flex;justify-content:space-between;align-items:center">
  <h1 style="margin:0;font-size:22px;font-weight:900">낙상 알림</h1>
  <span style="display:flex;align-items:center;gap:10px"><span class="mu" style="font-size:14px" id="conn">보호자용</span>
  <button class="btn" onclick="darkToggle()">다크 모드</button></span>
</div>

<div id="head" role="alert" class="card" style="padding:24px 20px;text-align:center;display:flex;flex-direction:column;gap:8px"></div>

<div class="card" style="background:#000;padding:8px 12px 10px;border:1px solid var(--ln)">
  <div style="display:flex;justify-content:space-between;font-size:13px;color:#C9D3DC;padding-bottom:4px"><b>실시간 관절 화면 (영상 없음)</b><span id="stg"></span></div>
  <canvas id="cv" width="640" height="360" style="width:100%;display:block;border-radius:8px"></canvas>
</div>

<div id="info" class="card" style="padding:4px 16px;display:none">
  <div style="display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid var(--ln)"><span class="mu">발생 시각</span><b id="when"></b></div>
  <div style="display:flex;justify-content:space-between;gap:12px;padding:10px 0"><span class="mu">장소</span><b id="where"></b></div>
</div>

<div id="steps" class="card" style="padding:16px;display:none;flex-direction:column;gap:12px">
  <b>간호사 확인 상태</b>
  <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px">
    <div class="step" id="s0"><b></b><span>확인 중</span></div>
    <div class="step" id="s1"><b></b><span>출동 중</span></div>
    <div class="step" id="s2"><b></b><span>조치 완료</span></div>
  </div>
  <div class="mu" style="font-size:14px" id="note"></div>
</div>

<div class="mu" style="font-size:14px">낙상이 감지된 경우에만 알려드립니다. 위험행동·낙상위험 단계는 간호사에게만 표시됩니다.</div>
<div class="mu" style="font-size:13px">이 시스템은 보조 수단이며 미탐지가 있을 수 있습니다. 영상은 저장하지 않습니다.</div>
</div>

<script>""" + COMMON_JS + r"""
const $ = id => document.getElementById(id);
function render(s){
  $('conn').textContent = s.stale ? '신호 없음' : '보호자용';
  drawPose($('cv'), s);
  $('stg').textContent = '';
  let mode = 'none';
  if (s.alert) mode = s.status === 'dispatched' ? 'dispatched' : 'checking';
  else if (s.status === 'done') mode = 'done';
  else if (s.status === 'false') mode = 'false';
  const h = $('head'); let bg = 'var(--card)', col = 'var(--tx)', html = '';
  if (mode === 'none') {
    html = '<div style="font-size:24px;font-weight:900">현재 알림이 없습니다</div><div class="mu">낙상이 감지되면 바로 알려드립니다.</div>';
  } else if (mode === 'checking' || mode === 'dispatched') {
    bg = '#C4161C'; col = '#fff';
    html = '<div style="font-size:26px;font-weight:900;line-height:1.2">낙상이 감지되었습니다</div><div>' +
           (mode === 'checking' ? '간호사가 확인 중입니다. 잠시만 기다려 주세요.' : '간호사가 출동했습니다.') + '</div>';
  } else if (mode === 'done') {
    bg = '#1E7A46'; col = '#fff';
    html = '<div style="font-size:26px;font-weight:900">조치가 끝났습니다</div><div>간호사가 조치를 마쳤습니다.</div>';
  } else {
    html = '<div style="font-size:22px;font-weight:900">오경보로 확인되었습니다</div><div class="mu">간호사가 확인한 결과 낙상이 아니었습니다.</div>';
  }
  h.style.background = bg; h.style.color = col; h.style.borderColor = bg === 'var(--card)' ? 'var(--ln)' : bg;
  h.innerHTML = html;

  const show = (mode === 'checking' || mode === 'dispatched' || mode === 'done');
  $('info').style.display = show ? 'block' : 'none';
  $('steps').style.display = show ? 'flex' : 'none';
  if (show) {
    $('when').textContent = s.alert_clock; $('where').textContent = s.place;
    const idx = {checking: 0, dispatched: 1, done: 2}[mode];
    for (let i = 0; i < 3; i++) {
      const e = $('s' + i);
      e.className = 'step' + (i === idx ? ' on' : (i < idx ? ' past' : ''));
      e.querySelector('b').textContent = i < idx ? '✓' : (i === idx ? '●' : '○');
    }
    $('note').textContent = {checking: '간호사가 상황을 확인하고 있습니다.', dispatched: '간호사가 환자에게 가고 있습니다.', done: '조치가 끝났습니다.'}[mode];
  }
}
darkInit();
setInterval(() => poll(render, () => { $('conn').textContent = '서버와 연결 끊김'; }), 200);
</script></body></html>
"""
