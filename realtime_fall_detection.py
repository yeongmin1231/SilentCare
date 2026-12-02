"""
realtime_fall_detection.py
실시간 낙상 감지 (몸 기준 좌표 + LSTM 단독, 4단계: 정상 / 위험행동 / 낙상위험 / 낙상)

학습 영상은 초당 59.94프레임이고 윈도우는 30프레임이라서, 모델은 '약 0.48초 동안의 움직임'을 보고 판정하도록 배웠습니다.
카메라가 30fps(일반 웹캠)여도, 60fps여도, 영상 파일이어도 같은 시간 간격으로 보이게
  '시간 기준으로 좌표를 보간(재샘플링)'해서 모델에 넣습니다.

처리 순서
  프레임 -> (가로 640으로 축소) -> MediaPipe Pose로 관절 33개 (x, y) -> 시각과 함께 버퍼에 저장
  -> 약 0.083초마다: 최근 0.48초를 59.94fps 간격 30개 점으로 보간 -> 몸 기준 좌표로 변환(pose_norm.py)
  -> LSTM(NumPy) -> 낙상 확률 -> 확률이 문턱값 이상으로 '연속 N번' 이어질 때만 단계 상승
     (평가에 쓴 evaluate_events.py와 같은 규칙. 연속 1번 = 약 0.083초)

필요한 파일 (같은 폴더): pose_norm.py, lstm_numpy.py, lstm_weights.npz
필요한 환경: Python 3.9~3.12 + mediapipe==0.10.21 (mp.solutions가 있는 버전) + opencv + numpy
             (한글 표시용 pillow는 선택. 없으면 영문으로 표시)

사용법
  python realtime_fall_detection.py                       웹캠 0번
  python realtime_fall_detection.py 1                     웹캠 1번
  python realtime_fall_detection.py D:\\videos\\xxx.mp4     영상 파일로 시험 (영상 속 시간 기준으로 처리)
  옵션: --weights 경로   --no-display(화면 없이 실행)   --no-mirror   --log 파일.csv   --trace 파일.csv   --beep
        --serve [포트]  간호사·보호자 대시보드 웹 서버를 함께 실행 (dashboard_server.py 필요, 기본 포트 8000)
        --place "장소"  대시보드에 표시할 설치 장소
        --bias-max 0.15  간호사 화면에서 입력한 MFS/BMFRAS 점수로 '낙상위험' 문턱값을 낮추는 최대 크기 (0이면 끔)
종료: 화면 창에서 q 키
"""

import argparse
import csv
import os
import time
from collections import deque

import cv2
import numpy as np

from lstm_numpy import NumpyLSTM
from pose_norm import normalize_windows

# =========================
# 설정
# =========================
TRAIN_FPS = 60000 / 1001  # 학습 영상의 초당 프레임 수 (D:\videos 영상에서 실측: 59.94005994fps, 600프레임 = 10초)
SEQ_LEN = 30             # 모델 입력 길이 (프레임 30개)
STRIDE = 5               # 평가 때 판정 간격 (59.94fps 기준 5프레임)
WINDOW_SEC = (SEQ_LEN - 1) / TRAIN_FPS      # 한 윈도우가 덮는 시간 (약 0.484초)
EVAL_INTERVAL = STRIDE / TRAIN_FPS          # 판정 간격 (약 0.083초)
BUF_SEC = WINDOW_SEC + 1.0                  # 좌표를 보관하는 시간
TIME_TOL = 0.004         # 판정 시각을 프레임 시각에 맞출 때 허용하는 오차(초). 60fps 프레임 간격(0.0167초)의 반보다 작게
MAX_FILLED_RATIO = 0.2   # 윈도우 중 사람이 안 잡힌 프레임이 이 비율을 넘으면 그 판정은 건너뜀(확률 0 처리)
MAX_WIDTH = 640          # 학습 때와 같이 가로 640으로 축소해서 처리
HOLD_SECONDS = 10        # '낙상' 판정 후 경보를 유지할 시간 (쓰러져서 관절 인식이 끊겨도 유지)

# (단계, 낙상 확률 문턱값, 연속 판정 횟수)  -- 위에서부터 심각한 순서
#   연속 1회 = 약 0.083초. 영상 단위 평가 결과 (지연은 낙상 시작부터 경보까지의 중앙값)
STAGES = [
    ("낙상",     0.90, 6),   # 낙상 영상의 85.4%를 잡고, 정상에서 시간당 약 3회, 지연 약 0.8초
    ("낙상위험", 0.85, 4),   # 89.6% / 약 13회 / 지연 약 0.55초
    ("위험행동", 0.70, 4),   # 92.7% / 약 28회 / 지연 약 0.55초
]
NORMAL = "정상"

COLORS = {NORMAL: (0, 200, 0), "위험행동": (0, 220, 220), "낙상위험": (0, 140, 255), "낙상": (0, 0, 255)}
EN = {NORMAL: "NORMAL", "위험행동": "CAUTION", "낙상위험": "FALL RISK", "낙상": "FALL!"}
RANK = {NORMAL: 0, "위험행동": 1, "낙상위험": 2, "낙상": 3}
FONT_PATHS = [r"C:\Windows\Fonts\malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
              "/System/Library/Fonts/AppleSDGothicNeo.ttc"]


class StateMachine:
    """확률이 문턱값 이상인 상태가 연속으로 몇 번째인지 세어서 단계를 정함"""

    def __init__(self, stages):
        self.stages = stages
        self.runs = [0] * len(stages)

    def update(self, prob):
        for i, (_, thr, _) in enumerate(self.stages):
            self.runs[i] = self.runs[i] + 1 if prob >= thr else 0
        for i, (name, _, k) in enumerate(self.stages):
            if self.runs[i] >= k:
                return name
        return NORMAL


def resample_window(times, coords, filled, t_end):
    """
    시각이 들쭉날쭉한 프레임들(times, coords)에서, t_end까지의 최근 구간을
    학습 영상과 같은 시간 간격(1/59.94초) 30개 점으로 선형 보간해서 (30, 66)으로 만듦.
    filled: 프레임별 '사람이 안 잡혀 이어붙인 프레임' 여부 -> 보간된 점마다 가장 가까운 프레임 기준으로 표시
    """
    ts = t_end - (SEQ_LEN - 1 - np.arange(SEQ_LEN)) / TRAIN_FPS
    ts = np.clip(ts, times[0], times[-1])
    idx = np.clip(np.searchsorted(times, ts, side="right") - 1, 0, len(times) - 2)
    t0, t1 = times[idx], times[idx + 1]
    w = np.clip((ts - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)[:, None]
    window = coords[idx] * (1.0 - w) + coords[idx + 1] * w
    nearest = np.where(w[:, 0] < 0.5, idx, idx + 1)
    return window.astype(np.float32), filled[nearest]


def create_pose():
    import mediapipe as mp
    if not hasattr(mp, "solutions"):
        raise SystemExit("이 mediapipe에는 mp.solutions가 없습니다. Python 3.9~3.12 환경에서 "
                         "mediapipe==0.10.21을 설치해서 실행하세요 (학습 때 좌표와 같은 방식이어야 합니다).")
    return mp.solutions.pose.Pose(model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)


def load_font(size):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for p in FONT_PATHS:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return None


def draw_texts(img, items, font):
    """items: [(문자열, (x, y), BGR색)]  한글 폰트가 있으면 한글, 없으면 (영문으로 바꿔 넘긴) 문자열 그대로"""
    if font is None:
        for text, (x, y), color in items:
            cv2.putText(img, text, (x, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return img
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, xy, (b, g, r) in items:
        d.text(xy, text, font=font, fill=(r, g, b))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def draw_skeleton(frame, results):
    import mediapipe as mp
    mp.solutions.drawing_utils.draw_landmarks(
        frame, results.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS,
        landmark_drawing_spec=mp.solutions.drawing_styles.get_default_pose_landmarks_style())


def open_source(arg):
    if arg is None:
        arg = "0"
    if arg.isdigit():
        idx = int(arg)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        return cap, False
    cap = cv2.VideoCapture(arg)
    # 휴대폰 세로 영상은 '회전 정보'가 파일에 따로 들어 있음. OpenCV 4.11 이하는 기본으로 무시해서 사람이 옆으로 누운 채 읽힘
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap, True


def run(args):
    default_w = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lstm_weights.npz")
    weights = args.weights or (default_w if os.path.exists(default_w) else "lstm_weights.npz")
    if not os.path.exists(weights):
        raise SystemExit(f"가중치 파일이 없습니다: {weights}\n코랩에서 export_lstm_numpy.py로 lstm_weights.npz를 만들어 같은 폴더에 두세요.")
    model = NumpyLSTM(weights)

    cap, is_file = open_source(args.source)
    if not cap.isOpened():
        raise SystemExit(f"입력을 열 수 없습니다: {args.source or '웹캠 0번'}")
    mirror = (not is_file) and (not args.no_mirror)       # 거울처럼 보이게 하는 건 화면 표시에만 적용 (좌표 추출은 원본 프레임)
    pose = create_pose()
    shared = None
    if args.serve is not None:
        from dashboard_server import Shared, start_server
        shared = Shared(place=args.place, mirror=mirror, bias_max=args.bias_max)
        start_server(shared, args.serve)
    font = None if args.no_display else load_font(30)

    if is_file:
        fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"프레임 크기 {fw}x{fh}" + (" (세로 영상)" if fh > fw else " (가로 영상)")
              + " -- 사람이 서 있는 모습이 화면에서 위아래로 서 있어야 정상입니다")

    step, src_fps = 1, None
    if is_file:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or TRAIN_FPS
        step = max(1, int(src_fps / TRAIN_FPS + 1e-3))     # 학습 영상보다 2배 이상 빠른 영상(120fps 등)만 줄여서 처리
        print(f"영상 fps {src_fps:.2f}" + (f" -> {step}프레임마다 1장 사용" if step > 1 else " (그대로 사용)")
              + f" / 학습 영상 {TRAIN_FPS}fps 기준으로 시간 보간")

    fbuf = deque()                                         # (시각, 좌표 66개, 이어붙인 프레임 여부)
    last_coords = None
    sm = StateMachine(STAGES)
    stage, shown = NORMAL, NORMAL
    hold_until = -1.0
    prob, history, transitions, transition_times, shown_hist = 0.0, [], [], [], []
    next_eval = None
    pmax, pmax_t = 0.0, 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
    wall0, next_pct, first_report = time.time(), 10, False
    read_idx, n_used, fps, t_prev = 0, 0, 0.0, time.time()
    t_start = time.perf_counter()
    t_now = 0.0
    log_f = open(args.log, "a", newline="", encoding="utf-8-sig") if args.log else None
    log = csv.writer(log_f) if log_f else None
    if log and log_f.tell() == 0:
        log.writerow(["시각", "영상시간(초)", "프레임", "단계", "낙상확률"])
    trace_f = open(args.trace, "w", newline="", encoding="utf-8-sig") if args.trace else None
    trace = csv.writer(trace_f) if trace_f else None
    if trace:
        trace.writerow(["영상시간(초)", "프레임", "낙상확률", "단계"])      # 판정(약 0.083초)마다 한 줄

    print("단계 기준:", ", ".join(f"{n}(확률>={t}, 연속 {k}회)" for n, t, k in STAGES))
    print("종료: 화면 창에서 q" if not args.no_display else "화면 없이 실행 중")

    try:
        while True:
            if not cap.grab():
                break
            read_idx += 1
            if is_file:
                if (read_idx - 1) % step != 0:
                    continue
                t_now = (read_idx - 1) / src_fps               # 영상 속 시간
            else:
                t_now = time.perf_counter() - t_start          # 웹캠은 실제 시간
            ret, frame = cap.retrieve()
            if not ret:
                break
            n_used += 1
            if is_file:
                el = time.time() - wall0
                pct = 100.0 * read_idx / total_frames if total_frames > 0 else None
                if (not first_report and el >= 10) or (pct is not None and pct >= next_pct):
                    first_report = True
                    while pct is not None and pct >= next_pct:
                        next_pct += 10
                    speed = read_idx / max(el, 1e-6)
                    if pct is not None:
                        remain = (total_frames - read_idx) / max(speed, 1e-6)
                        print(f"  ... 진행 {pct:.0f}% (영상 {t_now:.0f}초 / 전체 {total_frames / src_fps:.0f}초), 처리 속도 {speed:.1f}프레임/초, 남은 시간 약 {remain / 60:.1f}분")
                    else:
                        print(f"  ... 영상 {t_now:.0f}초까지 처리 중 (처리 속도 {speed:.1f}프레임/초)")

            h, w = frame.shape[:2]
            if w > MAX_WIDTH:
                frame = cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)))
            aspect = frame.shape[1] / frame.shape[0]

            results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if results.pose_landmarks:
                coords = [v for lm in results.pose_landmarks.landmark for v in (lm.x, lm.y)]
                last_coords, filled = coords, False
            else:                                              # 못 잡은 프레임은 직전 좌표로 이어붙임 (학습 때와 같은 처리)
                coords, filled = (last_coords if last_coords is not None else [0.0] * 66), True
            fbuf.append((t_now, coords, filled))
            while fbuf and fbuf[0][0] < t_now - BUF_SEC:
                fbuf.popleft()

            evaluated = False
            if len(fbuf) >= 2 and fbuf[0][0] <= t_now - WINDOW_SEC + TIME_TOL:          # 최근 0.48초가 채워졌을 때부터 판정
                if next_eval is None:
                    next_eval = t_now
                if t_now >= next_eval - TIME_TOL:
                    evaluated = True
                    next_eval += EVAL_INTERVAL
                    if next_eval < t_now - EVAL_INTERVAL:      # 처리가 밀렸으면 따라잡지 않고 간격을 다시 맞춤
                        next_eval = t_now + EVAL_INTERVAL
                    times = np.array([f[0] for f in fbuf])
                    win, fl = resample_window(times, np.array([f[1] for f in fbuf], dtype=np.float64),
                                              np.array([f[2] for f in fbuf]), t_now)
                    if fl.mean() <= MAX_FILLED_RATIO:
                        prob = float(model.predict(normalize_windows(win, aspect=aspect)))
                    else:
                        prob = 0.0                             # 사람이 잘 안 잡힌 구간은 판정하지 않음
                    if prob > pmax:
                        pmax, pmax_t = prob, t_now
                    new_stage = sm.update(prob)
                    history.append((read_idx, prob, new_stage))
                    if trace:
                        trace.writerow([f"{t_now:.3f}", read_idx, f"{prob:.4f}", new_stage])
                    if new_stage != stage:
                        transitions.append((read_idx, stage, new_stage, prob))
                        transition_times.append(t_now)
                        print(f"[{t_now:6.2f}초 / 프레임 {read_idx}] {stage} -> {new_stage}  (낙상 확률 {prob:.2f})")
                        if log:
                            log.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), f"{t_now:.2f}", read_idx, new_stage, f"{prob:.3f}"])
                            log_f.flush()
                        if new_stage == "낙상" and RANK[stage] < RANK["낙상"]:
                            hold_until = t_now + HOLD_SECONDS
                            if args.beep and os.name == "nt":
                                import winsound
                                winsound.Beep(1200, 400)
                        stage = new_stage
                    elif new_stage == "낙상":
                        hold_until = t_now + HOLD_SECONDS

            shown = "낙상" if t_now <= hold_until else stage            # 낙상 판정 후 일정 시간은 경보 유지
            if evaluated:
                shown_hist.append((read_idx, shown))
            if shared is not None:                              # 대시보드로는 관절 좌표·단계·확률만 보냄 (영상은 보내지 않음)
                shared.update(None if filled else coords, aspect, shown, prob)

            if not args.no_display:
                now = time.time()
                inst = 1.0 / max(now - t_prev, 1e-6)
                fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
                t_prev = now
                disp = frame.copy()
                if results.pose_landmarks:
                    draw_skeleton(disp, results)
                if mirror:
                    disp = cv2.flip(disp, 1)
                color = COLORS[shown]
                cv2.rectangle(disp, (0, 0), (disp.shape[1], 46), (30, 30, 30), -1)
                cv2.rectangle(disp, (0, 0), (10, 46), color, -1)
                # 낙상 확률 막대 + 단계별 문턱값 눈금
                bar_w = disp.shape[1] - 20
                y0 = disp.shape[0] - 24
                cv2.rectangle(disp, (10, y0), (10 + bar_w, y0 + 14), (60, 60, 60), -1)
                cv2.rectangle(disp, (10, y0), (10 + int(bar_w * prob), y0 + 14), color, -1)
                for _, thr, _ in STAGES:
                    cv2.line(disp, (10 + int(bar_w * thr), y0 - 4), (10 + int(bar_w * thr), y0 + 18), (255, 255, 255), 1)
                held = shown == "낙상" and stage != "낙상"
                low = (not is_file) and 0 < fps < 15            # 웹캠에서 처리가 느리면 0.5초 동안의 움직임을 촘촘히 못 봄
                if font is not None:
                    label = shown + (" (경보 유지)" if held else "")
                    info = f"확률 {prob:.2f}   FPS {fps:.0f}" + ("   [FPS가 낮아 정확도가 떨어집니다]" if low else "")
                else:                                           # 한글 폰트가 없으면 영문으로 표시
                    label = EN[shown] + (" (HOLD)" if held else "")
                    info = f"prob {prob:.2f}  FPS {fps:.0f}" + ("  [LOW FPS]" if low else "")
                draw_texts(disp, [(label, (18, 6), color), (info, (18, y0 - 30), (255, 255, 255))], font)
                cv2.imshow("Fall Detection", disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    hold_until = -1.0

    except KeyboardInterrupt:
        print("\n사용자가 중단했습니다 (Ctrl+C). 지금까지의 결과를 요약합니다.")

    cap.release()
    pose.close()
    if log_f:
        log_f.close()
    if trace_f:
        trace_f.close()
    if not args.no_display:
        cv2.destroyAllWindows()

    worst = max((s for _, _, s in history), key=lambda s: RANK[s], default=NORMAL)
    print(f"\n처리한 프레임 {n_used}개 ({t_now:.1f}초 분량) / 판정 {len(history)}회 / 단계 변화 {len(transitions)}회 / 가장 높았던 단계: {worst}")
    if history:
        probs = np.array([p for _, p, _ in history])
        print(f"낙상 확률: 최댓값 {pmax:.2f} ({pmax_t:.1f}초) / 0.5 이상이었던 시간 비율 {np.mean(probs >= 0.5):.1%} "
              f"/ 문턱값 {', '.join(str(t) for _, t, _ in STAGES)}")
    return {"history": history, "transitions": transitions, "transition_times": transition_times, "pmax": (pmax, pmax_t),
            "shown": shown_hist, "frames": n_used, "worst": worst}


def parse(argv=None):
    ap = argparse.ArgumentParser(description="실시간 낙상 감지 (몸 기준 좌표 + LSTM)")
    ap.add_argument("source", nargs="?", default=None, help="웹캠 번호(기본 0) 또는 영상 파일 경로")
    ap.add_argument("--weights", default=None, help="lstm_weights.npz 경로")
    ap.add_argument("--no-display", action="store_true", help="화면 없이 실행")
    ap.add_argument("--no-mirror", action="store_true", help="웹캠 화면을 좌우 반전하지 않음")
    ap.add_argument("--log", default=None, help="단계가 바뀔 때마다 기록할 CSV 파일")
    ap.add_argument("--beep", action="store_true", help="낙상 판정 시 경고음 (윈도우)")
    ap.add_argument("--trace", default=None, help="판정마다 낙상 확률을 기록할 CSV 파일 (문턱값을 바꿨을 때를 따로 계산해 보는 용도)")
    ap.add_argument("--serve", nargs="?", const=8000, type=int, default=None, help="간호사·보호자 대시보드 웹 서버 실행 (포트, 기본 8000)")
    ap.add_argument("--place", default="[설치 장소 입력]", help="대시보드에 표시할 설치 장소")
    ap.add_argument("--bias-max", type=float, default=0.15, help="고위험군 보정의 최대 크기: 낙상위험 문턱값(0.85)을 최대 이만큼 낮춤 (기본 0.15, 0이면 보정 없음)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
