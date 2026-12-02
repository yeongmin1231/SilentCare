"""
pose_norm.py
MediaPipe 관절 좌표(화면 기준 x, y)를 '몸 기준 좌표'로 바꾸는 함수.
학습 데이터 변환, 평가, 나중의 실시간 스크립트가 모두 이 함수를 똑같이 써야 결과가 일치합니다.

변환 규칙 (30프레임 윈도우 하나마다)
  1) 가로 좌표에 화면 가로/세로 비율을 곱함 -> x, y가 같은 단위가 됨
     (MediaPipe 좌표는 가로·세로를 각각 0~1로 정규화해서, 화면 비율이 다르면 몸이 찌그러져 보임)
  2) 윈도우에서 사람이 처음 잡힌 프레임의 '엉덩이 중심'을 원점으로 이동 -> 화면 안의 위치 영향 제거
  3) 윈도우 동안의 '몸통 길이(어깨 중심~엉덩이 중심)' 중앙값으로 나눔 -> 카메라와의 거리(크기) 영향 제거
  -> 윈도우 안에서의 움직임(몇 몸통 길이만큼 내려갔는지, 자세가 어떻게 변하는지)은 그대로 남음
  사람이 안 잡혀 0으로 채워진 프레임은 변환 후에도 0으로 유지

입력/출력 모양: (윈도우 수, 30, 66) -> (윈도우 수, 30, 66)   (66 = 관절 33개 x [x, y])
"""

import warnings

import numpy as np

L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 11, 12, 23, 24
TRAIN_ASPECT = 16 / 9     # 학습 영상(3840x2160)의 가로/세로 비율. 웹캠에서는 실제 해상도 비율을 넘길 것
MIN_SCALE = 0.02          # 몸통 길이가 너무 작게 잡힐 때(인식 오류 등) 값이 폭주하지 않게 하는 하한


def _normalize_chunk(X, aspect):
    n, t, _ = X.shape
    P = X.reshape(n, t, 33, 2).astype(np.float64)
    present = X.any(axis=2)                                   # (n, t) 사람이 잡힌 프레임

    P[..., 0] *= aspect
    hip = (P[:, :, L_HIP] + P[:, :, R_HIP]) / 2               # (n, t, 2)
    sho = (P[:, :, L_SHOULDER] + P[:, :, R_SHOULDER]) / 2

    first = np.argmax(present, axis=1)                        # 윈도우에서 처음 잡힌 프레임
    origin = hip[np.arange(n), first]                         # (n, 2)

    torso = np.linalg.norm(sho - hip, axis=2)                 # (n, t)
    torso = np.where(present & (torso > 1e-3), torso, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scale = np.nanmedian(torso, axis=1)                   # (n,)
    raw_scale = np.where(np.isnan(scale), MIN_SCALE, scale)
    scale = np.maximum(raw_scale, MIN_SCALE)

    out = (P - origin[:, None, None, :]) / scale[:, None, None, None]
    out = out * present[:, :, None, None]                     # 안 잡힌 프레임은 0 유지
    return out.reshape(n, t, 66).astype(np.float32), raw_scale


def normalize_windows(X, aspect=TRAIN_ASPECT, chunk=4096, return_scale=False):
    """X: (N, 30, 66) 또는 (30, 66) -> 같은 모양의 float32 (몸 기준 좌표)"""
    X = np.asarray(X, dtype=np.float32)
    single = X.ndim == 2
    if single:
        X = X[None]
    if X.ndim != 3 or X.shape[2] != 66:
        raise ValueError(f"입력 모양이 (N, 30, 66)이어야 합니다: {X.shape}")

    outs, scales = [], []
    for i in range(0, len(X), chunk):                         # 메모리 절약을 위해 나눠서 처리
        o, s = _normalize_chunk(X[i:i + chunk], aspect)
        outs.append(o)
        scales.append(s)
    out = np.concatenate(outs)
    scale = np.concatenate(scales)
    if single:
        out = out[0]
    return (out, scale) if return_scale else out
