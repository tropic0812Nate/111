import cv2
import numpy as np
import argparse
import time
import math
from datetime import datetime
from collections import deque


def snr_db_from_mean_std(mu: float, sigma: float) -> float:
    """SNR(dB) = 20*log10(mu/sigma)"""
    eps = 1e-12
    if sigma < eps or mu < eps:
        return float("-inf")
    return 20.0 * math.log10(mu / sigma)


def spatial_snr_db(gray_roi: np.ndarray) -> tuple[float, float, float]:
    """
    單張影像 ROI 的 SNR（空間法）：
      Signal = ROI mean
      Noise  = ROI std
    """
    roi_f = gray_roi.astype(np.float32)
    mu = float(np.mean(roi_f))
    sigma = float(np.std(roi_f, ddof=0))  # NumPy default = ddof=0
    return mu, sigma, snr_db_from_mean_std(mu, sigma)


def temporal_snr_db(roi_frames: list[np.ndarray]) -> tuple[float, float, float]:
    """
    多張 ROI 的 SNR（時間法 / 多幀統計）：
      對每個像素算 across-frame 的 std 當作 noise，再取平均
      signal 用 across-frame 的 mean 再取平均
    這個方法比直接對 “平均圖” 做 std 更像噪聲估計。
    """
    if len(roi_frames) < 2:
        return 0.0, 0.0, float("-inf")

    stack = np.stack(roi_frames, axis=0).astype(np.float32)  # (N,H,W)

    pixel_mean = stack.mean(axis=0)  # (H,W)
    pixel_std = stack.std(axis=0, ddof=0)  # (H,W)

    signal = float(pixel_mean.mean())
    noise = float(pixel_std.mean())

    return signal, noise, snr_db_from_mean_std(signal, noise)


def avg_frame_spatial_snr_db(roi_frames: list[np.ndarray]) -> tuple[float, float, float]:
    """
    多張平均後的 ROI，再用 “空間法 mean/std” 算一次 SNR。
    注意：ROI 內若有紋理/漸層，std 會被內容放大，這個值可能偏小。
    """
    if len(roi_frames) < 1:
        return 0.0, 0.0, float("-inf")

    avg = np.mean(np.stack(roi_frames, axis=0).astype(np.float32), axis=0)
    mu = float(avg.mean())
    sigma = float(avg.std(ddof=0))
    return mu, sigma, snr_db_from_mean_std(mu, sigma)


def best_worst_3x3(gray_roi: np.ndarray):
    """Find best/worst 3x3 block in ROI by SNR (mean/std) for current frame."""
    h, w = gray_roi.shape[:2]
    if h < 3 or w < 3:
        return None

    roi_f = gray_roi.astype(np.float32)
    mean = cv2.blur(roi_f, (3, 3))
    mean_sq = cv2.blur(roi_f * roi_f, (3, 3))
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(var)

    eps = 1e-12
    snr = np.full_like(mean, float("-inf"))
    mask = (mean > eps) & (std > eps)
    snr[mask] = 20.0 * np.log10(mean[mask] / std[mask])

    # Valid centers are [1:-1, 1:-1] -> top-left coords map to [0:h-3, 0:w-3]
    snr_valid = snr[1:-1, 1:-1]
    if snr_valid.size == 0:
        return None

    best_idx = int(np.argmax(snr_valid))
    worst_idx = int(np.argmin(snr_valid))
    best_y, best_x = np.unravel_index(best_idx, snr_valid.shape)
    worst_y, worst_x = np.unravel_index(worst_idx, snr_valid.shape)

    byc, bxc = best_y + 1, best_x + 1
    wyc, wxc = worst_y + 1, worst_x + 1

    best = (best_x, best_y, float(mean[byc, bxc]), float(std[byc, bxc]), float(snr[byc, bxc]))
    worst = (worst_x, worst_y, float(mean[wyc, wxc]), float(std[wyc, wxc]), float(snr[wyc, wxc]))
    return best, worst


def to_gray(frame_bgr: np.ndarray) -> np.ndarray:
    """轉成灰階（用亮度計算比較直覺）"""
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def draw_overlay(frame: np.ndarray, lines: list[str], org=(10, 25)):
    """在畫面上疊文字"""
    x, y = org
    for i, text in enumerate(lines):
        yy = y + i * 22
        cv2.putText(frame, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)


def save_images(frame: np.ndarray, show: np.ndarray):
    """Save original and overlay images with timestamped filenames."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_path = f"snr_roi_raw_{ts}.png"
    overlay_path = f"snr_roi_overlay_{ts}.png"
    cv2.imwrite(raw_path, frame)
    cv2.imwrite(overlay_path, show)


def avg_frame_from_buffer(frames: list[np.ndarray]) -> np.ndarray:
    if not frames:
        return None
    avg = np.mean(np.stack(frames, axis=0).astype(np.float32), axis=0)
    return np.clip(avg, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="RTSP + ROI SNR(dB) with averaged frames")
    parser.add_argument("--rtsp", required=True, help='RTSP url, e.g. "rtsp://user:pass@ip:554/stream1"')
    parser.add_argument("--avg", type=int, default=8, help="number of frames for averaging (default=8)")
    parser.add_argument("--resize", type=int, default=0, help="resize width (0 = no resize). ex: 1280")
    parser.add_argument("--show_fps", action="store_true", help="show FPS")
    parser.add_argument("--save_snr", type=float, default=None, help="auto-save when avg-frame SNR > this value")
    args = parser.parse_args()

    avg_n = max(1, int(args.avg))
    roi_rect = None  # (x, y, w, h)

    # --- Open RTSP ---
    cap = cv2.VideoCapture(args.rtsp, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        print("[ERROR] Cannot open RTSP stream.")
        return

    # 嘗試降低延遲（不保證每台都有效）
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass

    win_name = "RTSP SNR ROI"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    frame_buf = deque(maxlen=avg_n)
    save_count = 0

    last_t = time.time()
    fps = 0.0

    print("Controls:")
    print("  r : select ROI (drag rectangle)")
    print("  c : clear ROI")
    print("  [ : decrease avg frames")
    print("  ] : increase avg frames")
    print("  s : save original and ROI result images")
    print("  q / ESC : quit")

    while True:
        ret, frame = cap.read()
        

        if not ret or frame is None:
            # 簡單重連策略
            cv2.putText(np.zeros((240, 640, 3), dtype=np.uint8),
                        "Reconnecting...", (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            cap.release()
            time.sleep(0.5)
            cap = cv2.VideoCapture(args.rtsp, cv2.CAP_FFMPEG)
            continue

        if args.resize and args.resize > 0:
            h, w = frame.shape[:2]
            new_w = int(args.resize)
            new_h = int(h * (new_w / w))
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # FPS
        now = time.time()
        dt = now - last_t
        last_t = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        show = frame.copy()
        frame_buf.append(show.copy())
        avg_frame = avg_frame_from_buffer(list(frame_buf))

        # ROI 計算
        if roi_rect is not None:
            x, y, w, h = roi_rect
            x2, y2 = x + w, y + h
            H, W = show.shape[:2]
            x = max(0, min(x, W - 1))
            y = max(0, min(y, H - 1))
            x2 = max(1, min(x2, W))
            y2 = max(1, min(y2, H))

            roi_bgr = avg_frame[y:y2, x:x2] if avg_frame is not None else show[y:y2, x:x2]
            gray = to_gray(roi_bgr)

            # 1) 單張空間 SNR
            mu1, sig1, snr1 = spatial_snr_db(gray)

            bw = best_worst_3x3(gray)
            if bw is not None:
                (bx, by, bmu, bstd, bsnr), (wx, wy, wmu, wstd, wsnr) = bw
                cv2.rectangle(show, (x + bx, y + by), (x + bx + 3, y + by + 3), (0, 255, 0), 1)
                cv2.rectangle(show, (x + wx, y + wy), (x + wx + 3, y + wy + 3), (0, 0, 255), 1)

            # 畫 ROI 框
            cv2.rectangle(show, (x, y), (x2, y2), (0, 255, 0), 2)

            lines = [
                f"ROI: x={x}, y={y}, w={x2-x}, h={y2-y}",
                f"Avg-frame Spatial: mean={mu1:.2f}, std={sig1:.2f}, SNR={snr1:.2f} dB",
                f"Avg frames N = {avg_n} (buffer={len(frame_buf)})",
            ]

            #if bw is not None:
            #    lines.insert(4, f"Best 3x3: x={x+bx}, y={y+by}, mean={bmu:.2f}, std={bstd:.2f}, SNR={bsnr:.2f} dB")
            #    lines.insert(5, f"Worst 3x3: x={x+wx}, y={y+wy}, mean={wmu:.2f}, std={wstd:.2f}, SNR={wsnr:.2f} dB")

            if args.show_fps:
                lines.insert(0, f"FPS: {fps:.1f}")

            draw_overlay(show, lines)

            if args.save_snr is not None and snr1 > args.save_snr and save_count < 3:
                save_images(frame, show)
                save_count += 1

        else:
            lines = ["Press 'r' to select ROI, 'q' to quit."]
            if args.show_fps:
                lines.insert(0, f"FPS: {fps:.1f}")
            draw_overlay(show, lines)

        cv2.imshow(win_name, show)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):  # q 或 ESC：離開程式
            break

        elif key == ord('r'):
            # r：用滑鼠拖拉選取 ROI（會暫停一下畫面）
            tmp = frame.copy()
            rect = cv2.selectROI(win_name, tmp, fromCenter=False, showCrosshair=True)
            x, y, w, h = rect
            if w > 0 and h > 0:
                roi_rect = (int(x), int(y), int(w), int(h))
            else:
                roi_rect = None

        elif key == ord('c'):
            # c：清除 ROI
            roi_rect = None

        elif key == ord('['):
            # [：減少平均的影格數
            avg_n = max(1, avg_n - 1)
            frame_buf = deque(list(frame_buf), maxlen=avg_n)

        elif key == ord(']'):
            # ]：增加平均的影格數
            avg_n = min(300, avg_n + 1)
            frame_buf = deque(list(frame_buf), maxlen=avg_n)

        elif key == ord('s'):
            # s：儲存兩張圖片（原始畫面 / ROI+計算結果畫面）
            save_images(frame, show)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
