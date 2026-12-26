"""
Frame viewer for writing a ground-truth file: step through a video frame by frame, with the frame number on screen,
and mark the first and last frame of every pothole. Works on any video, including the *_tracked.mp4 that
video_track.py writes (so you can see where the tracker's boxes appear and disappear).

  python tools/frame_viewer.py --video "path/to/your_video.mp4" --out cityRoad_gt.csv

Keys (click on the video window first)
  space   play / pause           d  next frame        a  previous frame
  w       +10 frames             s  -10 frames        f  +50 frames        r  -50 frames
  n       mark START of a pothole (first frame where you can see it, even if tiny)
  e       mark END of that pothole (last frame where you can still see it)
  u       undo the last saved pothole
  q       save the CSV and quit
The CSV has the columns  id,start_frame,end_frame  and is read by tools/score_tracks.py.
"""
import argparse
import csv
import sys

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="ground_truth.csv")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.6, help="window size factor")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open video: {a.video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    pos, playing, start_mark, rows = max(0, a.start), False, None, []

    def read(p):
        cap.set(cv2.CAP_PROP_POS_FRAMES, p)
        ok, f = cap.read()
        return f if ok else None

    win = "frame viewer (q = save and quit)"
    while True:
        frame = read(pos)
        if frame is None:
            pos = max(0, min(pos, n - 1)); frame = read(pos)
            if frame is None:
                break
        h, w = frame.shape[:2]
        view = cv2.resize(frame, (int(w * a.scale), int(h * a.scale)))
        info = f"frame {pos}/{n - 1}   t={pos / fps:.2f}s   saved potholes: {len(rows)}   " + (f"START marked at {start_mark}" if start_mark is not None else "")
        cv2.putText(view, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(view, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.imshow(win, view)
        k = cv2.waitKey(int(1000 / fps) if playing else 0) & 0xFF
        if k == ord("q"):
            break
        elif k == ord(" "):
            playing = not playing
        elif k == ord("d"):
            pos += 1
        elif k == ord("a"):
            pos -= 1
        elif k == ord("w"):
            pos += 10
        elif k == ord("s"):
            pos -= 10
        elif k == ord("f"):
            pos += 50
        elif k == ord("r"):
            pos -= 50
        elif k == ord("n"):
            start_mark = pos
            print(f"start marked at frame {pos}")
        elif k == ord("e"):
            if start_mark is None:
                print("press n first to mark the start")
            elif pos < start_mark:
                print("end is before the start; move forward and press e again")
            else:
                rows.append((len(rows) + 1, start_mark, pos))
                print(f"saved pothole {len(rows)}: frames {start_mark}-{pos}")
                start_mark = None
        elif k == ord("u") and rows:
            print(f"removed pothole {rows.pop()[0]}")
        elif playing:
            pos += 1
        pos = max(0, min(pos, n - 1))
        if playing and pos >= n - 1:
            playing = False

    cap.release()
    cv2.destroyAllWindows()
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "start_frame", "end_frame"]); w.writerows(rows)
    print(f"Saved {len(rows)} potholes to {a.out}")


if __name__ == "__main__":
    main()
