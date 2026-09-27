"""Run: python detect_video.py test.mp4
Uses the existing ultralytics environment and local RDD2022 weights.
Outputs sampled-frame screenshots and detections.json; no event deduplication.
"""
import argparse
import json
import math
import tempfile
from pathlib import Path


def sample_frames(cap, cv2, interval):
    next_time = 0.0
    previous = -1.0
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(timestamp) or timestamp < 0 or (index and timestamp <= previous):
            raise ValueError('Video timestamps are unavailable or not increasing.')
        previous = timestamp
        if timestamp + 1e-6 >= next_time:
            yield index, timestamp, frame
            next_time = timestamp + interval
        index += 1


def self_test():
    class CV:
        CAP_PROP_POS_MSEC = 0
    class Capture:
        i = -1
        def read(self):
            self.i += 1
            return self.i < 61, self.i
        def get(self, key):
            return self.i * 1000 / 30
    samples = list(sample_frames(Capture(), CV, 0.5))
    assert [x[0] for x in samples] == [0, 15, 30, 45, 60]
    assert [round(x[1], 1) for x in samples] == [0, 0.5, 1, 1.5, 2]
    print('Sampling and timestamps: OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', nargs='?')
    parser.add_argument('--model', default='yolov8s_seed0_best.pt')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--interval', type=float, default=0.5)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.video or not Path(args.video).is_file():
        parser.error('Provide an existing video file, e.g. test.mp4')
    if not Path(args.model).is_file():
        parser.error('Model file missing: place the downloaded .pt file in this folder.')
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error('--interval must be positive')
    if not 0 < args.conf <= 1:
        parser.error('--conf must be greater than 0 and at most 1')

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.model)
    names = model.names
    items = names.items() if isinstance(names, dict) else enumerate(names)
    classes = [i for i, name in items if str(name).lower() in ('pothole', 'd40')]
    if not classes:
        raise ValueError(f'No pothole class found: {names}')
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        cap.release()
        raise ValueError('Cannot open video.')
    root = Path('outputs')
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='video_', dir=root))
    report = dict(video=Path(args.video).name, model=Path(args.model).name,
                  confidence_threshold=args.conf, interval_seconds=args.interval,
                  status='processing', sampled_frames=0, detections=[],
                  note='Frame detections, NOT unique pothole counts. No tracking/deduplication.')
    try:
        # ponytail: sample every 0.5 seconds; lower interval if short-lived targets are missed.
        for index, timestamp, frame in sample_frames(cap, cv2, args.interval):
            result = model(frame, conf=args.conf, device='cpu', verbose=False)[0]
            screenshot = f'frame_{index:06d}.jpg'
            # Keep every sampled frame, including no-detection frames, for inspection.
            if not cv2.imwrite(str(out / screenshot), result.plot()):
                raise OSError(f'Could not save {screenshot}')
            for box in result.boxes:
                report['detections'].append(dict(
                    frame_index=index, timestamp_seconds=round(timestamp, 3),
                    category=str(names[int(box.cls.item())]),
                    confidence=round(float(box.conf.item()), 4),
                    bbox_xyxy=[round(float(v), 2) for v in box.xyxy[0].tolist()],
                    screenshot=screenshot))
            report['sampled_frames'] += 1
            print(f'{timestamp:6.2f}s | {len(result.boxes)} candidate(s)', flush=True)
        if report['sampled_frames'] == 0:
            raise ValueError('No video frames could be decoded.')
        report['status'] = 'completed'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        raise
    finally:
        cap.release()
        (out / 'detections.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Complete. Results: {out.resolve()}')
    print('Detections are per frame; repeated appearances are not unique potholes.')


if __name__ == '__main__':
    main()
