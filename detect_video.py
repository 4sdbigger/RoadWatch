"""Run: python detect_video.py test.mp4
Uses the existing ultralytics environment and local RDD2022 weights.
Tracks every frame with BoT-SORT. --interval controls debug screenshots only.
events/ keeps one best screenshot per track; detections.json includes track counts.
Track IDs are estimates, not guaranteed unique physical road defects.
Try --no-fuse-score to match by geometry without the confidence-score penalty.
frame_tracks.jsonl records tracker output for every frame, including empty frames.
--relink-window START:END optionally merges fragmented tracks within a verified
fixed-camera shot. deduplicated_events/ has one screenshot per confirmed event.
"""
import argparse
import json
import math
import shutil
from copy import deepcopy
import tempfile
from collections import Counter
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


def update_event(events, track_id, detection):
    """Count an ID once, retaining its highest-confidence observation."""
    event = events.get(track_id)
    better = event is None or detection['confidence'] > event['best']['confidence']
    if event is None:
        event = events[track_id] = dict(
            track_id=track_id, first_seen_seconds=detection['timestamp_seconds'],
            observations=0, first=detection.copy(), best=detection.copy(),
            screenshot=f'events/track_{track_id:06d}.jpg')
    event['observations'] += 1
    event['last_seen_seconds'] = detection['timestamp_seconds']
    event['last'] = detection.copy()
    if better:
        event['best'] = detection.copy()
    return event, better


def parse_window(value):
    try:
        start, end = map(float, value.split(':'))
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError
        return start, end
    except ValueError:
        raise argparse.ArgumentTypeError('Use START:END in seconds, e.g. 3.7:5.4')


def box_iou(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: max(0, x[2] - x[0]) * max(0, x[3] - x[1])
    union = area(a) + area(b) - overlap
    return overlap / union if union > 0 else 0.0


def relink_events(events, windows, max_gap=1.0, min_iou=0.7):
    """Conservative offline association inside explicitly selected static shots.

    ponytail: image coordinates only; moving-camera footage needs motion-aware
    association. Never enable a window spanning camera movement or a scene cut.
    Original tracks remain unchanged. Ambiguous matches are left separate.
    """
    tracks = sorted(events.values(), key=lambda e: (e['first_seen_seconds'], e['track_id']))
    candidates = []
    for a in tracks:
        for b in tracks:
            gap = b['first_seen_seconds'] - a['last_seen_seconds']
            if not 0 < gap <= max_gap:
                continue  # Whole observed lifetimes must not overlap.
            if not any(start <= a['first_seen_seconds'] and b['last_seen_seconds'] <= end
                       for start, end in windows):
                continue
            # Do not associate tracks whose endpoint categories are unstable.
            if len({e[k]['category'] for e in (a, b) for k in ('first', 'last', 'best')}) != 1:
                continue
            # Within a static shot, the best observation avoids a distorted
            # last box caused by partial occlusion immediately before loss.
            score = box_iou(a['best']['bbox_xyxy'], b['best']['bbox_xyxy'])
            if score >= min_iou:
                candidates.append((a['track_id'], b['track_id'], gap, score))
    outgoing = Counter(a for a, b, gap, score in candidates)
    incoming = Counter(b for a, b, gap, score in candidates)
    links = {b: (a, gap, score) for a, b, gap, score in candidates
             if outgoing[a] == 1 and incoming[b] == 1}
    groups, owners, audit = {}, {}, []
    for track in tracks:
        raw_id = track['track_id']
        if raw_id not in links:
            owners[raw_id] = raw_id
            groups[raw_id] = deepcopy(track)
            groups[raw_id]['source_track_ids'] = [raw_id]
            continue
        previous, gap, score = links[raw_id]
        owner = owners[previous]
        owners[raw_id] = owner
        group = groups[owner]
        group['source_track_ids'].append(raw_id)
        group['observations'] += track['observations']
        group['last_seen_seconds'] = track['last_seen_seconds']
        group['last'] = deepcopy(track['last'])
        if track['best']['confidence'] > group['best']['confidence']:
            group['best'] = deepcopy(track['best'])
            group['screenshot'] = track['screenshot']
        audit.append(dict(from_track_id=previous, to_track_id=raw_id,
                          event_id=owner, gap_seconds=round(gap, 3), iou=round(score, 4)))
    return list(groups.values()), audit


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
    assert len(list(sample_frames(Capture(), CV, 0))) == 61
    events = {}
    for timestamp, confidence in [(0, 0.5), (1, 0.8), (2, 0.6)]:
        update_event(events, 7, dict(timestamp_seconds=timestamp, confidence=confidence))
    update_event(events, 8, dict(timestamp_seconds=2, confidence=0.7))
    assert len(events) == 2
    assert events[7]['observations'] == 3
    assert events[7]['best']['timestamp_seconds'] == 1
    assert events[7]['last_seen_seconds'] == 2
    assert sum(e['observations'] >= 3 for e in events.values()) == 1
    tracks = {}
    def observation(track_id, timestamp, box=None, category='pothole'):
        update_event(tracks, track_id, dict(timestamp_seconds=timestamp,
                     confidence=0.8, category=category,
                     bbox_xyxy=box or [10, 10, 30, 30]))
    observation(3, 0.2)
    observation(3, 0.4)
    observation(5, 1.0)
    observation(5, 1.2)
    merged, audit = relink_events(tracks, [(0, 2)])
    assert len(merged) == 1 and merged[0]['source_track_ids'] == [3, 5]
    assert merged[0]['observations'] == 4 and len(audit) == 1
    assert len(tracks) == 2 and tracks[3]['observations'] == 2  # Preserve raw data.
    assert len(relink_events(tracks, [])[0]) == 2
    assert len(relink_events(tracks, [(0, 0.5), (0.9, 2)])[0]) == 2
    assert len(relink_events(tracks, [(0, 2)], max_gap=0.3)[0]) == 2
    observation(3, 1.05)  # Coexisting tracks cannot be joined.
    assert len(relink_events(tracks, [(0, 2)])[0]) == 2
    tracks = {}
    observation(1, 0.2)
    observation(2, 0.2)
    observation(3, 0.8)  # Two plausible predecessors: refuse both.
    assert not relink_events(tracks, [(0, 2)])[1]
    tracks = {}
    observation(1, 0.2)
    observation(2, 0.8, category='alligator_crack')
    observation(3, 0.8, box=[100, 100, 120, 120])
    assert not relink_events(tracks, [(0, 2)])[1]
    print('Sampling, timestamps, ID counting and best observation: OK')
    print('Static-shot relinking, ambiguity, overlap, gap, category and window guards: OK')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', nargs='?')
    parser.add_argument('--model', default='yolov8s_seed0_best.pt')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--interval', type=float, default=0.5,
                        help='Debug screenshot interval in seconds; tracking uses EVERY frame.')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--iou', type=float, default=0.3)
    parser.add_argument('--device', default='cpu', help='cpu, or 0 for a supported CUDA GPU')
    parser.add_argument('--min-hits', type=int, default=3,
                        help='Minimum observed frames before a track is counted (default: 3).')
    parser.add_argument('--no-fuse-score', action='store_true',
                        help='Experimental: disable confidence weighting in tracker matching.')
    parser.add_argument('--track-buffer', type=int,
                        help='Optional lost-track retention in frames; omit to keep installed default.')
    parser.add_argument('--gmc-method', choices=['none', 'sparseOptFlow', 'orb', 'sift', 'ecc'],
                        help='Optional camera-motion compensation override. Try none for fixed-camera clips.')
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--relink-window', type=parse_window, action='append', default=[],
                        help='Opt-in static-camera shot START:END seconds; repeat for separate shots. '
                             'Must not contain cuts, pans, zooms or driving-camera movement.')
    parser.add_argument('--relink-gap', type=float, default=1.0)
    parser.add_argument('--relink-iou', type=float, default=0.7)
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
    if args.imgsz <= 0 or args.min_hits <= 0 or not 0 < args.iou <= 1:
        parser.error('--imgsz and --min-hits must be positive; --iou must be in (0, 1]')
    if args.track_buffer is not None and args.track_buffer <= 0:
        parser.error('--track-buffer must be positive')
    if not math.isfinite(args.relink_gap) or args.relink_gap <= 0 or not 0 < args.relink_iou <= 1:
        parser.error('--relink-gap must be positive; --relink-iou must be in (0, 1]')

    import cv2
    import yaml
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.utils.checks import check_yaml

    # Use this installation's complete config to preserve version-specific fields.
    with open(check_yaml('botsort.yaml'), encoding='utf-8') as stream:
        tracker_config = yaml.safe_load(stream)
    if args.no_fuse_score:
        tracker_config['fuse_score'] = False
    if args.track_buffer is not None:
        tracker_config['track_buffer'] = args.track_buffer
    if args.gmc_method is not None:
        tracker_config['gmc_method'] = args.gmc_method

    model = YOLO(args.model)
    names = model.names
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        cap.release()
        raise ValueError('Cannot open video.')
    root = Path('outputs')
    root.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='video_', dir=root))
    (out / 'events').mkdir()
    events = {}
    next_sample = 0.0
    report = dict(video=Path(args.video).name, model=Path(args.model).name,
                  confidence_threshold=args.conf, interval_seconds=args.interval,
                  imgsz=args.imgsz, iou=args.iou, tracker='botsort.yaml', min_hits=args.min_hits,
                  tracker_config=tracker_config, ultralytics_version=ultralytics.__version__,
                  frame_log='frame_tracks.jsonl',
                  relink_config=dict(static_windows=args.relink_window,
                                     max_gap=args.relink_gap, min_iou=args.relink_iou),
                  status='processing', processed_frames=0, sampled_frames=0, detections=[],
                  note='Counts are confirmed track IDs across all classes, not guaranteed unique physical defects. '
                       'Category uses the best-confidence observation. Lost tracks may receive new IDs. '
                       'detections contains sampled observations; events uses every frame. '
                       'frame_tracks.jsonl contains post-tracker output, not all raw detector predictions.')
    frame_log = None
    try:
        tracker_path = out / 'tracker_config.yaml'
        tracker_path.write_text(yaml.safe_dump(tracker_config), encoding='utf-8')
        frame_log = (out / 'frame_tracks.jsonl').open('w', encoding='utf-8')
        print(f"Tracker: fuse_score={tracker_config.get('fuse_score')}, "
              f"track_buffer={tracker_config.get('track_buffer')} frames, "
              f"gmc_method={tracker_config.get('gmc_method')}", flush=True)
        print('Tracking every frame; CPU processing may take a while.', flush=True)
        for index, timestamp, frame in sample_frames(cap, cv2, 0):
            result = model.track(frame, persist=True, tracker=str(tracker_path.resolve()),
                                 conf=args.conf, imgsz=args.imgsz, iou=args.iou,
                                 device=args.device, verbose=False)[0]
            sampled = timestamp + 1e-6 >= next_sample
            screenshot = f'frame_{index:06d}.jpg'
            if sampled and not cv2.imwrite(str(out / screenshot), result.plot()):
                raise OSError(f'Could not save {screenshot}')
            frame_detections = []
            for box_index, box in enumerate(result.boxes):
                track_id = int(box.id.item()) if box.id is not None else None
                detection = dict(
                    frame_index=index, timestamp_seconds=round(timestamp, 3),
                    track_id=track_id,
                    category=str(names[int(box.cls.item())]),
                    confidence=float(box.conf.item()),
                    bbox_xyxy=[round(float(v), 2) for v in box.xyxy[0].tolist()],
                    screenshot=screenshot if sampled else None)
                frame_detections.append(detection)
                if sampled:
                    report['detections'].append(detection)
                # Unassigned detections must not be treated as one shared target.
                if track_id is None:
                    continue
                event, better = update_event(events, track_id, detection)
                if better:
                    event['best']['screenshot'] = event['screenshot']
                    if not cv2.imwrite(str(out / event['screenshot']), result[box_index].plot()):
                        raise OSError(f"Could not save {event['screenshot']}")
            frame_log.write(json.dumps(dict(frame_index=index,
                                           timestamp_seconds=round(timestamp, 3),
                                           detections=frame_detections), ensure_ascii=False) + '\n')
            report['processed_frames'] += 1
            if sampled:
                report['sampled_frames'] += 1
                next_sample = timestamp + args.interval
                count = sum(e['observations'] >= args.min_hits for e in events.values())
                print(f'{timestamp:6.2f}s | {len(result.boxes)} visible | {count} confirmed track(s)', flush=True)
        if report['processed_frames'] == 0:
            raise ValueError('No video frames could be decoded.')
        report['status'] = 'completed'
    except Exception as exc:
        report['status'] = 'failed'
        report['error'] = str(exc)
        raise
    finally:
        cap.release()
        if frame_log is not None:
            frame_log.close()
        for event in events.values():
            event['confirmed'] = event['observations'] >= args.min_hits
        report['events'] = list(events.values())
        counts = Counter(e['best']['category'] for e in events.values() if e['confirmed'])
        report['confirmed_track_counts'] = dict(counts)
        report['confirmed_tracks'] = sum(counts.values())
        merged, audit = relink_events(events, args.relink_window, args.relink_gap, args.relink_iou)
        for event in merged:
            event['confirmed'] = event['observations'] >= args.min_hits
        report['deduplicated_events'] = merged
        report['relink_audit'] = audit
        merged_counts = Counter(e['best']['category'] for e in merged if e['confirmed'])
        report['deduplicated_counts'] = dict(merged_counts)
        report['deduplicated_total'] = sum(merged_counts.values())
        (out / 'detections.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.relink_window:
        (out / 'deduplicated_events').mkdir()
        for event in merged:
            if event['confirmed']:
                shutil.copyfile(out / event['screenshot'], out / 'deduplicated_events' /
                                f"event_{event['track_id']:06d}.jpg")
    print(f'Complete. Results: {out.resolve()}')
    print(f'Confirmed tracks by category: {dict(counts)}')
    print(f'Total confirmed tracks: {sum(counts.values())}')
    print('events/: one best screenshot per ID, including unconfirmed short tracks.')
    print('Tracking reduces repetition but ID switches can still cause double counting.')
    if args.relink_window:
        print(f'Static-shot relinking: {audit}')
        print(f'Deduplicated event estimates: {dict(merged_counts)}; total={sum(merged_counts.values())}')
        print('deduplicated_events/: one screenshot per confirmed event; drawn IDs remain raw tracker IDs.')


if __name__ == '__main__':
    main()
