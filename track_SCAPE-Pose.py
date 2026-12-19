#!/usr/bin/env python3
"""SCAPE-Pose showcase: one tracking pass per clip, three synchronized videos and raw CSVs."""
import argparse
from collections import defaultdict, deque
import colorsys
from contextlib import ExitStack
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_FFMPEG = Path('ffmpeg')
KEYPOINTS = ('nose', 'ear_midpoint', 'tail_base')
MODES = ('01_nose_trajectory', '02_head_orientation', '03_body_posture')
COLUMNS = ['frame_id', 'time_s', 'source_time_s', 'track_id', 'class_id', 'class_name',
           'box_conf', 'x1', 'y1', 'x2', 'y2']
for name in KEYPOINTS:
    COLUMNS.extend([name + '_x', name + '_y', name + '_conf'])


def bgr(hex_color):
    """Hex RGB -> OpenCV BGR."""
    return tuple(int(hex_color[i:i + 2], 16) for i in (4, 2, 0))


# Saturated YOLO-style identity colors for boxes, labels and nose trails.
ID_PALETTE = tuple(map(bgr, ('2457F5', '009C58', 'D94C35', '9748C8', '008DA4',
                             'C07900', 'CA3A82', '63871B', '366DC0', '874EAC',
                             'B66338', '008A81')))
UNTRACKED = bgr('606E7C')
LABEL_TEXT = (255, 255, 255)
NOSE = bgr('FF9B50')
EAR = bgr('FFE477')
TAIL = bgr('69DDF1')
POINT_COLORS = (NOSE, EAR, TAIL)
HEAD_LINE = NOSE
BODY_LINE = TAIL


def identity_color(track_id):
    if track_id is None:
        return UNTRACKED
    index = max(0, track_id - 1)
    if index < len(ID_PALETTE):
        return ID_PALETTE[index]
    # Deterministic extra hues if the tracker creates new IDs.
    hue = (index * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.76, 0.83)
    return (round(b * 255), round(g * 255), round(r * 255))


def save_json(path, value):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def number(value):
    value = float(value)
    return round(value, 6) if math.isfinite(value) else ''


def array(tensor):
    return tensor.detach().cpu().numpy()


def extract_detections(result, frame_id, fps, source_time):
    """Extract once; keep model/tracker data in the same CSV format as the old script."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return [], []
    xyxy, confidence, classes = array(boxes.xyxy), array(boxes.conf), array(boxes.cls)
    ids = array(boxes.id) if boxes.id is not None else None
    keypoints = array(result.keypoints.data) if result.keypoints is not None else None
    if keypoints is not None and (keypoints.ndim != 3 or
                                  keypoints.shape != (len(boxes), 3, 3)):
        raise ValueError(f'Expected three x/y/conf keypoints per detection; got {keypoints.shape}')
    rows, detections = [], []
    for i in range(len(boxes)):
        class_id = int(classes[i])
        names = result.names
        name = names.get(class_id, str(class_id)) if isinstance(names, dict) else names[class_id]
        track_id = int(ids[i]) if ids is not None and math.isfinite(float(ids[i])) else None
        row = [frame_id, number((frame_id - 1) / fps), source_time,
               track_id if track_id is not None else '', class_id, name,
               number(confidence[i]), *[number(v) for v in xyxy[i]]]
        animal = keypoints[i] if keypoints is not None else None
        for j in range(3):
            if animal is None:
                row.extend(['', '', ''])
            else:
                row.extend(number(v) for v in animal[j])
        rows.append(row)
        detections.append((track_id, xyxy[i], float(confidence[i]), animal, str(name)))
    return rows, detections


class ShowcaseRenderer:
    def __init__(self, cv2, width, height, fps, args):
        self.cv2 = cv2
        self.w, self.h = width, height
        # Reference sizes are for a video whose shorter edge is ~840 pixels.
        self.scale = max(0.7, min(width, height) / 840.0) * args.visual_scale
        self.box_width = self.px(3, 2)
        self.line_width = self.px(3, 2)
        self.trail_width = self.px(3, 2)
        self.dot_radius = self.px(5, 3)
        self.nose_radius = self.px(8, 5)
        self.font_scale = max(0.35, 0.45 * self.scale)
        self.font_width = self.px(1, 1)
        self.kpt_conf = args.kpt_conf
        self.trail_seconds = args.trail_seconds
        self.show_confidence = args.show_confidence
        self.fps = fps
        # Stores only real, visible nose observations; no ID/coordinate interpolation.
        self.histories = defaultdict(deque)

    def px(self, value, minimum=1):
        return max(minimum, int(round(value * self.scale)))

    def visible_point(self, point):
        if point is None:
            return None
        x, y, confidence = map(float, point)
        if not all(map(math.isfinite, (x, y, confidence))) or confidence < self.kpt_conf:
            return None
        # Some pose implementations mask invalid coordinates to (0, 0).
        if (x == 0 and y == 0) or not (0 <= x < self.w and 0 <= y < self.h):
            return None
        return (min(self.w - 1, round(x)), min(self.h - 1, round(y)))

    def box_coordinates(self, box):
        if not all(math.isfinite(float(x)) for x in box):
            return None
        x1, y1, x2, y2 = [int(round(float(x))) for x in box]
        x1, x2 = max(0, x1), min(self.w - 1, x2)
        y1, y2 = max(0, y1), min(self.h - 1, y2)
        return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None

    def update_histories(self, animals, frame_id):
        # Keep the latest trail_seconds of observations, even when a mouse disappears.
        for track_id, _, _, points, _ in animals:
            if track_id is not None and points[0] is not None:
                history = self.histories[track_id]
                if not history or history[-1][0] != frame_id:
                    history.append((frame_id, points[0]))
        for track_id in list(self.histories):
            history = self.histories[track_id]
            while history and (frame_id - history[0][0]) / self.fps >= self.trail_seconds:
                history.popleft()
            if not history:
                del self.histories[track_id]

    def fade_segment(self, frame, a, b, color, alpha):
        """Blend a small ROI only; avoid allocating a full-frame overlay per line."""
        if a == b or alpha <= 0:
            return
        cv = self.cv2
        margin = self.trail_width + 3
        x0, y0 = max(0, min(a[0], b[0]) - margin), max(0, min(a[1], b[1]) - margin)
        x1 = min(self.w, max(a[0], b[0]) + margin + 1)
        y1 = min(self.h, max(a[1], b[1]) + margin + 1)
        if x1 <= x0 or y1 <= y0:
            return
        patch = frame[y0:y1, x0:x1]
        overlay = patch.copy()
        p, q = (a[0] - x0, a[1] - y0), (b[0] - x0, b[1] - y0)
        cv.line(overlay, p, q, color, self.trail_width, cv.LINE_AA)
        patch[:] = cv.addWeighted(overlay, alpha, patch, 1.0 - alpha, 0.0)

    def draw_trails(self, frame, frame_id):
        for track_id, history in self.histories.items():
            color = identity_color(track_id)
            previous = None
            for idx, point in history:
                # Never connect across a missing frame/keypoint or an absent track ID.
                if previous is not None and idx == previous[0] + 1:
                    age = (frame_id - idx) / self.fps
                    alpha = max(0.0, 1.0 - age / self.trail_seconds) ** 1.4
                    self.fade_segment(frame, previous[1], point, color, alpha)
                previous = (idx, point)

    def draw_box(self, frame, box, color):
        if box is None:
            return
        cv = self.cv2
        x1, y1, x2, y2 = box
        cv.rectangle(frame, (x1, y1), (x2, y2), color, self.box_width, cv.LINE_AA)

    def draw_label(self, frame, box, track_id, confidence, class_name):
        if box is None:
            return
        cv = self.cv2
        color = identity_color(track_id)
        font = cv.FONT_HERSHEY_SIMPLEX
        # Compact YOLO label: e.g. "id:1 mouse 0.91". Class name comes from the model.
        label = f'id:{track_id} {class_name}' if track_id is not None else class_name
        if self.show_confidence and math.isfinite(confidence):
            label += f' {confidence:.2f}'
        (tw, th), baseline = cv.getTextSize(label, font, self.font_scale, self.font_width)
        x1, y1, _, _ = box
        pad_x, pad_y = self.px(2), self.px(1)
        tag_w, tag_h = tw + 2 * pad_x, th + baseline + 2 * pad_y
        x = min(x1, max(0, self.w - tag_w - 1))
        # Touch the upper box border; place the label inside if the box is near the frame edge.
        y = y1 - tag_h
        if y < 0:
            y = min(y1, max(0, self.h - tag_h - 1))
        cv.rectangle(frame, (x, y), (min(self.w - 1, x + tag_w), min(self.h - 1, y + tag_h)), color, -1)
        cv.putText(frame, label, (x + pad_x, y + pad_y + th), font, self.font_scale,
                   LABEL_TEXT, self.font_width, cv.LINE_AA)

    def draw_point(self, frame, point, color, radius=None):
        if point is None:
            return
        cv = self.cv2
        radius = self.dot_radius if radius is None else radius
        cv.circle(frame, point, radius, color, -1, cv.LINE_AA)

    def draw_line(self, frame, a, b, color):
        if a is None or b is None:
            return
        cv = self.cv2
        cv.line(frame, a, b, color, self.line_width, cv.LINE_AA)

    def draw_heading(self, frame, ear, nose):
        if ear is None or nose is None:
            return False
        dx, dy = nose[0] - ear[0], nose[1] - ear[1]
        length = math.hypot(dx, dy)
        if length < self.px(6):
            return False
        # Arrow endpoint = the real nose. The vector is ear -> nose, not velocity.
        cv = self.cv2
        ux, uy = dx / length, dy / length
        head_len = min(self.px(13), length * 0.48)
        half_width = min(self.px(7), head_len * 0.60)
        base_x, base_y = nose[0] - head_len * ux, nose[1] - head_len * uy
        left = (round(base_x - uy * half_width), round(base_y + ux * half_width))
        right = (round(base_x + uy * half_width), round(base_y - ux * half_width))
        polygon = np.array([nose, left, right], dtype=np.int32)
        self.draw_line(frame, ear, (round(base_x), round(base_y)), HEAD_LINE)
        cv.fillConvexPoly(frame, polygon, HEAD_LINE, cv.LINE_AA)
        return True

    def render(self, frame, detections, frame_id):
        """The same detections and IDs are rendered on three independent frame copies."""
        animals = []
        for track_id, box, confidence, animal, class_name in detections:
            points = tuple(self.visible_point(p) for p in animal) if animal is not None else (None, None, None)
            animals.append((track_id, self.box_coordinates(box), confidence, points, class_name))
        self.update_histories(animals, frame_id)
        for mode in MODES:
            annotated = frame.copy()
            if mode == MODES[0]:
                self.draw_trails(annotated, frame_id)
            for track_id, box, _, _, _ in animals:
                self.draw_box(annotated, box, identity_color(track_id))
            for _, _, _, (nose, ear, tail), _ in animals:
                if mode == MODES[0]:
                    self.draw_point(annotated, ear, EAR)
                    self.draw_point(annotated, tail, TAIL)
                    self.draw_point(annotated, nose, NOSE, self.nose_radius)
                elif mode == MODES[1]:
                    drawn = self.draw_heading(annotated, ear, nose)
                    self.draw_point(annotated, ear, EAR)
                    self.draw_point(annotated, tail, TAIL)
                    # A filled arrowhead marks the nose when the orientation is defined.
                    if not drawn:
                        self.draw_point(annotated, nose, NOSE)
                else:
                    self.draw_line(annotated, nose, ear, HEAD_LINE)
                    self.draw_line(annotated, ear, tail, BODY_LINE)
                    for point, color in zip((nose, ear, tail), POINT_COLORS):
                        self.draw_point(annotated, point, color)
            for track_id, box, confidence, _, class_name in animals:
                self.draw_label(annotated, box, track_id, confidence, class_name)
            yield mode, annotated


class VideoSink:
    """Stream annotated BGR frames to high-quality H.264, or OpenCV mp4v if requested."""
    def __init__(self, cv2, path, width, height, fps, ffmpeg, crf, preset):
        self.path = path
        self.process = self.writer = self.log = None
        self.log_path = path.with_suffix('.ffmpeg.log')
        if ffmpeg is not None:
            command = [str(ffmpeg), '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                       '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-video_size', f'{width}x{height}',
                       '-framerate', repr(fps), '-i', 'pipe:0', '-an']
            if width % 2 or height % 2:
                command += ['-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2']
            command += ['-c:v', 'libx264', '-threads', '2', '-preset', preset,
                        '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
            self.log = self.log_path.open('wb')
            try:
                self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                                stdout=subprocess.DEVNULL, stderr=self.log)
            except BaseException:
                self.log.close()
                raise
        else:
            if width % 2 or height % 2:
                raise ValueError('Odd source dimensions require the H.264 encoder to preserve all pixels.')
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            if not self.writer.isOpened():
                self.writer.release()
                raise RuntimeError(f'Cannot create video: {path}')

    def __enter__(self):
        return self

    def write(self, frame):
        if self.process is None:
            self.writer.write(frame)
            return
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError(f'FFmpeg stopped writing {self.path}; check {self.log_path}') from exc

    def __exit__(self, exc_type, exc, traceback):
        if self.writer is not None:
            self.writer.release()
            return False
        if self.process is not None:
            try:
                try:
                    self.process.stdin.close()
                except BrokenPipeError:
                    pass
                status = self.process.wait()
            finally:
                self.log.close()
            if status != 0 and exc_type is None:
                raise RuntimeError(f'FFmpeg returned {status} for {self.path}; check {self.log_path}')
            if status == 0 and self.log_path.stat().st_size == 0:
                self.log_path.unlink()
        return False


def resolve_ffmpeg(args):
    if args.encoder == 'mp4v':
        return None
    candidate = args.ffmpeg.expanduser()
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return candidate.resolve()
    available = shutil.which('ffmpeg')
    if available:
        return Path(available)
    if args.encoder == 'h264':
        raise FileNotFoundError(f'FFmpeg not found: {candidate}; set --ffmpeg or use --encoder mp4v')
    print('FFmpeg unavailable; using OpenCV mp4v encoding.', flush=True)
    return None


def process_clip(args, cv2, ultralytics, YOLO, source, model_path, tracker_path, ffmpeg, out):
    out.mkdir(parents=True)
    used_tracker = out / 'tracker_used.yaml'
    used_tracker.write_bytes(tracker_path.read_bytes())
    paths = {mode: out / (mode + '.mp4') for mode in MODES}
    metadata = dict(status='starting', model=str(model_path), source=str(source),
                    ultralytics_version=ultralytics.__version__, ultralytics_path=ultralytics.__file__,
                    tracker_original=str(tracker_path), tracker_snapshot=str(used_tracker),
                    imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device,
                    keypoint_order=list(KEYPOINTS), frame_index_base=1,
                    coordinate_unit='original-image pixels; origin top-left; x right, y down',
                    time_s_definition='(frame_id - 1) / output_fps',
                    source_time_s_definition='OpenCV CAP_PROP_POS_MSEC after reading frame; blank if unavailable',
                    missing_track_id='empty CSV cell; untracked objects have no nose trail',
                    missing_frame_policy='frames.csv includes all processed frames; tracks.csv has one row per returned object',
                    low_conf_keypoints='raw data exported; display hides confidence below kpt_conf and invalid coordinates',
                    kpt_conf=args.kpt_conf, trail_seconds=args.trail_seconds,
                    trail_policy='observed nose positions only; gradual age-based fading; breaks at missing frames',
                    heading_definition='ear_midpoint to nose; head orientation, not instantaneous velocity',
                    arrow_visibility='drawn whenever both endpoints are visible and separated',
                    posture_definition='nose to ear_midpoint; ear_midpoint to tail_base',
                    identity_colors='consistent tracker ID colors across modes within each clip',
                    visual_style='YOLO-style compact white labels, solid colors, no black outlines',
                    visual_scale=args.visual_scale, show_confidence=args.show_confidence,
                    videos={mode: str(path) for mode, path in paths.items()},
                    encoder='h264' if ffmpeg else 'mp4v', ffmpeg=str(ffmpeg) if ffmpeg else None,
                    crf=args.crf if ffmpeg else None, output_video_audio=False)
    meta_path = out / 'run_info.json'
    save_json(meta_path, metadata)
    capture = None
    frames = detections = 0
    unique_ids = set()
    started = time.monotonic()
    try:
        # Fresh tracker/model per clip prevents identity and trajectory carry-over.
        model = YOLO(str(model_path), task='pose')
        shape = getattr(model.model.model[-1], 'kpt_shape', None)
        if model.task != 'pose' or shape is None or list(shape) != [3, 3]:
            raise ValueError(f'Expected a pose model with kpt_shape=[3, 3], got {shape}')
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            raise RuntimeError(f'Cannot open video: {source}')
        input_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = float(args.fps) if args.fps is not None else input_fps
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('Cannot read a valid FPS; provide --fps with the actual video frame rate')
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        reported_frames = int(count) if math.isfinite(count) and count > 0 else 0
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError('No decodable video frame')
        h, w = frame.shape[:2]
        renderer = ShowcaseRenderer(cv2, w, h, fps, args)
        metadata.update(status='running', input_fps=input_fps if math.isfinite(input_fps) else None,
                        output_fps=fps, reported_input_frames=reported_frames, width=w, height=h,
                        output_width=w + w % 2 if ffmpeg else w,
                        output_height=h + h % 2 if ffmpeg else h,
                        box_width_px=renderer.box_width, point_radius_px=renderer.dot_radius,
                        trajectory_nose_radius_px=renderer.nose_radius,
                        segment_width_px=renderer.line_width, trail_width_px=renderer.trail_width)
        save_json(meta_path, metadata)
        print(f'\nSource: {source}\nOutput: {out}', flush=True)
        print(f'Video: {w}x{h}, {fps:g} fps; reported frames={reported_frames}', flush=True)
        with ExitStack() as stack:
            sinks = {mode: stack.enter_context(VideoSink(cv2, path, w, h, fps, ffmpeg, args.crf, args.preset))
                     for mode, path in paths.items()}
            f = stack.enter_context((out / 'tracks.csv').open('w', newline='', encoding='utf-8-sig'))
            g = stack.enter_context((out / 'frames.csv').open('w', newline='', encoding='utf-8-sig'))
            objects_writer, frames_writer = csv.writer(f), csv.writer(g)
            objects_writer.writerow(COLUMNS)
            frames_writer.writerow(['frame_id', 'time_s', 'source_time_s', 'n_objects', 'n_assigned_ids'])
            while ok:
                if frame.shape[:2] != (h, w):
                    raise ValueError('Video frame size changed during decoding')
                results = model.track(source=frame, persist=True, tracker=str(used_tracker),
                                      imgsz=args.imgsz, conf=args.conf, iou=args.iou,
                                      device=args.device, classes=[0], show=False, save=False, verbose=False)
                if len(results) != 1:
                    raise RuntimeError(f'Expected one result per decoded frame; got {len(results)}')
                frames += 1
                pos_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
                timestamp = number(pos_ms / 1000) if math.isfinite(pos_ms) and (frames == 1 or pos_ms > 0) else ''
                rows, animals = extract_detections(results[0], frames, fps, timestamp)
                objects_writer.writerows(rows)
                assigned = [row[3] for row in rows if row[3] != '']
                unique_ids.update(assigned)
                detections += len(rows)
                frames_writer.writerow([frames, number((frames - 1) / fps), timestamp, len(rows), len(assigned)])
                # Exactly one model.track call above; all three frames use its results.
                for mode, annotated in renderer.render(frame, animals, frames):
                    sinks[mode].write(annotated)
                if frames % 100 == 0:
                    f.flush()
                    g.flush()
                    elapsed = max(time.monotonic() - started, 1e-6)
                    print(f'Processed {frames}/{reported_frames if reported_frames > 0 else "?"} frames; '
                          f'rows={detections}; speed={frames / elapsed:.1f} frames/s', flush=True)
                if args.max_frames and frames >= args.max_frames:
                    break
                ok, frame = capture.read()
        metadata['status'] = 'completed_limited' if args.max_frames and frames >= args.max_frames else 'completed'
        if metadata['status'] == 'completed' and reported_frames > 0 and frames != reported_frames:
            metadata['frame_count_warning'] = 'Decoded frame count differs from input metadata.'
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        raise
    finally:
        if capture is not None:
            capture.release()
        metadata.update(processed_frames=frames, object_rows=detections, distinct_track_ids=len(unique_ids),
                        elapsed_seconds=round(time.monotonic() - started, 3))
        save_json(meta_path, metadata)
    print(f'DONE: {frames} frames; {detections} rows; {len(unique_ids)} distinct tracker IDs', flush=True)
    for path in paths.values():
        print('Saved:', path, flush=True)
    print('Saved:', out / 'tracks.csv', out / 'frames.csv', meta_path, flush=True)


def main(args):
    root = args.root.expanduser().resolve()
    model_path = (args.model or root / 'weights/SCAPE-Pose.pt').expanduser().resolve()
    sources = args.source or [root / 'examples' / f'example_{i:02d}.mp4' for i in (1, 2, 3)]
    sources = [p.expanduser().resolve() for p in sources]
    for path in [model_path, *sources]:
        if not path.is_file():
            raise FileNotFoundError(path)
    if len({p.stem for p in sources}) != len(sources):
        raise ValueError('Each input video must have a distinct filename stem')
    if args.package == 'local':
        repo = root / 'YOLO'
        if not (repo / 'ultralytics/__init__.py').is_file():
            raise FileNotFoundError(f'Local YOLO package missing: {repo}')
        sys.path.insert(0, str(repo))
    import cv2
    import ultralytics
    from ultralytics import YOLO
    tracker = Path(args.tracker).expanduser()
    tracker_path = (tracker.resolve() if tracker.is_file() else
                    Path(ultralytics.__file__).resolve().parent / 'cfg/trackers' / args.tracker)
    if not tracker_path.is_file():
        raise FileNotFoundError(f'Tracker config missing: {tracker_path}')
    ffmpeg = resolve_ffmpeg(args)
    out = (args.output.expanduser().resolve() if args.output else
           root / 'showcase_results' / datetime.now().strftime('showcase_%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    print('Model:', model_path, '\nTracker:', tracker_path, '\nOutput root:', out, flush=True)
    print('Encoder:', ffmpeg if ffmpeg else 'OpenCV mp4v', flush=True)
    for source in sources:
        process_clip(args, cv2, ultralytics, YOLO, source, model_path, tracker_path, ffmpeg, out / source.stem)
    print('\nALL DONE:', out, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--model', type=Path, help='Default: weights/SCAPE-Pose.pt under root')
    p.add_argument('--source', type=Path, nargs='+', help='One or more videos; default examples/example_01.mp4, example_02.mp4, example_03.mp4 under root')
    p.add_argument('--output', type=Path, help='New output directory; default root/showcase_results/showcase_TIMESTAMP')
    p.add_argument('--package', choices=['local', 'installed'], default='local')
    p.add_argument('--tracker', default='botsort.yaml')
    p.add_argument('--device', default='0')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.3)
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--kpt-conf', type=float, default=0.25, help='Display threshold only; CSV keeps raw model output')
    p.add_argument('--fps', type=float, help='Override only if source FPS is incorrect')
    p.add_argument('--max-frames', type=int, default=0, help='0=entire video; e.g. 100 for a preview of each input')
    p.add_argument('--trail-seconds', type=float, default=2.5, help='Nose trail fade duration in seconds (default 2.5)')
    p.add_argument('--visual-scale', type=float, default=1.0, help='Scale boxes, keypoints, lines and labels (default 1.0)')
    conf_group = p.add_mutually_exclusive_group()
    conf_group.add_argument('--show-confidence', dest='show_confidence', action='store_true', help='Include detection confidence in ID labels (default)')
    conf_group.add_argument('--hide-confidence', dest='show_confidence', action='store_false', help='Hide detection confidence in ID labels')
    p.set_defaults(show_confidence=True)
    p.add_argument('--encoder', choices=['auto', 'h264', 'mp4v'], default='auto')
    p.add_argument('--ffmpeg', type=Path, default=DEFAULT_FFMPEG)
    p.add_argument('--crf', type=int, default=18, help='H.264 quality, lower is better (default 18)')
    p.add_argument('--preset', choices=['ultrafast', 'superfast', 'veryfast', 'faster', 'fast', 'medium', 'slow'], default='fast')
    a = p.parse_args()
    if (a.max_frames < 0 or a.imgsz <= 0 or not all(0 <= v <= 1 for v in [a.conf, a.iou, a.kpt_conf]) or
            not math.isfinite(a.trail_seconds) or a.trail_seconds <= 0 or
            not math.isfinite(a.visual_scale) or a.visual_scale <= 0 or not 0 <= a.crf <= 51 or
            (a.fps is not None and (not math.isfinite(a.fps) or a.fps <= 0))):
        p.error('Invalid frame limit, image size, thresholds, trail duration, visual scale, FPS or CRF')
    return a


if __name__ == '__main__':
    main(parse_args())
