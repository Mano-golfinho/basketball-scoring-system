from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class Detection:
    """Single object detection in pixel coordinates."""

    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int
    track_id: int | None = None
    confidence: float = 0.0

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)

    @property
    def area(self) -> int:
        return max(0, self.x2 - self.x1) * max(0, self.y2 - self.y1)


@dataclass(frozen=True)
class HoopState:
    x1: int
    x2: int
    line_y: int


@dataclass(frozen=True)
class ScoreEvent:
    frame_index: int
    track_id: int
    point_value: int
    score: int
    ball_center: tuple[int, int]


@dataclass(frozen=True)
class FrameState:
    score: int
    cooldown_remaining: int
    hoop: HoopState | None
    event: ScoreEvent | None


@dataclass(frozen=True)
class ScoringConfig:
    ball_class: int = 0
    hoop_class: int = 1
    points_per_goal: int = 2
    hoop_line_ratio: float = 0.6
    cooldown_frames: int = 30
    stale_track_frames: int = 90

    def validate(self) -> None:
        if self.ball_class < 0 or self.hoop_class < 0:
            raise ValueError("Class ids must be zero or greater.")
        if self.ball_class == self.hoop_class:
            raise ValueError("Ball and hoop class ids must be different.")
        if not 0.0 <= self.hoop_line_ratio <= 1.0:
            raise ValueError("--line-ratio must be between 0 and 1.")
        if self.cooldown_frames < 0:
            raise ValueError("--cooldown must be zero or greater.")
        if self.points_per_goal <= 0:
            raise ValueError("--points must be greater than zero.")
        if self.stale_track_frames <= 0:
            raise ValueError("--stale-track-frames must be greater than zero.")


@dataclass
class _TrackPoint:
    cx: int
    cy: int
    frame_index: int


class BasketballScorer:
    """Stateful shot counter built around tracked ball centers."""

    def __init__(self, config: ScoringConfig | None = None) -> None:
        self.config = config or ScoringConfig()
        self.config.validate()
        self.score = 0
        self.cooldown_remaining = 0
        self._ball_history: dict[int, _TrackPoint] = {}

    def update(self, detections: Iterable[Detection], frame_index: int) -> FrameState:
        detections = list(detections)
        self._remove_stale_tracks(frame_index)

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        hoop_detection = self._select_hoop(detections)
        hoop = self._make_hoop_state(hoop_detection) if hoop_detection else None
        event: ScoreEvent | None = None

        for ball in self._iter_balls(detections):
            if ball.track_id is None:
                continue

            previous = self._ball_history.get(ball.track_id)
            cx, cy = ball.center

            if (
                hoop is not None
                and previous is not None
                and self.cooldown_remaining == 0
                and hoop.x1 < cx < hoop.x2
                and previous.cy < hoop.line_y <= cy
            ):
                self.score += self.config.points_per_goal
                self.cooldown_remaining = self.config.cooldown_frames
                event = ScoreEvent(
                    frame_index=frame_index,
                    track_id=ball.track_id,
                    point_value=self.config.points_per_goal,
                    score=self.score,
                    ball_center=(cx, cy),
                )
                break

        for ball in self._iter_balls(detections):
            if ball.track_id is not None:
                cx, cy = ball.center
                self._ball_history[ball.track_id] = _TrackPoint(cx, cy, frame_index)

        return FrameState(
            score=self.score,
            cooldown_remaining=self.cooldown_remaining,
            hoop=hoop,
            event=event,
        )

    def _select_hoop(self, detections: Sequence[Detection]) -> Detection | None:
        hoops = [d for d in detections if d.class_id == self.config.hoop_class]
        if not hoops:
            return None
        return max(hoops, key=lambda d: (d.confidence, d.area))

    def _make_hoop_state(self, hoop: Detection) -> HoopState:
        line_y = int(hoop.y1 + (hoop.y2 - hoop.y1) * self.config.hoop_line_ratio)
        return HoopState(x1=hoop.x1, x2=hoop.x2, line_y=line_y)

    def _iter_balls(self, detections: Iterable[Detection]) -> Iterable[Detection]:
        return (d for d in detections if d.class_id == self.config.ball_class)

    def _remove_stale_tracks(self, frame_index: int) -> None:
        max_age = self.config.stale_track_frames
        stale_ids = [
            track_id
            for track_id, point in self._ball_history.items()
            if frame_index - point.frame_index > max_age
        ]
        for track_id in stale_ids:
            del self._ball_history[track_id]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Track a basketball and hoop with YOLO, then count made shots."
    )
    parser.add_argument("--model", default="best.pt", help="Path to YOLO weights.")
    parser.add_argument("--video", default="test_match.mp4", help="Input video path.")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path for an annotated output video.",
    )
    parser.add_argument(
        "--display",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Show an OpenCV preview window. Use --no-display for headless runs.",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence.")
    parser.add_argument("--tracker", default=None, help="Optional tracker YAML path.")
    parser.add_argument("--device", default=None, help="Optional Ultralytics device.")
    parser.add_argument("--ball-class", type=int, default=0, help="Ball class id.")
    parser.add_argument("--hoop-class", type=int, default=1, help="Hoop class id.")
    parser.add_argument("--points", type=int, default=2, help="Points per made shot.")
    parser.add_argument(
        "--line-ratio",
        type=float,
        default=0.6,
        help="Hoop trigger line as a fraction from top to bottom.",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=30,
        help="Frames to ignore after a made shot.",
    )
    parser.add_argument(
        "--stale-track-frames",
        type=int,
        default=90,
        help="Frames before an unseen ball track is discarded.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit for quick checks.",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec for --output, for example mp4v or XVID.",
    )
    parser.add_argument(
        "--no-annotations",
        action="store_true",
        help="Disable drawing boxes, trigger line, and score text.",
    )
    return parser.parse_args(argv)


def load_runtime_dependencies() -> tuple[Any, Any]:
    missing: list[str] = []
    try:
        import cv2  # type: ignore
    except ImportError:
        cv2 = None
        missing.append("opencv-python")

    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError:
        YOLO = None
        missing.append("ultralytics")

    if missing:
        packages = ", ".join(missing)
        raise RuntimeError(
            f"Missing required package(s): {packages}. "
            "Install them with: python -m pip install -r requirements.txt"
        )

    return cv2, YOLO


def detections_from_yolo_result(result: Any) -> list[Detection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    class_ids = boxes.cls.int().cpu().numpy()
    confidences = (
        boxes.conf.cpu().numpy() if boxes.conf is not None else [0.0] * len(xyxy)
    )
    track_ids = (
        boxes.id.int().cpu().numpy()
        if boxes.id is not None
        else [None] * len(xyxy)
    )

    detections: list[Detection] = []
    for box, class_id, track_id, confidence in zip(
        xyxy, class_ids, track_ids, confidences
    ):
        x1, y1, x2, y2 = (int(value) for value in box)
        detections.append(
            Detection(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                class_id=int(class_id),
                track_id=None if track_id is None else int(track_id),
                confidence=float(confidence),
            )
        )
    return detections


def draw_frame(
    cv2: Any,
    frame: Any,
    detections: Sequence[Detection],
    state: FrameState,
    config: ScoringConfig,
) -> None:
    for detection in detections:
        if detection.class_id == config.hoop_class:
            cv2.rectangle(
                frame,
                (detection.x1, detection.y1),
                (detection.x2, detection.y2),
                (0, 255, 0),
                2,
            )
        elif detection.class_id == config.ball_class:
            cx, cy = detection.center
            cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
            if detection.track_id is not None:
                cv2.putText(
                    frame,
                    str(detection.track_id),
                    (cx + 8, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 0),
                    1,
                )

    if state.hoop is not None:
        cv2.line(
            frame,
            (state.hoop.x1, state.hoop.line_y),
            (state.hoop.x2, state.hoop.line_y),
            (0, 0, 255),
            2,
        )

    if state.cooldown_remaining > 0:
        cv2.putText(
            frame,
            "GOAL!!!",
            (200, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (0, 0, 255),
            5,
        )

    cv2.putText(
        frame,
        f"SCORE: {state.score}",
        (50, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 255, 255),
        3,
    )


def open_video_capture(cv2: Any, video_path: Path) -> Any:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    return capture


def open_video_writer(cv2: Any, output_path: Path, capture: Any, codec: str) -> Any:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    fourcc = cv2.VideoWriter_fourcc(*codec[:4].ljust(4))
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_path}")
    return writer


def run(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf must be between 0 and 1.")
    if args.max_frames is not None and args.max_frames < 0:
        raise ValueError("--max-frames must be zero or greater.")
    if len(args.codec) != 4:
        raise ValueError("--codec must be a four-character FourCC value.")

    config = ScoringConfig(
        ball_class=args.ball_class,
        hoop_class=args.hoop_class,
        points_per_goal=args.points,
        hoop_line_ratio=args.line_ratio,
        cooldown_frames=args.cooldown,
        stale_track_frames=args.stale_track_frames,
    )
    config.validate()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    cv2, YOLO = load_runtime_dependencies()
    model = YOLO(str(model_path))
    capture = open_video_capture(cv2, Path(args.video))
    writer = None

    scorer = BasketballScorer(config)
    frame_index = 0
    track_options: dict[str, Any] = {
        "persist": True,
        "conf": args.conf,
        "verbose": False,
    }
    if args.tracker:
        track_options["tracker"] = args.tracker
    if args.device:
        track_options["device"] = args.device

    try:
        if args.output:
            writer = open_video_writer(cv2, Path(args.output), capture, args.codec)

        while capture.isOpened():
            success, frame = capture.read()
            if not success:
                break
            if args.max_frames is not None and frame_index >= args.max_frames:
                break

            results = model.track(frame, **track_options)
            detections = detections_from_yolo_result(results[0]) if results else []
            state = scorer.update(detections, frame_index)

            if state.event is not None:
                event = state.event
                print(
                    "Goal! "
                    f"frame={event.frame_index} "
                    f"track={event.track_id} "
                    f"score={event.score}"
                )

            if not args.no_annotations:
                draw_frame(cv2, frame, detections, state, config)

            if writer is not None:
                writer.write(frame)

            if args.display:
                cv2.imshow("Basketball AI", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if args.display:
            cv2.destroyAllWindows()

    print(f"Final score: {scorer.score}")
    return 0


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
