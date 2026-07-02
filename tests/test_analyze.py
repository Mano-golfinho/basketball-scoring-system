import unittest

from analyze import BasketballScorer, Detection, ScoringConfig


def hoop() -> Detection:
    return Detection(x1=100, y1=100, x2=200, y2=200, class_id=1, confidence=0.9)


def ball(track_id: int, cy: int, cx: int = 150) -> Detection:
    return Detection(
        x1=cx - 10,
        y1=cy - 10,
        x2=cx + 10,
        y2=cy + 10,
        class_id=0,
        track_id=track_id,
        confidence=0.9,
    )


class BasketballScorerTest(unittest.TestCase):
    def test_counts_downward_crossing_inside_hoop(self) -> None:
        scorer = BasketballScorer(ScoringConfig(cooldown_frames=0))

        first = scorer.update([hoop(), ball(track_id=7, cy=140)], frame_index=0)
        second = scorer.update([hoop(), ball(track_id=7, cy=170)], frame_index=1)

        self.assertIsNone(first.event)
        self.assertIsNotNone(second.event)
        self.assertEqual(second.score, 2)

    def test_ignores_crossing_outside_hoop_width(self) -> None:
        scorer = BasketballScorer(ScoringConfig(cooldown_frames=0))

        scorer.update([hoop(), ball(track_id=7, cy=140, cx=250)], frame_index=0)
        state = scorer.update([hoop(), ball(track_id=7, cy=170, cx=250)], frame_index=1)

        self.assertIsNone(state.event)
        self.assertEqual(state.score, 0)

    def test_updates_ball_history_during_cooldown(self) -> None:
        scorer = BasketballScorer(ScoringConfig(cooldown_frames=2))

        scorer.update([hoop(), ball(track_id=7, cy=140)], frame_index=0)
        first_goal = scorer.update([hoop(), ball(track_id=7, cy=170)], frame_index=1)
        scorer.update([hoop(), ball(track_id=7, cy=140)], frame_index=2)
        second_goal = scorer.update([hoop(), ball(track_id=7, cy=170)], frame_index=3)

        self.assertIsNotNone(first_goal.event)
        self.assertIsNotNone(second_goal.event)
        self.assertEqual(second_goal.score, 4)

    def test_untracked_ball_does_not_score(self) -> None:
        scorer = BasketballScorer(ScoringConfig(cooldown_frames=0))

        scorer.update([hoop(), ball(track_id=7, cy=140)], frame_index=0)
        state = scorer.update(
            [
                hoop(),
                Detection(x1=140, y1=160, x2=160, y2=180, class_id=0),
            ],
            frame_index=1,
        )

        self.assertIsNone(state.event)
        self.assertEqual(state.score, 0)

    def test_stale_track_is_removed_before_scoring(self) -> None:
        scorer = BasketballScorer(
            ScoringConfig(cooldown_frames=0, stale_track_frames=1)
        )

        scorer.update([hoop(), ball(track_id=7, cy=140)], frame_index=0)
        state = scorer.update([hoop(), ball(track_id=7, cy=170)], frame_index=2)

        self.assertIsNone(state.event)
        self.assertEqual(state.score, 0)

    def test_rejects_invalid_class_config(self) -> None:
        with self.assertRaises(ValueError):
            ScoringConfig(ball_class=1, hoop_class=1).validate()


if __name__ == "__main__":
    unittest.main()
