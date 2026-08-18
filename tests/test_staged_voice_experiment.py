import unittest

import numpy as np

from staged_voice_experiment import (
    SAMPLE_RATE,
    align_tracks,
    choose_repeat_word,
    insert_silence_at_boundary,
    repeat_word,
    truncate_with_fade,
    validate_dialogue_shape,
)


class StagedExperimentTests(unittest.TestCase):
    def test_repeat_word_preserves_other_text(self):
        text = "I can confirm the appointment tomorrow."
        result = repeat_word(text, "appointment", 5)
        self.assertEqual(result.lower().count("appointment"), 5)
        self.assertTrue(result.endswith("tomorrow."))

    def test_content_word_fallback(self):
        self.assertEqual(choose_repeat_word("I can confirm the appointment tomorrow."), "appointment")

    def test_pause_is_exact(self):
        audio = np.ones(SAMPLE_RATE, dtype=np.float32)
        output, start, finish = insert_silence_at_boundary(audio, 3.5)
        self.assertEqual(len(output), len(audio) + round(3.5 * SAMPLE_RATE))
        self.assertAlmostEqual(finish - start, 3.5, places=6)

    def test_truncation_has_fade(self):
        output, cut = truncate_with_fade(np.ones(10000, dtype=np.float32), 0.6, 5.0)
        self.assertEqual(cut, 6000)
        self.assertEqual(len(output), 6000)
        self.assertAlmostEqual(float(output[-1]), 0.0, places=6)

    def test_overlap_alignment(self):
        user = np.ones(SAMPLE_RATE * 2, dtype=np.float32) * 0.1
        agent = np.ones(SAMPLE_RATE * 2, dtype=np.float32) * 0.1
        user_track, agent_track, mixed = align_tracks(user, agent, 1.0)
        self.assertEqual(len(mixed), SAMPLE_RATE * 3)
        self.assertTrue(np.allclose(mixed[SAMPLE_RATE : SAMPLE_RATE * 2], 0.2))
        self.assertEqual(len(user_track), len(agent_track))

    def test_dialogue_shape(self):
        dialogue = {
            "dialogue_id": "dlg_test",
            "intent_subtype": "follow_up",
            "patient_text": "Can I schedule a follow up appointment next Tuesday morning?",
            "agent_text": "I can check the Tuesday schedule for your follow-up visit and confirm an available morning appointment before completing the booking.",
            "expected_tool_action": "search_follow_up_availability",
        }
        self.assertEqual(validate_dialogue_shape(dialogue), [])


if __name__ == "__main__":
    unittest.main()
