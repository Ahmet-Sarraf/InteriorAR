"""
Gesture Module
Handles dwell-time calculation, hover triggers, and spatial interaction logic.
"""

import time
import numpy as np


class DwellTimer:
    """
    Manages dwell-time interaction.
    When a finger hovers steadily over an interactive object for `target_time` seconds,
    it triggers an activation event (e.g. opening the customization menu).
    """
    def __init__(self, target_time=2.0, max_drift_px=45):
        self.target_time = target_time
        self.max_drift_px = max_drift_px
        self.start_time = None
        self.anchor_point = None
        self.target_id = None
        self.has_triggered = False

    def update(self, current_point, target_id):
        """
        Updates the dwell timer with current cursor position (x, y) and target identifier.
        Returns:
            progress (float): 0.0 to 1.0 (for radial progress bar display)
            triggered (bool): True on the exact frame the dwell duration is reached.
        """
        if current_point is None or target_id is None:
            self.reset()
            return 0.0, False

        curr_x, curr_y = current_point

        # If target changed or first time entering
        if self.target_id != target_id:
            self.target_id = target_id
            self.anchor_point = (curr_x, curr_y)
            self.start_time = time.time()
            self.has_triggered = False
            return 0.0, False

        # Check if drifted too far from anchor point
        dist_from_anchor = np.linalg.norm(np.array(current_point) - np.array(self.anchor_point))
        if dist_from_anchor > self.max_drift_px:
            # Re-anchor to current point, reset timer
            self.anchor_point = (curr_x, curr_y)
            self.start_time = time.time()
            self.has_triggered = False
            return 0.0, False

        # Calculate progress
        elapsed = time.time() - self.start_time
        progress = min(1.0, elapsed / self.target_time)

        if progress >= 1.0 and not self.has_triggered:
            self.has_triggered = True
            return 1.0, True

        return progress, False

    def reset(self):
        self.start_time = None
        self.anchor_point = None
        self.target_id = None
        self.has_triggered = False
