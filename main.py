"""
InteriorAR - Main Application
Touchless Spatial AR Interior Design Assistant
Pair-programmed by Antigravity
"""

import sys
import os
import time
import cv2
import numpy as np

# Ensure src modules are resolvable
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.hand_tracker import HandTracker
from src.gesture import DwellTimer
from src.furniture import FurnitureItem
from src.ui import UIOverlay


def main():
    print("=" * 60)
    print("  InteriorAR: Touchless Spatial AR Interior Design")
    print("=" * 60)
    print("Controls:")
    print("  - Pinch (Thumb + Index) : Grab & Move furniture")
    print("  - Hover 1.8s on Item    : Open Color/Rotation Menu")
    print("  - Hover 0.8s on Button  : Select Color or Action")
    print("  - TAB key               : Switch to Next Furniture")
    print("  - R key                 : Manual Rotate 45 deg")
    print("  - + / - keys            : Scale furniture")
    print("  - Q key                 : Quit")
    print("=" * 60)

    # Initialize Camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam. Please verify camera permissions.")
        return

    # Request 1280x720 HD stream
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Load 3D Furniture Items
    models_dir = os.path.join(os.path.dirname(__file__), "assets", "models")
    furniture_catalog = [
        FurnitureItem("Modern Armchair", os.path.join(models_dir, "chairModernCushion.obj"), initial_pos=(640, 420), initial_scale=260.0),
        FurnitureItem("Floor Lamp",      os.path.join(models_dir, "lampRoundFloor.obj"),      initial_pos=(640, 420), initial_scale=280.0),
        FurnitureItem("Dining Table",    os.path.join(models_dir, "table.obj"),               initial_pos=(640, 420), initial_scale=240.0),
    ]
    active_idx = 0

    # Hand Tracking & Gesture Engines
    tracker = HandTracker(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.6)
    item_dwell_timer = DwellTimer(target_time=1.8, max_drift_px=40)
    menu_dwell_timer = DwellTimer(target_time=0.8, max_drift_px=30)

    menu_open = False
    active_menu_buttons = []

    # Rolling FPS calculation
    prev_time = time.time()
    fps = 60.0

    # Two-hand scaling state
    prev_two_hand_dist = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame from webcam.")
            break

        # Mirror horizontally for natural webcam interaction
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Calculate FPS
        curr_time = time.time()
        dt = curr_time - prev_time
        prev_time = curr_time
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # Process hands
        tracker.process(frame)
        hands = tracker.get_hand_landmarks((h, w))

        active_item = furniture_catalog[active_idx]
        current_mode = "IDLE (Search Hand)"
        instructions = "Show hand to camera | Pinch to Grab | 2s Hover for Customization"

        # Cursor and interaction states
        dominant_finger_tip = None
        is_pinching = False
        pinch_pt = None

        if len(hands) > 0:
            primary_hand = hands[0]
            # Index fingertip: landmark 8
            dominant_finger_tip = (primary_hand[8][0], primary_hand[8][1])
            is_pinching, px, py, pinch_dist = tracker.get_pinch(primary_hand, threshold_px=42)
            pinch_pt = (px, py)

            # Two-hand scale gesture
            if len(hands) >= 2:
                hand1_pinch, h1_x, h1_y, _ = tracker.get_pinch(hands[0], threshold_px=45)
                hand2_pinch, h2_x, h2_y, _ = tracker.get_pinch(hands[1], threshold_px=45)

                if hand1_pinch and hand2_pinch:
                    current_mode = "TWO-HAND SCALING"
                    curr_two_hand_dist = np.linalg.norm(np.array([h1_x, h1_y]) - np.array([h2_x, h2_y]))
                    if prev_two_hand_dist is not None:
                        delta_scale = (curr_two_hand_dist - prev_two_hand_dist) * 0.8
                        active_item.update_transform(delta_scale=delta_scale)
                    prev_two_hand_dist = curr_two_hand_dist
                else:
                    prev_two_hand_dist = None
            else:
                prev_two_hand_dist = None

            # Single-hand Grab & Move
            if is_pinching and prev_two_hand_dist is None:
                if active_item.is_grabbed:
                    # Continue moving
                    active_item.pos[0] = px
                    active_item.pos[1] = py
                    current_mode = f"GRABBED: {active_item.name}"
                    item_dwell_timer.reset()
                elif active_item.contains_point(pinch_pt):
                    # Start grabbing
                    active_item.is_grabbed = True
                    active_item.pos[0] = px
                    active_item.pos[1] = py
                    current_mode = f"GRABBED: {active_item.name}"
                    item_dwell_timer.reset()
                    menu_open = False
            else:
                active_item.is_grabbed = False

            # Dwell-time hover logic (when not dragging)
            if not active_item.is_grabbed and dominant_finger_tip:
                if menu_open:
                    current_mode = "MENU INTERACTION"
                    instructions = "Hover on a color/button for 0.8s to select"
                    # Check button hover
                    hovered_btn = None
                    for btn in active_menu_buttons:
                        bx1, by1, bx2, by2 = btn["bbox"]
                        if bx1 <= dominant_finger_tip[0] <= bx2 and by1 <= dominant_finger_tip[1] <= by2:
                            hovered_btn = btn
                            break

                    if hovered_btn:
                        btn_prog, btn_trig = menu_dwell_timer.update(dominant_finger_tip, hovered_btn["name"])
                        UIOverlay.draw_radial_progress(frame, hovered_btn["center"], btn_prog, radius=26)

                        if btn_trig:
                            action = hovered_btn.get("action")
                            if action == "rotate":
                                active_item.update_transform(delta_rot=45)
                            elif action == "close":
                                menu_open = False
                            else:
                                active_item.custom_color = hovered_btn["bgr"]
                            menu_dwell_timer.reset()
                    else:
                        menu_dwell_timer.reset()

                else:
                    # Hovering on the furniture item to open menu
                    if active_item.contains_point(dominant_finger_tip):
                        current_mode = "HOVERING ON ITEM"
                        instructions = "Keep hovering to open Customization Menu..."
                        prog, triggered = item_dwell_timer.update(dominant_finger_tip, active_item.name)
                        UIOverlay.draw_radial_progress(frame, dominant_finger_tip, prog, radius=36)

                        if triggered:
                            menu_open = True
                            item_dwell_timer.reset()
                    else:
                        item_dwell_timer.reset()
                        current_mode = "TRACKING (Hover or Pinch)"

        else:
            item_dwell_timer.reset()
            menu_dwell_timer.reset()
            active_item.is_grabbed = False
            prev_two_hand_dist = None

        # Render 3D Furniture onto frame
        active_item.render(frame)

        # Render skeletal landmarks for user visual feedback
        tracker.draw_landmarks(frame)

        # Draw pinch point indicator if active
        if is_pinching and pinch_pt:
            cv2.circle(frame, pinch_pt, 12, (0, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(frame, pinch_pt, 16, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        elif dominant_finger_tip:
            # Draw cursor dot
            cv2.circle(frame, dominant_finger_tip, 8, (0, 200, 255), -1, lineType=cv2.LINE_AA)

        # Render Menu if open
        if menu_open:
            active_menu_buttons = UIOverlay.draw_palette_menu(frame, active_item.pos)

        # Render Top Status HUD
        UIOverlay.draw_hud(frame, fps, current_mode, instructions)

        # Display window
        cv2.imshow("InteriorAR - Touchless Spatial Staging", frame)

        # Keyboard event handling
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:  # Q or ESC
            print("[INFO] Quitting application.")
            break
        elif key == 9:  # TAB: cycle next furniture
            active_idx = (active_idx + 1) % len(furniture_catalog)
            furniture_catalog[active_idx].pos = active_item.pos.copy()
            furniture_catalog[active_idx].scale = active_item.scale
            furniture_catalog[active_idx].rotation_y = active_item.rotation_y
            print(f"[INFO] Switched furniture to: {furniture_catalog[active_idx].name}")
        elif key == ord('r'):
            active_item.update_transform(delta_rot=45)
        elif key == ord('+') or key == ord('='):
            active_item.update_transform(delta_scale=20)
        elif key == ord('-') or key == ord('_'):
            active_item.update_transform(delta_scale=-20)
        elif key == ord('c'):
            # Cycle through palette colors
            color_choices = [p["bgr"] for p in UIOverlay.PALETTE if "action" not in p]
            if active_item.custom_color in color_choices:
                curr_c_idx = color_choices.index(active_item.custom_color)
                active_item.custom_color = color_choices[(curr_c_idx + 1) % len(color_choices)]
            else:
                active_item.custom_color = color_choices[0]
            print(f"[INFO] Color changed to: {active_item.custom_color}")
        elif key == ord('m'):
            menu_open = not menu_open

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
