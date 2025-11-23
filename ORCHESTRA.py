import cv2
import numpy as np
import mediapipe as mp
from collections import deque
import math
import time
import threading
from enum import Enum

# Audio imports
try:
    import pygame
    import pygame.midi
    PYGAME_AVAILABLE = True
except:
    PYGAME_AVAILABLE = False
    print("⚠️ pygame not available - install: pip install pygame")

try:
    import mido
    from mido import Message, MidiFile, MidiTrack
    MIDO_AVAILABLE = True
except:
    MIDO_AVAILABLE = False
    print("⚠️ mido not available - install: pip install mido python-rtmidi")

# ==================== INSTRUMENT BASE CLASS ====================
class Instrument:
    """Base class for all virtual instruments"""
    def __init__(self, name):
        self.name = name
        self.notes_playing = set()
        self.volume = 100
        self.enabled = True
        
    def play_note(self, note, velocity=100):
        """Play a MIDI note"""
        pass
    
    def stop_note(self, note):
        """Stop a MIDI note"""
        pass
    
    def process_hands(self, hands_data):
        """Process hand tracking data"""
        pass
    
    def draw(self, img):
        """Draw instrument visualization"""
        pass

# ==================== VIRTUAL PIANO ====================
class VirtualPiano(Instrument):
    """Piano with finger-based keys"""
    def __init__(self, midi_output=None):
        super().__init__("Piano")
        self.midi_out = midi_output
        self.instrument = 0  # Acoustic Grand Piano
        
        # Piano keys mapping (C4 to C6)
        self.keys = {
            'C4': 60, 'D4': 62, 'E4': 64, 'F4': 65, 'G4': 67, 'A4': 69, 'B4': 71,
            'C5': 72, 'D5': 74, 'E5': 76, 'F5': 77, 'G5': 79, 'A5': 81, 'B5': 83,
            'C6': 84
        }
        
        # Finger to key mapping
        self.finger_keys = [60, 62, 64, 65, 67]  # Thumb to pinky = C, D, E, F, G
        self.octave_offset = 0
        self.active_notes = {}
        
    def play_note(self, note, velocity=100):
        if self.midi_out and note not in self.notes_playing:
            self.midi_out.note_on(note, velocity, channel=0)
            self.notes_playing.add(note)
            
    def stop_note(self, note):
        if self.midi_out and note in self.notes_playing:
            self.midi_out.note_off(note, channel=0)
            self.notes_playing.discard(note)
    
    def process_hands(self, hands_data):
        """Detect finger positions and play notes"""
        if not hands_data:
            # Stop all playing notes
            for note in list(self.notes_playing):
                self.stop_note(note)
            self.active_notes.clear()
            return
        
        for hand_idx, hand_data in enumerate(hands_data):
            landmarks = hand_data['landmarks']
            handedness = hand_data['handedness']
            
            # Right hand plays notes
            if handedness == 'Right':
                # Detect which fingers are extended
                finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
                finger_pips = [2, 6, 10, 14, 18]
                
                current_frame_notes = set()
                
                for finger_idx, (tip_idx, pip_idx) in enumerate(zip(finger_tips, finger_pips)):
                    tip = landmarks[tip_idx]
                    pip = landmarks[pip_idx]
                    
                    # Check if finger is extended (tip is higher than pip)
                    is_extended = tip.y < pip.y
                    
                    if is_extended:
                        # Calculate note based on finger and hand height
                        octave_shift = int((0.5 - tip.y) * 24 / 0.5)  # Hand height affects octave
                        note = self.finger_keys[finger_idx] + octave_shift
                        note = max(21, min(108, note))  # MIDI range
                        
                        # Velocity based on finger extension speed
                        velocity = min(127, max(50, 100))
                        
                        current_frame_notes.add(note)
                        
                        if note not in self.active_notes:
                            self.play_note(note, velocity)
                            self.active_notes[note] = time.time()
                
                # Stop notes that are no longer active
                for note in list(self.active_notes.keys()):
                    if note not in current_frame_notes:
                        self.stop_note(note)
                        del self.active_notes[note]
    
    def draw(self, img):
        """Draw piano keys visualization"""
        h, w = img.shape[:2]
        
        # Piano keyboard at bottom
        key_width = w // 15
        key_height = 150
        y_start = h - key_height - 20
        
        white_keys = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
        
        for i, key_name in enumerate(white_keys * 2):
            x = 20 + i * key_width
            note_num = 60 + i  # Starting from C4
            
            # Check if note is playing
            is_playing = note_num in self.notes_playing
            color = (100, 255, 100) if is_playing else (240, 240, 240)
            
            # Draw white key
            cv2.rectangle(img, (x, y_start), (x + key_width - 2, y_start + key_height), 
                         color, -1)
            cv2.rectangle(img, (x, y_start), (x + key_width - 2, y_start + key_height), 
                         (0, 0, 0), 2)
            
            # Key label
            cv2.putText(img, key_name, (x + 10, y_start + key_height - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

# ==================== AIR DRUMS ====================
class AirDrums(Instrument):
    """Drum kit with hand gesture drumming"""
    def __init__(self, midi_output=None):
        super().__init__("Drums")
        self.midi_out = midi_output
        
        # Drum mapping (General MIDI Percussion)
        self.drums = {
            'kick': 36,      # Bass Drum
            'snare': 38,     # Snare
            'hihat': 42,     # Closed Hi-Hat
            'tom1': 45,      # Low Tom
            'tom2': 47,      # Mid Tom
            'crash': 49,     # Crash Cymbal
            'ride': 51       # Ride Cymbal
        }
        
        # Drum pad positions (normalized coordinates)
        self.drum_pads = {
            'kick': (0.5, 0.8, 0.15),    # (x, y, radius)
            'snare': (0.3, 0.6, 0.12),
            'hihat': (0.2, 0.4, 0.1),
            'tom1': (0.5, 0.5, 0.1),
            'tom2': (0.65, 0.5, 0.1),
            'crash': (0.8, 0.3, 0.12),
            'ride': (0.75, 0.5, 0.1)
        }
        
        self.last_hit_time = {}
        self.hit_cooldown = 0.1  # seconds
        self.prev_positions = {}
        
    def play_note(self, note, velocity=100):
        if self.midi_out:
            # Drums use channel 9 (10 in 1-based)
            self.midi_out.note_on(note, velocity, channel=9)
            time.sleep(0.05)
            self.midi_out.note_off(note, channel=9)
    
    def process_hands(self, hands_data):
        """Detect drumming gestures"""
        if not hands_data:
            self.prev_positions.clear()
            return
        
        current_time = time.time()
        
        for hand_idx, hand_data in enumerate(hands_data):
            landmarks = hand_data['landmarks']
            
            # Use index finger tip as drumstick
            index_tip = landmarks[8]
            pos = (index_tip.x, index_tip.y)
            
            # Calculate velocity based on movement
            velocity = 80
            if hand_idx in self.prev_positions:
                prev_pos = self.prev_positions[hand_idx]
                speed = math.sqrt((pos[0] - prev_pos[0])**2 + (pos[1] - prev_pos[1])**2)
                velocity = min(127, int(speed * 500 + 50))
            
            # Check collision with drum pads
            for drum_name, (pad_x, pad_y, pad_radius) in self.drum_pads.items():
                distance = math.sqrt((pos[0] - pad_x)**2 + (pos[1] - pad_y)**2)
                
                if distance < pad_radius:
                    # Check cooldown
                    last_hit = self.last_hit_time.get(drum_name, 0)
                    if current_time - last_hit > self.hit_cooldown:
                        self.play_note(self.drums[drum_name], velocity)
                        self.last_hit_time[drum_name] = current_time
            
            self.prev_positions[hand_idx] = pos
    
    def draw(self, img):
        """Draw drum pads"""
        h, w = img.shape[:2]
        
        drum_colors = {
            'kick': (50, 50, 200),
            'snare': (200, 50, 50),
            'hihat': (200, 200, 50),
            'tom1': (100, 200, 100),
            'tom2': (200, 100, 200),
            'crash': (50, 200, 200),
            'ride': (150, 150, 150)
        }
        
        current_time = time.time()
        
        for drum_name, (pad_x, pad_y, pad_radius) in self.drum_pads.items():
            x = int(pad_x * w)
            y = int(pad_y * h)
            radius = int(pad_radius * min(w, h))
            
            # Flash effect if recently hit
            last_hit = self.last_hit_time.get(drum_name, 0)
            is_recent = (current_time - last_hit) < 0.2
            
            color = drum_colors[drum_name]
            if is_recent:
                color = tuple([min(255, c + 100) for c in color])
            
            # Draw pad
            cv2.circle(img, (x, y), radius, color, -1)
            cv2.circle(img, (x, y), radius, (255, 255, 255), 3)
            
            # Label
            cv2.putText(img, drum_name.upper(), (x - 30, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

# ==================== THEREMIN ====================
class VirtualTheremin(Instrument):
    """Theremin controlled by hand distance and height"""
    def __init__(self, midi_output=None):
        super().__init__("Theremin")
        self.midi_out = midi_output
        self.current_note = None
        self.current_pitch_bend = 0
        
    def play_note(self, note, velocity=100):
        # Stop previous note
        if self.current_note and self.current_note != note:
            self.stop_note(self.current_note)
        
        if self.midi_out and note != self.current_note:
            self.midi_out.note_on(note, velocity, channel=0)
            self.current_note = note
    
    def stop_note(self, note):
        if self.midi_out and self.current_note:
            self.midi_out.note_off(self.current_note, channel=0)
            self.current_note = None
    
    def process_hands(self, hands_data):
        """Control pitch with right hand, volume with left"""
        if not hands_data:
            if self.current_note:
                self.stop_note(self.current_note)
            return
        
        right_hand = None
        left_hand = None
        
        for hand_data in hands_data:
            if hand_data['handedness'] == 'Right':
                right_hand = hand_data['landmarks']
            elif hand_data['handedness'] == 'Left':
                left_hand = hand_data['landmarks']
        
        if right_hand:
            # Pitch control with right hand height
            index_tip = right_hand[8]
            height = 1 - index_tip.y  # Invert (higher = higher pitch)
            
            # Map to MIDI note range (C3 to C6)
            note = int(48 + height * 36)
            note = max(48, min(84, note))
            
            # Volume control
            velocity = 100
            if left_hand:
                left_height = 1 - left_hand[8].y
                velocity = int(left_height * 127)
                velocity = max(30, min(127, velocity))
            
            self.play_note(note, velocity)
        else:
            if self.current_note:
                self.stop_note(self.current_note)
    
    def draw(self, img):
        """Draw theremin visualization"""
        h, w = img.shape[:2]
        
        # Draw frequency spectrum
        cv2.putText(img, "THEREMIN MODE", (w // 2 - 100, 50),
                   cv2.FONT_HERSHEY_DUPLEX, 1, (255, 100, 255), 2)
        
        # Pitch indicator
        if self.current_note:
            pitch_y = int(h * (1 - (self.current_note - 48) / 36))
            cv2.line(img, (w // 2 - 50, pitch_y), (w // 2 + 50, pitch_y),
                    (255, 100, 255), 3)
            
            note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
            note_name = note_names[self.current_note % 12]
            octave = self.current_note // 12 - 1
            
            cv2.putText(img, f"{note_name}{octave}", (w // 2 + 60, pitch_y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

# ==================== GUITAR ====================
class AirGuitar(Instrument):
    """Virtual guitar with strumming"""
    def __init__(self, midi_output=None):
        super().__init__("Guitar")
        self.midi_out = midi_output
        
        # Guitar strings (standard tuning: E A D G B E)
        self.strings = [40, 45, 50, 55, 59, 64]  # MIDI notes
        self.fret_positions = []  # Will be set by left hand
        self.last_strum_time = 0
        self.strum_cooldown = 0.15
        
    def play_note(self, note, velocity=100):
        if self.midi_out:
            self.midi_out.note_on(note, velocity, channel=0)
            threading.Timer(0.5, lambda: self.midi_out.note_off(note, channel=0)).start()
    
    def process_hands(self, hands_data):
        """Left hand = frets, Right hand = strum"""
        if not hands_data:
            return
        
        right_hand = None
        left_hand = None
        
        for hand_data in hands_data:
            if hand_data['handedness'] == 'Right':
                right_hand = hand_data['landmarks']
            elif hand_data['handedness'] == 'Left':
                left_hand = hand_data['landmarks']
        
        # Detect fret position with left hand
        fret = 0
        if left_hand:
            # Hand position determines fret
            hand_x = left_hand[9].x  # Middle finger base
            fret = int(hand_x * 12)  # 12 frets
        
        # Detect strum with right hand
        if right_hand:
            current_time = time.time()
            index_tip = right_hand[8]
            
            # Detect downward strum motion
            if hasattr(self, 'prev_strum_y'):
                delta_y = index_tip.y - self.prev_strum_y
                
                if delta_y > 0.05 and (current_time - self.last_strum_time) > self.strum_cooldown:
                    # Strum all strings
                    for string_idx, base_note in enumerate(self.strings):
                        note = base_note + fret
                        velocity = int(delta_y * 1000)
                        velocity = min(127, max(50, velocity))
                        
                        # Slight delay between strings
                        threading.Timer(string_idx * 0.02, 
                                      lambda n=note, v=velocity: self.play_note(n, v)).start()
                    
                    self.last_strum_time = current_time
            
            self.prev_strum_y = index_tip.y
    
    def draw(self, img):
        """Draw guitar strings"""
        h, w = img.shape[:2]
        
        # Draw strings
        for i in range(6):
            y = int(h * 0.3 + i * (h * 0.4 / 5))
            cv2.line(img, (100, y), (w - 100, y), (200, 200, 200), 2)
            
            # String name
            string_names = ['E', 'A', 'D', 'G', 'B', 'e']
            cv2.putText(img, string_names[i], (50, y + 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

# ==================== PARTICLE SYSTEM ====================
class MusicParticle:
    """Visual particle that reacts to music"""
    def __init__(self, position, color=(255, 255, 255)):
        self.pos = np.array(position, dtype=float)
        self.vel = np.random.uniform(-5, 5, 2)
        self.life = 1.0
        self.size = np.random.randint(3, 10)
        self.color = color
        
    def update(self):
        self.pos += self.vel
        self.vel *= 0.95
        self.life -= 0.02
        
    def draw(self, img):
        if self.life > 0:
            x, y = int(self.pos[0]), int(self.pos[1])
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                alpha = self.life
                color = tuple([int(c * alpha) for c in self.color])
                size = int(self.size * alpha)
                cv2.circle(img, (x, y), size, color, -1, cv2.LINE_AA)

class MusicVisualizer:
    """Visual effects synchronized with music"""
    def __init__(self):
        self.particles = []
        
    def emit(self, position, count=10, color=(255, 255, 255)):
        for _ in range(count):
            self.particles.append(MusicParticle(position, color))
    
    def update(self, img):
        for particle in self.particles[:]:
            particle.update()
            if particle.life <= 0:
                self.particles.remove(particle)
            else:
                particle.draw(img)

# ==================== MAIN ORCHESTRA SYSTEM ====================
class AirOrchestra:
    """Main orchestration system"""
    def __init__(self):
        print("[INIT] Initializing Air Instrument Orchestra...")
        
        # Initialize pygame MIDI
        if PYGAME_AVAILABLE:
            pygame.init()
            pygame.midi.init()
            
            # List MIDI devices
            print("\n[MIDI] Available MIDI devices:")
            for i in range(pygame.midi.get_count()):
                info = pygame.midi.get_device_info(i)
                print(f"  {i}: {info[1].decode()}")
            
            # Open default MIDI output
            try:
                self.midi_out = pygame.midi.Output(pygame.midi.get_default_output_id())
                print(f"[OK] MIDI output initialized")
            except:
                self.midi_out = None
                print("[WARNING] MIDI output not available")
        else:
            self.midi_out = None
        
        # Initialize instruments
        self.instruments = {
            'piano': VirtualPiano(self.midi_out),
            'drums': AirDrums(self.midi_out),
            'theremin': VirtualTheremin(self.midi_out),
            'guitar': AirGuitar(self.midi_out)
        }
        
        self.current_instrument = 'piano'
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Initialize MediaPipe
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )
        
        # Visual effects
        self.visualizer = MusicVisualizer()
        
        # Recording
        self.recording = False
        self.recorded_notes = []
        
        print("[OK] Orchestra ready!\n")
    
    def process_frame(self):
        """Process single frame"""
        success, img = self.cap.read()
        if not success:
            return None
        
        img = cv2.flip(img, 1)
        h, w, c = img.shape
        
        # Process hand tracking
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = self.hands.process(img_rgb)
        
        # Prepare hand data
        hands_data = []
        if result.multi_hand_landmarks:
            for hand_idx, (landmarks, handedness) in enumerate(zip(
                result.multi_hand_landmarks, 
                result.multi_handedness
            )):
                hands_data.append({
                    'landmarks': landmarks.landmark,
                    'handedness': handedness.classification[0].label
                })
                
                # Draw hand skeleton
                mp_drawing = mp.solutions.drawing_utils
                mp_drawing.draw_landmarks(
                    img, landmarks, self.mp_hands.HAND_CONNECTIONS
                )
        
        # Process current instrument
        current_inst = self.instruments[self.current_instrument]
        current_inst.process_hands(hands_data)
        current_inst.draw(img)
        
        # Update visualizer
        self.visualizer.update(img)
        
        # Draw UI
        self.draw_ui(img)
        
        return img
    
    def draw_ui(self, img):
        """Draw user interface"""
        h, w = img.shape[:2]
        
        # Instrument name
        cv2.putText(img, f"Instrument: {self.current_instrument.upper()}", 
                   (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)
        
        # Controls info
        controls = [
            "Controls:",
            "Q - Quit",
            "1-4 - Switch instrument",
            "R - Record",
            "P - Playback",
            "Space - Clear"
        ]
        
        y_pos = 80
        for text in controls:
            cv2.putText(img, text, (20, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            y_pos += 25
    
    def run(self):
        """Main run loop"""
        print("[START] Starting Air Orchestra...")
        print("[HELP] Press 'Q' to quit, '1-4' to switch instruments\n")
        
        while True:
            img = self.process_frame()
            if img is None:
                break
            
            # Display
            cv2.imshow("Air Instrument Orchestra", img)
            
            # Keyboard control
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[EXIT] Closing Air Orchestra")
                break
            elif key == ord('1'):
                self.current_instrument = 'piano'
                print("[INFO] Switched to Piano")
            elif key == ord('2'):
                self.current_instrument = 'drums'
                print("[INFO] Switched to Drums")
            elif key == ord('3'):
                self.current_instrument = 'theremin'
                print("[INFO] Switched to Theremin")
            elif key == ord('4'):
                self.current_instrument = 'guitar'
                print("[INFO] Switched to Guitar")
            elif key == ord('r'):
                self.recording = not self.recording
                print(f"[INFO] Recording: {'ON' if self.recording else 'OFF'}")
            elif key == ord(' '):
                self.recorded_notes.clear()
                print("[INFO] Cleared recording")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        if self.midi_out:
            self.midi_out.close()
        pygame.midi.quit()
        pygame.quit()

# ==================== MAIN ====================
if __name__ == "__main__":
    orchestra = AirOrchestra()
    orchestra.run()