import cv2
import numpy as np
import mediapipe as mp
import random
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Game parameters
WIDTH, HEIGHT = 1280, 720
GRID_SIZE = 30
GRID_WIDTH = WIDTH // GRID_SIZE
GRID_HEIGHT = HEIGHT // GRID_SIZE

# Colors
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
BLACK = (0, 0, 0)

class SnakeGame:
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.snake = [(GRID_WIDTH//2, GRID_HEIGHT//2)]
        self.direction = (1, 0)
        self.food = self.new_food_position()
        self.score = 0
        self.game_over = False
        self.growing = False
    
    def new_food_position(self):
        while True:
            position = (random.randint(0, GRID_WIDTH-1), random.randint(0, GRID_HEIGHT-1))
            if position not in self.snake:
                return position
    
    def update(self):
        if self.game_over:
            return
            
        # Move snake
        head_x, head_y = self.snake[-1]
        new_x = (head_x + self.direction[0]) % GRID_WIDTH
        new_y = (head_y + self.direction[1]) % GRID_HEIGHT
        new_head = (new_x, new_y)
        
        # Check self-collision
        if new_head in self.snake[:-1]:
            self.game_over = True
            return
        
        self.snake.append(new_head)
        
        # Check food collision
        if new_head == self.food:
            self.score += 1
            self.growing = True
            self.food = self.new_food_position()
        
        # Remove tail unless growing
        if not self.growing:
            self.snake.pop(0)
        else:
            self.growing = False

# Initialize game
game = SnakeGame()

# Initialize camera
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

last_update_time = time.time()
update_interval = 0.1  # seconds

cv2.namedWindow('Finger Tracking Snake Game', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Finger Tracking Snake Game', WIDTH, HEIGHT)

def process_hand_movement(results, game):
    if not results.multi_hand_landmarks or game.game_over:
        return
        
    hand_landmarks = results.multi_hand_landmarks[0]
    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    
    # Convert to grid coordinates
    finger_x = int(index_tip.x * GRID_WIDTH)
    finger_y = int(index_tip.y * GRID_HEIGHT)
    
    # Get snake head position
    head_x, head_y = game.snake[-1]
    
    # Determine direction (simple version that worked well)
    dx = finger_x - head_x
    dy = finger_y - head_y
    
    if abs(dx) > abs(dy):
        new_dir = (1 if dx > 0 else -1, 0)
    else:
        new_dir = (0, 1 if dy > 0 else -1)
    
    # Prevent 180-degree turns
    if (new_dir[0] != -game.direction[0] or new_dir[1] != -game.direction[1]):
        game.direction = new_dir

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Mirror the frame
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Hand tracking
    results = hands.process(rgb_frame)
    
    # Game board
    game_board = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    
    # Draw food
    fx, fy = game.food
    cv2.circle(game_board, 
              (fx * GRID_SIZE + GRID_SIZE//2, fy * GRID_SIZE + GRID_SIZE//2),
              GRID_SIZE//2, RED, -1)
    
    # Draw snake
    for i, (x, y) in enumerate(game.snake):
        color = (0, 200, 0) if i == len(game.snake)-1 else GREEN
        cv2.circle(game_board, 
                  (x * GRID_SIZE + GRID_SIZE//2, y * GRID_SIZE + GRID_SIZE//2),
                  GRID_SIZE//2 - 1, color, -1)
    
    # Game update
    current_time = time.time()
    if current_time - last_update_time > update_interval:
        last_update_time = current_time
        
        if results.multi_hand_landmarks:
            process_hand_movement(results, game)
        
        game.update()
    
    # Draw hand landmarks
    if results.multi_hand_landmarks:
        mp_drawing.draw_landmarks(frame, results.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)
    
    # UI elements
    cv2.putText(game_board, f"Score: {game.score}", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, WHITE, 2)
    
    if game.game_over:
        cv2.putText(game_board, "GAME OVER", (WIDTH//2-180, HEIGHT//2-50),
                   cv2.FONT_HERSHEY_SIMPLEX, 2, RED, 4)
        cv2.putText(game_board, "Press R to restart", (WIDTH//2-150, HEIGHT//2+50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, WHITE, 2)
    
    # Combine frames
    frame_resized = cv2.resize(frame, (WIDTH, HEIGHT))
    combined = cv2.addWeighted(frame_resized, 0.3, game_board, 0.7, 0)
    cv2.imshow('Finger Tracking Snake Game', combined)
    
    key = cv2.waitKey(1)
    if key == ord('q'):
        break
    elif key == ord('r') and game.game_over:
        game.reset()

cap.release()
cv2.destroyAllWindows()