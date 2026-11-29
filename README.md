# racing-cars

A 2D autonomous racing simulator built with Python, Pygame, and NumPy that explores reinforcement learning through neuroevolution. Each car uses a small neural network to steer from nine wall-distance readings. Checkpoint progress and lap performance determine which networks survive and seed the next generation. You can train or replay a saved champion on five courses.

## How to run

From the project folder in PowerShell, create a virtual environment and install the dependencies. Pygame Community Edition provides the `pygame` import.

```powershell
python.exe -m venv .venv
.\.venv\Scripts\python.exe -m pip install pygame-ce numpy
.\.venv\Scripts\python.exe .\racing_game.py
```

If your active Python environment already has the dependencies, run `python.exe .\racing_game.py` directly. The following examples assume that environment is active.

```powershell
python.exe .\racing_game.py --help
python.exe .\racing_game.py --track ridge-loop
python.exe .\racing_game.py --car crimson
python.exe .\racing_game.py --track harbor-chicane --car lime
```

| Option | Values | Default |
| --- | --- | --- |
| `--track` | `original`, `desert-oval`, `harbor-chicane`, `ridge-loop`, `switchback-circuit` | `original` |
| `--car` | `classic`, `crimson`, `lime` | `classic` |
| `--headless` | Train without a window or a real-time frame cap | Off |

Liveries share the same handling, collision shape, and track-specific champion save. If the selected track has no save, fresh training starts automatically. When a saved champion exists, both launch modes prompt for a mode in the terminal.

| Key | Mode | Behavior |
| --- | --- | --- |
| `R` | Reset training | Deletes the selected track's saved champion and starts with randomized networks. |
| `W` | Watch champion | Runs the saved network on one car and restarts the run after a lap, crash, or timeout. |
| `C` | Continue training | Seeds a new population with the saved champion and its mutated copies. |

During interactive training, press **Space** to switch to replay once a champion has been saved.

### Headless training

```powershell
python.exe .\racing_game.py --headless --track ridge-loop
```

With a saved champion, **R** resets and **C** continues training without a window. **W** opens the replay window so you can watch the champion. With no saved champion, fresh headless training starts automatically. Headless mode logs each generation in the terminal. Press **Ctrl+C** to stop and save any improvement.

The simulation uses the same rules in both modes. Only interactive mode waits for the 60 FPS cap. Lap times in either mode still use simulation frames divided by 60.

## Repository structure

```text
.
├── racing_game.py              # CLI, configuration, startup modes, simulation loop
├── car.py                      # Vehicle state, movement, collisions, lap progress
├── sensor.py                   # Ray casting and normalized wall distances
├── network.py                  # Dense feed-forward layers and parameter mutation
├── checkpoint.py               # Numbered rectangular checkpoint objects
├── tracks.py                   # TMX parser, route smoothing, road and mask generation
├── utils.py                    # Controls, selection, mutation schedule, HUD, and saves
├── assets/
│   ├── car.png                 # Classic blue sprite
│   ├── car-crimson.png
│   ├── car-lime.png
│   ├── test_map.png            # Visible artwork for the original course
│   └── test_map_border.png     # Collision image for the original course
├── tracks/
│   ├── desert-oval.tmx
│   ├── harbor-chicane.tmx
│   ├── ridge-loop.tmx
│   └── switchback-circuit.tmx
├── docs/
│   └── neural-network.svg     # Network architecture diagram
└── README.md
```

Champion files appear in the project root as `best_brain.pkl` for the original course and `best_brain_<track>.pkl` for the Tiled courses. `.venv/` and `__pycache__/` are local Python environment and cache directories.

## Simulation and vehicle controls

Interactive mode targets 60 FPS. Headless mode advances the same simulation as fast as it can. On each frame, every active car reads its sensors, evaluates its network, applies the outputs, and updates collision and checkpoint state. The HUD displays generation, best score, elapsed simulation time, best lap, and surviving cars.

The vehicle uses a signed speed and heading. Steering adds or subtracts 12 degrees per control update. Forward and reverse change speed by 0.25, with speed limits of 10 forward and 5 in reverse. With neither drive output active, the car decelerates toward zero. Movement projects the speed onto the screen axes using the heading. With zero degrees pointing up, `dx = -speed × sin(heading)` and `dy = -speed × cos(heading)`. A rotated car sprite supplies the pixel mask for track-boundary collisions. Cars are evaluated independently and can overlap each other.

## Track loading and sensors

The original course uses a pair of PNGs. `test_map.png` is the artwork assembled from existing online assets. `test_map_border.png` is converted to a bitmask for wall detection. Its start, finish, and checkpoints are defined in `racing_game.py`.

The other courses use Tiled XML maps. `tracks.py` reads the `Route` polygon from the `Course` object layer, treats it as a closed centerline, and applies three passes of corner cutting. Each pass replaces a segment with points at 25% and 75% along that segment. The same smoothed route and road width generate the visible road and a collision mask whose solid pixels represent off-road areas. The loader also reads `Start`, the horizontal `Finish` gate, and the rectangles in the `Checkpoints` layer, sorting the rectangles by their numeric names.

Open a file in `tracks/` with Tiled to edit its route, width, start, or gates. The `Start` point is the car sprite's top-left position, with the car facing up. After moving the route, align the numbered gates and finish with the new driving line. The rounded road appears in the game window.

Each car casts nine rays across a 120-degree forward arc. Each ray samples the wall mask in one-pixel steps from the car center until it hits a solid pixel, leaves the map, or reaches its 100-pixel range. To account for the sprite's size, the sensor subtracts the distance from the center to the edge of the car's bounding box along that ray.

```text
reading = max(hit_distance - car_edge_distance, 0)
          / (ray_range - car_edge_distance)
```

A reading near zero means the boundary is close to the car. A reading of one means the ray reached its full range.

## Neural network

![Neural network diagram showing nine ray inputs, twenty tanh hidden neurons, and four independent driving controls](docs/neural-network.svg)

Each car has a fully connected, feed-forward `9 → 20 → 4` network. Its 284 trainable parameters comprise 260 weights and 24 biases.

| Layer | Computation | Design rationale |
| --- | --- | --- |
| 9 inputs | One normalized value per sensor ray | The inputs encode local track geometry in the car's frame of reference. The same input layout works on any course, without supplying an image, global position, or checkpoint coordinates. |
| 20 hidden units | `h = tanh(xW₁ − b₁)` | Dense connections let hidden units combine readings from different directions, so they can respond to patterns such as a narrowing gap or an approaching bend. The nonlinear, bounded activation lets the policy represent more than a linear threshold while keeping this layer's outputs in a fixed range. A single hidden layer keeps the number of parameters small for per-frame evaluation and population-based search. |
| 4 outputs | `aⱼ = 1` if `(hW₂)ⱼ > b₂ⱼ`, otherwise `0` | Each output maps directly to an independent forward, reverse, left, or right control. This lets the car accelerate and steer during the same frame. The outputs are discrete and there is no mutual exclusion between opposite controls. |

The policy is reactive. It receives the current ray readings with no recurrent state or explicit speed input. Training can judge a policy by its driving results even though the action thresholds are discrete, because parameter updates use mutation and selection rather than gradients.

## Training model

### Fitness and episode termination

Cars are rewarded for reaching checkpoints in order. Progress gives partially successful policies a useful fitness signal before any car can finish a lap, and ordered gates make it harder to gain score by circling or repeatedly crossing the same gate. Checkpoint detection uses rectangle overlap with the rotated sprite's bounding rectangle. Tiled courses count an upward finish crossing only after every numbered checkpoint has been reached. The original course handles its finish crossing separately.

A car becomes inactive after a wall collision or more than 200 frames without reaching its next checkpoint. A generation ends when any car completes a lap, every car is inactive, or the frame counter exceeds 3,000. The winner is the car with the highest score, using the earlier last-checkpoint frame as the tiebreaker. The score is `completed_laps × lap_bonus + checkpoints_this_lap`. Each course has 15 numbered checkpoints. The lap bonus is 16 on the Tiled courses and 17 on the original course, so a completed lap scores above any partial lap. Lap time is calculated as elapsed frames divided by the target FPS.

### Selection and mutation

1. **Initialize.** Fresh training spawns 20 cars at the same starting position. Each network's weights and biases are sampled independently from a uniform distribution on `[-1, 1]`.
2. **Evaluate.** The cars drive under the same simulation rules. If the best car scores zero, the next generation starts with fresh random networks.
3. **Preserve and mutate.** Once a car scores, its network is deep-copied unchanged into the next population. The other 19 cars receive independently mutated copies of that same network. For each copy, all parameters are blended toward independently sampled random values using `parameter_new = parameter + α × (random_value − parameter)`.
4. **Adjust search strength.** Each offspring uses `α = base × U(0.25, 2.5)`. The base is `0.25` in generations 1–14 and 36–49, and `0.05` in generations 15–35 and 50 onward. Larger steps explore more varied policies, while smaller steps refine the current parent locally.

### Champion persistence

The generation winner seeds the next population. The **saved champion** is the best result recorded for the course across generations. A higher score replaces the saved result. At equal score, a completed lap replaces a missing or slower saved lap time. The pickle stores the network, generation, score, and lap time, allowing replay or a new training population seeded from that network.

### Configuration

Edit the defaults near the top of `racing_game.py` to change population size (`NO_OF_CARS`), time limits (`MAX_FRAMES`, `MAX_IDLE_FRAMES`), mutation strengths (`INITIAL_MUTATION`, `REFINING_MUTATION`), or handling (`MAX_SPEED`, `MAX_ROT_SPEED`, `ACCELERATION`). Sensor geometry lives in `sensor.py`. The hidden-layer width is set when `AbstractCar` constructs its network in `car.py`.
