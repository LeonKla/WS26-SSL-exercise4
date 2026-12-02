# SSL Student Strategy API

This package provides a simulator-independent SSL strategy framework, where strategy commands use physical units (for example, linear velocities in meters per second and angular velocities in radians per second). It has no runtime dependencies and requires Python 3.10 or newer.

Instructions for Ubuntu (For macOS and windows there are some extra files provided): First create a folder (for example `robocup_project`), then clone the rSoccer repository, then clone this `ssl_strategy_api` repository. After that, create `rsoccer_venv` inside the `rSoccer` repository, activate it, and install both packages:

```sh
mkdir -p robocup_project
cd robocup_project

git clone <RSOCCER_REPO_URL>
git clone <SSL_STRATEGY_API_REPO_URL>

cd rSoccer
python3.10 -m venv rsoccer_venv
source rsoccer_venv/bin/activate
python -m pip install -e .
python -m pip install --no-deps -e ../ssl_strategy_api
```

Replace `<RSOCCER_REPO_URL>` and `<SSL_STRATEGY_API_REPO_URL>` with the real repository URLs.

Note: use Python 3.10 or higher; ideally use python version 3.10 explicitly when creating the virtual environment.

`--no-deps` is safe for the shared API because it has no third-party dependencies; `-e` makes the venv import the package directly from this workspace, so local edits are immediately available.

## Strategy Interface

`WorldState` contains the ball, blue and yellow robot mappings, field geometry, and optional frame metadata. Positions are in meters, linear velocities are in m/s, headings are radians, and angular velocities are in rad/s. Velocity values may be absent; `velocity_source` distinguishes measured, estimated, and unavailable planar velocity. rSoccer provides you already with a velocity observation for the ball and robots. Though when you use other simulators (e.g. grSim) the velocities may need to be estimated by you.

Strategies implement the function `decide(state, config)`. This function gets the current state of the game (e.g. robot positions, ball position) and config (e.g. which team are we handling? for example YELLOW_TEAM, which robots are we controlling? e.g. controlled_robot_ids= (0,1)) as arguments and return a mapping from controlled robot IDs to `RobotIntent` (which is an action for each robot). Intents use field-frame velocities in physical units. Set `kick_speed_mps` to a value from 0 to 5; zero means no kick. The dribbler remains a boolean. For example, `RobotIntent(kick_speed_mps=2.5)` requests a 2.5 m/s kick.

`MotionLimits()` centrally caps planar speed at 2.0 m/s by vector magnitude and angular speed at 3.0 rad/s. For example, a request of `(vx_mps=2, vy_mps=2)` has magnitude about 2.83 m/s, so it is scaled to about `(1.41, 1.41)` while preserving direction. A task may configure lower limits, but not higher ones. Runners use this shared default rather than redefining limits at each command call. The rSoccer command adapter also rotates field-frame velocity into robot-relative command coordinates.

## Example Goalkeeper Environment

Initially, we provide a complete goalkeeper baseline in two versions:

- Rule-based goalkeeper: `src/ssl_strategy_api/strategies/goalkeeper.py`
- RL-based goalkeeper (Q-table style): `src/ssl_strategy_api/strategies/goalkeeper_rl.py`

You can run an example environment that uses the rule-based goalkeeper while a ball is repeatedly shot against it, so you can observe the baseline behavior:

```sh
python -m ssl_strategy_api.run_demos.run_rsoccer_goalkeeper
```

## Run Exercise 1

Run Exercise 1 with:

```sh
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise1
```

In the default setup, blue controls robot id 0 with the striker strategy (student side), and yellow uses an idle goalkeeper strategy.

Choosing the goalkeeper strategy

In the Exercise 1 runner, the yellow strategy is selected through the `--yellow-strategy` argument.
By default, it uses the idle goalkeeper:

```text
default="ssl_strategy_api.strategies.idle_goalkeeper_rl:IdleGoalkeeperStrategy"
```

You can switch to other provided goalkeeper baselines by changing that default in the parser:

- Rule-based goalkeeper:

```text
default="ssl_strategy_api.strategies.goalkeeper:GoalkeeperStrategy"
```

- RL-based goalkeeper (Q-table):

```text
default="ssl_strategy_api.strategies.goalkeeper_rl:QTableGoalkeeperStrategy"
```

You can also choose the goalkeeper at runtime without editing code:

```sh
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise1 --yellow-strategy ssl_strategy_api.strategies.goalkeeper:GoalkeeperStrategy

python -m ssl_strategy_api.run_demos.run_rsoccer_exercise1 --yellow-strategy ssl_strategy_api.strategies.goalkeeper_rl:QTableGoalkeeperStrategy
```

Rendering and duration options

If you do not want the simulator window to open, run in headless mode:

```sh
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise1 --no-render
```

This is useful for longer runs, batch evaluations, or RL training loops where visual rendering is unnecessary and can slow execution.

You can also control the maximum run duration:

```sh
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise1 --duration-seconds 300
```

The default duration is 90 seconds.

## Run Exercise 1 Evaluation

Run the Exercise 1 evaluation file with:

```sh
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise1_eval
```


### Exercise 1 vs Exercise 1 Eval

`run_rsoccer_exercise1.py` and `run_rsoccer_exercise1_eval.py` are very similar, but they are used for different purposes.

- `run_rsoccer_exercise1.py` is episode-based. The episode stops when the ball goes out of the field bounds, a goal is scored, or the ball is idle in the opponent goal area. Then a new episode is started and the blue robot along with the ball are respawned in random positions in the field. This is useful for RL training episodes and quick checks of rule-based strategies.
- `run_rsoccer_exercise1_eval.py` is the final evaluation runner. The episode does not stop on those events. Instead, when the ball goes out of the field bounds, a goal is scored, or the ball is idle in the opponent goal area, the ball is immediately respawned at a random valid position on the field, while robot positions remain unchanged.

## Exercise 2: Conflict Avoidance

The blue robot must reach its target position (orange circle on tha field) without touching any yellow robot, leaving the field, or entering the opponent goal area. Implement your strategy in `src/ssl_strategy_api/strategies/conflict_avoidance.py`. The runner calls `set_target(x, y)` on your strategy at the start of every episode; yellow robots are in `state.robots_yellow`. The reward function in `_calculate_reward_and_done` (`run_rsoccer_exercise2.py`) is left for you to implement in case you want to use an RL strategy.

**Robot size and collisions.** Every robot is a circle with a radius of 0.09 m (18 cm diameter). A collision is detected when the distance between the centres of the blue robot and any yellow robot is at most 0.18 m (0.09 m + 0.09 m), which means the robots touch. The collision check adds no safety margin: passing at 0.19 m is not a collision (if you want any extra margin, it has to come from your own strategy). The blue robot leaves the field when its centre crosses a field line.

```sh
# random episodes with static yellow robots
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2
# random episodes with 10 yellow robots instead of 5
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2 --num-obstacles 10
# random episodes with moving yellow robots (each axis of the velocity (vx and vy) is constant and random in [-1, 1] m/s per episode and per robot. For example yellow_robot1 can have a ux = 0.5 and uy = -0.2 and yellow_robot2 can have a ux = -0.7 and uy = 0.4)
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2 --obstacle-speed 1
# harder random episodes: more yellow robots on the straight path to the target (levels 1-5)
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2 --difficulty 3
# the following 3 fixed scenarios are provided to test your strategies
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2_eval --scenario basic
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2_eval --scenario static
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2_eval --scenario dynamic
# all fixed scenarios in a row
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise2_eval --scenario all
```

### `run_rsoccer_exercise2.py` (develop and test your strategy)

Runs episodes back to back for `--duration-seconds` (default 90). Every episode uses new random positions on the right side of the field (x > 0):

- 5 yellow robots (`--num-obstacles`), not overlapping each other. They are static unless you set `--obstacle-speed` u (each velocity axis is drawn then once per episode from [-u, u] m/s and then stays constant; the yellow agents bounce back to the field if they reach the boundaries of the field).
- the blue robot with a random heading, outside the opponent goal area and on the right side of the field.
- a target in the right field, outside the opponent goal area and not on any robots' initial position.

**Difficulty levels (`--difficulty 1..5`, default 1).** Without any conflicting robots on the blue agent's path, the blue robot can simply drive straight to the target, so the level controls how often the yellow robots stand on that straight path. Each of the first 5 yellow robots is independently placed on the straight line from the blue start to the target with the probability shown on the table below (each robot is shifted sideways from the line by a random amount of up to 0.5 m on either side, so the robots are spread out around the path instead of standing exactly on it, and some only sit near the line). The other robots (if there are more than 5) are placed anywhere on the right side of the field. Thus they may also end up on the path of the blue robot by chance. At higher difficulty levels the target is also farther from the blue robot's starting position.

| Level | Chance that each yellow robot is on the path | Minimum blue-robot-to-target distance |
|---|---|---|
| 1 | 10% | none (random) |
| 2 | 25% | none (random) |
| 3 | 50% | 1.5 m |
| 4 | 70% | 1.5 m |
| 5 | 80% | 2.0 m |


An episode ends if the blue robot collides with any other robot, leaves the field, enters the opponent goal area, reaches the target, or after 30 seconds have passed. A new random episode then starts, and a summary of the outcomes is printed at the end. Use `--seed` for reproducible layouts. `Exercise2Env()` can also be used directly for RL: each `reset()` draws a new layout.

### `run_rsoccer_exercise2_eval.py` (fixed scenarios for testing your strategies)

- Scenarios (`--scenario`): `basic` (no yellow robots, just avoiding entering the opponent's goal area), `static` (3 fixed yellow robots), `dynamic` (3 static yellow robots and 1 yellow robot moving), or `all` to run the three in a row. Moving robots can roam anywhere in the field and bounce off the field lines.
- Each scenario defines its own blue start, yellow robots and target. The blue robot has 30 seconds to reach the target position. Reaching the target stops the run and prints the remaining seconds; any failure stops the run and reports the reason with 0 seconds remaining.

## Exercise 3: Pass, shoot and defend

Implement the two blue strategies (passer and striker) in
`src/ssl_strategy_api/strategies/exercise3_blue.py` and the two yellow strategies
(goalkeeper and interceptor) in `src/ssl_strategy_api/strategies/exercise3_yellow.py`.
Set `TEAM_NAME` at the top of these files so that we can test your implementations (of blue or yellow team) against the implementations of other teams.
Blue robot 0 passes to blue robot 1, which receives the ball and shoots at the
right goal. Yellow robot 1 intercepts passes and yellow robot 0 is the goalkeeper.

Each episode in `src/ssl_strategy_api/run_demos/run_rsoccer_exercise3.py` starts with random positions (in metres):

| Robot | Role | Initial centre position |
|---|---|---|
| Blue 0 | Passer | `-3.5 < x < -1.5`, `-3 < y < 3` |
| Blue 1 | Striker | `1.5 < x < 3.5`, `-3 < y < 3` |
| Yellow 1 | Interceptor | `-1.5 < x < 1.5`, `-3 < y < 3` |
| Yellow 0 | Goalkeeper | `(4.3, 0)` |

The ball starts within 0.3 m of the blue robot with id=0 and inside `-3.5 < x < -1.5`,
`-3 < y < 3`, without overlapping with any robot. Robot starting positions also do not overlap with each other.

### Episode stop conditions in run_rsoccer_exercise3

In run_rsoccer_exercise3, an episode ends and a fresh random layout starts when any of these happens:

- **Goal:** a goal is scored.
- **Out of bounds:** the ball gets out of the bounds of the field.
- **Interception:** the ball centre is less than 0.15 m from yellow robot 1's
  centre and their relative speed is at most 0.4 m/s for 10 consecutive steps
  (0.25 simulated seconds). This is a heuristic way to identify ball interception.
- **Stationary ball:** the ball moves slower than 0.06 m/s for two consecutive
  simulated seconds while `x < -3.5` or `x > 3.5`. A stationary ball with
  `-3.5 <= x <= 3.5` does not
  trigger this rule.
- **Timeout:** 60 simulated seconds have passed.
- **Blue robot in the yellow goal area:** either blue robot's centre enters or touches the boundary of the yellow team's (right) goal area.

### Assigned areas and commands

Blue robot 0 should always remain in the rectangle defined by the following coordinates: `-3.5 < x < -1.5` and `-3 < y < 3`. Blue robot 1 should remain in `1.5 < x < 3.5` and `-3 < y < 3`. Yellow robot 1 in `-1.5 < x < 1.5` and `-3 < y < 3`. Yellow robot 0 (Goalkeeper) should remain at `3.5 < x < 4.7`and `-3 < y < 3` Its centre may go up to x = 4.7, so standing on the goal line is not a foul.

These are boundaries on the robot's centre. Your strategy should keep each robot inside its area. In the evaluation, every time a robot's centre leaves its area, it is counted as an out-of-area event for its team.


```sh
# Training episodes run until Ctrl+C; optionally set a simulated-time limit.
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise3
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise3 --no-render --seed 1 --duration-seconds 300

# Evaluation runs for 60 simulated seconds
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise3_eval
python -m ssl_strategy_api.run_demos.run_rsoccer_exercise3_eval --no-render --seed 1
```

Both runners accept `--passer-strategy`, `--striker-strategy`,
`--goalkeeper-strategy` and `--interceptor-strategy` in `module:ClassName`
format. Training resets strategy state between episodes.

### Evaluation: when the ball respawns

Evaluation runs for 60 simulated seconds in total. Instead of ending, it
respawns the ball and continues when any of the following events happen:

- **Goal:** a goal is scored.
- **Out of bounds:** the ball gets out of the bounds of the field.
- **Interception:** same definition as in the stopping condition of run_rsoccer_exercise3.
- **Stationary ball:**  the ball moves slower than 0.06 m/s for two consecutive simulated seconds while x < -3.5 or x > 3.5 (same as in training), or for more than 10 simulated seconds anywhere on the field.

On a respawn, the ball is placed within 0.3 m of blue robot 0, inside the passer's area (-3.5 < x < -1.5, -3 < y < 3) and without overlapping any robot. If blue robot 0 is outside its area, so no such spot exists, the ball is placed at a random position inside the passer's area instead. On a respawn the robots staty where they were, except that they stop moving:

- Positions and headings stay the same.

- Strategy state stays the same, so your strategy keeps its own memory.
Velocities are set to 0. 

- Every robot stands still after the respawn (velocity = 0), with no momentum from before, and has to speed up again from rest.


The evaluation window shows a line at the top with both team names, in the form
`Blue Team (name) - Yellow Team (name)`. Each name is the `TEAM_NAME` set in the
file that provides that team's strategies. Below it, the overlay shows six counters:

- **Blue Team Goals:** goals scored by the blue team.
- **Blue Team Fouls / Yellow Team Fouls:** collision fouls committed by each
  team, following the SSL "Crashing" rule (see below).
- **Blue Out of Area / Yellow Out of Area:** times a robot with an assigned area
  left it (see below).
- **Ball Interceptions:** interceptions by yellow robot 1.

**Team fouls (crashing).** When robots of different teams collide, the
difference of their velocity vectors (taken just before the impact) is projected
onto the line through both robot centres. If that projection is greater than
1.5 m/s, the faster robot's team commits a foul. Though, if the two robots' speeds also
differ by less than 0.3 m/s, both teams commit a foul. Slower contacts, and
contacts between robots of the same team, are not fouls. A crash is counted once
per contact. It can be counted again after the robots separate, or after two
simulated seconds of continuous contact. The check is in
`src/ssl_strategy_api/helpers/fouls.py` (`crash_fouls`, `CrashFoulTracker`),
based on rule 8.4.2 of the
[SSL rules](https://robocup-ssl.github.io/ssl-rules/sslrules.html).

**Out of area.** Dashed red rectangles mark the blue robots' assigned areas and
the interceptor's (yellow robot with id=1) and goalkeepr's (yellow robot with id=0) area. These lines are visual guides, not barriers. An
out-of-area event is counted separately for each robot with an assigned area
when its centre leaves or touches its boundary. Another one is counted for that
robot every two simulated seconds (80 steps) it remains outside. Returning
inside resets its timer, so leaving again counts immediately. A ball respawn
resets all these timers. If a robot is still outside, a new one is counted on
the next step. The robots are not restricted in evaluation, fouls and out-of-area events do not stop play. However, they are recorded as negative performance indicators and negatively affect your strategies' score.

## Exercise 4: Sim-to-sim (Exercise 3 on grSim)

Exercise 4 is Exercise 3 (pass, shoot and defend) run in a second simulator, grSim, to check
that your strategies also work outside rSoccer. You still develop and train in rSoccer; grSim
is used only for the evaluation (60 simulated seconds, with the scoreboard counters printed in
the terminal and shown in a small window).

Implement the two blue strategies in `src/ssl_strategy_api/strategies/exercise4_blue.py` and the
two yellow strategies in `src/ssl_strategy_api/strategies/exercise4_yellow.py` (same classes
as in Exercise 3, set `TEAM_NAME` at the top of these files).

There are two differences to Exercise 3. Everything else stays as in Exercise 3.

**1. The interceptor's area:** yellow robot 1 (the interceptor) may move in a larger area,
`-3.5 < x < 3.5`, `-3 < y < 3`, which includes the passer's and striker's areas. Leaving this
larg area still raises an out-of-area event for the yellow team. The interceptor still
starts at a random position in `-1.5 < x < 1.5`, `-3 < y < 3`.

**2. Vision noise:** a real camera system does not give exact positions, and robots or the ball
can be missing from a frame. The noise is off by default. The following options set it:

| Option | Meaning | Range |
|---|---|---|
| `--noise-mm` | Standard deviation of the position error (x and y) of the ball and of every robot, in mm | 0 to 50 |
| `--noise-deg` | Standard deviation of the heading error of every robot, in degrees | 0 to 10 |
| `--robot-vanish-prob` | Probability that a robot is missing from a frame (every robot, both teams) | 0 to 0.5 |
| `--ball-vanish-prob` | Probability that the ball is missing from a frame | 0 to 0.5 |

What this does:

- In every frame, new random errors are drawn for the position of the ball and of every robot, and for
  the heading of every robot (the ball has no heading). The errors follow a Gaussian distribution with the
  standard deviation you set, and they are independent of the previous frame and independent for every
  robot and the ball. A robot that stands still is therefore reported at a slightly different position in
  every frame: the values your strategy receives jump around the true position. The grSim window
  still shows the true positions, because the errors are only in the state your strategy receives. These
  are the same kind of settings as grSim's own "Gaussian noise" and "Vanishing" options (grSim uses mm for
  the position and degrees for the heading).
- A vanished robot is missing from `state.robots_blue` or `state.robots_yellow` in that frame, and a
  vanished ball is `state.ball = None`. Each robot and the ball vanish independently in every frame,
  usually for a single frame. Your strategy has to work when a robot or the ball is missing.
- Unlike rSoccer, grSim does not give the velocities. The API gives your strategy an **estimate** of them
  (`velocity_source` is `ESTIMATED`), calculated from the positions of two successive frames. When the noise
  is on, these are the noisy positions, so the estimates jump much more than the real velocities (for
  example, 3 mm of position noise gives a speed error of about 0.25 m/s on each axis). After a robot or the
  ball was missing, it has no velocity (`None`) for one frame. The angular velocity of the robots is not
  provided in grSim.
- You do not have to use our velocity estimates. Your strategy can remember the positions it received in
  the last frames and calculate its own velocities, for example from several frames or from filtered
  positions. This usually works much better with noise.
- The noise is only in the state your strategy receives. The referee and the counters (goals, fouls,
  out-of-area events, interceptions, respawns) always use the exact positions, and the robots are
  controlled in their real direction.
- `--seed` also fixes the noise, so the same seed gives the same noise.

### Create the grSim environment

grSim is controlled through the TeamControl package. Create a separate virtual environment
`grsim_venv` for it, inside the TeamControl repository (in the same folder where you cloned the
other repositories, the `ssl_strategy_api` repository must already be there):

```sh
cd robocup_project

git clone -b lab-course --single-branch https://github.com/WSU-TurtleRabbit/2025-TeamControl.git

cd 2025-TeamControl
python3.10 -m venv grsim_venv
source grsim_venv/bin/activate
python -m pip install -e .
python -m pip install --no-deps -e ../ssl_strategy_api
python -m pip install pygame
```

`-b lab-course --single-branch` downloads only the `lab-course` branch of the TeamControl repository. On macOS the commands are the same as above
(use `python3.10 -m venv grsim_venv` and `source grsim_venv/bin/activate`). On Windows use
`py -3.10 -m venv grsim_venv` and `grsim_venv\Scripts\Activate.ps1`.

### Start grSim and run the evaluation

Start grSim in Docker and wait until the grSim window is shown at
http://localhost:6080 

On Linux, Windows and Macs with an Intel processor:

```sh
docker run --rm -p 6080:6080 -p 20011:20011/udp --add-host=host.docker.internal:host-gateway alibmj/ssl_lab
```

On Macs with Apple silicon (M1, M2, M3, M4, ...):

```sh
docker run --rm --platform linux/amd64 -p 6080:6080 -p 20011:20011/udp alibmj/ssl_lab
```

On Apple silicon the image runs under emulation, so
grSim may run slower; the evaluation still covers 60 simulated seconds but can take longer in real time.

grSim must use the Division B field (9 x 6 m) and at least 2 robots per team. Then, in
another terminal with `grsim_venv` active, run the evaluation:

```sh
python -m ssl_strategy_api.run_demos.run_grsim_exercise4
```

The runner uses the strategies in `src/ssl_strategy_api/strategies/exercise4_blue.py` and
`src/ssl_strategy_api/strategies/exercise4_yellow.py`. Use `--seed` for a reproducible start
and `--no-window` to skip the scoreboard window.

To run it with vision noise (3 mm position error, 2 degrees heading error, and a robot or the ball
missing in about 5 % of the frames):

```sh
python -m ssl_strategy_api.run_demos.run_grsim_exercise4 \
  --noise-mm 3 --noise-deg 2 --robot-vanish-prob 0.05 --ball-vanish-prob 0.05
```

