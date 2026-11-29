# StarCraft II VLM Arena

Project 7: Multi-Agent Adversarial RTS. CPSC 4420/6420, Clemson University.

A small vision-language model (VLM), Gemma 4, plays StarCraft II by picking one option from a short list, and code carries the choice out. With the game paused for its replies, the VLM won 3 of 5 full matches against the game's built-in Hard AI, where a fixed script won 4 of 5. In real-time squad fights the VLM won 23 of 72, where the script won 56. With its orders delayed as long as the VLM's replies, the script won 16.

## Project requirements

| Requirement | Result | Study |
| --- | --- | --- |
| A VLM plays a simple RTS level | 3 of 5 full matches won against the Hard AI | `code/studies/match` |
| Real-time squad fights | The VLM won 23 of 72, a fixed script 56, and the script with the VLM's delays 16 | `code/studies/repeats`, `code/studies/controls` |
| Full gameplay to the end condition | One recorded match, from the opening to victory | `demo/full-match` |
| Task decomposition to reduce computation | Asking the VLM only on game events made 62% fewer calls, with the game paused | `code/studies/inference` |
| Play-style preferences and ablation | Rush, turtle, and resource-gathering instructions changed how the VLM played | `code/studies/match-styles` |
| A player can lose while the team wins | One squad lost every Marine in 41 of 184 team wins | `code/studies/styles` |
| VLM with reinforcement learning | A trained policy that can ask the VLM won 45 of 72 squad fights | `code/studies/gate` |

Team building was not tested, because Marines are the only army unit.

## How the VLM controls the game

```mermaid
flowchart LR
  G[StarCraft II] -->|screenshot and game state| V[VLM]
  V -->|one option from a short list| C[Code]
  C -->|orders| G
```

## One order in a real-time squad fight

```mermaid
sequenceDiagram
  participant G as StarCraft II
  participant C as Code
  participant V as VLM
  G->>C: squad view
  C->>V: screenshot, unit list, and order menu
  Note over G: the fight continues
  V->>C: ATTACK a target, about 2.6 seconds later
  C->>G: the order, if its target is still in view
```

## Contents

| Folder | Contents |
| --- | --- |
| `code/arena` | The game runner, the worker that sends orders, and the controllers |
| `code/studies` | One folder per experiment, with one row per game and a script that recounts the results |
| `demo` | Two recorded games: a full match and a team squad fight |

## Recounting a result

```sh
python3 code/studies/controls/analyze.py
```

Each `analyze.py` recounts its study's results from the saved game table. It starts neither the game nor the model. The request-frequency study keeps its counts as tables in `code/studies/inference/results`.
