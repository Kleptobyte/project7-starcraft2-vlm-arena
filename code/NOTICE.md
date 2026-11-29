# Sources

- [PySC2 4.0.0](https://github.com/google-deepmind/pysc2/tree/v4.0):
  game lifecycle, stepping, native observations and replay access. Workers use
  its private controller interfaces.
- [Blizzard SC2 API](https://github.com/Blizzard/s2client-proto):
  raw unit state, debug setup and executable commands.
  [Linux SC2 4.10 and Flat64](https://github.com/Blizzard/s2client-proto/blob/master/docs/linux.md)
  are downloaded separately under Blizzard's AI/ML license. Asset hashes and
  the download URL are in [bootstrap.py](bootstrap.py).
- [dm_env](https://github.com/google-deepmind/dm_env): observation and action
  specifications. The reset/step adapter here is a custom parallel interface.
- [Ollama](https://github.com/ollama/ollama): optional local vision-model serving.
  Model weights and their licenses are separate. Tags can change; runs record
  the resolved digest, and `--expected-model-digest` rejects a mismatch.
- [alignmutex](third_party/alignmutex/NOTICE): unmodified GPL-3.0 source from
  JustinAWei/local-play-bootstrap. Its complete license, immutable source URLs
  and hashes accompany it. Compiled locally for SC2's misaligned mutexes under
  Linux Rosetta; disabled by default on native x86-64.

Squad ownership, dispatch validation, action menus, scheduling, logs and the RL
adapter are implemented here. This is not a SMACv2 or PettingZoo implementation.
The Python lockfile fixes dependency versions; Ubuntu/apt rebuilds are not
bit-identical.

## Inference study

The study in `studies/inference` evaluates a fixed Gemma 4 model served through Ollama, using the PySC2 arena. Persistent commands and event-triggered requests have prior work, including [LLM-PySC2](https://arxiv.org/html/2411.05348v2) and [JEV-Star](https://arxiv.org/html/2609.27331v1). No upstream scheduling code or model weights are included.

The [running-clock comparison](studies/realtime/) uses the same Gemma 4 checkpoint. The [model-input study](studies/inputs/) also uses [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct). Each study records the local model digest.
