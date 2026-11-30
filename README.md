<div align="center">

# RobotWorld

**English** | [简体中文](README.zh-CN.md)

### Benchmarking Multimodal Agents for Robot Use Across Diverse Tasks and Embodiments

[![Project](https://img.shields.io/badge/Project-Page-2563eb)](https://robotworldai.github.io/)
[![Paper](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/abs/2610.10409)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Papers-ffd21e)](https://huggingface.co/papers/2610.10409)
[![Leaderboard](https://img.shields.io/badge/Results-Leaderboard-0ea5e9)](https://robotworldai.github.io/#leaderboard)
[![WeChat](https://img.shields.io/badge/WeChat-Community-07C160?logo=wechat&logoColor=white)](#community)

<a href="https://robotworldai.github.io/#showreel">
  <img src="https://robotworldai.github.io/assets/images/showreel-poster.png" alt="Watch RobotWorld in 45 seconds" width="720">
</a>

**[▶ Watch RobotWorld in 45 seconds](https://robotworldai.github.io/#showreel)** · [中文版](https://robotworldai.github.io/zh/#showreel)

[Tasks & recordings](https://robotworldai.github.io/#gallery) · [Results](https://robotworldai.github.io/#leaderboard) · [Protocol](https://robotworldai.github.io/#protocol) · [Analysis](https://robotworldai.github.io/blog/)

**84 tasks · 20 simulator integrations · Manipulation, locomotion, driving & flight**

</div>

## 🗞️ News

- **2026-11-27**: Public Harbor packaging is live — run RobotWorld tasks with Claude Code or Codex through Harbor.
- **2026-10**: Paper and project site released — [arXiv:2610.10409](https://arxiv.org/abs/2610.10409) · [robotworldai.github.io](https://robotworldai.github.io/)

## ✨ Highlights

- **Cross-embodiment robot use** — one shared agent interface over manipulation, mobile manipulation, locomotion, driving and flight.
- **84 packaged Harbor tasks** — each task ships observations, bounded robot tools, a native step budget and an independent verifier.
- **Agent sees tools, not the checker** — simulation pauses while the agent reasons; scores come from executable checks, not the agent's self-report.
- **Browse before you scale** — task videos, trajectories and the live leaderboard are on the [project site](https://robotworldai.github.io/).

## 🤖 What is RobotWorld?

RobotWorld packages robot-control tasks from 20 simulators for Harbor. An agent observes the scene and sends robot commands over MCP. The simulator advances the episode and records the outcome. Harbor runs a separate verifier to score the trajectory.

This repository is the runnable task suite and Harbor entry points. Historical paper episodes and newer CLI-agent results are summarised on the [leaderboard](https://robotworldai.github.io/#leaderboard); treat those as evaluation snapshots, not a guarantee that every task has a verified successful trajectory on your host.

## 🚀 Quick start

Use an **amd64 Linux** host with Docker, NVIDIA Container Toolkit, a compatible GPU driver and `zstd`. Run the commands below from the repository root.

### 1. Install

```bash
git clone https://github.com/robotworldai/robotworld.git
cd robotworld
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install 'harbor==0.24.0' PyYAML huggingface_hub
```

### 2. Assets and simulator images

Start with the RoboCasa drawer example. Download assets for each additional benchmark with `--bench`. The image archive is shared across tasks (12.42 GiB compressed) — import it once per Docker host. For restricted repositories, use a Hugging Face account with read access.

Some tasks bind-mount upstream source code. Before downloading their assets, restore the matching checkout from `sources.lock.json`. For the two-task example below, run `python scripts/fetch_sources.py humanoid_soccer` followed by `python scripts/download_assets.py --bench humanoid_soccer`. For all pinned checkouts, use `python scripts/fetch_sources.py --all`.

```bash
python scripts/download_assets.py --bench robocasa
hf download visity/RobotWorld-Images --repo-type dataset \
  --revision 2f8c0e5f33d481c2dfa699dd523041c917a39273 --local-dir var/image-bundle
bash var/image-bundle/import_images.sh var/image-bundle
```

The asset downloader checks the manifest and file hashes. The image importer checks the archive parts and loaded image IDs. Harbor builds the agent and verifier images from the Dockerfiles in each task. Some benchmarks need extra setup, including the upstream data agreement for BEHAVIOR-1K.

[Asset guide](docs/ASSETS.md) · [Image bundle](docs/PREBUILT_IMAGES.md)

OmniIsaacGymEnvs needs the original Isaac Sim 4.0 Gym extension, including its license archive. Use the [extension extraction script](third_party/benchmarks/omniisaacgymenvs/compat/extract_gym.py) with the pinned image.

The [asset release](https://huggingface.co/datasets/visity/RobotWorld-Assets/tree/c7fcb40e7c503cc137a24ce53e5198b7222d0798) includes a runtime supplement for OmniDrones and RoboLab. Five files come directly from NVIDIA; the downloader checks their SHA-256 before installation.

### 3. Credentials

Set credentials in the shell where you launch Harbor, or inject them from your secret manager. For Claude Code in Bash:

```bash
read -rp 'Model ID: ' MODEL_ID
read -rsp 'Anthropic API key: ' ANTHROPIC_API_KEY
echo
export ANTHROPIC_API_KEY
```

Set `MODEL_ID` to the model identifier on your account. Claude Code uses `ANTHROPIC_API_KEY` and optionally `ANTHROPIC_BASE_URL` for a Messages-compatible endpoint. To run Codex, set `OPENAI_API_KEY`, use `--agent codex` and pass `--model "openai/$MODEL_ID"`. Codex also supports subscription login. The Hugging Face CLI stores download credentials separately. The launcher creates the simulator episode token for each job.

[Agent configuration](docs/HARBOR_BUILTIN_AGENTS.md)

### 4. Run one task

```bash
export WORLD_ASSETS="$PWD/Assets"
bash scripts/harbor_run.sh --path tasks/close-drawer --agent claude-code \
  --model "anthropic/${MODEL_ID:?Set MODEL_ID to your provider model ID}" \
  --n-attempts 1 --n-concurrent 1 --jobs-dir "$PWD/outputs/harbor"
```

### 5. Run multiple tasks

```bash
python scripts/make_harbor_job.py --agent claude-code --model "anthropic/$MODEL_ID" \
  --task close-drawer --task play-soccer --attempts 1 --concurrency 1 \
  --output var/jobs/two-tasks.yaml
bash scripts/harbor_run.sh --config var/jobs/two-tasks.yaml
```

Use `--task all` for the full suite. Each trial writes its agent trace to `agent/`, simulation state and video to `artifacts/simulation/`, and score to `verifier/reward.txt` under the job directory. The job-level `result.json` reports scores and trial exceptions.

[Task catalog](docs/TASK_NAMES.md) · [Task development](docs/HARBOR_DEVELOPMENT.md)

## 📚 Documentation

| Guide | Contents |
| --- | --- |
| [Harbor overview](docs/HARBOR.md) | How tasks, agents and verifiers fit together |
| [Assets](docs/ASSETS.md) / [Prebuilt images](docs/PREBUILT_IMAGES.md) | Pinned downloads, access and licences |
| [Built-in agents](docs/HARBOR_BUILTIN_AGENTS.md) | Claude Code, Codex and credential wiring |
| [Task names](docs/TASK_NAMES.md) | CLI IDs and historical aliases |
| [Task development](docs/HARBOR_DEVELOPMENT.md) | Regenerating and verifying task packages |
| [Legacy evaluation](docs/LEGACY_EVALUATION.md) | Pre-Harbor rollout notes |

## 🧪 Tasks and results

Task directory names under [tasks/](tasks/) are the IDs accepted by Harbor:

```bash
ls tasks
```

Each task's `instruction.md` specifies the robot interface and native step limit. Simulation pauses between actions. A successful episode can end before its limit. Check the trial's `result.json` for exceptions, then read `artifacts/simulation/episode.json` for the control-step count and termination reason.

Browse recorded episodes on the [task gallery](https://robotworldai.github.io/#gallery). Live aggregate scores are on the [leaderboard](https://robotworldai.github.io/#leaderboard).

Simulator code and data retain their upstream licences. To regenerate a package from an upstream benchmark, restore its pinned sources first.

<a id="community"></a>

## 💬 Community

Scan to join the RobotWorld WeChat group. This invitation is valid before **December 4, 2026**.

<p align="center">
  <a href="docs/images/robotworld-community.png"><img src="docs/images/robotworld-community.png" width="220" alt="RobotWorld community invitation QR code"></a>
</p>

Discuss robot-use agents, reproduction and new tasks. Feedback, task proposals and code contributions are welcome for the next release.

## 📎 Citation

```bibtex
@misc{yang2026robotworld,
  title  = {{RobotWorld}: Benchmarking Multimodal Agents for Robot Use Across Diverse Tasks and Embodiments},
  author = {Yang, Zhiqin and Li, Chenxin and Hu, Xiaomeng and Liu, Yibin and Huang, Weidong and Sun, Jiankai and Li, Haitao and Wu, Zijian and Huang, Yuzhi and Huang, Fanding and Sun, Hanwen and Liu, Jiashun and Tong, Jingqi and Huang, Mingxin and Hu, Shaoli and Huang, Shijue and Bai, Tianyi and Wang, Xinyuan and Lin, Yunlong and Tang, Zhengyang and Zhang, Zhexin and Chen, Zhuo and Song, Xierui and Dai, Juntao and Chen, Boyuan and Ji, Jiaming and Zhan, Fangneng and Hu, Mengkang and Xue, Wei and Zhang, Yonggang and Hu, Han and Ho, Tsung-Yi and Guo, Yike},
  year   = {2026},
  eprint = {2610.10409},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2610.10409}
}
```
