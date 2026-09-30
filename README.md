# Mini-VLA Continual Skills

Language-conditioned Mini-VLA: MiniGrid RGB + English instruction → discrete actions. Sequential behavior cloning on BabyAI skills, comparing **naive fine-tuning** vs **keeping ~2% of old trajectories**. Built to talk about forgetting in a group meeting and to put a small GitHub project on an internship resume.

This is a small, trainable stand-in for a continual VLA *protocol*. It is **not** a reproduction of OpenVLA, LIBERO, or CLARE. Do not describe it that way in talks, README, or a resume.

Week-4 figure: [`results/week4.png`](results/week4.png). **Official numbers are from the local RTX 5060**, seed `42`. Kaggle is optional and not the source of truth: sessions wipe `/kaggle/working`.

## Architecture (code, not the old CLIP-vision plan)

| Part | What actually runs |
| --- | --- |
| Vision | Trainable small CNN (`RgbLangPolicy`). RGB resized to **84×84**. |
| Language | Frozen CLIP ViT-B/32 **text** embeddings (`openai/clip-vit-base-patch32`). |
| Actions | MiniGrid discrete (7-way). |
| Why CNN | Frozen CLIP **vision** on MiniGrid tiles does not learn actions (accuracy stuck on the majority class). |

Do not revert vision to frozen CLIP.

## Protocol (week 4)

- Skills in order: `goto` (`BabyAI-GoToLocal-v0`) then `pickup` (`BabyAI-PickupLoc-v0`).
- Expert: `BabyAIBot`. Headless: `SDL_VIDEODRIVER=dummy` (already set in `make_env`).
- **Naive:** train skill 2 on skill-2 demos only.
- **Replay:** keep **2% of each old skill’s transitions** (`REPLAY_KEEP_FRAC = 0.02`) and mix them into the new-skill training set. This is not “2% of each batch”.
- Official run: **200 expert episodes / skill**, **50 eval episodes / skill** after each skill, **10 epochs**, seed **42**.

## Metrics

After each skill, evaluate all skills seen so far:

- **Current skill success:** success rate of the skill just learned.
- **Average success:** mean success over all skills seen so far.
- **Forgetting:** historical max success of an old skill minus its current success.

These are rollout success rates, not training loss.

## Official local-GPU result (RTX 5060, seed=42)

From `results/naive.json`, `results/replay.json`, `results/week4.csv`, and `results/week4.png`.

| After learning | Method | goto | pickup | average | forgetting (goto) |
| --- | --- | ---: | ---: | ---: | ---: |
| goto | naive | 34% | — | 34% | 0 |
| goto | replay | 22% | — | 22% | 0 |
| pickup | naive | 16% | 0% | 8% | 0.18 |
| pickup | replay | 16% | 2% | 9% | 0.06 |

How to read `week4.png`: x-axis is the skill just finished; y-axis is **goto success**. After pickup, both methods sit at 16% goto; replay forgot less (0.06 vs 0.18) because it started lower after skill 1.

Talking points:

- Replay **reduces goto forgetting**. Direction is right.
- **Pickup is almost unlearned** (0% / 2%). Group-meeting story is goto forgetting; pickup is an open difficulty.
- Eval is 50 episodes. After skill 1, naive 34% vs replay 22% includes **random initialization** (replay buffer is still empty on the first skill).

## Setup (isolated venv)

```powershell
cd C:\Users\被窝\CursorProject\mini_vla_cl
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not reuse another project’s virtualenv (including MNIST). This project’s `.venv` already has `torch 2.11.0+cu128` for the local 8GB RTX 5060.

Hugging Face often times out on this machine. For local CLIP text encoding:

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:SDL_VIDEODRIVER = "dummy"
```

## Local smoke (fake encoder)

```powershell
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill goto --n 4 --encoder fake --out results/cache/goto.npz
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill pickup --n 4 --encoder fake --out results/cache/pickup.npz
.\.venv\Scripts\python.exe -m mini_vla_cl train --method naive --skills goto,pickup --epochs 1 --encoder fake --device cpu --eval-episodes 2
```

## Reproduce the week-4 GPU numbers

Uses CLIP **text** only at collect/eval time; the policy CNN trains on cached 84×84 RGB.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:SDL_VIDEODRIVER = "dummy"
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill goto --n 200 --encoder clip --device cuda
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill pickup --n 200 --encoder clip --device cuda
.\.venv\Scripts\python.exe -m mini_vla_cl train --method naive --skills goto,pickup --encoder clip --device cuda --eval-episodes 50
.\.venv\Scripts\python.exe -m mini_vla_cl train --method replay --skills goto,pickup --encoder clip --device cuda --eval-episodes 50
.\.venv\Scripts\python.exe -m mini_vla_cl plot --naive results/naive.json --replay results/replay.json --out results/week4.png
```

## Kaggle (optional, not official)

Do not register or operate Kaggle from the Cursor embedded browser. If you use Kaggle anyway: enable Internet, install on CPU, then switch to GPU T4; download `results/` before the session ends. Kaggle will clear `/kaggle/working`. **Do not replace the local-GPU numbers above with a Kaggle run unless you persist Output with Save Version and re-check.**

## Boundary

Grid-world language-conditioned control. Trainable CNN vision + frozen CLIP text. Sequential BC with naive vs 2% replay. Not OpenVLA. Not LIBERO. Not CLARE. Not a claim that 2% replay solves pickup or scales to a pretrained VLA.
