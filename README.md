# Mini-VLA Continual Skills

Language-conditioned Mini-VLA: MiniGrid RGB + English instruction → discrete actions. Sequential behavior cloning on BabyAI skills, comparing **naive fine-tuning** vs **keeping ~2% of old trajectories**. Built to talk about forgetting in a group meeting and to put a small GitHub project on an internship resume.

This is a small, trainable stand-in for a continual VLA *protocol*. It is **not** a reproduction of OpenVLA, LIBERO, or CLARE. Do not describe it that way in talks, README, or a resume.

4-skill figure: [`results/full.png`](results/full.png) · Week-4 2-skill figure: [`results/week4.png`](results/week4.png). **Official numbers are from the local RTX 5060**, seed `42`. Kaggle is optional and not the source of truth: sessions wipe `/kaggle/working`.

![4-Skill Continual Learning](results/full.png)

## Architecture (code, not the old CLIP-vision plan)

| Part | What actually runs |
| --- | --- |
| Vision | Trainable 7×7 grid-aligned CNN with FiLM language conditioning (`RgbLangPolicy`). Native **84×84** egocentric 7×7 RGB (`RGBImgPartialObsWrapper(tile_size=12)`). |
| Language | Frozen CLIP ViT-B/32 **text** embeddings (`openai/clip-vit-base-patch32`). |
| Actions | MiniGrid discrete (7-way). |
| Why CNN + partial obs | Frozen CLIP **vision** on MiniGrid tiles does not learn actions (stuck on the majority class); full-grid allocentric RGB also left `pickup` near 0%, whereas 7×7 egocentric RGB + FiLM aligns spatial grids directly with agent-relative actions. |

Do not revert vision to frozen CLIP.

## Protocol (2-skill week-4 & 4-skill Task 13)

- Skills in order:
  1. `goto` (`BabyAI-GoToLocal-v0`, 800 expert episodes)
  2. `pickup` (`BabyAI-PickupDist-v0`, 800 episodes; switched from `PickupLoc` because ~38% of `PickupLoc` missions use initial-pose relative locations unsolvable from a single frame)
  3. `open` (`BabyAI-OpenDoorColor-v0`, 800 episodes; switched from `OpenDoor` because ~51% of `OpenDoor` missions use initial-pose relative locations)
  4. `putnext` (`BabyAI-PutNextLocal-v0`, 1200 episodes; two-stage pickup + drop)
- Expert: `BabyAIBot`. Headless: `SDL_VIDEODRIVER=dummy` (already set in `make_env`).
- **Naive:** train skill *k* on skill-*k* demos only.
- **Replay:** keep **2% of each old skill’s transitions** (`REPLAY_KEEP_FRAC = 0.02`) and mix them into the new-skill training set. This is not “2% of each batch”.
- Official run: **50 eval episodes / skill** after each skill, **30 epochs**, batch size **64**, seed **42** (seeded initialization and per-skill Adam reset so skill-1 starts identically for both methods).

## Metrics

After each skill, evaluate all skills seen so far:

- **Current skill success:** success rate of the skill just learned.
- **Average success:** mean success over all skills seen so far.
- **Forgetting:** historical max success of an old skill minus its current success.

These are rollout success rates, not training loss.

## Official local-GPU results (RTX 5060, seed=42)

### 4-skill sequence (`goto -> pickup -> open -> putnext`, Task 13)

From `results/naive_full.json`, `results/replay_full.json`, `results/full.csv`, and `results/full.png`.

| After learning | Method | goto | pickup | open | putnext | average | avg forgetting (old skills) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| goto | naive / replay | 100% / 100% | — | — | — | 100.0% / 100.0% | 0.000 / 0.000 |
| pickup | naive / replay | 90% / 90% | 88% / 88% | — | — | 89.0% / 89.0% | 0.100 / 0.100 |
| open | **naive** | 54% | **0%** | 92% | — | **48.7%** | **0.670** |
| open | **2% replay** | **86%** | **72%** | **94%** | — | **84.0%** | **0.150** |
| putnext | **naive** | 70% | 86% | **0%** | 30% | **46.5%** | **0.413** |
| putnext | **2% replay** | **72%** | 84% | **56%** | **34%** | **61.5%** | **0.233** |

Key takeaways:

- **All four skills are genuinely learned** (`goto` 100%, `pickup` 88%, `open` 92%–94%, two-stage `putnext` 30%–34%), with identical skill-1 starting baselines.
- **Catastrophic forgetting emerges sharply under action/scene shift:** learning `open` (`toggle` doors) drops naive `pickup` to **0%** and `goto` to **54%** (avg 48.7%, avg forgetting 0.67); 2% replay keeps `goto` at **86%** and `pickup` at **72%** (avg **84.0%**, cutting avg forgetting by 78% to **0.15**).
- **After all 4 skills:** naive collapses `open` to **0%** (while `putnext` partially revives `pickup` via shared picking steps), whereas 2% replay keeps `open` at **56%** with no skill collapsing to zero (**61.5% vs 46.5%** average success, **0.233 vs 0.413** avg forgetting).
- **Next step (Task 14 & 15):** per-skill LoRA adapters on `RgbLangPolicy` `Linear` layers with CLIP-text cosine routing (not a CLARE reproduction) to further reduce cross-skill forgetting, followed by a local Streamlit Demo.

### 2-skill week-4 baseline (`goto -> pickup`)

From `results/naive.json`, `results/replay.json`, `results/week4.csv`, and `results/week4.png`.

| After learning | Method | goto | pickup | average | forgetting (goto) |
| --- | --- | ---: | ---: | ---: | ---: |
| goto | naive | 100% | — | 100% | 0.00 |
| goto | replay | 100% | — | 100% | 0.00 |
| pickup | naive | 90% | 88% | 89% | 0.10 |
| pickup | replay | 90% | 90% | 90% | 0.10 |

On this 2-skill pair, `pickup` shares navigation with `goto` (strong positive transfer), so both lines overlap at `100% -> 90%` (`0.10` forgetting) before diverging strongly on the 4-skill sequence above.

## Setup (isolated venv)

```powershell
cd D:\CursorProject\mini_vla_cl
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Do not reuse another project’s virtualenv. This project’s `.venv` already has `torch 2.11.0+cu128` for the local 8GB RTX 5060.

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

## Reproduce the local GPU numbers

Uses CLIP **text** only at collect/eval time; the policy CNN trains on cached 84×84 RGB (`results/cache/*.npz` is gitignored and generated locally).

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:SDL_VIDEODRIVER = "dummy"

# Collect all 4 skills
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill goto --n 800 --encoder clip --device cuda
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill pickup --n 800 --encoder clip --device cuda
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill open --n 800 --encoder clip --device cuda
.\.venv\Scripts\python.exe -m mini_vla_cl collect --skill putnext --n 1200 --encoder clip --device cuda

# 2-skill week-4 run
.\.venv\Scripts\python.exe -m mini_vla_cl train --method naive --skills goto,pickup --encoder clip --device cuda --eval-episodes 50
.\.venv\Scripts\python.exe -m mini_vla_cl train --method replay --skills goto,pickup --encoder clip --device cuda --eval-episodes 50
.\.venv\Scripts\python.exe -m mini_vla_cl plot --naive results/naive.json --replay results/replay.json --out results/week4.png

# 4-skill Task 13 run
.\.venv\Scripts\python.exe -m mini_vla_cl train --method naive --skills goto,pickup,open,putnext --tag full --encoder clip --device cuda --eval-episodes 50
.\.venv\Scripts\python.exe -m mini_vla_cl train --method replay --skills goto,pickup,open,putnext --tag full --encoder clip --device cuda --eval-episodes 50
.\.venv\Scripts\python.exe -m mini_vla_cl plot --naive results/naive_full.json --replay results/replay_full.json --out results/full.png
```

## Kaggle (optional, not official)

Do not register or operate Kaggle from the Cursor embedded browser. If you use Kaggle anyway: enable Internet, install on CPU, then switch to GPU T4; download `results/` before the session ends. Kaggle will clear `/kaggle/working`. **Do not replace the local-GPU numbers above with a Kaggle run unless you persist Output with Save Version and re-check.**

## Boundary

Grid-world language-conditioned control. Trainable FiLM CNN vision + frozen CLIP text. Sequential BC with naive vs 2% replay. Not OpenVLA. Not LIBERO. Not CLARE. Not a claim that two-skill results generalize directly to harder multi-skill shifts or a pretrained VLA.
