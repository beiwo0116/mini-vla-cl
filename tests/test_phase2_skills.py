import numpy as np

from mini_vla_cl.env.expert import collect_skill_demos
from mini_vla_cl.env.make_env import make_skill_env
from mini_vla_cl.env.skills import FULL_SKILL_IDS, SKILLS


def test_open_and_putnext_specs():
    assert FULL_SKILL_IDS == ("goto", "pickup", "open", "putnext")
    assert SKILLS["open"].env_id == "BabyAI-OpenDoorColor-v0"
    assert SKILLS["putnext"].env_id == "BabyAI-PutNextLocal-v0"
    assert SKILLS["open"].phase == 2
    assert SKILLS["putnext"].phase == 2


def test_make_env_phase2_rgb_and_mission():
    for sid in ("open", "putnext"):
        env = make_skill_env(sid, seed=0)
        obs, _info = env.reset(seed=0)
        assert env.action_space.n == 7
        assert obs["image"].shape == (84, 84, 3)
        assert obs["image"].dtype == np.uint8
        assert isinstance(obs["mission"], str) and len(obs["mission"]) > 0
        env.close()


def test_bot_can_solve_open_and_putnext():
    open_rows = collect_skill_demos("open", n_episodes=1, start_seed=0)
    assert len(open_rows) >= 1
    assert open_rows[-1].action == 5

    putnext_rows = collect_skill_demos("putnext", n_episodes=1, start_seed=0)
    assert len(putnext_rows) >= 2
    actions = [r.action for r in putnext_rows]
    assert 3 in actions
    assert actions[-1] == 4
