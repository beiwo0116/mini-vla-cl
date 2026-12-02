from pathlib import Path

from mini_vla_cl.eval.plot import (
    plot_full,
    plot_week4,
    write_full_table,
    write_week4_table,
)


def _fake():
    def pack(g1, g2, p2):
        return {
            "method": "x",
            "after_skill": [
                {
                    "just_learned": "goto",
                    "success": {"goto": g1},
                    "average": g1,
                    "forgetting_goto": 0.0,
                },
                {
                    "just_learned": "pickup",
                    "success": {"goto": g2, "pickup": p2},
                    "average": (g2 + p2) / 2,
                    "forgetting_goto": g1 - g2,
                },
            ],
        }

    return {"naive": pack(0.9, 0.3, 0.8), "replay": pack(0.9, 0.75, 0.8)}


def test_plot_and_csv(tmp_path: Path):
    data = _fake()
    png = tmp_path / "week4.png"
    csv = tmp_path / "week4.csv"
    plot_week4(data, png)
    write_week4_table(data, csv)
    assert png.exists() and png.stat().st_size > 0
    text = csv.read_text(encoding="utf-8")
    assert "naive" in text and "replay" in text
    assert "goto_forget_after_task2" in text


def _fake_full():
    def pack(scores):
        skills = ["goto", "pickup", "open", "putnext"]
        after = []
        hist = {}
        for i, sid in enumerate(skills):
            cur = scores[i]
            for k, v in cur.items():
                hist[k] = max(hist.get(k, v), v)
            fg = {k: hist[k] - cur[k] for k in cur}
            old = skills[:i]
            avg_fg = sum(fg[k] for k in old) / len(old) if old else 0.0
            after.append(
                {
                    "just_learned": sid,
                    "success": cur,
                    "average": sum(cur.values()) / len(cur),
                    "forgetting_goto": fg["goto"],
                    "forgetting": fg,
                    "average_forgetting": avg_fg,
                }
            )
        return {"method": "x", "after_skill": after}

    naive = pack(
        [
            {"goto": 1.0},
            {"goto": 0.9, "pickup": 0.88},
            {"goto": 0.4, "pickup": 0.3, "open": 0.92},
            {"goto": 0.2, "pickup": 0.2, "open": 0.1, "putnext": 0.7},
        ]
    )
    replay = pack(
        [
            {"goto": 1.0},
            {"goto": 0.9, "pickup": 0.9},
            {"goto": 0.78, "pickup": 0.72, "open": 0.9},
            {"goto": 0.7, "pickup": 0.68, "open": 0.66, "putnext": 0.68},
        ]
    )
    return {"naive": naive, "replay": replay}


def test_plot_full_and_table_4_skills(tmp_path: Path):
    data = _fake_full()
    png = tmp_path / "full.png"
    csv = tmp_path / "full.csv"
    plot_full(data, png)
    write_full_table(data, csv)
    assert png.exists() and png.stat().st_size > 0
    text = csv.read_text(encoding="utf-8")
    assert "avg_after_all" in text
    assert "avg_forgetting_after_all" in text
    assert "open_success" in text and "putnext_success" in text
