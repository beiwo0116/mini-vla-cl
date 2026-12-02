import csv
from pathlib import Path


def _goto_curve(result: dict) -> list[float]:
    return [row["success"]["goto"] for row in result["after_skill"]]


def plot_week4(results_by_method: dict[str, dict], out_png: Path) -> None:
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    xs = ["goto", "pickup"]
    fig, ax = plt.subplots()
    for name, result in results_by_method.items():
        ys = _goto_curve(result)
        ax.plot(xs[: len(ys)], ys, marker="o", label=name)
    ax.set_title("GoTo success after each skill (naive vs 2% replay)")
    ax.set_xlabel("After learning")
    ax.set_ylabel("GoTo success rate")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white", dpi=150)
    plt.close(fig)


def write_week4_table(results_by_method: dict[str, dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "avg_after_task2",
        "goto_forget_after_task2",
        "goto_success_after_task2",
        "pickup_success_after_task2",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, result in results_by_method.items():
            last = result["after_skill"][-1]
            writer.writerow(
                {
                    "method": method,
                    "avg_after_task2": last["average"],
                    "goto_forget_after_task2": last["forgetting_goto"],
                    "goto_success_after_task2": last["success"].get("goto"),
                    "pickup_success_after_task2": last["success"].get("pickup"),
                }
            )


def _avg_curve(result: dict) -> list[float]:
    return [float(row["average"]) for row in result["after_skill"]]


def _skill_labels(results_by_method: dict[str, dict]) -> list[str]:
    first = next(iter(results_by_method.values()))
    return [str(row["just_learned"]) for row in first["after_skill"]]


def plot_full(results_by_method: dict[str, dict], out_png: Path) -> None:
    import matplotlib.pyplot as plt

    out_png.parent.mkdir(parents=True, exist_ok=True)
    xs = _skill_labels(results_by_method)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)

    ax_goto, ax_avg = axes
    for name, result in results_by_method.items():
        goto_ys = _goto_curve(result)
        avg_ys = _avg_curve(result)
        ax_goto.plot(xs[: len(goto_ys)], goto_ys, marker="o", linewidth=2, label=name)
        ax_avg.plot(xs[: len(avg_ys)], avg_ys, marker="s", linewidth=2, label=name)

    ax_goto.set_title("GoTo success after each skill")
    ax_goto.set_xlabel("After learning")
    ax_goto.set_ylabel("Success rate")
    ax_goto.set_ylim(0, 1.05)
    ax_goto.grid(True, linestyle="--", alpha=0.35)
    ax_goto.legend()

    ax_avg.set_title("Average success across seen skills")
    ax_avg.set_xlabel("After learning")
    ax_avg.set_ylim(0, 1.05)
    ax_avg.grid(True, linestyle="--", alpha=0.35)
    ax_avg.legend()

    fig.suptitle("4-Skill Continual Learning (MiniGrid 7x7 Partial RGB + CLIP Text)")
    fig.tight_layout()
    fig.savefig(out_png, facecolor="white", dpi=150)
    plt.close(fig)


def write_full_table(results_by_method: dict[str, dict], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    xs = _skill_labels(results_by_method)
    fieldnames = [
        "method",
        "avg_after_all",
        "avg_forgetting_after_all",
        "goto_forget_after_all",
        *[f"{sid}_success" for sid in xs],
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method, result in results_by_method.items():
            last = result["after_skill"][-1]
            row = {
                "method": method,
                "avg_after_all": last["average"],
                "avg_forgetting_after_all": last.get("average_forgetting"),
                "goto_forget_after_all": last.get("forgetting_goto"),
            }
            for sid in xs:
                row[f"{sid}_success"] = last["success"].get(sid)
            writer.writerow(row)
