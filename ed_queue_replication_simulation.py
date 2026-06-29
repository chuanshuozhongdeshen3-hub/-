import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
np.random.seed(42)
out_dir = Path("ed_queue_replication_figures")
out_dir.mkdir(parents=True, exist_ok=True)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

a = -4.2
b = 0.95
c = 0.12

wait_grid = np.linspace(0, 5, 101)
fixed_queue = 10
p_wait = sigmoid(a + b * wait_grid + c * fixed_queue)

plt.figure(figsize=(7, 4.8))
plt.plot(wait_grid, p_wait, linewidth=2)
plt.xlabel("等待时间（小时）")
plt.ylabel("患者放弃等待概率")
plt.title("图1 等待时间与患者放弃等待概率\n（队列长度固定为10）")
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "fig1.png", dpi=200)

queue_grid = np.arange(0, 41)
fixed_wait = 1.5
p_queue = sigmoid(a + b * fixed_wait + c * queue_grid)

plt.figure(figsize=(7, 4.8))
plt.plot(queue_grid, p_queue, linewidth=2)
plt.xlabel("可见排队人数（候诊人数）")
plt.ylabel("患者放弃等待概率")
plt.title("图2 可见排队人数与患者放弃等待概率\n（等待时间固定为1.5小时）")
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "fig2.png", dpi=200)

crowding_levels = {
    "低拥挤（队列=5）": 5,
    "中拥挤（队列=15）": 15,
    "高拥挤（队列=25）": 25
}
plt.figure(figsize=(7, 4.8))
for label, q in crowding_levels.items():
    plt.plot(wait_grid, sigmoid(a + b * wait_grid + c * q), linewidth=2, label=label)
plt.xlabel("等待时间（小时）")
plt.ylabel("患者放弃等待概率")
plt.title("图3 不同拥挤程度下等待时间对患者放弃等待的影响")
plt.ylim(0, 1)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out_dir / "fig3.png", dpi=200)

def simulate_ed_queue(arrival_rate_per_hour=5.0, service_rate_per_server_per_hour=1.2, servers=5,
                      hours=720, dt_hours=1/12, warmup_hours=48, a=-4.2, b=0.95, c=0.12, seed=42):
    rng = np.random.default_rng(seed)
    n_steps = int(hours / dt_hours)
    warmup_steps = int(warmup_hours / dt_hours)
    queue = []
    in_service_remaining = []
    total_arrivals = total_served = total_abandoned = 0
    wait_served = []
    wait_abandoned = []
    queue_lengths_observed = []

    for step in range(n_steps):
        t = step * dt_hours
        in_service_remaining = [rem - dt_hours for rem in in_service_remaining]
        completed = [rem for rem in in_service_remaining if rem <= 0]
        if step >= warmup_steps:
            total_served += len(completed)
        in_service_remaining = [rem for rem in in_service_remaining if rem > 0]

        n_arrivals = rng.poisson(arrival_rate_per_hour * dt_hours)
        if step >= warmup_steps:
            total_arrivals += n_arrivals
        for _ in range(n_arrivals):
            queue.append(t)

        new_queue = []
        q_len_before = len(queue)
        for arrival_time in queue:
            elapsed_wait = t - arrival_time
            p_level = sigmoid(a + b * elapsed_wait + c * q_len_before)
            p_step = min(0.35, p_level * 0.09)
            if rng.random() < p_step:
                if step >= warmup_steps:
                    total_abandoned += 1
                    wait_abandoned.append(elapsed_wait)
            else:
                new_queue.append(arrival_time)
        queue = new_queue

        free_servers = servers - len(in_service_remaining)
        n_to_start = min(free_servers, len(queue))
        for _ in range(n_to_start):
            arrival_time = queue.pop(0)
            if step >= warmup_steps:
                wait_served.append(t - arrival_time)
            service_time = rng.exponential(1 / service_rate_per_server_per_hour)
            in_service_remaining.append(service_time)

        if step >= warmup_steps:
            queue_lengths_observed.append(len(queue))

    return {
        "arrival_rate_per_hour": arrival_rate_per_hour,
        "utilization_approx": arrival_rate_per_hour / (servers * service_rate_per_server_per_hour),
        "arrivals": total_arrivals,
        "served": total_served,
        "abandoned": total_abandoned,
        "abandonment_rate": total_abandoned / max(total_arrivals, 1),
        "service_completion_ratio": total_served / max(total_arrivals, 1),
        "avg_wait_served_hours": np.mean(wait_served) if wait_served else np.nan,
        "avg_wait_abandoned_hours": np.mean(wait_abandoned) if wait_abandoned else np.nan,
        "avg_visible_queue_length": np.mean(queue_lengths_observed) if queue_lengths_observed else np.nan
    }

arrival_rates = np.linspace(2.5, 7.5, 11)
sim_rows = []
for i, lam in enumerate(arrival_rates):
    reps = [simulate_ed_queue(arrival_rate_per_hour=lam, seed=1000 + i*20 + r) for r in range(12)]
    sim_rows.append(pd.DataFrame(reps).mean(numeric_only=True).to_dict())
sim_df = pd.DataFrame(sim_rows)
sim_df = sim_df.rename(columns={
    "arrival_rate_per_hour": "每小时到达率",
    "utilization_approx": "系统利用率",
    "arrivals": "总到达人数",
    "served": "完成服务人数",
    "abandoned": "放弃等待人数",
    "abandonment_rate": "放弃率",
    "service_completion_ratio": "服务完成率",
    "avg_wait_served_hours": "服务患者平均等待时间（小时）",
    "avg_wait_abandoned_hours": "放弃患者平均等待时间（小时）",
    "avg_visible_queue_length": "平均可见队列长度"
})
sim_df.to_csv(out_dir / "simulation.csv", index=False)


plt.figure(figsize=(7, 4.8))
plt.plot(sim_df["系统利用率"], sim_df["放弃率"], marker="o", linewidth=2)
plt.xlabel("系统利用率（到达率/总服务能力）")
plt.ylabel("模拟患者放弃率")
plt.title("图4 系统负荷与患者总体放弃率")
plt.ylim(0, max(sim_df["放弃率"].max() * 1.15, 0.05))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "fig4.png", dpi=200)

plt.figure(figsize=(7, 4.8))
plt.plot(sim_df["系统利用率"], sim_df["平均可见队列长度"], marker="o", linewidth=2)
plt.xlabel("系统利用率（到达率/总服务能力）")
plt.ylabel("平均可见队列长度")
plt.title("图5 系统负荷与平均可见队列长度")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "fig5.png", dpi=200)
