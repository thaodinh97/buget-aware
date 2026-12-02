"""Descriptive A7 analysis of the recorded DT Queue operations."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "results"
SOURCE = ROOT / "dt_orchestration"
OUTPUT = ROOT / "dt_orchestration_a7"
EXPERTS = ("struct_a03", "struct_a10", "last", "rows")
PREDICTORS = (*EXPERTS, "combined", "combined_x_gamma")
ENVIRONMENTS = {"none": "normal", "gradual_clients": "slow_clients", "jitter_bandwidth": "bandwidth"}
REFERENCE = {"normal": (195, "0.090"), "slow_clients": (184, "0.699"), "bandwidth": (175, "1.235")}


def operations():
    paths = sorted(SOURCE.glob("*/dt_queue/events.jsonl"))
    if len(paths) != 54:
        raise ValueError(f"Expected 54 blocks, found {len(paths)}")
    records = []
    for path in paths:
        block = path.parents[1]
        meta = json.loads((block / "run.json").read_text(encoding="utf-8"))
        for line in path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            details = event["forecast_details"]
            experts, weights = details["experts"], details["weights"]
            combined, gamma = event["forecast_round_seconds"], event["margin_factor"]
            weighted = math.fsum(w * t for w, t in zip(weights, experts, strict=True))
            error = abs(weighted - combined)
            if not error < 1e-9:
                raise ValueError(f"{block.name} event {event['event']}: {weighted=} {combined=}")
            if (event["policy"] != event["rollout"]["policy"] or
                    details["rounds"] != {"shard_full": 20, "shard_fixed": 10}[event["policy"]] or
                    combined != details["mean_round"] or gamma != details["margin"] or
                    abs(combined * gamma - details["upper_round"]) >= 1e-9):
                raise ValueError(f"Inconsistent forecast in {block.name}, event {event['event']}")
            records.append(dict(
                environment=ENVIRONMENTS[meta["environment"]], block=block.name,
                event=event["event"], policy=event["policy"], rounds=details["rounds"],
                requests=event["requests"], T_b=event["round_seconds"],
                **dict(zip(EXPERTS, experts, strict=True)), combined=combined,
                combined_x_gamma=combined * gamma, gamma=gamma,
                **{"w_" + name: w for name, w in zip(EXPERTS, weights, strict=True)},
                weighted_sum_abs_error=error,
            ))
    return records


def summarize(records):
    rng = np.random.default_rng(1)
    metrics, differences = [], []
    for env, (n_ref, mae_ref) in REFERENCE.items():
        rows = [r for r in records if r["environment"] == env]
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row["block"]].append(i)
        if len(groups) != 18 or len(rows) != n_ref:
            raise ValueError(f"Unexpected block or operation count for {env}")
        actual = np.array([r["T_b"] for r in rows])
        combined_loss = np.abs(np.array([r["combined"] for r in rows]) - actual)
        if f"{combined_loss.mean():.3f}" != mae_ref:
            raise ValueError(f"Table 4.13 MAE mismatch for {env}: {combined_loss.mean()}")
        # One paired cluster draw for all predictors. Pool operations in sampled blocks.
        draws = rng.integers(0, len(groups), size=(10_000, len(groups)))
        sizes = np.array([len(indices) for indices in groups.values()])
        denominators = sizes[draws].sum(axis=1)
        for predictor in PREDICTORS:
            estimate = np.array([r[predictor] for r in rows])
            if not (np.all(estimate > 0) and np.all(actual > 0)):
                raise ValueError(f"Nonpositive duration in {env}/{predictor}")
            residual = estimate - actual
            loss = np.abs(residual)
            metrics.append(dict(environment=env, predictor=predictor, n=len(rows),
                                mae_s=loss.mean(), bias_s=residual.mean(),
                                mean_abs_log_ratio=np.abs(np.log(actual / estimate)).mean(),
                                pct_actual_gt_forecast=100 * np.mean(actual > estimate)))
            if predictor in EXPERTS:
                delta = combined_loss - loss
                totals = np.array([delta[indices].sum() for indices in groups.values()])
                boot = totals[draws].sum(axis=1) / denominators
                low, high = np.quantile(boot, [0.025, 0.975])
                differences.append(dict(environment=env, component=predictor, n=len(rows),
                                        n_blocks=len(groups), delta_mae_s=delta.mean(),
                                        ci95_low_s=low, ci95_high_s=high))
    return metrics, differences


def write_csv(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def number(x, places=3):
    return f"{x:.{places}f}".replace(".", ",")


def main():
    records = operations()
    metrics, differences = summarize(records)
    max_error = max(r["weighted_sum_abs_error"] for r in records)
    lines = [
        "# A7 — Sai số dự báo thời gian vòng FU theo thành phần",
        "",
        "Phân tích mô tả bổ sung, ngoài protocol. Dữ liệu gồm 554 thao tác DT Queue đã thực thi trong 54 block. "
        "Mỗi thao tác có trọng số bằng nhau, kể cả khi lô có nhiều yêu cầu. Mỗi môi trường có 18 block.",
        "",
        "Dự báo được lấy từ `forecast_details` của phương án Full hoặc Fixed đã chọn trước khi thực thi. "
        "Thời gian thực T là `round_seconds`, tổng thời gian các vòng FU của thao tác. "
        "Bốn thành phần lần lượt là dự báo cấu trúc với α = 0,3 và α = 1,0, dự báo từ lần gần nhất của shard "
        "và dự báo theo số dòng. `combined` là trung bình có trọng số. `combined_x_gamma` nhân dự báo đó "
        "với hệ số biên γ trước khi chạy.",
        "",
        "Nguồn là `results/dt_orchestration/<block>/dt_queue/events.jsonl`. Nhãn môi trường "
        "`normal`, `slow_clients`, `bandwidth` tương ứng với `none`, `gradual_clients`, `jitter_bandwidth` trong run.json.",
        "",
        "## Sai số trên từng thao tác",
        "",
        "Bias dương nghĩa là dự báo cao hơn thực tế về trung bình. Cột cuối đếm các thao tác mà thời gian thực lớn hơn dự báo.",
        "",
        "| Môi trường | Dự báo | n | MAE (s) | Bias (s) | Trung bình ∣ln(T/T̂)∣ | T > T̂ (%) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in metrics:
        lines.append(f"| {r['environment']} | {r['predictor']} | {r['n']} | {number(r['mae_s'])} | "
                     f"{number(r['bias_s'])} | {number(r['mean_abs_log_ratio'], 4)} | {number(r['pct_actual_gt_forecast'], 1)} |")
    lines.extend([
        "", "## Chênh lệch MAE và khoảng tin cậy bootstrap 95%", "",
        "Δ = MAE(combined) − MAE(thành phần). Giá trị âm nghĩa là combined có MAE thấp hơn. "
        "Trong từng môi trường, lấy mẫu 18 block có hoàn lại 10.000 lần (NumPy PCG64, seed 1). "
        "Mỗi lần lấy toàn bộ thao tác trong các block được chọn và dùng cùng mẫu cho hai dự báo. "
        "Hai cận là phân vị 2,5% và 97,5% của các chênh lệch MAE gộp theo thao tác.",
        "", "| Môi trường | Thành phần | Δ MAE (s) | KTC 95% (s) |", "|---|---|---:|---:|",
    ])
    for r in differences:
        lines.append(f"| {r['environment']} | {r['component']} | {number(r['delta_mae_s'], 4)} | "
                     f"[{number(r['ci95_low_s'], 4)}; {number(r['ci95_high_s'], 4)}] |")
    lines.extend([
        "", "## Đối chiếu", "",
        f"Cả {len(records)} thao tác đều có sẵn dự báo thành phần và trọng số trong log. "
        f"Sai lệch tuyệt đối lớn nhất giữa ∑ wₕT̂ₕ và combined là {max_error:.3e} s, dưới ngưỡng 10⁻⁹ s.",
        "", "MAE của combined làm tròn đến ba chữ số thập phân trùng Bảng 4.13 ở cả ba môi trường "
        "(normal 0,090 s, slow_clients 0,699 s, bandwidth 1,235 s).",
    ])
    OUTPUT.mkdir(exist_ok=True)
    write_csv("operations.csv", records)
    write_csv("metrics.csv", metrics)
    write_csv("mae_differences.csv", differences)
    (OUTPUT / "A7.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
