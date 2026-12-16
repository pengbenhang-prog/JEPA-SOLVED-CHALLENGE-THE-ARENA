#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""jepa_audit.py — 「JEPA 到底解没解决」自动校验器

用法:
    python jepa_audit.py                 # 内置自检（正方形 / 平移 / 压扁）
    python jepa_audit.py emb.npy         # 审计一份 (N, d) 嵌入矩阵（.npy）
    python jepa_audit.py emb.csv         # 或逗号分隔的文本矩阵

它做什么:
    1) 算旧指标 f(H) = ||H - mu||_F^2 / ||H||_F^2（会被整体平移骗）
    2) 算平移不变指标：有效秩 effective rank、参与比 participation ratio
    3) 给初步结论：suspicious collapse / dimensionally OK

它不做什么:
    不能证明「JEPA 已解决」，也不能替代完整复现实验。
"""

from __future__ import annotations

import math
import sys

import numpy as np


def f_naive(H: np.ndarray) -> float:
    """原版坍缩指标 f(H) = sum||h_i - mu||^2 / sum||h_i||^2（平移敏感）。"""
    mu = H.mean(axis=0, keepdims=True)
    num = float(((H - mu) ** 2).sum())
    den = float((H ** 2).sum())
    return num / den if den > 0 else float("nan")


def _positive_eigs(H: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = H - H.mean(axis=0, keepdims=True)
    C = (X.T @ X) / max(1, H.shape[0] - 1)
    ev = np.linalg.eigvalsh(C)
    return ev[ev > eps]


def effective_rank(H: np.ndarray) -> float:
    """exp(H(p))，p = lambda / sum(lambda)。对整体平移不变。"""
    ev = _positive_eigs(H)
    if ev.size == 0:
        return 0.0
    p = ev / ev.sum()
    return float(np.exp(-(p * np.log(p + 1e-15)).sum()))


def participation_ratio(H: np.ndarray) -> float:
    """(sum lambda)^2 / sum(lambda^2)。对整体平移不变。"""
    ev = _positive_eigs(H)
    if ev.size == 0:
        return 0.0
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def audit(H: np.ndarray, label: str = "") -> dict:
    H = np.asarray(H, dtype=float)
    if H.ndim != 2:
        raise ValueError("expected a 2-D array (N, d)")
    er = effective_rank(H)
    pr = participation_ratio(H)
    verdict = "collapse" if (er < 1.5 or pr < 1.5) else "dimensionally OK"
    return {
        "label": label,
        "shape": H.shape,
        "f_naive": f_naive(H),
        "eff_rank": er,
        "participation_ratio": pr,
        "verdict": verdict,
    }


def print_row(r: dict) -> None:
    print(
        f"{r['label']:<28} {str(r['shape']):<10} "
        f"f_naive={r['f_naive']:.4f}  eff_rank={r['eff_rank']:.3f}  "
        f"PR={r['participation_ratio']:.3f}  -> {r['verdict']}"
    )


def check_fexc() -> None:
    """复现 Fexc 上界取等条件的反例（论文默认参数）。"""
    gamma, d, m, f = 9.0, 3, 3, 1.0
    e = 8.0 / (4 * 3)
    lambdas = [1.0, 1.0, 0.0]
    lhs = sum(math.log(1 + gamma * l / e) for l in lambdas if l > 0) / (
        m * math.log(1 + gamma * d / m)
    )
    rhs = math.log(1 + gamma * d * f / m) / math.log(1 + gamma * d / m)
    print(f"Fexc  lhs={lhs:.6f}  rhs={rhs:.6f}  equal? {abs(lhs - rhs) < 1e-9}")
    assert abs(lhs - 0.774245) < 1e-4
    assert abs(rhs - 1.0) < 1e-12


def demo() -> None:
    square = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
    shifted = square + 10.0
    flat = np.array([[-1.5, 0], [-0.5, 0], [0.5, 0], [1.5, 0]], dtype=float)

    rows = [
        audit(square, "square at origin"),
        audit(shifted, "square shifted (10,10)"),
        audit(flat, "flattened line (mean 0)"),
    ]
    for r in rows:
        print_row(r)
    print()
    check_fexc()
    print()

    # 平移不变：平移后两个指标必须完全一样
    assert abs(rows[0]["eff_rank"] - rows[1]["eff_rank"]) < 1e-9
    assert abs(rows[0]["participation_ratio"] - rows[1]["participation_ratio"]) < 1e-9
    # 压扁：有效秩掉到 1
    assert abs(rows[2]["eff_rank"] - 1.0) < 1e-9
    # 旧指标被平移骗
    assert rows[0]["f_naive"] > 0.99 and rows[1]["f_naive"] < 0.01
    print("All assertions passed.")


def load_matrix(path: str) -> np.ndarray:
    if path.endswith(".npy"):
        return np.load(path)
    return np.loadtxt(path, delimiter=",")


def main() -> None:
    if len(sys.argv) > 1:
        H = load_matrix(sys.argv[1])
        print_row(audit(H, sys.argv[1]))
    else:
        demo()


if __name__ == "__main__":
    main()
