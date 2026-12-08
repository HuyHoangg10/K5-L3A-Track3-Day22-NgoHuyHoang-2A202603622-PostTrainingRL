"""Pass-at-k and paired, family-stratified intervals."""

import math
import random

_STR_FIELDS = ("checkpoint", "family", "id")
_BOOL_FIELDS = ("greedy", "formatted", "truncated")


def _check_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in _STR_FIELDS:
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    for key in _BOOL_FIELDS:
        if type(row.get(key)) is not bool:
            raise ValueError(f"Trường {key} phải là bool.")
    for key in ("sample_idx", "length"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(f"Trường {key} phải là int không âm.")
    if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
        raise ValueError("Trường correct phải là int 0 hoặc 1.")


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def _summary(by_id: dict[str, list[dict]], ks: list[int]) -> dict:
    """Số liệu của một tập ID (một checkpoint, hoặc một họ trong checkpoint)."""
    rows = [row for pair_rows in by_id.values() for row in pair_rows]
    summary = {}
    for k in ks:
        scores = []
        for pair_rows in by_id.values():
            sampled = [row for row in pair_rows if not row["greedy"]]
            scores.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
        summary[f"pass_at_{k}"] = _mean(scores)
    summary["greedy_accuracy"] = _mean(row["correct"] for row in rows if row["greedy"])
    summary["format_rate"] = _mean(float(row["formatted"]) for row in rows)
    summary["truncation_rate"] = _mean(float(row["truncated"]) for row in rows)
    summary["mean_length"] = _mean(row["length"] for row in rows)
    return summary


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    for value in (n, c, k):
        if type(value) is not int:
            raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là int dương và seed phải là int.")
    for task_id in a:
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("ID phải là str khác rỗng.")
        if not isinstance(families[task_id], str) or not families[task_id]:
            raise ValueError("Họ phải là str khác rỗng.")
        for value in (a[task_id], b[task_id]):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Giá trị a và b phải là số hữu hạn.")
    by_family: dict[str, list[float]] = {}
    for task_id in sorted(a):
        by_family.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    groups = [by_family[name] for name in sorted(by_family)]
    total = sum(len(group) for group in groups)
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for group in groups:
            m = len(group)
            drawn.extend(group[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(drawn) / total)
    means.sort()

    def percentile(p):
        return means[min(iters - 1, max(0, math.ceil(p * iters) - 1))]

    point = math.fsum(d for group in groups for d in group) / total
    return point, percentile(0.025), percentile(0.975)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        _check_row(row)
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    ks = list(k_list)
    if (any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks)):
        raise ValueError("k_list phải là dãy int dương, duy nhất.")
    for pair_rows in pairs.values():
        if len({row["family"] for row in pair_rows}) != 1:
            raise ValueError("Mỗi cặp checkpoint và id chỉ có một họ.")
        if len({row["sample_idx"] for row in pair_rows}) != len(pair_rows):
            raise ValueError("sample_idx bị lặp trong một cặp.")
        sampled = sum(not row["greedy"] for row in pair_rows)
        if sampled < 1 or len(pair_rows) - sampled != 1:
            raise ValueError("Mỗi cặp cần ít nhất một mẫu thường và đúng một greedy.")
        if any(k > sampled for k in ks):
            raise ValueError("k vượt số mẫu thường của một cặp.")
    result = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        mine = {task_id: pair_rows for (name, task_id), pair_rows in pairs.items() if name == checkpoint}
        entry = _summary(mine, ks)
        families = sorted({pair_rows[0]["family"] for pair_rows in mine.values()})
        entry["by_family"] = {
            family: _summary({task_id: pair_rows for task_id, pair_rows in mine.items()
                              if pair_rows[0]["family"] == family}, ks)
            for family in families}
        result[checkpoint] = entry
    return result
