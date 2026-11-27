"""Export the existing Q63 census for human review; makes no model calls."""
import argparse
import html
import json
from pathlib import Path

from .data import load_query, load_tables, reference_cardinality, sha256

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.run / "manifest.json"
    samples_path = args.run / "samples.jsonl"
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]
    if (config["query"], config["scale_factor"]) != (63, 10):
        raise ValueError("This review layout is specific to Q63 sf10")
    repo = ROOT / "references/repos/SemCEB"
    query = load_query(repo, 63)
    tables, identities = load_tables(repo, ROOT / "references/datasets/semceb/amazon-reviews", query, 10)
    table = tables[query.datasets[0].table_ref]
    ids = identities[query.datasets[0].table_ref]
    samples = [json.loads(line) for line in samples_path.read_text().splitlines() if line.strip()]
    pairs = {(x["left_index"], x["right_index"]): x for x in samples}
    if len(samples) != 100 or set(pairs) != {(i, j) for i in range(10) for j in range(10)}:
        raise ValueError("Expected exactly 100 unique ordered pairs")
    for (i, j), sample in pairs.items():
        if sample["left_id"] != ids[i] or sample["right_id"] != ids[j]:
            raise ValueError("Source row identity mismatch")
    reference = reference_cardinality(repo, query, 10)
    lines = [
        "# Q63 sf10：语义连接人工审核表", "",
        "**官方只公开了总数 52，没有公开具体哪 52 对成立。下面列出全部 100 个候选配对，不能称为官方的 52 个匹配对。**", "",
        "本表用于独立人工审核并比较总数；人工判断不是官方模型的逐对标签，也不能仅凭数量差异认定官方计算错误。", "",
        "## 查询与审核方法", "",
        "> The first product primarily provides crafting materials and the second product primarily provides tools that could be used with those materials.", "",
        "中文辅助理解：第一个商品主要提供手工制作材料，第二个商品主要提供可以用于这些材料的工具。以英文原查询为准。", "",
        "只依据下方完整的 `description_json` 原文审核；商品编号与实验中的 0–9 一致。左右有方向，包含自配对。", "",
        "建议先填写人工判断，再展开文末 DM 分数，避免被模型结果引导。三个条件栏和最终结论均填：是 / 否 / 不确定。最终成立要求三个条件同时成立；证据不足可以保留不确定。", "",
        "人工成立总数：____；不成立：____；不确定：____；审核人及日期：____。三项合计应为 100。", "",
        "## 商品原文（10 件）", "",
    ]
    for i, row in table.iterrows():
        lines += [f'<a id="product-{i}"></a>', "", f"### 商品 {i}", "",
                  f"记录标识：`{ids[i]['parent_asin']}`", "",
                  "<pre>" + html.escape(str(row["description_json"])) + "</pre>", ""]
    lines += ["## 全部配对审核表", "",
              "| 配对 | 左商品 | 右商品 | 左侧主要提供材料？ | 右侧主要提供工具？ | 工具可用于左侧材料？ | 最终成立？ | 原文依据 / 备注 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for i, j in sorted(pairs):
        lines.append(f"| ({i},{j}) | [商品 {i}](#product-{i}) | [商品 {j}](#product-{j}) | 待审 | 待审 | 待审 | 待审 | |")
    lines += ["", "## DM 判断（建议人工审核后再看）", "", "<details>",
              "<summary>展开全部 DM 分数与阈值判断；这些不是官方标签</summary>", "",
              "| 配对 | DM 分数 | DM 判定（≥ 0.5） | 官方逐对标签 |",
              "| --- | ---: | --- | --- |"]
    for (i, j), sample in sorted(pairs.items()):
        p = sample["dm_probability"]
        lines.append(f"| ({i},{j}) | {p:.6f} | {'成立' if p >= .5 else '不成立'} | 未公开 |")
    lines += ["", "</details>", "", "## 导出来源", "",
              f"- 官方参考总数：{reference['cardinality']}；参考模型：{reference['model']}。",
              f"- DM 阈值成立数：{sum(x['dm_probability'] >= .5 for x in samples)}。",
              f"- 运行来源：`{args.run.resolve().relative_to(ROOT)}`。",
              f"- manifest SHA256：`{sha256(manifest_path)}`。",
              f"- samples SHA256：`{sha256(samples_path)}`。",
              f"- 官方基数缓存 SHA256：`{reference['cache_sha256']}`。",
              "- 导出复用官方固定版本的数据加载器；已核对全部 100 对的记录标识。没有发起 API 调用。", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        f.write("\n".join(lines))
    print(f"Exported 10 descriptions and 100 ordered pairs to {args.output}")


if __name__ == "__main__":
    main()
