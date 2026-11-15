# 版本与实验管理

目标很具体：**半年后能回答"哪个参数组合、用哪版代码、跑出了什么数，要不要退回去"。**
做到这件事需要两样东西，缺一不可——

1. **git** 记住代码长什么样；
2. **`runs/`** 记住那次代码 + 那套参数跑出了什么数。

只做 git，会得到 40 个 commit 和 0 个可比较的结果；只做 `runs/`，会得到一堆数字但无法复现代码。

## 一次改动的标准流程

```bash
# 1. 跑变体（会自动落账到 runs/<run_id>/ 并打印 commit message）
python scripts/experiment.py --name momentum-030 --set momentum_ratio=0.30

# 2. 看数：改动了什么、结果变了多少，都在打印的 commit message 里
cat runs/<run_id>/commit_message.txt

# 3. 提交：用刚才生成的 message（它已经写好了参数 diff 与结果 diff）
git add -A
git commit -F runs/<run_id>/commit_message.txt

# 4. 标杆打 tag，方便以后直接 checkout
git tag v0.2.0-momentum-030
```

**规矩：任何影响回测结果的改动（参数、信号、成本、股票池）都必须带一条 `runs/` 记录；
纯文档/重构可以不带。**

## commit message 规范

```
exp(<变体短名>): <一句话说明>

参数变更:
  momentum_ratio: 0.2 → 0.3
  stop_buffer: 0.01 → 0.005

结果（全池 4H，818 标的 / 1579 币·年 / seed 42）:
  成交 505 笔 | 胜率 33.1% | 期望 +0.278R
  总收益 +828.9% | 最大回撤 -20.6%
  PoP 99.4% | 破产 0.6% | 中位期末 80,958 | 最差 782
  对比上一条 [20261115T1129_baseline]: 成交 505→529, 期望 +0.278→+0.259R

run: runs/20261115T1142_momentum-030/
```

- `exp(...)` —— 策略/参数实验；`fix(...)` —— 修 bug；`feat(...)` —— 新能力；`docs(...)`；`refactor(...)`。
- 参数变更用 `旧 → 新`，不要只写"调整了动能阈值"。
- 结果必须是**同一次运行**的数字，禁止手工拼。
- `run:` 一行指向证据；`runs/<run_id>/meta.json` 里还存了完整参数快照与 commit。

## 横向比较

```bash
python -c "import pandas as pd; print(pd.read_csv('runs/index.csv').to_string())"
```

或按期望排序找历史最优：

```bash
python -c "import pandas as pd; d=pd.read_csv('runs/index.csv'); print(d.sort_values('expectancy_r',ascending=False).head(10)[['run_id','trades','expectancy_r','max_dd_pct','ruin']].to_string(index=False))"
```

**比较时必须同时看三列：`trades`（样本够不够）、`expectancy_r`（有没有边际）、`ruin`/`max_dd_pct`（尾部能不能承受）。**
只看期望会系统性偏向"交易极少、全靠一笔大赢"的变体——本项目已经踩过这个坑。

## 回溯最优策略

```bash
# 1. 在 index.csv 里找到那一条
# 2. 拿到它的 commit 和参数
python -c "import json;print(json.load(open('runs/<run_id>/meta.json'))['git_commit'])"
python -c "import json;print(json.load(open('runs/<run_id>/meta.json'))['overrides'])"

# 3. 切回去
git checkout <commit>

# 4. 或者只回到参数（代码不动）
python scripts/experiment.py --name replay-<run_id> $(python -c "
import json;o=json.load(open('runs/<run_id>/meta.json'))['overrides']
print(' '.join(f'--set {k}={v}' for k,v in o.items()))")
```

## 分支约定

- `main`：只有"跑过、记过账、测试通过"的状态。
- 每次实验一个短分支 `exp/<短名>`，跑完记账后合回 `main`（`--no-ff`，保留实验拓扑）。
- 出结论前必须 `python -m pytest tests -q` 通过。

## 已入库的基线

| tag | commit | 说明 |
|---|---|---|
| `v0.1.0-baseline` | 基线导入 | 505 笔 / 期望 +0.278R / 破产 0.6%；对应 `runs/20261115T1129_baseline` |
