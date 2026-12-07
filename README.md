# 冷站换档训练回放服务

FastAPI 训练回放服务：采集器按回合上报换档前后水温、冷机档位、奖励与结束标记，
服务把同回合的连续步拼成片段，训练器按权重抽批、回写 TD 误差调整权重。

## 启动

```bash
docker compose up --build
# 浏览器打开 http://localhost:8000/
# OpenAPI 文档 http://localhost:8000/docs
```

缓冲容量启动时可配（原始步数，默认 100000，上限 100000）：

```bash
BUFFER_CAPACITY=20000 docker compose up --build
```

本地不用 Docker：

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

测试：

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

## 行为约定

### 采集上报

- `POST /api/steps`（单步）或 `POST /api/steps/batch`（批量，可交错回合）。
- 字段：`episode_id`、`step_index`（回合内从 0 递增）、`chiller_mode`、
  `temp_before`、`temp_after`、`reward`、`done`。
- 同一回合的步号必须连续；跳号或重复返回 `409`。回合末步（`done=true`）之后
  再报该回合也返回 `409`。不同回合可任意交错。
- **淘汰不影响回合校验**：序列校验记录（每回合的“下一个期望步号 + 是否已结束”）
  独立于回放池，轨迹步被 FIFO 淘汰、池内回合簿记被回收后，校验记录仍在本次
  运行内保留。因此即使某回合的旧轨迹已全部出池：未结束回合仍只接收它的下一步
  （重复步/跳号步一律 `409`）；已结束回合的任何续报一律 `409`。
- 冲突步在任何池变更之前完成校验：**本步不入池、不追加容量计数、不触发淘汰**。
- 批量上报按顺序处理；某一步返回 `409`（或 `503`）时立即中止，响应 `detail` 带
  `index` 与 `accepted_before_error`；**此前已成功接收的步骤保留、不回滚**。
- 回合校验记录由独立的 `app/episode_registry.py` 管理，默认后端是带容量上限的
  LRU 内存表（`EPISODE_REGISTRY_MAX`，默认 100000，上限 1000000），常驻内存
  为 O(上限)，不随“已淘汰回合数”无限增长；`GET /api/state` 与 `/api/health`
  返回 `validation_records` / `validation_capacity` 可观测。
- 若某步所需的校验记录读/写失败（后端故障或 I/O 错误），服务返回
  **`503` 且 `retryable: true`**（单步为 `detail.retryable`，批量同构），
  失败步不提交、回合进度与池内片段保持不变；客户端重试同一步即可。抽批与
  TD 误差回写不经过校验台账，故障期间照常可用。
- `POST /api/reset` 清空回放池的同时清空校验记录（先清台账，台账失败时池不动，
  可重试）。片段编号仍跨 reset 单调递增。

### 片段

- 每个回合内部独立拼片段，**不会跨回合混合**。
- 从该回合最早未消费的步开始，取连续四步为一个片段；不足四步时若到达末步，
  片段截到末步为止（长度 1..3）。
- 每凑齐一个片段分配全局唯一编号，初始权重 `1.0`。
- 原始步按到达顺序 FIFO 计容量；满容量时淘汰最早入池的步。若被淘汰的步属于
  某个片段，该片段整条失效、不可再抽，也不接受误差回写。

### 抽批

- `POST /api/samples`，body `{"batch_size": n}`；训练器可指定批大小。
- 按同一时刻所有合格片段（权重 > 0）的权重**带放回**抽样。
- 每个样本返回 `fragment_id`、`trajectory`、`weight` 和单次抽中概率
  `probability = weight / 总权重`。
- 没有可抽片段时返回 `samples: []` 和 `waiting_for_data: true`，提示继续采集。

### TD 误差回写

- `POST /api/td-errors`，body `{"fragment_id", "td_error", "update_step"}`；
  或 `POST /api/td-errors/batch`（`{"reports": [...]}`）。
- 生效条件：片段仍在池中，且是该片段首次回报或 `update_step` **严格大于**
  上次生效的步号。
- 生效时权重改为 `|td_error| + 0.01`，记录本次生效步号。
- 跳过时返回 `applied: false` 与原因：
  - `fragment_not_in_buffer`（片段已不在池中）
  - `stale_update_step`（步号未超过上次生效值）
  - `negative_update_step` / `invalid_update_step`（步号非法）
- 响应同时带 `message` 中文说明。

### 状态与演示

- `GET /api/state?fragment_limit=N`：容量、池内步数、片段数、各片段权重、
  校验记录条数/上限、冲突与校验故障计数等。
- `GET /api/fragments/{id}`：单个片段详情。
- `POST /api/reset`：清空缓冲池与回合校验记录（演示/测试用）。
- `GET /`：演示网页，可样例入池、抽批、回填误差，并显示每次操作耗时
  （服务端 `elapsed_ms` 与浏览器往返耗时）。
- 网页内置 **“①+ 淘汰后续报演练”** 面板：一键跑完
  「小容量下上报两个回合 → 填充回合挤出旧轨迹 → 合法续报 200 →
  重复/跳号/已结束续报 409 且池与淘汰计数不变 → 混合批量部分成功不回滚 →
  抽批与 TD 回写」全流程，并提供四个单步冲突按钮和校验记录数指标。
  用小容量启动可秒级复现淘汰：

  ```bash
  BUFFER_CAPACITY=16 docker compose up --build
  # 或使用专用覆盖文件：
  docker compose -f docker-compose.yml -f docker-compose.demo.yml up --build
  ```

  然后打开 http://localhost:8000/ ，点击“一键演练”。

所有响应带 `X-Process-Time-Ms` 响应头；JSON 响应内另有 `elapsed_ms`。

## 并发

`ReplayBuffer` 用一把 `RLock` 保护入池、抽批和误差回写，三者可并发送达。
每次上报、抽批、回写都在同一把锁内完成；回合校验台账的读-校验-写也在该锁内、
且先于任何池变更，抽批返回的权重与概率来自同一个快照，不会读到半更新状态。
校验后端实现需自身保证线程安全（默认 LRU 后端只在该锁内被访问）。

## 目录

```
app/main.py              FastAPI 路由、请求模型、耗时中间件、503 故障映射
app/replay.py            回放池、片段拼装、加权抽样、TD 误差权重、入池事务顺序
app/episode_registry.py 回合序列校验台账：LRU 有界后端 + 可插拔存储协议
app/replay_errors.py     EpisodeSequenceError(409) / ValidationStoreError(503)
app/settings.py         BUFFER_CAPACITY、EPISODE_REGISTRY_MAX 等环境配置
static/index.html        演示网页（无外部依赖，含淘汰后续报演练面板）
tests/                   42 个用例（片段/容量/抽样/回写/并发/API + 淘汰后校验回归）
Dockerfile, docker-compose.yml, docker-compose.demo.yml
```

## 实测结果与未完成项

本次修复的验证均在本机（Python 3.11，已按 `requirements*.txt` 安装
FastAPI 0.165.2 / pytest 9.2.0 / httpx 0.29.0）实跑：

- `python -m pytest tests -q`：**42 passed**（原 29 个用例全部保持通过，
  新增 `tests/test_post_eviction.py` 13 个回归用例）。
- 以 `BUFFER_CAPACITY=16` 原生启动 `uvicorn app.main:app`（与 Dockerfile
  相同的启动命令），用 `/tmp/repro/live_demo.py` 对真实 HTTP 服务跑完整
  淘汰演练：**24 项断言全部 PASS**——旧目标片段 404、合法续报 200、
  重复/跳号/已结束续报均 409 且池内步数与累计淘汰数不变、混合批量 409
  `index=1` 且 `accepted_before_error` 含 1 步、抽批与 TD 回写成功、
  首页含演练面板。
- 用 jsdom 加载真实 `static/index.html` 并点击“一键演练”：页面脚本零报错，
  演练日志与上述服务端结果一致，手动“重报重复步”按钮返回 409。
- 校验记录故障：另起一个注入故障后端的真实 uvicorn（:8001），单步上报返回
  `503 {"retryable":true,...}`、批量返回带 `index/accepted_before_error` 的
  503；故障期间池内片段完好（4 步/1 片段），抽批正常、TD 回写生效
  （权重 1.0 → 3.21）。对应的单元/API 用例覆盖读失败、写失败后重试只前进一次、
  批量故障保留前序步骤、以及 reset 时台账清除失败返回 503 且池不被清空。
  另有 6 生产者 + 4 训练器 + 1 重置线程的并发压测（小容量、含冲突与 LRU 上限）
  无异常、台账记录数不超过上限。

未完成 / 环境限制：

- 本沙箱内**没有 Docker CLI 与 Docker 守护进程**（无 `/var/run/docker.sock`，
  也无 root/sudo 安装），因此 `docker compose up --build` 未在本机实际启动；
  已用 PyYAML 校验 `docker-compose.yml` 与 `docker-compose.demo.yml`
  及合并后的环境变量，并以容器内同款 uvicorn 命令完成等价实测。
  在有 Docker 的环境执行 README 中的两条 compose 命令即可复现网页演练。
- 校验台账默认采用有界 LRU（默认上限 100000 回合）以满足常驻内存不随淘汰
  回合数增长；超过上限的最久未用回合记录会被回收，届时该极旧回合的序列约束
  不再有台账保护（LRU 策略的固有取舍；演练与常规采集的回合数远低于上限，
  且可通过 `EPISODE_REGISTRY_MAX` 调大）。若要求任意历史回合都永久校验，
  可实现 `ValidationBackend` 协议的磁盘/SQLite 后端注入 `ReplayBuffer`。
