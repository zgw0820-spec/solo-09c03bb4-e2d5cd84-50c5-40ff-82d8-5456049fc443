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

- `GET /api/state?fragment_limit=N`：容量、池内步数、片段数、各片段权重等。
- `GET /api/fragments/{id}`：单个片段详情。
- `POST /api/reset`：清空缓冲池（演示/测试用）。
- `GET /`：演示网页，可样例入池、抽批、回填误差，并显示每次操作耗时
  （服务端 `elapsed_ms` 与浏览器往返耗时）。

所有响应带 `X-Process-Time-Ms` 响应头；JSON 响应内另有 `elapsed_ms`。

## 并发

`ReplayBuffer` 用一把 `RLock` 保护入池、抽批和误差回写，三者可并发送达。
每次上报、抽批、回写都在同一把锁内完成，抽批返回的权重与概率来自同一个快照，
不会读到半更新状态。

## 目录

```
app/main.py      FastAPI 路由、请求模型、耗时中间件
app/replay.py    回放池、片段拼装、加权抽样、TD 误差权重
app/settings.py  BUFFER_CAPACITY 等环境配置
static/index.html 演示网页（无外部依赖）
tests/           28 个用例（片段/容量/抽样/回写/并发/API）
Dockerfile, docker-compose.yml
```

## 实测结果与未完成项

见交付说明（本次运行环境无 Docker 守护进程，容器启动未实测）。
